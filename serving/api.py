"""화면(React)이 부르는 게시글 만들기 API. 주소와 값은 docs/api-spec.md를 따른다.

켜고 끄는 방법은 serving/README.md.
"""
import argparse
import gc
import io
import logging
import os
import queue
import re
import secrets
import subprocess
import sys
import threading
import time
import tomllib
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

from fastapi import Body, Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.generative_ai.llm.hashtags import generate_hashtags  # noqa: E402
from models.generative_ai.llm.product_captions import generate_product_captions, rewrite_product_captions  # noqa: E402
from models.generative_ai.llm.store_bios import generate_store_bios  # noqa: E402
from models.generative_ai.llm.usage_suggestions import generate_usage_suggestions_with_reasons  # noqa: E402
from instagram_photo import delete_from_instagram_bucket, upload_for_instagram  # noqa: E402
from instagram_publish import MAX_PHOTOS, InstagramError, publish_carousel, publish_photo  # noqa: E402

PRESETS_FILE = ROOT / "models/generative_ai/camera_angle_presets/angle_presets.toml"
OUTPUT_DIR = Path(os.environ.get("API_OUTPUT_DIR", "/data/outputs/jobs"))
MAX_BYTES = 10 * 1024 * 1024
MAX_SIDE = 1024  # 원본 크기 그대로면 VM 메모리를 넘을 수 있다
FORMATS = {"JPEG", "PNG", "WEBP"}
ANGLE_FAILED = "이 각도는 만들지 못했습니다."
JOB_FAILED = "게시글을 만들지 못했습니다. 다시 시도해 주세요."
CAPTION_FAILED = "문구를 만들지 못했습니다. 다시 시도해 주세요."
USAGE_FAILED = "활용 예시 사진을 만들지 못했습니다."
USAGE_TIMEOUT = 900  # 활용 예시 한 개당. 최대 세 번의 문장 인코딩·모델 불러오기·생성과 검사·수정 시간을 포함합니다. 넘으면 멈추고 실패로 둔다
REDO_PHOTO_FAILED = "사진을 다시 만들지 못했습니다. 이전 사진은 그대로입니다."
REDO_CAPTION_FAILED = "문구를 다시 쓰지 못했습니다. 이전 문구는 그대로입니다."
MAX_REQUEST = 200
MAX_STORE_NAME = 30  # 인스타그램 이름 칸 길이. 화면의 가게 이름 제한과 같다
MAX_STORE_TEXT = 150  # 업종, 분위기, 사장님이 쓴 소개(인스타그램 소개 칸 길이)
PUBLISH_FAILED = "인스타그램에 올리지 못했습니다. 다시 시도해 주세요."
CANCELLED = "만들기를 그만두었습니다."
POSTS = ("product_photo", "usage_example")

log = logging.getLogger("api")


def read_presets() -> list[dict]:
    with open(PRESETS_FILE, "rb") as f:
        table = tomllib.load(f)
    return [{"id": k, "label": v["label"], "method": v["method"]} for k, v in table.items() if k != "original"]


PRESETS = read_presets()
PRESET_IDS = {p["id"] for p in PRESETS}

# ponytail: 작업 상태는 메모리에만 둔다. 서버를 다시 켜면 사라진다 (문서에 적힌 동작).
jobs: dict[str, dict] = {}
waiting: list[str] = []  # 순서를 기다리는 작업 번호
running = 0
lock = threading.Lock()
work: queue.Queue = queue.Queue()
usage_process: subprocess.Popen | None = None  # 지금 도는 활용 예시 사진 프로세스. 취소하면 끝낸다


class Cancelled(Exception):
    """취소 요청을 받은 작업을 단계 사이에서 멈춘다."""


def stop_if_cancelled(job: dict) -> None:
    if job["cancel"]:
        raise Cancelled


def no_angle_model(photo: Image.Image, angle: str, seed: int = 0) -> Image.Image:
    raise RuntimeError("각도 모델을 불러오지 않았습니다 (--no-models)")


make_angle = no_angle_model  # 서버를 켤 때 모델을 불러 바꾼다. 테스트는 가짜로 바꾼다.
retouch_photo = None  # 서버를 켤 때 보정 모델을 불러 채운다. None이면 보정 없이 원본을 쓴다.
make_usage_photo = None  # 서버를 켤 때 채운다. None이면 활용 예시 사진을 만들지 않는다(image_url은 null).


def load_gpu_models() -> None:
    """각도 모델과 보정 모델을 올린다. 각도 모델이 실패하면 예외를 그대로 올린다(켤 때는 서버가 멈추게)."""
    global make_angle, retouch_photo
    make_angle = load_angle_model()
    try:
        retouch_photo = load_retouch_model()
    except Exception:
        # 보정은 없어도 되는 기능이라 실패해도 서버는 켠다. 대표 사진은 원본으로 나간다(단비님 리뷰 반영).
        log.exception("보정 모델을 불러오지 못했습니다. 보정 없이 켭니다.")


def free_gpu_models() -> None:
    """모델을 잡고 있는 함수를 놓아 그래픽 메모리를 비운다. 작업은 한 번에 하나라 그동안 다른 작업이 모델을 쓰지 않는다."""
    global make_angle, retouch_photo
    make_angle, retouch_photo = no_angle_model, None
    gc.collect()
    if "torch" in sys.modules:  # 모델을 올렸다면 이미 불러와 있다. 테스트에서는 없다
        sys.modules["torch"].cuda.empty_cache()


def usage_items(text: str) -> list[str]:
    """활용 예시 칸을 쉼표로 나눈다(화면 postForm.js의 usageItems와 같다). 겹치면 한 번만 둔다."""
    return list(dict.fromkeys(item.strip() for item in re.split(r"[,，、]", text) if item.strip()))


def usage_photo_process(folder: Path, usages: list[str], seed: int = 0) -> list[Image.Image | None]:
    """활용 예시마다 한 장씩 만든다. 해석·MOSS 생성·검사는 별도 프로세스 하나로 돌린다(MOSS는 다시 그리는 회차마다 한 번). 죽어도 서버는 남는다.
    서버 모델(약 10GB)과 MOSS 문장 인코더(15.6GB)를 같이 올리면 L4(23GB)를 넘으므로(11/30 측정)
    그동안 서버 모델을 내리고, 끝나면 다시 올린다. seed는 설정의 시드에 더할 값이다(다시 만들 때 그림을 바꾼다).
    ponytail: 요청마다 각도 모델을 다시 불러온다. 느리면 MOSS를 문장 인코딩만 따로 하거나 GPU를 나누는 방법을 본다."""
    global usage_process
    raws = [folder / f"usage_raw_{i}.png" for i in range(len(usages))]
    for raw in raws:  # 지난번 사진이 남아 있으면 이번에 검사에서 떨어진 사진 대신 나간다
        raw.unlink(missing_ok=True)
    free_gpu_models()
    try:
        with open(folder / "usage.log", "w", encoding="utf-8") as out:
            # run 대신 Popen: 취소 요청이 오면 다른 스레드가 이 프로세스를 끝낼 수 있게 잡아 둔다
            process = subprocess.Popen([sys.executable, str(ROOT / "serving/usage_photo.py"), str(folder), str(seed), *usages],
                                       cwd=ROOT, stdout=out, stderr=subprocess.STDOUT)
            with lock:
                usage_process = process
                if any(job["cancel"] for job in jobs.values()):  # 서버 모델을 내리는 사이에 들어온 취소 (원영님 리뷰)
                    process.terminate()
            try:
                code = process.wait(timeout=USAGE_TIMEOUT * len(usages))
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                raise
            finally:
                with lock:
                    usage_process = None
            if code != 0:
                raise subprocess.CalledProcessError(code, process.args)
    finally:
        started = time.perf_counter()
        try:
            load_gpu_models()
        except Exception:
            # 다시 못 올려도 서버는 남긴다. 이후 각도는 "만들지 못했습니다"로 나간다
            log.exception("각도 모델을 다시 불러오지 못했습니다")
        log.info("모델 다시 올리기 %.1f초", time.perf_counter() - started)
    return [Image.open(raw) if raw.exists() else None for raw in raws]  # 없으면 검사에서 세 번 다 떨어진 사진


def load_retouch_model():
    """보정 모델은 한 번만 불러 두고, 사진마다 함수만 부른다. 업스케일은 빼고 1024 사진에 건다(11/27 회의 결정)."""
    from models.generative_ai.photo_retouch.retouch import load_models, retouch

    started = time.perf_counter()
    models = load_models()
    log.info("보정 모델 불러오기 %.1f초", time.perf_counter() - started)

    def run(photo):
        return retouch(photo, models)["image"]

    return run


def load_angle_model():
    """민기님 PR #13 방식: 모델은 한 번만 불러 두고, 각도마다 함수만 부른다."""
    from models.generative_ai.camera_angle_presets.change_camera_angle import change_camera_angle, load_models
    from models.generative_ai.camera_angle_presets.settings import load_settings as angle_settings

    started = time.perf_counter()
    models = load_models(depth=True, generation=True)
    log.info("각도 모델 불러오기 %.1f초", time.perf_counter() - started)

    base_seed = angle_settings()["generation"]["seed"]

    def angle(photo, name, seed=0):
        # 한 장씩 불러야 고른 순서대로, 끝난 각도부터 화면에 보낼 수 있다. seed는 설정의 시드에 더할 값(다시 만들 때 그림을 바꾼다)
        results, _ = change_camera_angle(photo, [name], models, seed=base_seed + seed)
        return results[0].image

    return angle


def make_texts(job_id: str, fields: dict) -> tuple[dict, dict, str | None]:
    """문구 두 편과 해시태그를 만든다. 문구가 실패하면 빈 문구와 이유를 돌려주고, 사진 결과는 그대로 둔다."""
    started = time.perf_counter()
    try:
        try:
            captions = generate_product_captions(**fields)
        except Exception:
            log.warning("%s 문구 생성 실패, 한 번 더 시도합니다", job_id, exc_info=True)
            captions = generate_product_captions(**fields)
    except Exception:
        log.exception("%s 문구 실패", job_id)
        return {"product_caption": "", "usage_caption": ""}, {"product_photo": [], "usage_example": []}, CAPTION_FAILED
    log.info("%s 문구 %.1f초", job_id, time.perf_counter() - started)
    started = time.perf_counter()
    # 해시태그 함수는 실패해도 예외 없이 빈 목록을 돌려준다. 빈 목록이면 화면이 해시태그 줄을 숨긴다.
    tags = generate_hashtags(fields["product_name"], fields["usage_example"],
                             captions["product_caption"], captions["usage_caption"])
    log.info("%s 해시태그 %.1f초", job_id, time.perf_counter() - started)
    return captions, tags, None


def file_url(job_id: str, name: str) -> str:
    return f"/jobs/{job_id}/files/{name}"


def versioned(name: str, n: int) -> str:
    """다시 만든 사진은 새 이름으로 저장한다. 이름이 같으면 브라우저가 이전 사진을 보여 줄 수 있다."""
    return name if n == 1 else name.replace(".png", f"_{n}.png")


def make_usage_examples(job_id: str, folder: Path, usages: list[str], which: list[int], n: int = 1) -> list[dict]:
    """usages 중 which 번째 활용 예시 사진을 만들고 보정한다. 실패하면 그 사진들에 이유만 적고, 대표 사진과 문구는 그대로 둔다.
    n은 몇 번째로 만드는지다. 다시 만들 때는 시드를 바꾸고 새 이름으로 저장한다."""
    def item(i: int, url: str | None = None, error: str | None = None) -> dict:
        return {"usage": usages[i], "image_url": url, "error": error}

    if make_usage_photo is None:
        return [item(i) for i in which]
    started = time.perf_counter()
    try:
        photos = make_usage_photo(folder, [usages[i] for i in which], n - 1)
    except Exception:
        log.exception("%s 활용 예시 사진 실패", job_id)
        return [item(i, error=USAGE_FAILED) for i in which]
    log.info("%s 활용 예시 %d장 생성 %.1f초", job_id, len(which), time.perf_counter() - started)
    items = []
    for i, photo in zip(which, photos):
        if photo is None:
            items.append(item(i, error=USAGE_FAILED))
            continue
        if retouch_photo is not None:
            try:
                photo = retouch_photo(photo)
            except Exception:
                log.exception("%s 활용 예시 보정 실패, 생성 원본을 씁니다", job_id)
        name = versioned(f"usage_example_{i}.png", n)
        photo.save(folder / name)
        items.append(item(i, file_url(job_id, name)))
    return items


def usage_photo_summary(images: list[dict]) -> tuple[str | None, str | None]:
    """게시글의 image_url(만든 첫 장)과, 한 장도 못 만들었을 때의 이유."""
    made = [shot["image_url"] for shot in images if shot["image_url"]]
    failed = any(shot["error"] for shot in images)
    return (made[0] if made else None), (USAGE_FAILED if failed and not made else None)


def run_job(job_id: str) -> None:
    job = jobs[job_id]
    folder = OUTPUT_DIR / job_id
    photo = Image.open(folder / "input.png")
    post = job["product_photo"]
    shown = photo  # 대표 사진만 보정한다. 각도 사진은 보정 전 원본으로 만든다.
    job["stage"] = "retouch"
    if retouch_photo is not None:
        try:
            shown = retouch_photo(photo)
        except Exception:
            log.exception("%s 보정 실패, 원본을 씁니다", job_id)
    shown.save(folder / "product_photo.png")
    post["image_url"] = file_url(job_id, "product_photo.png")

    job["stage"] = "angles"
    for angle in job["angles"]:
        stop_if_cancelled(job)  # 각도 모델은 이 프로세스 안에서 돌아 중간에 끊지 못한다. 한 장이 끝난 뒤 멈춘다
        started = time.perf_counter()
        try:
            name = f"angle_{angle}.png"
            make_angle(photo, angle).save(folder / name)
            item = {"angle": angle, "image_url": file_url(job_id, name), "error": None}
        except Exception:
            log.exception("%s 각도 %s 실패", job_id, angle)
            item = {"angle": angle, "image_url": None, "error": ANGLE_FAILED}
        log.info("%s 각도 %s %.1f초", job_id, angle, time.perf_counter() - started)
        with lock:
            post["angle_images"].append(item)

    stop_if_cancelled(job)
    if job["usage_photo"]:
        job["stage"] = "usage_photo"
    usages = job["usages"]
    images = make_usage_examples(job_id, folder, usages, list(range(len(usages))))
    stop_if_cancelled(job)  # 취소로 끝낸 활용 예시 프로세스는 실패로 돌아온다. 문구로 넘어가지 않는다
    usage_url, usage_error = usage_photo_summary(images)
    job["stage"] = "texts"
    captions, tags, error = make_texts(job_id, job["fields"])
    stop_if_cancelled(job)  # 문구를 쓰는 중에 들어온 취소 (원영님 리뷰)
    usage = {"image_url": usage_url, "usage_images": images, "caption": captions["usage_caption"],
             "error": error or usage_error, "hashtags": tags["usage_example"]}
    with lock:
        post["caption"], post["hashtags"], post["error"] = captions["product_caption"], tags["product_photo"], error
        job["usage_example"], job["status"], job["stage"] = usage, "ready", None


def redo_photo(job_id: str, post: str, angle: str | None, n: int, usage: int = 0) -> None:
    """고른 사진 한 장만 다시 만든다. 활용 예시는 usage 번째 사진이다. 실패하면 예외를 올리고, 이전 결과는 그대로 둔다."""
    job = jobs[job_id]
    folder = OUTPUT_DIR / job_id
    photo = Image.open(folder / "input.png")
    if post == "usage_example":
        job["stage"] = "usage_photo"
        [shot] = make_usage_examples(job_id, folder, job["usages"], [usage], n)
        stop_if_cancelled(job)
        if shot["error"]:
            raise RuntimeError(shot["error"])
        with lock:
            post = job["usage_example"]
            post["usage_images"][usage] = shot
            post["image_url"], _ = usage_photo_summary(post["usage_images"])
            if post["error"] == USAGE_FAILED:  # 문구 실패 이유는 남긴다
                post["error"] = None
    else:  # 대표 사진은 다시 만들지 않는다. 보정에 시드가 없어 같은 사진이 나온다(12/2 단비님과 정함)
        job["stage"] = "angles"
        name = versioned(f"angle_{angle}.png", n)
        make_angle(photo, angle, n - 1).save(folder / name)
        stop_if_cancelled(job)  # 다 만들었어도 취소했으면 이전 사진을 둔다
        with lock:
            shots = job["product_photo"]["angle_images"]
            i = next(i for i, shot in enumerate(shots) if shot["angle"] == angle)
            shots[i] = {"angle": angle, "image_url": file_url(job_id, name), "error": None}


def redo_caption(job_id: str, post: str, request: str) -> None:
    """고른 게시글의 문구를 다시 쓰고, 문구가 바뀐 게시글의 해시태그만 바꾼다. 실패하면 예외를 올리고 이전 문구는 그대로 둔다."""
    job = jobs[job_id]
    job["stage"] = "texts"
    posts = {"product_photo": job["product_photo"], "usage_example": job["usage_example"]}
    keys = {"product_photo": "product_caption", "usage_example": "usage_caption"}
    current = {keys[p]: posts[p]["caption"] for p in POSTS if posts[p]["caption"]}  # 처음에 못 만든 문구(빈 문자열)는 새로 쓴다
    started = time.perf_counter()
    try:
        rewritten = rewrite_product_captions(**job["fields"], target=post, revision_request=request, current_captions=current)
    except Exception:
        # 12/4 시연에서 한 번 실패했고 원인은 확인하지 못했다(AD-85). 한 번 더 해 보고, 또 실패하면 예외를 올린다.
        log.warning("%s 문구 다시 쓰기 실패, 한 번 더 시도합니다", job_id, exc_info=True)
        rewritten = rewrite_product_captions(**job["fields"], target=post, revision_request=request, current_captions=current)
    captions = {**current, **rewritten}
    log.info("%s 문구 다시 쓰기 %.1f초", job_id, time.perf_counter() - started)
    tags = generate_hashtags(job["fields"]["product_name"], job["fields"]["usage_example"],
                             captions.get("product_caption", ""), captions.get("usage_caption", ""))
    stop_if_cancelled(job)
    with lock:
        for p in POSTS if post == "both" else (post,):
            target = posts[p]
            target["caption"], target["hashtags"] = captions[keys[p]], tags[p]
            if target["error"] == CAPTION_FAILED:  # 처음 문구 실패 이유를 지운다. 활용 예시 사진이 없으면 그 이유를 남긴다
                no_photo = p == "usage_example" and job["usage_photo"] and target["image_url"] is None
                target["error"] = USAGE_FAILED if no_photo else None


def worker() -> None:
    global running
    while True:
        job_id, redo, redo_failed = work.get()  # redo가 None이면 새 작업, 아니면 다시 만들 함수
        with lock:  # 대기열에서 빼기와 running 표시를 한 번에. 사이에 조회가 끼면 queue_position을 못 구한다
            if jobs[job_id]["skip"]:  # 기다리다 취소된 차례. 취소할 때 waiting에서 이미 뺐다
                jobs[job_id]["skip"] -= 1
                continue
            waiting.remove(job_id)
            running += 1
            jobs[job_id]["status"] = "running"
            if redo is None:
                jobs[job_id]["product_photo"] = {
                    "image_url": None, "angle_images": [], "caption": "", "hashtags": [], "error": None}
        started = time.perf_counter()
        try:
            if redo is None:
                run_job(job_id)
            else:
                redo()
                with lock:
                    jobs[job_id].update(status="ready", stage=None)
        except Exception:
            with lock:
                job = jobs[job_id]
                if job["cancel"]:
                    # 새 작업은 그만둔 상태로, 다시 만들기는 이전 결과가 있으니 ready로 돌린다
                    log.info("%s 취소", job_id)
                    if redo is None:
                        job.update(status="cancelled", message=CANCELLED, stage=None)
                    else:
                        job.update(status="ready", stage=None)
                elif redo is None:
                    log.exception("%s 실패", job_id)
                    jobs[job_id].update(status="failed", message=JOB_FAILED, stage=None)
                else:  # 다시 만들기가 실패해도 이전 결과는 남아 있으니 ready로 돌린다
                    log.exception("%s 실패", job_id)
                    jobs[job_id].update(status="ready", redo_error=redo_failed, stage=None)
        finally:
            with lock:
                running -= 1
                jobs[job_id]["cancel"] = False  # 다 끝난 뒤 들어온 취소 요청은 결과를 바꾸지 않는다
            log.info("%s 끝 %.1f초", job_id, time.perf_counter() - started)


def create_app() -> FastAPI:
    @asynccontextmanager
    async def lifespan(app):
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        threading.Thread(target=worker, daemon=True).start()
        yield

    app = FastAPI(title="게시글 만들기 API", lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:8504", "http://127.0.0.1:8504"],
                       allow_methods=["*"], allow_headers=["*"])

    @app.exception_handler(RequestValidationError)
    async def korean_422(request: Request, exc: RequestValidationError):
        return JSONResponse(status_code=422, content={"detail": "입력 형식이 올바르지 않습니다."})

    def bad(message: str):
        raise HTTPException(status_code=422, detail=message)

    async def has_usage_details(request: Request) -> bool:
        # Form parsing treats an empty string as missing, but an explicitly sent field takes precedence.
        form = await request.form()
        return "usage_selections" in form or "usage_note" in form

    @app.post("/jobs", status_code=202)
    def create_job(
        photo: UploadFile | None = File(None),
        product_name: str = Form(""),
        unit: str = Form(""),
        price_krw: str = Form(""),
        usage_example: str = Form(""),
        notes: str = Form(""),
        angles: list[str] = Form([]),
        usage_selections: list[str] | None = Form(None),
        usage_note: str | None = Form(None),
        use_usage_details: bool = Depends(has_usage_details),
    ):
        if photo is None:
            bad("제품 사진을 올려 주세요.")
        selections = [label.strip() for label in (usage_selections or [])]
        usage_memo = (usage_note or "").strip()
        if any(not label for label in selections):
            bad("선택한 활용 예시는 비워 둘 수 없습니다.")
        if use_usage_details:
            usage_parts = ([usage_memo] if usage_memo else []) + selections
            usage_example = ", ".join(usage_parts)
            usages = list(dict.fromkeys(usage_parts))
        else:
            usages = usage_items(usage_example)
        # 화면에 그대로 보여주므로 값 이름 대신 화면에 보이는 이름으로 쓴다
        for label, value in (("품목 이름을", product_name), ("단위를", unit), ("활용 예시를", usage_example)):
            if not value.strip():
                bad(f"{label} 입력해 주세요.")
        if not usages:
            bad("활용 예시를 입력해 주세요.")
        if len(usages) > MAX_PHOTOS:  # 활용 예시 사진은 한 게시글에 모두 올라간다
            bad(f"활용 예시는 {MAX_PHOTOS}개까지 고를 수 있습니다.")
        price = price_krw.strip()
        if not price.isdecimal() or int(price) <= 0:
            bad("가격은 0보다 큰 숫자로 입력해 주세요.")
        unknown = [a for a in angles if a not in PRESET_IDS]
        if unknown:
            bad(f"없는 각도입니다: {', '.join(unknown)}")

        data = photo.file.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            bad("사진은 10MB 이하여야 합니다.")
        try:
            image = Image.open(io.BytesIO(data))
            if image.format not in FORMATS:
                bad("사진은 jpg, png, webp 파일이어야 합니다.")
            image = ImageOps.exif_transpose(image).convert("RGB")
        except HTTPException:
            raise
        except Exception:
            bad("사진 파일을 읽을 수 없습니다.")
        image.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)  # 긴 변을 1024로. 작으면 그대로

        job_id = f"{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(3)}"
        folder = OUTPUT_DIR / job_id
        folder.mkdir(parents=True)
        image.save(folder / "input.png")
        fields = {"product_name": product_name.strip(), "unit": unit.strip(), "price_krw": int(price),
                  "usage_example": usage_example.strip(), "notes": notes.strip()}
        if use_usage_details:
            fields.update(usage_selections=selections, usage_note=usage_memo)
        with lock:
            jobs[job_id] = {"job_id": job_id, "status": "queued", "message": "", "product_photo": None,
                            "usage_example": None, "fields": fields, "usages": usages, "angles": list(angles), "published": {},
                            "stage": None, "usage_photo": make_usage_photo is not None,
                            "redo_error": None, "made": 1, "cancel": False, "skip": 0}
            waiting.append(job_id)
        work.put((job_id, None, None))
        return {"job_id": job_id}

    @app.get("/jobs/{job_id}")
    def job_status(job_id: str):
        with lock:
            job = jobs.get(job_id)
            if job is None:
                raise HTTPException(status_code=404, detail="없는 작업 번호입니다.")
            post = job["product_photo"]
            return {
                "job_id": job_id,
                "status": job["status"],
                "message": job["message"],
                "queue_position": waiting.index(job_id) + running if job["status"] == "queued" else None,
                "stage": job["stage"],
                "usage_photo": job["usage_photo"],
                "redo_error": job["redo_error"],
                "product_photo": post and {**post, "angle_images": list(post["angle_images"]),
                                           "hashtags": list(post["hashtags"])},
                "usage_example": job["usage_example"] and {
                    **job["usage_example"], "usage_images": list(job["usage_example"]["usage_images"])},
            }

    @app.get("/jobs/{job_id}/files/{name}")
    def job_file(job_id: str, name: str):
        path = OUTPUT_DIR / job_id / name
        if job_id not in jobs or name != Path(name).name or not name.endswith(".png") or not path.is_file():
            raise HTTPException(status_code=404, detail="없는 파일입니다.")
        return FileResponse(path, media_type="image/png")

    @app.post("/jobs/{job_id}/redo/photo", status_code=202)
    def redo_photo_request(job_id: str, post: str = Body("", embed=True), angle: str | None = Body(None, embed=True),
                           usage: str | None = Body(None, embed=True)):
        with lock:
            job = jobs.get(job_id)
            if job is None:
                raise HTTPException(status_code=404, detail="없는 작업 번호입니다.")
            if post not in POSTS or (post == "product_photo" and angle not in job["angles"]) or (
                    post == "usage_example" and usage is not None and usage not in job["usages"]):
                bad("어느 사진을 다시 만들지 알 수 없습니다.")
            if job["status"] != "ready":
                raise HTTPException(status_code=409, detail="지금 만드는 중이라 끝난 뒤에 다시 만들 수 있습니다.")
            if post == "usage_example" and not job["usage_photo"]:
                raise HTTPException(status_code=409, detail="지금 서버는 활용 예시 사진을 만들지 않습니다.")
            # 같은 작업의 값을 동시에 바꾸지 않게 새 작업과 같은 줄에 선다(12/1 단비님과 정함)
            job["made"] += 1
            n, shot = job["made"], None if post == "usage_example" else angle
            which = job["usages"].index(usage) if usage is not None else 0  # 고르지 않으면 첫 활용 예시
            job.update(status="queued", redo_error=None)
            waiting.append(job_id)
        work.put((job_id, lambda: redo_photo(job_id, post, shot, n, which), REDO_PHOTO_FAILED))
        return {"job_id": job_id}

    @app.post("/jobs/{job_id}/redo/caption", status_code=202)
    def redo_caption_request(job_id: str, post: str = Body("", embed=True), request: str = Body("", embed=True)):
        with lock:
            job = jobs.get(job_id)
            if job is None:
                raise HTTPException(status_code=404, detail="없는 작업 번호입니다.")
            if post not in (*POSTS, "both"):
                bad("어느 문구를 다시 쓸지 알 수 없습니다.")
            if len(request.strip()) > MAX_REQUEST:
                bad(f"요청은 {MAX_REQUEST}자 이하로 적어 주세요.")
            if job["status"] != "ready":
                raise HTTPException(status_code=409, detail="지금 만드는 중이라 끝난 뒤에 다시 만들 수 있습니다.")
            job.update(status="queued", redo_error=None)  # 문구만 쓸 때도 같은 작업의 값을 동시에 바꾸지 않게 같은 줄에 선다
            waiting.append(job_id)
        work.put((job_id, lambda: redo_caption(job_id, post, request.strip()), REDO_CAPTION_FAILED))
        return {"job_id": job_id}

    @app.post("/jobs/{job_id}/cancel")
    def cancel_job(job_id: str):
        """만들던 작업을 그만둔다. 기다리는 중이면 바로 빠지고, 만드는 중이면 지금 단계가 끝나는 대로 멈춘다(AD-95)."""
        with lock:
            job = jobs.get(job_id)
            if job is None:
                raise HTTPException(status_code=404, detail="없는 작업 번호입니다.")
            if job["status"] == "queued":
                waiting.remove(job_id)
                job["skip"] += 1  # 대기열(work)에 남은 차례는 worker가 꺼낼 때 건너뛴다
                if job["product_photo"] is None:  # 새 작업
                    job.update(status="cancelled", message=CANCELLED)
                else:  # 다시 만들기: 이전 결과가 그대로 있다
                    job.update(status="ready")
            elif job["status"] == "running":
                job["cancel"] = True
                if usage_process is not None:  # 활용 예시 사진은 따로 도는 프로세스라 바로 끝낸다
                    usage_process.terminate()
            else:
                raise HTTPException(status_code=409, detail="이미 끝난 작업입니다.")
            return {"job_id": job_id, "status": job["status"]}

    @app.post("/jobs/{job_id}/publish")
    def publish(job_id: str, post: str = Body("", embed=True), angles: list[str] | None = Body(None, embed=True)):
        """게시글 하나를 인스타그램에 올린다. angles를 주면 대표 사진 뒤에 그 각도 사진을 붙여 여러 장으로 올린다."""
        if post not in POSTS:
            bad("어느 게시글을 올릴지 알 수 없습니다.")
        angles = angles or []
        if angles and post != "product_photo":
            bad("각도 사진은 제품 소개 게시글에만 있습니다.")
        if len(set(angles)) != len(angles):
            bad("같은 각도를 두 번 고를 수 없습니다.")
        if len(angles) > MAX_PHOTOS - 1:
            bad(f"사진은 게시글 하나에 {MAX_PHOTOS}장까지 올릴 수 있습니다.")

        def refuse(message: str):
            raise HTTPException(status_code=409, detail=message)

        with lock:
            job = jobs.get(job_id)
            if job is None:
                raise HTTPException(status_code=404, detail="없는 작업 번호입니다.")
            if job["status"] != "ready":
                refuse("게시글이 다 만들어진 뒤에 올릴 수 있습니다.")
            item = job[post]
            if item["error"] or not item["image_url"] or not item["caption"]:
                refuse("사진이나 문구가 없는 게시글은 올릴 수 없습니다.")
            shots = {shot["angle"]: shot for shot in item.get("angle_images", [])}
            for angle in angles:
                if angle not in shots:
                    bad("이 게시글에 없는 각도입니다.")
                if not shots[angle]["image_url"]:
                    refuse("만들지 못한 각도 사진은 올릴 수 없습니다.")
            if post in job["published"]:  # 버튼을 두 번 눌러도 같은 글이 두 번 올라가지 않게 한다
                refuse("이미 인스타그램에 올렸거나 올리는 중인 게시글입니다.")
            job["published"][post] = None  # 올리는 중
            # 대표 사진이 첫 장이고, 각도 사진은 화면에 보이는 순서(만든 순서)대로 붙인다.
            # 활용 예시는 만든 사진을 고른 순서대로 모두 올린다
            names = ([item["image_url"]] + [shots[angle]["image_url"] for angle in shots if angle in angles]
                     if post == "product_photo" else [shot["image_url"] for shot in item["usage_images"] if shot["image_url"]])
            photos = [OUTPUT_DIR / job_id / name.rsplit("/", 1)[-1] for name in names]
            caption = "\n\n".join(part for part in (item["caption"], " ".join(item["hashtags"])) if part)

        urls = []
        try:
            for photo in photos:
                urls.append(upload_for_instagram(photo))
            result = publish_photo(urls[0], caption) if len(urls) == 1 else publish_carousel(urls, caption)
        except Exception as e:
            log.exception("%s %s 게시 실패", job_id, post)
            with lock:
                del job["published"][post]  # 다시 시도할 수 있게 한다
            detail = str(e) if isinstance(e, InstagramError) else PUBLISH_FAILED
            raise HTTPException(status_code=502, detail=detail) from None
        finally:
            for url in urls:  # Meta가 사진을 가져간 뒤라 버킷에서 바로 지운다. 못 지워도 주소는 1시간 뒤에 닫힌다
                try:
                    delete_from_instagram_bucket(url)
                except Exception:
                    log.exception("%s 버킷 사진을 지우지 못했습니다", job_id)
        with lock:
            job["published"][post] = result
        log.info("%s %s 게시 (사진 %d장) %s", job_id, post, len(urls), result["permalink"])
        return {"post": post, **result}

    @app.get("/presets")
    def presets():
        return PRESETS

    @app.get("/usage-suggestions")
    def usage_suggestions(product_name: str = ""):
        # 그래픽 카드를 쓰지 않는다. 실패하면 빈 목록을 돌려준다(화면은 직접 입력만 보여 준다).
        if not product_name.strip():
            bad("품목 이름을 입력해 주세요.")
        # 모델은 한 번만 부른다. suggestions(이름만)는 이유를 아직 안 읽는 화면을 위해 그대로 둔다
        items = generate_usage_suggestions_with_reasons(product_name)
        return {"suggestions": [item["name"] for item in items], "items": items}

    @app.get("/store/bio-suggestions")
    def store_bio_suggestions(store_name: str = "", category: str = "", mood: str = "", note: str = ""):
        # 인스타그램 API로는 프로필을 바꿀 수 없어서, 소개글 후보를 돌려주고 사장님이 복사해 붙여 넣는다.
        # 그래픽 카드를 쓰지 않는다. 실패하면 빈 목록을 돌려준다(화면은 직접 쓴 소개만 보여 준다).
        if not store_name.strip():
            bad("가게 이름을 입력해 주세요.")
        if len(store_name.strip()) > MAX_STORE_NAME or any(len(value.strip()) > MAX_STORE_TEXT for value in (category, mood, note)):
            bad(f"가게 이름은 {MAX_STORE_NAME}자, 나머지 칸은 {MAX_STORE_TEXT}자 이하로 적어 주세요.")
        return {"bios": generate_store_bios(store_name, category=category, mood=mood, note=note)}

    return app


if __name__ == "__main__":
    import uvicorn

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--no-models", action="store_true", help="각도 모델을 불러오지 않는다")
    p.add_argument("--no-usage-photo", action="store_true", help="활용 예시 사진(MOSS)을 만들지 않는다")
    p.add_argument("--port", type=int, default=8003)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    for key in ("OPENAI_API_KEY", "GEMINI_API_KEY"):
        if not os.environ.get(key):
            log.warning("%s가 없습니다. README의 켜기 순서대로 키 파일을 불러와야 문구와 해시태그가 나옵니다.", key)
    for key in ("INSTAGRAM_ACCESS_TOKEN", "INSTAGRAM_USER_ID"):
        if not os.environ.get(key):
            log.warning("%s가 없습니다. 인스타그램 게시는 502로 거절합니다.", key)
    if not args.no_models:
        # 요청을 받기 전에 불러온다. 실패하면 여기서 멈춰서, 모든 각도가 조용히 실패하는 서버가 뜨지 않는다.
        load_gpu_models()
        if not args.no_usage_photo:
            make_usage_photo = usage_photo_process
    uvicorn.run(create_app(), host="127.0.0.1", port=args.port)
