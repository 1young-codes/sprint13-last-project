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
import shutil
import subprocess
import sys
import threading
import time
import tomllib
import unicodedata
from collections.abc import Iterable
from contextlib import asynccontextmanager, contextmanager, nullcontext
from datetime import datetime
from functools import cache
import json
from pathlib import Path

from fastapi import Body, Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.generative_ai.llm.hashtags import generate_hashtags  # noqa: E402
from models.generative_ai.llm.product_captions import generate_product_captions, rewrite_product_captions  # noqa: E402
from models.generative_ai.llm.store_bios import generate_store_bios  # noqa: E402
from models.generative_ai.llm.usage_suggestions import generate_usage_suggestions_with_reasons  # noqa: E402
from models.generative_ai.ad_layers.post_edit import run as post_edit  # noqa: E402
from models.generative_ai.ad_layers.post_edit.router import load_branches  # noqa: E402
from portrait_head import HeadEdit  # noqa: E402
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
AD_DIR = Path(os.environ.get("API_AD_DIR", "/data/outputs/ads"))  # 레이어 광고 결과 폴더(layout.json, ad.png)
EDIT_FAILED = "광고를 고치지 못했습니다. 이전 광고는 그대로입니다."
EDIT_TIMEOUT = 1200  # 각도 분기는 광고 전체를 다시 만든다
AD_CREATE_TIMEOUT = 3600  # 시안당 상한. 촬영·레터링 재시도와 재기획 포함
AD_FAILED = "광고를 만들지 못했습니다. 다시 시도해 주세요."
AD_CANCELLED = "광고 만들기를 그만두었습니다."
AD_STAGES = ("brief", "scene", "typeset", "review", "mobile", "compose")
AD_FIELDS = ("product_name", "unit", "price_krw", "usage_example", "notes")
INTERPRET_FAILED = "수정 요청을 해석하지 못했습니다. 다시 시도해 주세요."
LOGO_DIR = Path(os.environ.get("API_LOGO_DIR", "/data/outputs/logos"))  # 로고 후보 폴더(candidates.json과 이미지)
LOGO_TIMEOUT = 1800  # VM 실측 1131.7초(12/11, Qwen 456.7초·MOSS 615.7초·서버 모델 다시 올리기 46.4초). 여유를 둔다
LOGO_FAILED = "로고를 만들지 못했습니다. 다시 시도해 주세요."
LOGO_CANCELLED = "로고 만들기를 그만두었습니다."
LOGO_FIELDS = ("store_name", "category", "mood", "note", "logo_type", "colors", "avoid")
LOGO_TYPES = ("symbol_only", "symbol_with_text", "wordmark")

log = logging.getLogger("api")


def read_presets() -> list[dict]:
    with open(PRESETS_FILE, "rb") as f:
        table = tomllib.load(f)
    return [{"id": k, "label": v["label"], "method": v["method"]} for k, v in table.items() if k != "original"]


PRESETS = read_presets()
PRESET_IDS = {p["id"] for p in PRESETS}

# ponytail: 작업 상태는 메모리에만 둔다. 서버를 다시 켜면 사라진다 (문서에 적힌 동작).
jobs: dict[str, dict] = {}
plans: dict[str, dict] = {}  # 후수정 계획. 키는 plan_id이고, 대기열에는 작업 번호 대신 plan_id로 선다
ads: dict[str, dict] = {}  # 광고 최초 생성 작업. 다 만든 뒤에는 디스크(API_AD_DIR)가 기준이다
waiting: list[str] = []  # 순서를 기다리는 작업 번호
running = 0
lock = threading.Lock()
work: queue.Queue = queue.Queue()
usage_process: subprocess.Popen | None = None  # 지금 도는 활용 예시 사진 프로세스. 취소하면 끝낸다
ad_process: subprocess.Popen | None = None  # 지금 도는 광고 생성 프로세스. 취소하면 끝낸다
logos: dict[str, dict] = {}  # 로고 작업. 다 만든 뒤에는 디스크(LOGO_DIR)가 기준이다
logo_process: subprocess.Popen | None = None  # 지금 도는 로고 생성 프로세스. 취소하면 끝낸다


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
ad_command: list[str] | None = None  # 서버를 켤 때 광고 생성 명령을 채운다. None이면 광고를 만들지 않는다(--no-models).
logo_command: list[str] | None = None  # 서버를 켤 때 로고 생성 명령(serving/logo_run.py)을 채운다. None이면 로고를 만들지 않는다


def new_id() -> str:
    return f"{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(3)}"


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


@contextmanager
def gpu_released():
    """서버 모델(약 10GB)을 내린 동안만 다른 생성 모델을 쓰고, 끝나면 다시 올린다. L4(23GB)에 같이 못 올리기 때문이다."""
    loaded = make_angle is not no_angle_model  # --no-models로 켠 서버는 끝나도 올리지 않는다
    free_gpu_models()
    try:
        yield
    finally:
        if loaded:
            reload_gpu_models()


def reload_gpu_models() -> None:
    started = time.perf_counter()
    try:
        load_gpu_models()
    except Exception:
        # 다시 못 올려도 서버는 남긴다. 이후 각도는 "만들지 못했습니다"로 나간다
        log.exception("각도 모델을 다시 불러오지 못했습니다")
    log.info("모델 다시 올리기 %.1f초", time.perf_counter() - started)


def usage_key(text: str) -> str:
    """공백·유니코드 정규화·영문 대소문자 차이를 무시한 활용 예시 중복 판별용 키."""
    return re.sub(r"\s+", "", unicodedata.normalize("NFC", text)).casefold()


def dedupe_usages(items: Iterable[str]) -> list[str]:
    """앞뒤·연속 공백을 정리하고, 공백·표기만 다른 중복은 처음 등장한 표기만 남긴다."""
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        cleaned = " ".join(item.split())
        if not cleaned:
            continue
        key = usage_key(cleaned)
        if not key or key in seen:
            continue
        seen.add(key)
        result.append(cleaned)
    return result


def usage_items(text: str) -> list[str]:
    """활용 예시 칸을 쉼표로 나눈다(화면 postForm.js의 usageItems와 같다). 겹치면 처음 표기만 한 번 둔다."""
    return dedupe_usages(re.split(r"[,，、]", text))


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


# ── 후수정: 레이어 광고를 사장님 말로 고친다 (models/generative_ai/ad_layers/post_edit) ─────────────

@cache
def editor():
    """언어모델과 분기 검색기. 처음 수정 요청이 올 때 한 번 만든다."""
    from models.generative_ai.ad_layers.post_edit.router import Retriever, openai_embedder
    from models.generative_ai.photo_retouch.interpret import Interpreter

    ai = Interpreter()
    return ai, Retriever(openai_embedder(ai.client), ROOT / "data" / "post_edit")


def plan_edit(folder: Path, request: str) -> dict:
    from models.generative_ai.ad_layers.post_edit.router import plan

    ai, retriever = editor()
    result = plan(ai, retriever, post_edit.version_folder(folder, post_edit.load_history(folder)["current"]), request)
    for question in result["clarify"]:
        # 검색 결과가 크기와 위치로만 좁혀져도 서체 분위기를 직접 고를 수 있게 한다.
        part = question["part"]
        if (any(word in part for word in ("글자", "글씨", "글꼴", "폰트", "서체", "제목"))
                and any(word in part for word in ("세련", "고급", "깔끔", "귀엽", "부드럽", "힘 있게"))):
            question["question"] = "어떤 글꼴이나 배치로 바꿀까요?"
            question["choices"] = font_question(part)["choices"] + [
                choice for choice in question["choices"] if choice["branch"] not in ("text_font", "text_lettering")
            ]
    return result


def font_question(part: str) -> dict:
    from models.generative_ai.ad_layers.layers import load_settings

    choices = [{"branch": f"text_font:{key}", "label": tone["label"].split(".")[0]}
               for key, tone in load_settings()["type"]["tones"].items()]
    choices.insert(0, {"branch": "text_lettering", "label": "제품에 맞춰 제목 새로 그리기"})
    return {"part": part, "question": "제목을 새로 그리거나 글꼴을 고를 수 있어요.", "choices": choices}


def answer_clarify(folder: Path, part: str, branch: str) -> dict:
    from models.generative_ai.ad_layers.post_edit.router import plan_parts

    if branch == "text_lettering":
        return {"steps": [{"part": part, "branch": branch, "label": "맞춤 레터링 생성", "layer": "text",
                           "arguments": {}, "summary": "제품에 맞춰 제목을 새로 그리고 검수합니다."}],
                "clarify": []}
    if branch.startswith("text_font:"):
        tone = branch.split(":", 1)[1]
        label = next(c["label"] for c in font_question(part)["choices"] if c["branch"] == branch)
        return {"steps": [{"part": part, "branch": "text_font", "label": "폰트", "layer": "text",
                           "arguments": {"tone": tone}, "summary": "제목 글꼴 변경 · " + label}],
                "clarify": []}
    ai, retriever = editor()
    current = post_edit.version_folder(folder, post_edit.load_history(folder)["current"])
    result = plan_parts(ai, retriever, current, [{"text": part, "branches": [branch]}])
    if branch == "text_font" and not result["steps"]:
        result["clarify"] = [font_question(part)]
    return result


def edit_process(folder: Path, steps: list[dict], request: str) -> dict:
    """사진 분기는 별도 프로세스에서 돈다(생성 모델이 커서 서버 모델을 내린 동안). 실패 이유는 마지막 줄로 받는다."""
    plan_file = folder / "edits" / "pending_steps.json"
    plan_file.parent.mkdir(exist_ok=True)
    plan_file.write_text(json.dumps(steps, ensure_ascii=False), encoding="utf-8")
    with gpu_released(), open(folder / "edits" / "edit.log", "w", encoding="utf-8") as out:
        done = subprocess.run([sys.executable, "-m", "models.generative_ai.ad_layers.post_edit.run", str(folder), request,
                               "--steps", str(plan_file)], cwd=ROOT, stdout=subprocess.PIPE, stderr=out, text=True,
                              encoding="utf-8", timeout=EDIT_TIMEOUT)
    last = (done.stdout.strip().splitlines() or [""])[-1]
    if done.returncode == 2 and last.startswith(post_edit.FAILED):
        raise ValueError(last.removeprefix(post_edit.FAILED))
    if done.returncode:
        raise RuntimeError(f"후수정 프로세스 종료 코드 {done.returncode}")
    return json.loads(last)


def run_edit(plan_id: str) -> None:
    plan = plans[plan_id]
    folder = AD_DIR / plan["ad_id"]
    if post_edit.load_history(folder)["current"] != plan["base"]:
        raise ValueError("그사이 광고가 바뀌었어요. 지금 광고를 보고 다시 요청해 주세요")
    steps = plan["steps"]
    if all(step["branch"] in post_edit.NO_GPU for step in steps):  # 글자와 색감은 그래픽 카드 없이 여기서 바로
        from models.generative_ai.ad_layers.post_edit.image_edits import Tools

        done = post_edit.apply_plan(folder, steps, Tools(editor()[0], review=True), plan["request"])
    else:
        done = edit_process(folder, steps, plan["request"])
    with lock:
        plan.update(status="done", version=done["version"], notes=done["notes"])


def run_edit_task(plan_id: str) -> None:
    global running
    plan = plans[plan_id]
    with lock:
        waiting.remove(plan_id)
        running += 1
        plan["status"] = "running"
    started = time.perf_counter()
    try:
        run_edit(plan_id)
    except ValueError as error:  # 실행기가 사장님께 알릴 이유를 담아 올린다
        with lock:
            plan.update(status="failed", error=str(error))
    except Exception:
        log.exception("%s 후수정 실패", plan_id)
        with lock:
            plan.update(status="failed", error=EDIT_FAILED)
    finally:
        with lock:
            running -= 1
        log.info("%s 후수정 끝 %.1f초", plan_id, time.perf_counter() - started)


def editing_plan(ad_id: str) -> str | None:
    """이 광고를 고치는 중(queued/running)인 계획. 같은 광고는 하나씩만 고치므로 많아야 하나다. lock 안에서 부른다."""
    return next((p["plan_id"] for p in plans.values() if p["ad_id"] == ad_id and p["status"] in ("queued", "running")), None)


# ── 광고 최초 생성 (docs/ad-post-edit-integration-contract.md 3-1) ─────────────

def draft_dir(ad_id):
    return AD_DIR / ".drafts" / ad_id


def save_draft(ad):
    path = draft_dir(ad["ad_id"]) / "state.json"
    temp = path.with_suffix(".new")
    temp.write_text(json.dumps(ad, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


def find_ad(ad_id):
    # 호출자가 lock을 잡는다. 중단된 작업은 자동 재결제 없이 마지막 선택으로 복구한다.
    if ad_id not in ads and re.fullmatch(r"[0-9]{8}-[0-9]{6}-[0-9a-f]{6}", ad_id):
        path = draft_dir(ad_id) / "state.json"
        if path.is_file() and not (AD_DIR / ad_id / "ad.png").exists():
            ad = json.loads(path.read_text(encoding="utf-8"))
            if ad["status"] != "awaiting":
                ad.update(status="awaiting", message="작업이 중단됐어요. 마지막 단계에서 다시 시도해 주세요.")
                if ad["proofs"]:
                    ad["headline"] = ad["proof_headline"]
            ads[ad_id] = ad
    return ads.get(ad_id)


def draft_result(ad):
    rev = ad["revision"]
    result = json.loads((draft_dir(ad["ad_id"]) / f"{rev}.json").read_text(encoding="utf-8"))
    if ad["phase"] in ("background", "reference"):
        kind = ad["phase"]
        if result.get(kind) != rev or not (draft_dir(ad["ad_id"]) / f"scene_{rev}.png").is_file():
            raise ValueError("생성한 사진을 찾을 수 없어요.")
        return {"status": "awaiting", kind: rev}
    if ad["phase"] == "slogan":
        return dict(status="awaiting", slogans=result["slogans"], headline=result["slogans"][0], proofs=[], caption=result.get("caption", ""))
    if result["headline"] != ad["headline"]:
        raise ValueError("슬로건이 달라졌어요. 다시 시도해 주세요.")
    prior = ad["proofs"] if ad.get("proof_headline") == ad["headline"] else []
    batch = result.get("proofs", [rev])
    message = "검수를 통과한 시안만 표시합니다." if len(batch) < 3 and not ad.get("revision_plan") else ""
    return dict(status="awaiting", proofs=[*prior, *batch], proof_headline=ad["headline"], message=message)


def ad_temp(ad_id: str) -> tuple[Path, Path, Path]:
    """서버가 넘기는 사진·입력값과, 생성 명령이 결과를 모으는 스테이징 폴더. 같은 디스크라 다 만든 뒤 한 번에 옮길 수 있다."""
    tmp = AD_DIR / ".tmp"
    return tmp / f"{ad_id}.png", tmp / f"{ad_id}.fields.json", tmp / f"{ad_id}.staging"


def clean_ad_temp(ad_id: str) -> None:
    """강제로 끝난 생성 명령은 스스로 못 치우므로 서버가 이름으로 찾아 지운다."""
    photo, fields, staging = ad_temp(ad_id)
    photo.unlink(missing_ok=True)
    fields.unlink(missing_ok=True)
    shutil.rmtree(staging, ignore_errors=True)
    shutil.rmtree(draft_dir(ad_id), ignore_errors=True)


def ad_stage(line: str) -> str | None:
    """진행 단계 줄({"stage": "scene"})만 읽는다. 라이브러리가 섞어 찍는 다른 줄은 단계로 보지 않는다."""
    try:
        stage = json.loads(line).get("stage")
    except (ValueError, AttributeError):
        return None
    return stage if stage in AD_STAGES else None


def ad_create_process(ad_id: str) -> None:
    """광고 생성 명령을 서버 모델을 내린 동안 별도 프로세스로 돌린다. 사장님께 알릴 실패 이유는 마지막 줄로 받는다."""
    global ad_process
    ad = ads[ad_id]
    photo, fields, _ = ad_temp(ad_id)
    phase = ad.get("phase")
    if phase:
        folder = draft_dir(ad_id)
        photo, fields = folder / "input.png", folder / "fields.json"
    command = [*ad_command, str(photo), str(fields), str(AD_DIR / ad_id), *(["--idea", ad["idea"]] if ad["idea"] else [])]
    if phase:
        command.extend(["--draft", str(folder)])
    if ad["designs"] != 3:
        command.extend(["--count", str(ad["designs"])])
    if ad["ratio"] != "1:1":
        command.extend(["--ratio", ad["ratio"]])
    timeout = AD_CREATE_TIMEOUT * ad["designs"]
    logs = AD_DIR / ".logs"
    logs.mkdir(exist_ok=True)
    expired, last = [], ""
    plan = ad.get("revision_plan") or {}
    color_only = plan.get("scopes") == ["color"] and not plan.get("color_target")
    with (nullcontext() if phase == "slogan" or color_only else gpu_released()), open(logs / f"{ad_id}.log", "a", encoding="utf-8") as out:
        # stdout은 단계를 읽느라 PIPE, stderr는 파일로 바로 보낸다. 둘 다 PIPE면 읽지 않는 쪽 버퍼가 차서 멈출 수 있다
        process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=out, text=True, encoding="utf-8")
        timer = threading.Timer(timeout, lambda: (expired.append(True), process.kill()))
        with lock:
            ad_process = process
            if ad["cancel"]:  # 서버 모델을 내리는 사이에 들어온 취소
                process.terminate()
        timer.start()
        try:
            for line in process.stdout:  # stdout을 끝까지 읽어야 해서 wait(timeout=) 대신 타이머로 끝낸다
                if stage := ad_stage(line):
                    event = json.loads(line)
                    out.write(line)
                    out.flush()
                    with lock:
                        ad["stage"] = stage
                        ad["progress"] = {key: event[key] for key in ("candidate", "total", "elapsed", "attempt", "step", "percent", "iteration", "iterations")
                                          if key in event}
                elif line.strip():
                    last = line.strip()
                    out.write(line)
            code = process.wait()
        finally:
            timer.cancel()
            with lock:
                ad_process = None
    if phase in ("slogan", "lettering", "background", "reference") and code == 0 and not ad["cancel"]:
        return
    if code == 0 and all((AD_DIR / ad_id / name).is_file() for name in ("layout.json", "ad.png")):
        return  # 다 만든 뒤 들어온 취소는 결과를 바꾸지 않는다
    if ad["cancel"]:
        raise Cancelled
    if expired:
        raise TimeoutError(f"광고 생성이 {timeout}초를 넘었습니다")
    if code == 2 and last.startswith(post_edit.FAILED):
        raise ValueError(last.removeprefix(post_edit.FAILED))
    raise RuntimeError(f"광고 생성 프로세스 종료 코드 {code}")


def run_ad_task(ad_id: str) -> None:
    global running
    ad = ads[ad_id]
    with lock:
        if ad["status"] == "cancelled":  # 기다리다 취소된 차례. 취소할 때 waiting에서 이미 뺐다
            return
        waiting.remove(ad_id)
        running += 1
        ad["status"] = "running"
    started = time.perf_counter()
    try:
        ad["started"] = time.monotonic()
        ad_create_process(ad_id)
        update = draft_result(ad) if ad.get("phase") in ("slogan", "lettering", "background", "reference") else {"status": "ready"}
    except Cancelled:
        log.info("%s 광고 취소", ad_id)
        update = {"status": "cancelled", "message": AD_CANCELLED}
    except ValueError as error:  # 생성 명령이 사장님께 알릴 이유를 담아 올린다
        update = {"status": "failed", "message": str(error)}
    except Exception:
        log.exception("%s 광고 생성 실패", ad_id)
        update = {"status": "failed", "message": AD_FAILED}
    if ad.get("phase") and update["status"] == "failed":
        update["status"] = "awaiting"
        if ad["proofs"]:
            update["headline"] = ad["proof_headline"]
    if update["status"] == "awaiting":
        shutil.rmtree(ad_temp(ad_id)[2], ignore_errors=True)
    else:
        clean_ad_temp(ad_id)
    with lock:
        running -= 1
        ad.update(update, stage=None)
        if ad["status"] == "awaiting":
            if ad["cancel"]:
                ad.update(status="cancelled", message=AD_CANCELLED)
                clean_ad_temp(ad_id)
            else:
                try:
                    save_draft(ad)
                except OSError:
                    log.exception("%s 승인 상태 저장 실패", ad_id)
    log.info("%s 광고 생성 끝 %.1f초", ad_id, time.perf_counter() - started)


def logo_candidates(logo_id: str) -> list[dict] | None:
    """다 만든 로고 후보(모델, 시드, 이미지 파일). 아직 없거나 없는 작업이면 None."""
    path = LOGO_DIR / logo_id / "candidates.json"
    if logo_id != Path(logo_id).name or not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))["candidates"]


def logo_create_process(logo_id: str) -> None:
    """로고 생성 명령을 서버 모델을 내린 동안 별도 프로세스로 돌린다. 후보가 한 장 이상 있어야 다 만든 것이다."""
    global logo_process
    logo = logos[logo_id]
    folder = LOGO_DIR / logo_id
    folder.mkdir(parents=True, exist_ok=True)
    fields = folder / "fields.json"
    fields.write_text(json.dumps(logo["fields"], ensure_ascii=False), encoding="utf-8")
    logs = LOGO_DIR / ".logs"
    logs.mkdir(exist_ok=True)
    with gpu_released(), open(logs / f"{logo_id}.log", "w", encoding="utf-8") as out:
        process = subprocess.Popen([*logo_command, str(fields), str(folder)], cwd=ROOT, stdout=out, stderr=subprocess.STDOUT)
        with lock:
            logo_process = process
            if logo["cancel"]:  # 서버 모델을 내리는 사이에 들어온 취소
                process.terminate()
        try:
            code = process.wait(timeout=LOGO_TIMEOUT)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            raise TimeoutError(f"로고 생성이 {LOGO_TIMEOUT}초를 넘었습니다")
        finally:
            with lock:
                logo_process = None
    if code == 0 and logo_candidates(logo_id):
        return  # 다 만든 뒤 들어온 취소는 결과를 바꾸지 않는다
    if logo["cancel"]:
        raise Cancelled
    raise RuntimeError(f"로고 생성 프로세스 종료 코드 {code}")


def run_logo_task(logo_id: str) -> None:
    global running
    logo = logos[logo_id]
    with lock:
        if logo["status"] == "cancelled":  # 기다리다 취소된 차례. 취소할 때 waiting에서 이미 뺐다
            return
        waiting.remove(logo_id)
        running += 1
        logo["status"] = "running"
    started = time.perf_counter()
    try:
        logo_create_process(logo_id)
        update = {"status": "ready"}
    except Cancelled:
        log.info("%s 로고 취소", logo_id)
        update = {"status": "cancelled", "message": LOGO_CANCELLED}
    except Exception:
        log.exception("%s 로고 생성 실패", logo_id)
        update = {"status": "failed", "message": LOGO_FAILED}
    finally:
        with lock:
            running -= 1
        log.info("%s 로고 생성 끝 %.1f초", logo_id, time.perf_counter() - started)
    if update["status"] != "ready":
        shutil.rmtree(LOGO_DIR / logo_id, ignore_errors=True)  # 만들다 만 후보는 남기지 않는다. 로그는 .logs에 남는다
    with lock:
        logo.update(update)


def ad_view(ad_id: str) -> dict:
    """다 만든 광고. 고치거나 되돌린 뒤에도 맞도록 지금 버전을 디스크에서 읽는다(서버를 다시 켠 뒤에도 같다)."""
    folder = AD_DIR / ad_id
    current = post_edit.load_history(folder)["current"]
    layout = json.loads((post_edit.version_folder(folder, current) / "layout.json").read_text(encoding="utf-8"))
    created = layout.get("created") or datetime.fromtimestamp((folder / "layout.json").stat().st_mtime).isoformat(timespec="seconds")
    return {"ad_id": ad_id, "status": "ready", "stage": None, "queue_position": None, "message": "",
            "current": current, "image_url": ad_url(ad_id, current),
            "fields": {key: layout.get("fields", {}).get(key, "") for key in AD_FIELDS}, "created": created}


def ad_list() -> list[dict]:
    """다 만든 광고 폴더(layout.json과 ad.png가 있는)만 고친 시각이 최신인 순서로. 만드는 중이거나 .tmp는 빠진다."""
    items = []
    for folder in AD_DIR.iterdir() if AD_DIR.is_dir() else []:
        if not all((folder / name).is_file() for name in ("layout.json", "ad.png")):
            continue
        try:
            view = ad_view(folder.name)
            history = post_edit.load_history(folder)
        except Exception:  # 고장 난 폴더 하나 때문에 목록 전체가 안 나오지 않게 한다
            log.exception("%s 광고 폴더를 읽지 못했습니다", folder.name)
            continue
        changed = max(p.stat().st_mtime for p in (folder / "layout.json", post_edit.history_path(folder)) if p.is_file())
        label = {}
        if "first_candidate" in history:
            label = {"candidate": history["first_candidate"]}
            edit_number = 0
            for version in history["versions"]:
                if "candidate" not in version:
                    edit_number += 1
                if version["id"] == view["current"]:
                    label = {"candidate": version["candidate"]} if "candidate" in version else {"edit_number": edit_number}
                    break
        items.append({**label, "ad_id": folder.name, "product_name": view["fields"]["product_name"], "current": view["current"],
                      "version_count": 1 + len(history["versions"]), "image_url": view["image_url"],
                      "updated": datetime.fromtimestamp(changed).isoformat(timespec="seconds")})
    return sorted(items, key=lambda item: item["updated"], reverse=True)


def ad_url(ad_id: str, version: str) -> str:
    return f"/ads/{ad_id}/versions/{version}/ad.png"


def plan_view(plan: dict) -> dict:
    """화면에 보여 줄 해석. 인자는 확인용으로 같이 준다."""
    return {"plan_id": plan["plan_id"], "status": plan["status"], "request": plan["request"], "base": plan["base"],
            "steps": [{key: step[key] for key in ("branch", "label", "layer", "summary", "arguments")}
                      for step in plan["steps"]],
            "clarify": [{"question": item["question"], "choices": item["choices"]} for item in plan["clarify"]],
            "version": plan["version"], "notes": plan["notes"], "error": plan["error"],
            "image_url": ad_url(plan["ad_id"], plan["version"]) if plan["version"] else None}


def versions_view(ad_id: str) -> dict:
    history = post_edit.load_history(AD_DIR / ad_id)
    original = {"id": post_edit.ORIGINAL, "parent": None, "request": "", "notes": [], "created": None}
    if "first_candidate" in history:
        original["candidate"] = history["first_candidate"]
    return {"current": history["current"],
            **{key: history[key] for key in ("requested", "generation_seconds", "ratio") if key in history},
            "versions": [{key: item[key] for key in ("id", "parent", "request", "notes", "created")}
                         | {"image_url": ad_url(ad_id, item["id"])}
                         | ({"candidate": item["candidate"]} if "candidate" in item else {})
                         for item in [original, *history["versions"]]]}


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

    angle.editor = models["generation"]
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
        if isinstance(redo, HeadEdit):
            with lock:
                waiting.remove(job_id)
                running += 1
            try:
                redo.run(getattr(make_angle, "editor", None))
            finally:
                with lock:
                    running -= 1
                del redo
            continue
        if job_id in plans:  # 후수정은 작업 번호 대신 plan_id로 선다
            run_edit_task(job_id)
            continue
        if job_id in ads:  # 광고 최초 생성은 ad_id로 선다
            run_ad_task(job_id)
            continue
        if job_id in logos:  # 로고는 logo_id로 선다
            run_logo_task(job_id)
            continue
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
        # 다시 켜면 만들던 광고 작업은 메모리와 함께 사라진다. 남은 임시 사진과 스테이징 폴더를 비운다(계약 문서 안건 7)
        shutil.rmtree(AD_DIR / ".tmp", ignore_errors=True)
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

    def read_photo(photo: UploadFile) -> Image.Image:
        """10MB 이하 jpg·png·webp를 읽어 휴대폰 회전을 바로잡고 긴 변을 1024로 줄인다. 작으면 그대로."""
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
        image.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
        return image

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
            usages = dedupe_usages(usage_parts)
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

        image = read_photo(photo)
        job_id = new_id()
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

    def ad_folder(ad_id: str) -> Path:
        folder = AD_DIR / ad_id
        if ad_id != Path(ad_id).name or not (folder / "layout.json").is_file():
            raise HTTPException(status_code=404, detail="없는 광고입니다.")
        return folder

    def find_plan(ad_id: str, plan_id: str) -> dict:
        plan = plans.get(plan_id)
        if plan is None or plan["ad_id"] != ad_id:
            raise HTTPException(status_code=404, detail="없는 수정 계획입니다.")
        return plan

    from portrait_publish import router as portrait_router
    app.include_router(portrait_router)

    @app.post("/portrait/finish")
    def finish_portrait(scene: UploadFile = File(...)):
        image = read_photo(scene)
        if abs(image.width / image.height - .8) > .005:
            bad("4:5 인물 포스터를 확인해 주세요.")
        return stream_edit(HeadEdit(None, image))

    @app.post("/portrait/head")
    def replace_head(selfie: UploadFile = File(...), reference: UploadFile = File(...)):
        return stream_edit(HeadEdit(read_photo(selfie), read_photo(reference)))

    def stream_edit(edit):
        if ad_command is None and not hasattr(make_angle, "editor"):
            raise HTTPException(503, "인물 합성 모델이 준비되지 않았어요.")
        job_id = new_id()
        with lock:
            if len(waiting) >= 8:
                raise HTTPException(429, "작업이 많습니다. 잠시 후 다시 시도해 주세요.")
            edit.events.put({"ahead": len(waiting) + running})
            waiting.append(job_id)
        work.put((job_id, edit, None))
        return StreamingResponse(edit.stream(), media_type="application/x-ndjson",
                                 headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})

    @app.post("/ads/portrait", status_code=202)
    @app.post("/ads/guided", status_code=202)
    @app.post("/ads", status_code=202)
    def create_ad(
        request: Request,
        photo: UploadFile | None = File(None),
        product_name: str = Form(""),
        unit: str = Form(""),
        price_krw: str = Form(""),
        usage_example: str = Form(""),
        notes: str = Form(""),
        idea: str = Form(""),
        designs: int = Form(3, ge=1, le=3),
        ratio: str = Form("1:1", pattern="^(1:1|4:5|9:16)$"),
    ):
        if ad_command is None:
            raise HTTPException(status_code=409, detail="지금 서버는 모델 없이 켜져 있어 광고를 만들 수 없습니다.")
        portrait = request.url.path.endswith("/portrait")
        if photo is None and not portrait:
            bad("제품 사진을 올려 주세요.")
        if not product_name.strip():
            bad("품목 이름을 입력해 주세요.")
        price = price_krw.strip()
        if not portrait and (not price.isdecimal() or int(price) <= 0):
            bad("가격은 0보다 큰 숫자로 입력해 주세요.")
        fields = {"product_name": product_name.strip(), "unit": unit.strip(), "price_krw": None if portrait else int(price),
                  "usage_example": usage_example.strip(), "notes": notes.strip()}
        idea = idea.strip()
        for label, value, limit in (("품목 이름은", fields["product_name"], 50), ("단위는", fields["unit"], 30),
                                    ("활용 예시는", fields["usage_example"], MAX_REQUEST),
                                    ("강조할 점은", fields["notes"], MAX_REQUEST),
                                    ("원하는 분위기 요청은", idea, MAX_REQUEST)):
            if len(value) > limit:
                bad(f"{label} {limit}자 이하로 적어 주세요.")
        if portrait:
            designs, ratio = 1, "4:5"
            image = Image.new("RGB", (128, 128), "white")
        else:
            image = read_photo(photo)
        ad_id = new_id()
        photo_path, fields_path, _ = ad_temp(ad_id)
        guided = portrait or request.url.path.endswith("/guided")
        if guided:
            folder = draft_dir(ad_id)
            photo_path, fields_path = folder / "input.png", folder / "fields.json"
        photo_path.parent.mkdir(parents=True, exist_ok=True)
        image.save(photo_path)
        fields_path.write_text(json.dumps(fields, ensure_ascii=False), encoding="utf-8")
        with lock:
            ads[ad_id] = {"ad_id": ad_id, "status": "queued", "stage": None, "message": "", "fields": fields,
                          "idea": idea, "designs": designs, "ratio": ratio, "created": datetime.now().isoformat(timespec="seconds"), "cancel": False}
            if guided:
                ads[ad_id].update(portrait=portrait, phase="slogan", revision=1, slogans=[], headline="", style="", proofs=[])
                save_draft(ads[ad_id])
            waiting.append(ad_id)
        work.put((ad_id, None, None))
        return {"ad_id": ad_id}

    @app.get("/ads")
    def list_ads():
        return {"ads": ad_list()}

    @app.get("/ads/{ad_id}")
    def ad_status(ad_id: str):
        with lock:
            ad = find_ad(ad_id)
            if ad is not None and ad["status"] != "ready":
                draft = {key: ad[key] for key in ("phase", "revision", "slogans", "headline", "style", "proofs", "selected", "portrait", "background", "reference", "caption")
                         if key in ad}
                return {key: ad[key] for key in ("ad_id", "status", "stage", "message", "fields", "created")} | draft | {
                    "queue_position": waiting.index(ad_id) + running if ad["status"] == "queued" else None,
                    "progress": {"total": ad["designs"], **ad.get("progress", {}),
                                 "revising": bool(ad.get("revision_plan")),
                                 "elapsed": round(time.monotonic() - ad["started"]) if "started" in ad else 0},
                    "current": None, "image_url": None, "editing_plan_id": None}
        ad_folder(ad_id)  # 메모리에 없으면(서버를 다시 켠 뒤) 디스크에서 찾는다. 만들던 중이었다면 404
        view = ad_view(ad_id)
        with lock:
            return view | {"editing_plan_id": editing_plan(ad_id)}

    @app.post("/ads/{ad_id}/proofs/{number}/plan")
    def plan_proof(ad_id: str, number: int, revision: int = Body(...), request: str = Body("")):
        from models.generative_ai.ad_layers.proof_edit import propose

        if len(request) > MAX_REQUEST:
            bad(f"요청은 {MAX_REQUEST}자 이내로 적어 주세요.")
        with lock:
            ad = find_ad(ad_id)
            if (not ad or ad["status"] != "awaiting" or revision != ad.get("revision")
                    or number not in ad.get("proofs", [])):
                raise HTTPException(status_code=409, detail="현재 글자 시안을 다시 선택해 주세요.")
            folder = draft_dir(ad_id)
            source = json.loads((folder / f"{number}.json").read_text(encoding="utf-8"))
            with Image.open(folder / source["info"]["master"]) as image:
                master = image.convert("RGBA")
        try:
            plan = propose(master, ad["headline"], request.strip())
        except Exception:
            log.exception("%s 글자 분석 실패", ad_id)
            raise HTTPException(status_code=502, detail="글자 분석에 실패했어요. 다시 시도해 주세요.")
        with lock:
            if ads.get(ad_id) is not ad or ad["status"] != "awaiting":
                raise HTTPException(status_code=409, detail="시안이 변경됐어요. 다시 열어 주세요.")
            plan.update(selected=number, plan_id=secrets.token_hex(12))
            ad["proof_plan"] = plan
            return plan

    @app.post("/ads/{ad_id}/advance", status_code=202)
    def advance_ad(ad_id: str, action: str = Body(...), revision: int = Body(...),
                   headline: str = Body(""), style: str = Body(""), selected: int = Body(0),
                   plan_id: str = Body(""), scopes: list[str] | None = Body(None)):
        from models.generative_ai.ad_layers.creative_brief import MAX_HEADLINE_LENGTH

        with lock:
            ad = find_ad(ad_id)
            if not ad or ad.get("status") != "awaiting" or revision != ad["revision"] or ad_command is None:
                raise HTTPException(status_code=409, detail="이미 진행됐거나 변경된 작업이에요. 다시 열어 주세요.")
            ad = ad.copy()
            plan = ad.pop("proof_plan", None)
            ad.pop("revision_plan", None)
            if action == "revise":
                from models.generative_ai.ad_layers.proof_edit import SCOPES

                if not plan or plan["plan_id"] != plan_id or plan["selected"] != selected or selected not in ad["proofs"]:
                    raise HTTPException(status_code=409, detail="수정안을 다시 확인해 주세요.")
                if not scopes or not set(scopes).issubset(SCOPES):
                    bad("수정할 항목을 선택해 주세요.")
                ad["revision_plan"] = dict(plan, scopes=list(dict.fromkeys(scopes)))
                action = "lettering"
            elif action == "lettering":
                headline = " ".join(headline.split())
                if not headline or len(headline) > MAX_HEADLINE_LENGTH or len(style) > MAX_REQUEST:
                    bad(f"슬로건은 1~{MAX_HEADLINE_LENGTH}자, 요청은 {MAX_REQUEST}자 이내로 적어 주세요.")
                ad.update(headline=headline, style=style.strip())
            elif action in ("background", "reference") and ad.get("portrait"):
                if not style.strip() or len(style) > MAX_REQUEST:
                    bad("이미지 설명은 1~200자로 적어 주세요.")
                ad["scene"] = style.strip()
            elif action == "poster" and not ad.get("portrait"):
                if selected not in ad["proofs"]:
                    bad("확인한 글자 시안을 선택해 주세요.")
                ad["selected"] = selected
            elif action != "slogan":
                bad("올바른 작업 단계를 선택해 주세요.")
            ad.update(phase=action, revision=revision+1, status="queued", stage=None, progress={}, message="")
            ad.pop("started", None)
            save_draft(ad)
            ads[ad_id] = ad
            waiting.append(ad_id)
        work.put((ad_id, None, None))
        return {"ad_id": ad_id}

    @app.get("/ads/{ad_id}/background/{revision}")
    @app.get("/ads/{ad_id}/reference/{revision}")
    def portrait_image(request: Request, ad_id: str, revision: int):
        kind = request.url.path.split("/")[-2]
        with lock:
            ad = find_ad(ad_id)
            if not ad or not ad.get("portrait") or ad.get(kind) != revision:
                raise HTTPException(status_code=404, detail="완성된 이미지가 없습니다.")
            return FileResponse(draft_dir(ad_id) / f"scene_{revision}.png", media_type="image/png")

    @app.get("/ads/{ad_id}/proofs/{number}")
    def ad_proof(ad_id: str, number: int):
        with lock:
            ad = find_ad(ad_id)
            if not ad or number not in ad.get("proofs", []) or ad["status"] != "awaiting":
                raise HTTPException(status_code=404, detail="없는 글자 시안입니다.")
            folder = draft_dir(ad_id)
            info = json.loads((folder / f"{number}.json").read_text(encoding="utf-8"))["info"]
            return FileResponse(folder / info["master"], media_type="image/png")

    @app.post("/ads/{ad_id}/cancel")
    def cancel_ad(ad_id: str):
        """만들던 광고를 그만둔다. 기다리는 중이면 바로 빠지고, 만드는 중이면 생성 프로세스를 끝낸다(모델을 다시 올린 뒤 cancelled)."""
        with lock:
            ad = find_ad(ad_id)
            if ad is None:
                ad_folder(ad_id)  # 없으면 404
                raise HTTPException(status_code=409, detail="이미 끝난 작업입니다.")  # 서버를 다시 켠 뒤의 완성 광고
            if ad["status"] in ("queued", "awaiting"):
                if ad["status"] == "queued":
                    waiting.remove(ad_id)
                ad.update(status="cancelled", message=AD_CANCELLED)
            elif ad["status"] == "running":
                ad["cancel"] = True
                if ad_process is not None:
                    ad_process.terminate()
            else:
                raise HTTPException(status_code=409, detail="이미 끝난 작업입니다.")
            status = ad["status"]
        if status == "cancelled":
            clean_ad_temp(ad_id)
        return {"ad_id": ad_id, "status": status}

    @app.post("/ads/{ad_id}/edit")
    def edit_plan(ad_id: str, request: str = Body("", embed=True)):
        """사장님 말을 수정 단계로 해석만 한다. 화면은 해석을 보여 주고, 확인을 받으면 apply를 부른다."""
        folder = ad_folder(ad_id)
        request = request.strip()
        if not request:
            bad("어떻게 고칠지 적어 주세요.")
        if len(request) > MAX_REQUEST:
            bad(f"요청은 {MAX_REQUEST}자 이하로 적어 주세요.")
        base = post_edit.load_history(folder)["current"]
        try:
            result = plan_edit(folder, request)
        except Exception:
            log.exception("%s 수정 요청 해석 실패", ad_id)
            raise HTTPException(status_code=502, detail=INTERPRET_FAILED) from None
        plan_id = secrets.token_hex(6)
        with lock:
            plans[plan_id] = {"plan_id": plan_id, "ad_id": ad_id, "request": request, "base": base, "status": "planned",
                              "steps": result["steps"], "clarify": result["clarify"], "version": None, "notes": [],
                              "error": None, "answering": False}
            return plan_view(plans[plan_id])

    @app.post("/ads/{ad_id}/edit/{plan_id}/answer")
    def edit_answer(ad_id: str, plan_id: str, answers: list[str] = Body([], embed=True)):
        """되물은 질문마다 고른 분기(choices의 branch)를 순서대로 받아 그 부분을 다시 해석한다."""
        folder, plan = ad_folder(ad_id), find_plan(ad_id, plan_id)
        with lock:  # 같은 답이 겹쳐 오면 해석한 단계가 두 번 붙으므로, 확인과 표시를 한 번에 한다
            if plan["status"] != "planned" or not plan["clarify"]:
                raise HTTPException(status_code=409, detail="답할 질문이 없습니다.")
            if plan["answering"]:
                raise HTTPException(status_code=409, detail="답을 반영하는 중입니다.")
            clarify = plan["clarify"]
            if len(answers) != len(clarify) or any(answer not in {choice["branch"] for choice in item["choices"]}
                                                   for answer, item in zip(answers, clarify)):
                bad("질문마다 보기 중 하나를 골라 주세요.")
            plan["answering"] = True
        try:
            added, pending = [], []
            for answer, item in zip(answers, clarify):
                result = answer_clarify(folder, item["part"], answer)
                added.extend(result["steps"])
                if not result["steps"] and not result["clarify"]:
                    pending.append(item)
                else:
                    pending.extend(result["clarify"])
            order = list(load_branches())
            with lock:
                plan["steps"] = sorted(plan["steps"] + added, key=lambda step: order.index(step["branch"]))
                plan["clarify"] = pending
                return plan_view(plan)
        except Exception:
            log.exception("%s 되묻기 답 해석 실패", plan_id)
            raise HTTPException(status_code=502, detail=INTERPRET_FAILED) from None
        finally:
            with lock:
                plan["answering"] = False

    @app.post("/ads/{ad_id}/edit/{plan_id}/apply", status_code=202)
    def edit_apply(ad_id: str, plan_id: str):
        folder, plan = ad_folder(ad_id), find_plan(ad_id, plan_id)
        with lock:
            if plan["status"] != "planned":
                raise HTTPException(status_code=409, detail="이미 실행한 수정 계획입니다.")
            if editing_plan(ad_id):  # 같은 버전에서 만든 계획 둘을 연달아 보내면 둘째는 실행할 때 실패하므로 미리 막는다
                raise HTTPException(status_code=409, detail="광고를 고치는 중이라 끝난 뒤에 다시 고칠 수 있습니다.")
            if plan["clarify"]:
                raise HTTPException(status_code=409, detail="되물은 질문에 먼저 답해 주세요.")
            if not plan["steps"]:
                raise HTTPException(status_code=409, detail="고칠 내용을 찾지 못했습니다. 다시 적어 주세요.")
            if post_edit.load_history(folder)["current"] != plan["base"]:
                raise HTTPException(status_code=409, detail="그사이 광고가 바뀌었습니다. 다시 요청해 주세요.")
            plan["status"] = "queued"
            waiting.append(plan_id)
        work.put((plan_id, None, None))
        return {"plan_id": plan_id}

    @app.get("/ads/{ad_id}/edit/{plan_id}")
    def edit_status(ad_id: str, plan_id: str):
        plan = find_plan(ad_id, plan_id)
        with lock:
            return plan_view(plan) | {"queue_position": waiting.index(plan_id) + running
                                      if plan["status"] == "queued" else None}

    @app.get("/ads/{ad_id}/versions")
    def ad_versions(ad_id: str):
        ad_folder(ad_id)
        return versions_view(ad_id)

    @app.post("/ads/{ad_id}/revert")
    def ad_revert(ad_id: str, version: str = Body("", embed=True)):
        folder = ad_folder(ad_id)
        with lock:  # 수정 중인 광고는 되돌리지 않는다. 실행 중 수정은 시작할 때의 버전을 기준으로 삼기 때문이다
            if editing_plan(ad_id):
                raise HTTPException(status_code=409, detail="광고를 고치는 중이라 끝난 뒤에 되돌릴 수 있습니다.")
            try:
                post_edit.revert(folder, version)
            except ValueError:
                bad("없는 버전입니다.")
        return versions_view(ad_id)

    @app.get("/ads/{ad_id}/versions/{version}/ad.png")
    def ad_image(ad_id: str, version: str):
        folder = ad_folder(ad_id)
        known = {post_edit.ORIGINAL, *(item["id"] for item in post_edit.load_history(folder)["versions"])}
        if version not in known:
            raise HTTPException(status_code=404, detail="없는 버전입니다.")
        saved = post_edit.version_folder(folder, version)
        image = saved / "print.png"
        return FileResponse(image if image.is_file() else saved / "ad.png", media_type="image/png")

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

    @app.post("/logos", status_code=202)
    def create_logo(store_name: str = Form(""), category: str = Form(""), mood: str = Form(""), note: str = Form(""),
                    logo_type: str = Form(""), colors: str = Form(""), avoid: str = Form("")):
        if logo_command is None:
            raise HTTPException(status_code=409, detail="지금 서버는 모델 없이 켜져 있어 로고를 만들 수 없습니다.")
        fields = {key: value.strip() for key, value in zip(LOGO_FIELDS, (store_name, category, mood, note, logo_type, colors, avoid))}
        if not fields["store_name"]:
            bad("가게 이름을 입력해 주세요.")
        if not fields["category"]:
            bad("업종을 입력해 주세요.")
        if fields["logo_type"] not in ("", *LOGO_TYPES):
            bad("로고 모양은 symbol_only, symbol_with_text, wordmark 중 하나여야 합니다.")
        if len(fields["store_name"]) > MAX_STORE_NAME or any(len(fields[key]) > MAX_STORE_TEXT for key in LOGO_FIELDS[1:]):
            bad(f"가게 이름은 {MAX_STORE_NAME}자, 나머지 칸은 {MAX_STORE_TEXT}자 이하로 적어 주세요.")
        logo_id = new_id()
        with lock:
            logos[logo_id] = {"logo_id": logo_id, "status": "queued", "message": "", "fields": fields,
                              "created": datetime.now().isoformat(timespec="seconds"), "cancel": False}
            waiting.append(logo_id)
        work.put((logo_id, None, None))
        return {"logo_id": logo_id}

    @app.get("/logos/{logo_id}")
    def logo_status(logo_id: str):
        with lock:
            logo = logos.get(logo_id)
            if logo is not None and logo["status"] != "ready":
                return {key: logo[key] for key in ("logo_id", "status", "message", "fields", "created")} | {
                    "queue_position": waiting.index(logo_id) + running if logo["status"] == "queued" else None,
                    "candidates": []}
        items = logo_candidates(logo_id)  # 메모리에 없으면(서버를 다시 켠 뒤) 디스크에서 찾는다
        if items is None:
            raise HTTPException(status_code=404, detail="없는 로고 작업입니다.")
        fields = json.loads((LOGO_DIR / logo_id / "fields.json").read_text(encoding="utf-8"))
        return {"logo_id": logo_id, "status": "ready", "message": "", "fields": fields,
                "created": logo["created"] if logo else None, "queue_position": None,
                "candidates": [{"model": item["model"], "seed": item["seed"],
                                "image_url": f"/logos/{logo_id}/candidates/{n}.png"} for n, item in enumerate(items)]}

    @app.get("/logos/{logo_id}/candidates/{n}.png")
    def logo_file(logo_id: str, n: int):
        items = logo_candidates(logo_id) or []
        if not 0 <= n < len(items):
            raise HTTPException(status_code=404, detail="없는 로고 후보입니다.")
        return FileResponse(LOGO_DIR / logo_id / items[n]["file"], media_type="image/png")

    @app.post("/logos/{logo_id}/cancel")
    def cancel_logo(logo_id: str):
        """기다리는 중이면 바로 빠지고, 만드는 중이면 생성 프로세스를 끝낸다(모델을 다시 올린 뒤 cancelled)."""
        with lock:
            logo = logos.get(logo_id)
            if logo is None:
                if logo_candidates(logo_id) is None:
                    raise HTTPException(status_code=404, detail="없는 로고 작업입니다.")
                raise HTTPException(status_code=409, detail="이미 끝난 작업입니다.")
            if logo["status"] == "queued":
                waiting.remove(logo_id)
                logo.update(status="cancelled", message=LOGO_CANCELLED)
            elif logo["status"] == "running":
                logo["cancel"] = True
                if logo_process is not None:
                    logo_process.terminate()
            else:
                raise HTTPException(status_code=409, detail="이미 끝난 작업입니다.")
            return {"logo_id": logo_id, "status": logo["status"]}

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
        ad_command = [sys.executable, "-m", "models.generative_ai.ad_layers.poster_service"]  # 모델 담당의 생성 명령(계약 문서 3-1 (1))
        logo_command = [sys.executable, str(ROOT / "serving" / "logo_run.py")]
    uvicorn.run(create_app(), host="127.0.0.1", port=args.port)
