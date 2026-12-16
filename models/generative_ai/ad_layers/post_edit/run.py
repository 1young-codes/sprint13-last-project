"""확인받은 후수정 계획을 실행하고 버전을 남깁니다.

광고 폴더 안에 edits/를 만들고, 수정할 때마다 edits/v1, v2 ...에 광고 전체를 새로 저장합니다.
edits/history.json은 버전마다 부모 버전, 요청, 실행한 단계, 사장님께 알릴 말을 적고, current가 지금 보여 줄 버전입니다.
되돌리기는 current만 옮기므로 어떤 버전도 지워지지 않습니다. 원래 광고는 "original"입니다.

    python -m models.generative_ai.ad_layers.post_edit.run 광고폴더 "제목 더 크게, 배경은 바다로"

사진 분기는 그래픽 카드가 필요합니다(색감 제외). 서버는 확인받은 계획을 --steps로 넘겨 묻지 않고 실행합니다(사장님께 알릴 실패 이유는
마지막 줄에 "실패: "로 찍고 종료 코드 2).
"""

import argparse
from copy import deepcopy
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.ndimage import gaussian_filter

from ..layers import PROJECT_ROOT, compose, load_layout, save_layout
from ..typeset import subject_mask
from .image_edits import EDITS as IMAGE_EDITS, Tools
from .router import branch_card, dynamic_choices, load_branches, valid_arguments
from .text_edits import EDITS as TEXT_EDITS, collides, contrast_of, ink_box, lines_of, retext, under_ink

ORIGINAL = "original"


def regenerate_lettering(stage, layout, arguments, tools):
    from ..campaign import finish

    request = arguments["request"]
    redesign = any(word in request for word in ("광고", "포스터", "상업"))
    model = tools.model("qwen")
    model.use_lora(None, 0)
    direction = "Custom commercial lettering"
    protected = {}
    original = compose(layout, stage) if layout.get("texts") else None
    for attempt in range(2):
        trial = deepcopy(layout)
        verdict = finish(stage, trial, model, tools.ai, direction, request, seed=1 + attempt, redesign=redesign,
                         protected=protected, original=original)
        if verdict["finding"] == "ready":
            layout.update(trial)
            return
        if protected and verdict.get("target") != "lettering":
            break
        direction = "Correct the lettering issue: " + str(verdict.get("fix", ""))
        (stage / "campaign.json").replace(stage / f"lettering_review_{attempt}.json")
    raise ValueError("레터링 검수를 통과하지 못해 원본을 유지했어요. 다른 분위기를 지정해 주세요.")


EDITS = IMAGE_EDITS | TEXT_EDITS | {"text_lettering": regenerate_lettering}
NO_GPU = {"image_tone", *TEXT_EDITS}  # 그래픽 카드 없이 도는 분기
FAILED = "실패: "


def history_path(folder: Path) -> Path:
    return folder / "edits" / "history.json"


def load_history(folder: Path) -> dict:
    path = history_path(folder)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"current": ORIGINAL, "versions": []}


def save_history(folder: Path, history: dict) -> None:
    history_path(folder).parent.mkdir(exist_ok=True)  # 한 번도 고치지 않은 광고를 되돌릴 때도 있다
    history_path(folder).write_text(json.dumps(history, ensure_ascii=False, indent=1), encoding="utf-8")


def version_folder(folder: Path, version: str) -> Path:
    return folder if version == ORIGINAL else folder / "edits" / version


def busy(pixels: np.ndarray) -> np.ndarray:
    """윤곽이 있는 화소(물건 가장자리, 나뭇결). 민무늬 바닥은 거의 0입니다."""
    gy, gx = np.gradient(gaussian_filter(pixels.mean(axis=2) / 255, 1.5))
    return np.hypot(gx, gy) > 0.02


def needs_retext(stage: Path, layout: dict, branches: list[str], before: np.ndarray | None = None) -> str | None:
    """사진만 고친 뒤 글자를 다시 앉혀야 하면 사장님께 알릴 말(없으면 "")을, 아니면 None을 돌려줍니다.
    새 시점으로 다시 만들었거나, 글자가 바뀐 제품을
    가리거나, 바뀐 사진 위에서 글자 대비가 3 미만일 때입니다(배경을 나무 탁자로 바꾸자 판매 정보가 묻혔음).
    그 밖에는 글자 레이어를 그대로 둬서 사진 수정이 글자에 영향을 주지 않게 합니다."""
    if "typeset" not in layout:
        return None
    if "image_angle" in branches:
        return ""  # 새 광고에 기록된 글자 수정을 다시 얹습니다
    lines = lines_of(layout["texts"], "all")
    if collides(lines, subject_mask(stage, layout), []):
        return "바뀐 사진에서 글자가 제품을 가려 글자 자리를 다시 맞췄어요."
    pixels = np.asarray(compose(layout | {"texts": []}, stage).convert("RGB"))
    if before is not None and before.shape == pixels.shape:  # 맥주잔이 제목 밑으로 들어왔음(12/6 4회차)
        old, new = busy(before), busy(pixels)
        for line in lines:
            x0, y0, x1, y1 = ink_box(line)
            # 줄 전체 평균이면 글자 한두 자 밑에 놓인 소품이 묻혀 글자 높이만큼씩 잘라 봅니다(12/7 버블티 펄 0.017 → 0.077).
            step = max(1, (y1 - y0) // 2)
            worst = max((new[y0:y1, x:x + y1 - y0].mean() - old[y0:y1, x:x + y1 - y0].mean()
                         for x in range(max(0, x0), max(x0 + 1, x1), step)), default=0.0)
            if new[y0:y1, x0:x1].mean() - old[y0:y1, x0:x1].mean() > 0.03 or worst > 0.05:
                return "바뀐 사진에서 글자 밑이 복잡해져 글자 자리를 다시 맞췄어요."
    if any(contrast_of(line["color"], under_ink(line, pixels)) < 3 for line in lines):
        return "바뀐 사진에서 글자가 잘 안 읽혀 글자 자리와 색을 다시 맞췄어요."
    return None


def keep_lettering(stage, layout, title, steps):
    """다른 항목의 재조판으로 생성형 제목이 일반 글꼴로 바뀌지 않게 한다."""
    from PIL import Image
    from ..campaign import set_title
    from .text_edits import bounds

    if not title:
        return
    moves = False
    for step in steps:
        branch, args = step["branch"], step["arguments"]
        if branch == "text_lettering" or branch in ("text_font", "text_emphasis"):
            return
        if args.get("role") in ("headline", "all"):
            if branch not in ("text_size", "text_layout"):
                return
            moves = True
    for i, item in enumerate(layout["texts"]):
        if item["role"] != "headline" or item.get("master"):
            continue
        if moves or any(step["branch"] in IMAGE_EDITS for step in steps):
            x, y, right, bottom = bounds(lines_of([item], "headline"))
            title.update(x=x, y=y, w=right-x, h=bottom-y)
            with Image.open(stage / title["master"]) as master:
                set_title(stage, title, master, title)
        layout["texts"][i] = title


def apply_plan(folder: Path, steps: list[dict], tools: Tools | None = None, request: str = "") -> dict:
    """steps(라우터가 만든 순서)를 지금 버전에 차례로 적용해 새 버전을 만듭니다. 하나라도 실패하면 새 버전은 없습니다."""
    tools = tools or Tools()
    unknown = [step["label"] for step in steps if step["branch"] not in EDITS]
    if unknown:
        raise ValueError(f"아직 준비되지 않은 수정이에요: {', '.join(unknown)}")
    history = load_history(folder)
    source = version_folder(folder, history["current"])
    # 둘째 단계 요청은 바깥에서 고쳐 들어올 수 있어 라우터와 같은 목록으로 다시 봅니다('playful' 글꼴이 KeyError로 새었음).
    dynamic = dynamic_choices(load_layout(source))
    wrong = [step["label"] for step in steps if not valid_arguments(branch_card(step["branch"], dynamic), step["arguments"])]
    if wrong:
        raise ValueError(f"고를 수 없는 값이 들어 있어요: {', '.join(wrong)}")
    new_id = f"v{len(history['versions']) + 1}"
    (folder / "edits").mkdir(exist_ok=True)
    notes = []
    with TemporaryDirectory(dir=folder / "edits") as temporary:
        stage = Path(temporary) / new_id
        shutil.copytree(source, stage, ignore=shutil.ignore_patterns("edits"))
        layout = load_layout(stage)
        before = np.asarray(compose(layout | {"texts": []}, stage).convert("RGB"))
        for item in layout["texts"]:
            if (item["role"] == "headline" and not item.get("master")
                    and item.get("file", "").startswith(("designed_headline", "campaign_"))):
                # 이전 버전에는 원본 경로가 없어 실제 표시 중인 제목을 보존한다.
                item["master"] = "legacy_" + item["file"]
                shutil.copyfile(stage / item["file"], stage / item["master"])
        title = next((deepcopy(t) for t in layout["texts"] if t.get("master") and t["role"] == "headline"), None)
        for step in steps:
            args = {"request": request} if step["branch"] == "text_lettering" else step["arguments"]
            notes += EDITS[step["branch"]](stage, layout, args, tools) or []
        branches = [step["branch"] for step in steps]
        layers = {load_branches()[branch]["layer"] for branch in branches}
        # 시점 교체는 글자 레이어를 다시 그려야 합니다. 나머지 서비스 요청은 실제 합성본부터 봅니다.
        if (layers == {"image"} and ("image_angle" in branches or not tools.review)
                and (reason := needs_retext(stage, layout, branches, before)) is not None):
            try:
                notes += [reason, *retext(stage, layout)] if reason else retext(stage, layout)
            except ValueError as no_room:
                if "image_angle" not in branches:
                    raise
                # 새 시점 사진에 제목 자리가 없으면 2분 걸린 사진을 버리지 않고 한 번 줄여 위쪽에 자리를 만듭니다(12/7
                # 비빔밥 탑뷰). 가운데로 줄이면 위아래로 나뉘어 제목이 들어갈 만큼 비지 않았습니다.
                try:
                    notes += IMAGE_EDITS["image_composition"](stage, layout, {"zoom": 0.75, "position": "bottom"}, tools)
                except ValueError:
                    raise no_room from None
                notes += ["새 시점 사진에 제목 자리가 없어 사진을 조금 줄였어요.", *retext(stage, layout)]
        keep_lettering(stage, layout, title, steps)
        if tools.review and "text_lettering" not in branches:
            from .visual_review import verify_edit

            checks, changes = verify_edit(tools.ai, source, stage, layout, steps)
            notes.extend(changes)
            (stage / "review.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8")
        image = compose(layout, stage)
        image.save(stage / "ad.png")
        if (stage / "print.png").exists():
            from ..campaign import export

            export(image, stage)
        save_layout(layout, stage)
        stage.rename(folder / "edits" / new_id)
    history["versions"].append({"id": new_id, "parent": history["current"], "request": request, "steps": steps,
                                "notes": notes, "created": datetime.now().isoformat(timespec="seconds")})
    history["current"] = new_id
    save_history(folder, history)
    return {"version": new_id, "notes": notes}


def revert(folder: Path, version: str) -> dict:
    history = load_history(folder)
    if version != ORIGINAL and version not in {item["id"] for item in history["versions"]}:
        raise ValueError("그런 버전이 없어요")
    history["current"] = version
    save_history(folder, history)
    return history


def main() -> None:
    from ...photo_retouch.interpret import Interpreter
    from .router import Retriever, openai_embedder, plan, plan_parts

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("folder", type=Path, help="광고 결과 폴더(layout.json, ad.png)")
    p.add_argument("request", help="사장님 수정 요청")
    p.add_argument("--steps", type=Path, help="확인받은 계획(JSON 단계 목록). 주면 해석 없이 바로 실행")
    p.add_argument("--yes", action="store_true", help="해석 결과를 묻지 않고 실행")
    p.add_argument("--low-vram", action="store_true", help="생성 모델 가중치를 나눠 그래픽 카드로 옮김")
    args = p.parse_args()
    ai = Interpreter()
    tools = Tools(ai, args.low_vram, review=True)
    if args.steps:
        try:
            done = apply_plan(args.folder, json.loads(args.steps.read_text(encoding="utf-8")), tools, args.request)
        except ValueError as error:
            print(FAILED + str(error), flush=True)
            sys.exit(2)
        print(json.dumps(done, ensure_ascii=False))
        return
    retriever = Retriever(openai_embedder(ai.client), PROJECT_ROOT / "data" / "post_edit")
    result = plan(ai, retriever, version_folder(args.folder, load_history(args.folder)["current"]), args.request)
    steps = result["steps"]
    for item in result["clarify"]:
        print(item["question"])
        for number, choice in enumerate(item["choices"], 1):
            print(f"  {number}. {choice['label']}")
        picked = item["choices"][int(input("번호: ")) - 1]["branch"]
        current = version_folder(args.folder, load_history(args.folder)["current"])
        steps += plan_parts(ai, retriever, current, [{"text": item["part"], "branches": [picked]}])["steps"]
    order = list(load_branches())
    steps.sort(key=lambda step: order.index(step["branch"]))
    for step in steps:
        print(f"- {step['summary']} ({step['label']})")
    if steps and (args.yes or input("이대로 고칠까요? (y/n) ").strip().lower() == "y"):
        done = apply_plan(args.folder, steps, tools, args.request)
        print(done["version"], *done["notes"], sep="\n")


def die_with_parent() -> None:
    """서버가 어떻게 꺼지든(pkill, 오류) 후수정 프로세스도 같이 끝나게 합니다. 남으면 그래픽 메모리를 계속 잡습니다.
    리눅스에서만 동작합니다."""
    if sys.platform != "linux":
        return
    import ctypes
    import os
    import signal

    ctypes.CDLL(None).prctl(1, signal.SIGKILL)  # 1 = PR_SET_PDEATHSIG
    if os.getppid() == 1:  # 등록하기 전에 서버가 이미 꺼졌으면 바로 끝냅니다
        sys.exit(1)


if __name__ == "__main__":
    die_with_parent()
    main()
