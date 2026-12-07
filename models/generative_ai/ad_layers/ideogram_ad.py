"""Ideogram 4가 글자까지 그린 초안을 층으로 풀어 포스터를 만듭니다(ComfyArt 방식). 설계는 ideogram_poster_spec.md.

    python -m models.generative_ai.ad_layers.ideogram_ad items.json 사진폴더 출력폴더 --presets V4_DEFAULT_20 V4_QUALITY_48

상품마다 출력폴더/NN_이름/ 아래에 plan.json(기획과 캡션), drafts/(Ideogram 초안), c1_설정이름/(완성 광고 폴더)을 만듭니다.
광고 폴더는 scene_ad와 같은 형식이라 후수정(post_edit.run)이 그대로 받습니다. 이미 있는 기획·초안·광고는 다시 만들지 않으므로,
같은 캡션으로 설정만 바꿔 비교할 수 있습니다. --drafts-only는 초안까지만 만듭니다.

순서: 기획·캡션(언어모델) → 초안(Ideogram, 별도 프로세스) → 글자 찾아 지우기 → 실제 제품으로 교체(Qwen) → 글꼴 조판 → 저장.
"""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from .layers import compose, load_settings, save_layout, to_float

# ComfyArt(MIT, github.com/jtydhr88/ComfyArt)의 workflows/ideogram4-caption.json 원문. Ideogram 공식 지시문 v1과 같은 글입니다.
SOURCE = json.loads((Path(__file__).parent / "ideogram_caption.json").read_text(encoding="utf-8"))
DRAW = "models.generative_ai.fast_image_generation.ideogram_model"


def poster_idea(brief: dict, art: dict, fields: dict, texts: list[str], used: list[str]) -> str:
    from .art_direction import LIGHTING

    lines = [f"A finished Korean advertising poster for the product in the attached photo ({fields['product_name']}).",
             f"Message: {brief['message']}", f"Scene: {brief['scene']}",
             f"Lighting: {LIGHTING.get(art['lighting'], art['lighting'])} Photographic device: {art['photo_device']}",
             "Text to typeset, exactly as written: " + ", ".join(f'"{text}"' for text in texts)]
    if used:
        lines.append("Posters already made for this product are listed below. Make this one clearly different in "
                     "framing, product placement and where the lettering sits: " + " | ".join(used))
    return "\n".join(lines)


def caption_request(rules: str, size: tuple[int, int], idea: str) -> str:
    width, height = size
    unit = math.gcd(width, height)
    return f"{SOURCE['system']}\n\n{rules}\n\n" + SOURCE["template"].format(w=width // unit, h=height // unit, prompt=idea)


def clean_caption(answer: dict, headline: str) -> dict:
    """언어모델 답을 공식 검사기가 받는 키와 순서로 다시 짓습니다. 비율과 상자는 공식 코드의 기본 동작대로 뗍니다
    (strip_aspect_ratio_and_bboxes). 글자는 뒤에서 검출한 실제 위치를 쓰므로 상자가 필요 없습니다."""
    parts = answer.get("compositional_deconstruction")
    if (not isinstance(parts, dict) or not isinstance(parts.get("background"), str)
            or not isinstance(parts.get("elements"), list)):
        raise ValueError("캡션에 배경 설명과 요소 목록이 필요합니다")
    elements = []
    for element in parts["elements"]:
        kind = element.get("type") if isinstance(element, dict) else None
        if kind not in ("obj", "text") or not isinstance(element.get("desc"), str):
            raise ValueError("캡션 요소마다 종류(obj, text)와 설명이 필요합니다")
        if kind == "text" and not isinstance(element.get("text"), str):
            raise ValueError("캡션의 글자 요소에 글자가 필요합니다")
        elements.append({"type": kind} | ({"text": element["text"]} if kind == "text" else {}) | {"desc": element["desc"]})
    if not any(element["type"] == "obj" for element in elements):
        raise ValueError("캡션에 제품 요소가 필요합니다")
    drawn = "".join("".join(element["text"].split()) for element in elements if element["type"] == "text")
    if "".join(headline.split()) not in drawn:
        raise ValueError("캡션의 글자 요소에 제목이 글자 그대로 들어 있어야 합니다")
    summary = answer.get("high_level_description")
    return (({"high_level_description": summary} if isinstance(summary, str) else {})
            | {"compositional_deconstruction": {"background": parts["background"], "elements": elements}})


def write_captions(ai, photo: Image.Image, brief: dict, art: dict, fields: dict, size: tuple[int, int],
                   count: int) -> list[dict]:
    """구도가 서로 다른 캡션 count개. 형식이 어긋나면 이유를 붙여 한 번 다시 묻습니다."""
    from ..photo_retouch.interpret import parse_json
    from .creative_brief import MODEL

    rules = load_settings()["ideogram"]["rules"]
    texts = [brief["headline"], fields["product_name"], f"{fields['price_krw']:,}원"]
    captions = []
    for _ in range(count):
        used = [caption.get("high_level_description", "") for caption in captions]
        request = caption_request(rules, size, poster_idea(brief, art, fields, texts, used))
        error = None
        for _ in range(2):
            retry = f"\nYour previous answer was rejected: {error}" if error else ""
            try:
                captions.append(clean_caption(parse_json(ai.ask("ideogram_caption", [to_float(photo)], request + retry,
                                                                model=MODEL)), brief["headline"]))
                break
            except ValueError as problem:
                error = problem
        else:
            raise ValueError(f"캡션 단계: {error}")
    return captions


def find_text(engine, image: Image.Image, subject: np.ndarray) -> list[list[tuple[float, float]]]:
    """그려진 글자 줄마다 네 꼭짓점. 검출만 쓰므로 한글 인식 모델이 필요 없습니다.
    절반 넘게 피사체 위에 있는 상자는 버립니다(케이크 1차: 시트 층을 글자 줄로 보고 케이크를 지웠습니다)."""
    boxes = engine(np.asarray(image.convert("RGB")), use_det=True, use_cls=False, use_rec=False).boxes
    found = []
    for box in ([] if boxes is None else boxes):
        box = [(float(x), float(y)) for x, y in box]
        area = Image.new("L", image.size)
        ImageDraw.Draw(area).polygon(box, fill=255)
        inside = np.asarray(area) > 0
        if inside.any() and subject[inside].mean() <= 0.5:
            found.append(box)
    return found


def swap_product(model, photo: Image.Image, scene: Image.Image, subject: np.ndarray, product: str, rule: dict,
                 generation: dict) -> Image.Image:
    """그려진 제품을 사장님의 실제 제품으로 바꿉니다. 피사체 둘레만 잘라 키워서 다시 그리고 제자리에 붙입니다
    (케이크 1차: 화면 전체를 넘기면 제품이 작아 Qwen이 그려진 케이크를 거의 그대로 뒀습니다)."""
    from PIL import ImageFilter

    ys, xs = np.nonzero(subject)
    pad = round(rule["swap_margin"] * max(np.ptp(xs), np.ptp(ys)))
    box = (max(0, xs.min() - pad), max(0, ys.min() - pad),
           min(scene.width, xs.max() + pad), min(scene.height, ys.max() + pad))
    crop = scene.crop(box)
    scale = rule["swap_long_side"] / max(crop.size)
    work = crop.resize((round(crop.width * scale), round(crop.height * scale)), Image.Resampling.LANCZOS)
    drawn = model.edit_with_reference(photo, work, rule["swap_prompt"].format(product=product), generation["seed"],
                                      generation["steps"])
    feather = max(2, pad // 2)  # 잘라 낸 가장자리가 보이지 않게 둘레를 원래 사진과 섞습니다
    blend = Image.new("L", crop.size)
    blend.paste(255, (feather, feather, crop.width - feather, crop.height - feather))
    scene = scene.copy()
    scene.paste(drawn.resize(crop.size, Image.Resampling.LANCZOS), box[:2], blend.filter(ImageFilter.GaussianBlur(feather / 2)))
    return scene


def text_hole(boxes: list, size: tuple[int, int], grow: float) -> np.ndarray:
    """지울 화소. 획 끝과 그림자까지 덮도록 줄 높이의 grow배만큼 넓힙니다."""
    from scipy.ndimage import binary_dilation

    hole = np.zeros(size[::-1], bool)
    for box in boxes:
        line = Image.new("L", size)
        ImageDraw.Draw(line).polygon(box, fill=255)
        margin = max(1, round(grow * (max(y for _, y in box) - min(y for _, y in box))))
        hole |= binary_dilation(np.asarray(line) > 0, iterations=margin)
    return hole


def headline_place(boxes: list, size: tuple[int, int]) -> tuple[list[float], str] | None:
    """초안에서 제목이 놓인 자리(캔버스 % [왼쪽, 위, 가로, 세로])와 정렬. 글자가 없으면 None."""
    if not boxes:
        return None
    # ponytail: 가장 큰 줄과 그 0.6배 이상인 줄을 제목으로 봅니다. 가격이 제목만큼 크면 함께 묶입니다.
    # 틀리는 일이 잦으면 글자 인식으로 제목 문구와 맞춰 봅니다.
    spans = [(min(x for x, _ in box), min(y for _, y in box), max(x for x, _ in box), max(y for _, y in box))
             for box in boxes]
    tallest = max(bottom - top for _, top, _, bottom in spans)
    lines = [span for span in spans if span[3] - span[1] >= 0.6 * tallest]
    left, top = min(span[0] for span in lines), min(span[1] for span in lines)
    right, bottom = max(span[2] for span in lines), max(span[3] for span in lines)
    width, height = size
    center = (left + right) / 2 / width
    align = "left" if center < 0.4 else "right" if center > 0.6 else "center"
    return [100 * left / width, 100 * top / height, 100 * (right - left) / width, 100 * (bottom - top) / height], align


def make_ideogram_ad(photo: Image.Image, fields: dict, brief: dict, caption: dict, draft: Image.Image, models: dict,
                     folder: Path, record: dict) -> dict:
    """초안 한 장을 광고 폴더(scene.png, foreground.png, 글자 층, layout.json, ad.png)로 만듭니다."""
    from ..photo_retouch.cleanup import inpaint
    from .scene_ad import find_foreground
    from .typeset import apply_typeset

    settings = load_settings()
    rule, generation = settings["ideogram"], settings["generation"]
    size = draft.size
    threshold = settings["product"]["mask_threshold"]
    scene = draft.convert("RGB")
    drawn_subject = find_foreground(scene, models["mask"], threshold)
    boxes = find_text(models["ocr"], draft, drawn_subject)
    if boxes:
        erased = inpaint(models["inpaint"], to_float(scene), text_hole(boxes, size, rule["text_margin"]), max(size))
        scene = Image.fromarray((erased * 255).round().astype(np.uint8))
    # 결과는 검토 없이 씁니다(판단은 팀 순위 비교).
    product = next(element["desc"] for element in caption["compositional_deconstruction"]["elements"]
                   if element["type"] == "obj")  # 캡션의 첫 물체 요소가 실제 사진을 보고 적은 제품 설명입니다
    scene = swap_product(models["generation"], photo, scene, drawn_subject, product, rule, generation)
    foreground = find_foreground(scene, models["mask"], threshold)

    folder.mkdir(parents=True, exist_ok=True)
    draft.save(folder / "draft.png")
    scene.save(folder / "scene.png")
    Image.fromarray(foreground).save(folder / "foreground.png")
    Image.new("RGB", size).save(folder / "background.png")
    layout = {"size": list(size), "background": {"file": "background.png"},
              "artwork": {"file": "scene.png", "x": 0, "y": 0, "w": size[0], "h": size[1]}, "texts": [],
              "fields": fields | {"headline": brief["headline"]}, "brief": brief, "ideogram": record | {"caption": caption}}
    if place := headline_place(boxes, size):  # 초안에서 제목이 있던 자리를 조판의 우선 자리로 넘깁니다
        layout["design"] = {"boxes": {"headline": place[0]}, "styles": {"headline": {"align": place[1]}}}
    layout = apply_typeset(layout, folder, models["ai"])
    compose(layout, folder).save(folder / "ad.png")
    save_layout(layout, folder)
    return layout


def plan_item(ai, photo: Image.Image, item: dict, size: tuple[int, int], count: int) -> dict:
    from .art_direction import plan_art_direction
    from .creative_brief import plan_copy

    fields, idea = item["fields"], item.get("idea", "")
    brief = plan_copy(ai, photo, fields, idea)
    art = plan_art_direction(ai, fields, brief, idea, [to_float(photo)])
    return {"brief": brief, "art_direction": art, "captions": write_captions(ai, photo, brief, art, fields, size, count)}


def main() -> None:
    from ..photo_retouch.interpret import Interpreter
    from .scene_ad import TracedAI

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("items", type=Path, help="파일명, 장면 한 줄, 상품 정보를 담은 JSON (scene_ad와 같은 형식)")
    parser.add_argument("photos", type=Path, help="제품 사진 폴더")
    parser.add_argument("output", type=Path)
    parser.add_argument("--presets", nargs="+", default=["V4_DEFAULT_20"], help="Ideogram 공식 설정 이름")
    parser.add_argument("--drafts-only", action="store_true", help="초안까지만 만들기")
    args = parser.parse_args()
    settings = load_settings()
    size = (settings["canvas"]["width"], settings["canvas"]["height"])
    seed, count = settings["generation"]["seed"], settings["ideogram"]["captions"]
    ai = TracedAI(Interpreter())

    # 1. 기획과 캡션 (그래픽 카드 없음)
    works = []
    for index, item in enumerate(json.loads(args.items.read_text(encoding="utf-8")), 1):
        folder = args.output / f"{index:02d}_{Path(item['file']).stem}"
        with Image.open(args.photos / item["file"]) as source:
            photo = ImageOps.exif_transpose(source).convert("RGB")
        folder.mkdir(parents=True, exist_ok=True)
        if not (folder / "plan.json").is_file():
            ai.path = folder / "trace.jsonl"
            try:
                plan = plan_item(ai, photo, item, size, count)
            except ValueError as error:  # 한 상품이 실패해도 나머지 상품은 만듭니다
                print(f"실패 {folder.name}: {error}", flush=True)
                continue
            (folder / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
        works.append((folder, photo, item["fields"], json.loads((folder / "plan.json").read_text(encoding="utf-8"))))

    # 2. 초안: Ideogram을 별도 프로세스로 한 번만 올려 빠진 초안을 모두 그립니다
    drafts = [(folder / "drafts" / f"c{number}_{preset}.png", caption, preset, seed + number)
              for folder, _, _, plan in works for number, caption in enumerate(plan["captions"], 1) for preset in args.presets]
    missing = [draft for draft in drafts if not draft[0].is_file()]
    if missing:
        staging = args.output / "ideogram_jobs"
        staging.mkdir(exist_ok=True)
        (staging / "jobs.json").write_text(json.dumps([
            {"caption": json.dumps(caption, ensure_ascii=False, separators=(",", ":")), "preset": preset, "seed": draft_seed}
            for _, caption, preset, draft_seed in missing], ensure_ascii=False), encoding="utf-8")
        subprocess.run([sys.executable, "-m", DRAW, str(staging / "jobs.json"), str(staging)], check=True)
        for number, (path, *_) in enumerate(missing):
            if (made := staging / f"{number:02d}.png").is_file():  # 안전 검사에 걸린 초안은 없습니다
                path.parent.mkdir(exist_ok=True)
                made.replace(path)
    if args.drafts_only:
        return

    # 3. 층 풀기와 조판: Ideogram이 내려간 뒤에 Qwen을 올립니다
    from rapidocr import RapidOCR

    from ..photo_retouch.cleanup import load_inpaint_model
    from .make_ad import load_models

    models = load_models() | {"ai": ai, "inpaint": load_inpaint_model(), "ocr": RapidOCR()}
    for folder, photo, fields, plan in works:
        for number, caption in enumerate(plan["captions"], 1):
            for preset in args.presets:
                draft, ad = folder / "drafts" / f"c{number}_{preset}.png", folder / f"c{number}_{preset}"
                if not draft.is_file() or (ad / "ad.png").is_file():
                    continue
                ai.path = folder / "trace.jsonl"
                try:
                    with Image.open(draft) as image:
                        make_ideogram_ad(photo, fields, plan["brief"], caption, image.convert("RGB"), models, ad,
                                         {"preset": preset, "seed": seed + number})
                except ValueError as error:
                    print(f"실패 {ad}: {error}", flush=True)
                    continue
                print(ad / "ad.png", flush=True)


if __name__ == "__main__":
    main()
