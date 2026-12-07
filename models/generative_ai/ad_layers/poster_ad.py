"""언어모델이 디자인 콘셉트를 짜고, Qwen-Image 2.1이 제품 사진을 보고 글자까지 포스터를 한 번에 그립니다.

    python -m models.generative_ai.ad_layers.poster_ad items.json 사진폴더 출력폴더

상품마다 출력폴더/NN_이름/ 아래에 plan.json(기획과 콘셉트)과 c1/, c2/ ...(ad.png, plate.png, text_layer.png,
poster.json)을 만듭니다. 이미 있는 기획과 포스터는 다시 만들지 않습니다.

장면·글자·제품을 따로 만들어 이어 붙이면 단계마다 디자인이 깎여 "사진 위에 글자만 얹은" 결과가 됐습니다(12/7 케이크).
그래서 한 번에 포스터 초안을 그린 뒤, 글자를 지운 깨끗한 바탕(plate)과 투명 글자 층(text_layer)으로 분리합니다.
초안의 한글이 틀렸으면 바탕 위에 맞는 한글 밑그림을 제자리에 얹어 모델이 디자인 레터링으로 다시 그리게 하고,
바뀐 글자 영역만 원본 바탕 위에 합성해 배경 열화 없이 한글 정확도를 확보합니다.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

from .layers import load_settings, to_float
from .text_render import font_file

DRAWN = ("layout", "headline_style", "product_style", "price_style", "lettering", "palette", "backdrop", "accents")
GUIDE_FONTS = {
    "black_han_sans": None,
    "nanum_myeongjo": None,
    "noto_serif_kr": "Bold",
    "noto_sans_kr": "Bold",
    "pretendard": "Bold",
}


def squeeze(text: str) -> str:
    return "".join(text.split())


def poster_texts(fields: dict, headline: str) -> list[str]:
    return [headline, fields["product_name"], f"{fields['price_krw']:,}원"]


def plan_concepts(ai, photo: Image.Image, fields: dict, brief: dict, rule: dict) -> list[dict]:
    from ..photo_retouch.interpret import parse_json
    from .creative_brief import MODEL

    texts = poster_texts(fields, brief["headline"])
    request = rule["concept_prompt"].format(product=fields["product_name"], message=brief["message"], count=rule["concepts"],
                                            texts=", ".join(f'"{text}"' for text in texts))
    concepts = parse_json(ai.ask("poster_concepts", [to_float(photo)], request, model=MODEL)).get("concepts") or []
    for concept in concepts:  # 줄을 나누다 제목 글자를 바꾼 콘셉트는 한 줄 제목으로 되돌립니다
        if squeeze("".join(concept.get("headline_lines") or [])) != squeeze(brief["headline"]):
            concept["headline_lines"] = [brief["headline"]]
    if not concepts:
        raise ValueError("디자인 콘셉트를 받지 못했습니다")
    return concepts[:rule["concepts"]]


def draw_request(concept: dict, texts: list[str], rule: dict) -> str:
    return rule["draw_prompt"].format(
        # 이름과 한 줄 요약은 뺍니다: 그림 모델이 포스터에 글자로 그렸습니다
        concept=json.dumps({key: concept[key] for key in DRAWN if key in concept}, ensure_ascii=False, indent=1),
        headline=texts[0],
        lines=" / ".join(concept["headline_lines"]), others=" and ".join(f'"{text}"' for text in texts[1:]))


def wrong_lettering(ai, poster: Image.Image, texts: list[str], rule: dict) -> str | None:
    """그려진 글자가 정해진 문구와 다르면 읽힌 글자를 돌려줍니다. 맞으면 None."""
    from ..photo_retouch.interpret import parse_json

    seen = parse_json(ai.ask("poster_lettering", [to_float(poster)], rule["check_prompt"],
                             model=rule["check_model"])).get("lettering") or []
    # ponytail: 글자 구성만 비교합니다(읽는 순서는 배치마다 달라 믿을 수 없음). 글자 순서만 뒤바뀐 오타는 못 잡습니다.
    return None if Counter(squeeze("".join(seen))) == Counter(squeeze("".join(texts))) else " / ".join(seen)


def _fallback_boxes(concept: dict, texts: list[str]) -> list[dict]:
    lines = concept.get("headline_lines") or [texts[0]]
    items = []
    for index, line in enumerate(lines):
        y1 = 0.06 + index * 0.14
        items.append({"role": "headline", "text": line, "box": [0.08, y1, 0.92, y1 + 0.12],
                      "angle": 0, "color": "#FFFFFF", "font": "black_han_sans"})
    items.append({"role": "product", "text": texts[1], "box": [0.08, 0.82, 0.54, 0.91],
                  "angle": 0, "color": "#FFFFFF", "font": "noto_sans_kr"})
    items.append({"role": "price", "text": texts[2], "box": [0.58, 0.84, 0.92, 0.92],
                  "angle": 0, "color": "#FFFFFF", "font": "noto_sans_kr"})
    return items


def _typography_summary(concept: dict) -> str:
    parts = [f"{k}: {concept[k]}" for k in ("headline_style", "product_style", "price_style", "lettering") if concept.get(k)]
    return "\n".join(parts)


def plan_guide_boxes(ai, draft: Image.Image, plate: Image.Image, concept: dict, texts: list[str], rule: dict) -> list[dict]:
    """초안 포스터와 글자 지운 바탕을 보고, 맞는 한글 밑그림을 올릴 자리·크기·색을 정합니다."""
    from ..photo_retouch.interpret import parse_json

    request = rule["box_prompt"].format(
        headline=texts[0], product=texts[1], price=texts[2], style=_typography_summary(concept),
    )
    items = parse_json(ai.ask("poster_guide_boxes", [to_float(draft), to_float(plate)], request,
                              model=rule["check_model"])).get("items") or []
    if not items:
        return _fallback_boxes(concept, texts)

    headline_items = [item for item in items if item.get("role") == "headline"]
    if squeeze("".join(item.get("text", "") for item in headline_items)) != squeeze(texts[0]):
        fallback_lines = concept.get("headline_lines") or [texts[0]]
        if len(headline_items) == len(fallback_lines):
            for item, line in zip(headline_items, fallback_lines):
                item["text"] = line
        elif headline_items:
            headline_items[0]["text"] = texts[0]
            for extra in headline_items[1:]:
                items.remove(extra)
        else:
            items.insert(0, _fallback_boxes(concept, texts)[0])
    for item in items:
        if item.get("role") == "product":
            item["text"] = texts[1]
        elif item.get("role") == "price":
            item["text"] = texts[2]
    return items


def load_guide_font(key: str, size: int) -> ImageFont.FreeTypeFont:
    font_key = key if key in GUIDE_FONTS else "black_han_sans"
    font = ImageFont.truetype(str(font_file(font_key)), max(12, size))
    weight = GUIDE_FONTS[font_key]
    if weight:
        try:
            font.set_variation_by_name(weight)
        except Exception:
            pass
    return font


def _hex_to_rgba(value: str) -> tuple[int, int, int, int]:
    cleaned = (value or "#FFFFFF").strip().lstrip("#")
    if len(cleaned) != 6:
        return (255, 255, 255, 255)
    try:
        return (int(cleaned[0:2], 16), int(cleaned[2:4], 16), int(cleaned[4:6], 16), 255)
    except ValueError:
        return (255, 255, 255, 255)


def render_guide_layer(plate: Image.Image, items: list[dict]) -> Image.Image:
    """정해진 자리와 색에 맞는 한글 밑그림을 투명 층으로 그립니다. 배경과 대비가 낮으면 얇은 외곽선을 더합니다."""
    width, height = plate.size
    plate_arr = np.asarray(plate.convert("RGB"), dtype=np.float32)
    canvas = Image.new("RGBA", plate.size, (0, 0, 0, 0))
    for item in items:
        text = item["text"]
        x1, y1, x2, y2 = [float(v) for v in item["box"]]
        bw = max(24, int((x2 - x1) * width))
        bh = max(16, int((y2 - y1) * height))
        font_key = item.get("font", "black_han_sans")
        lo, hi, best = 12, min(bh * 2, 260), 24
        while lo <= hi:
            mid = (lo + hi) // 2
            font = load_guide_font(font_key, mid)
            left, top, right, bottom = font.getbbox(text)
            if (right - left) <= bw * 0.96 and (bottom - top) <= bh * 0.94:
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1
        font = load_guide_font(font_key, best)
        left, top, right, bottom = font.getbbox(text)
        rgba = _hex_to_rgba(item.get("color", "#FFFFFF"))

        rx1, ry1 = max(0, int(x1 * width)), max(0, int(y1 * height))
        rx2, ry2 = min(width, max(rx1 + 1, int(x2 * width))), min(height, max(ry1 + 1, int(y2 * height)))
        bg_mean = plate_arr[ry1:ry2, rx1:rx2].mean(axis=(0, 1))
        bg_luma = 0.299 * bg_mean[0] + 0.587 * bg_mean[1] + 0.114 * bg_mean[2]
        fg_luma = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
        stroke_w = max(2, round(5 * width / 1024)) if abs(fg_luma - bg_luma) < 75 else 0
        stroke_fill = (250, 245, 235, 255) if fg_luma < 128 else (25, 20, 18, 255)

        pad = max(8, round(28 * width / 1024))
        stamp = Image.new("RGBA", ((right - left) + pad * 2, (bottom - top) + pad * 2), (0, 0, 0, 0))
        ImageDraw.Draw(stamp).text(
            (pad - left, pad - top), text, font=font, fill=rgba,
            stroke_width=stroke_w, stroke_fill=stroke_fill if stroke_w else None,
        )
        angle = float(item.get("angle", 0.0) or 0.0)
        if abs(angle) > 0.5:
            stamp = stamp.rotate(-angle, resample=Image.Resampling.BICUBIC, expand=True)
        cx, cy = int(((x1 + x2) / 2.0) * width), int(((y1 + y2) / 2.0) * height)
        px = max(0, min(width - stamp.width, cx - stamp.width // 2))
        py = max(0, min(height - stamp.height, cy - stamp.height // 2))
        canvas.alpha_composite(stamp, (px, py))
    return canvas


def extract_text_layer(plate: Image.Image, styled: Image.Image,
                       boxes: list[dict] | None = None) -> tuple[Image.Image, Image.Image, float]:
    """원본 바탕(plate)과 레터링 결과(styled)의 차이로 투명 글자 층과 합성본을 만듭니다.

    boxes가 있으면 각 글자 상자 좌우·상하로 여유 띠를 잡아 구도가 살짝 이동해도 획이 잘리지 않게 합니다.
    돌려주는 세 번째 값(bg_noise)은 글자 밖 배경 차이로, 크면 모델이 배경·제품 위치를 밀어 버린 신호입니다.
    """
    width, height = plate.size
    plate_arr = np.asarray(plate.convert("RGB"), dtype=np.float32)
    styled_arr = np.asarray(styled.convert("RGB").resize(plate.size, Image.Resampling.LANCZOS), dtype=np.float32)
    diff = np.linalg.norm(styled_arr - plate_arr, axis=-1)

    if boxes:
        band = Image.new("L", (width, height), 0)
        draw = ImageDraw.Draw(band)
        mx, my = round(220 * width / 1024), round(90 * height / 1024)
        for item in boxes:
            x1, y1, x2, y2 = [float(v) for v in item["box"]]
            draw.rectangle([max(0, int(x1 * width) - mx), max(0, int(y1 * height) - my),
                            min(width, int(x2 * width) + mx), min(height, int(y2 * height) + my)], fill=255)
        blur = max(1, round(14 * width / 1024))
        zone_soft = np.asarray(band.filter(ImageFilter.GaussianBlur(blur)), dtype=np.float32) / 255.0
        outside = zone_soft < 0.05
        bg_noise = float(np.percentile(diff[outside], 97)) if outside.any() else 40.0
        low = float(np.clip(bg_noise * 1.15, 40.0, 120.0))
    else:
        zone_soft = np.ones((height, width), dtype=np.float32)
        bg_noise = float(np.percentile(diff, 50))
        low = float(np.clip(bg_noise * 2.0, 35.0, 95.0))
    high = low + 65.0

    core = ((diff > high) & (zone_soft > 0.1)).astype(np.uint8) * 255
    core_clean = Image.fromarray(core).filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(5))
    near_stroke = np.asarray(core_clean.filter(ImageFilter.MaxFilter(11)).filter(ImageFilter.GaussianBlur(2)),
                             dtype=np.float32) / 255.0

    edge_alpha = np.clip((diff - low) / (high - low), 0.0, 1.0) * near_stroke
    core_alpha = np.clip((diff - high) / 25.0, 0.0, 1.0) * (np.asarray(core_clean, dtype=np.float32) / 255.0)
    alpha = np.clip(np.maximum(edge_alpha, core_alpha) * zone_soft, 0.0, 1.0)

    comp = plate_arr * (1.0 - alpha[..., None]) + styled_arr * alpha[..., None]
    final = Image.fromarray(np.clip(comp, 0, 255).astype(np.uint8), "RGB")
    layer_arr = np.concatenate([np.clip(styled_arr, 0, 255).astype(np.uint8),
                                np.clip(alpha * 255, 0, 255).astype(np.uint8)[..., None]], axis=-1)
    return final, Image.fromarray(layer_arr, "RGBA"), bg_noise


def make_poster(model, ai, photo: Image.Image, concept: dict, texts: list[str], size: tuple[int, int], settings: dict,
                folder: Path) -> bool:
    rule, generation = settings["poster"], settings["generation"]
    prompt, base_seed, steps = draw_request(concept, texts, rule), generation["seed"], generation["steps"]
    misreads: list[str] = []

    draft = model.edit(photo, prompt, base_seed, steps, size=size).resize(size)
    wrong = wrong_lettering(ai, draft, texts, rule)
    plate = model.edit(draft, rule["erase_prompt"], base_seed, steps, size=size).resize(size)

    used_seed, repaired, boxes = base_seed, False, []
    if wrong is None:
        _, text_layer, _ = extract_text_layer(plate, draft)
        final = draft
    else:
        misreads.append(wrong)
        repaired = True
        boxes = plan_guide_boxes(ai, draft, plate, concept, texts, rule)
        guide_layer = render_guide_layer(plate, boxes)
        guide = Image.alpha_composite(plate.convert("RGBA"), guide_layer).convert("RGB")
        fallback_style = concept.get("lettering", "")
        restyle = rule["restyle_prompt"].format(
            headline_style=concept.get("headline_style") or fallback_style,
            product_style=concept.get("product_style") or "styled commercial product title matching the headline",
            price_style=concept.get("price_style") or "styled commercial price callout matching the headline",
            accents=concept.get("accents", "none"),
            lines=" / ".join(f'"{item["text"]}"' for item in boxes),
        )
        final, text_layer = draft, guide_layer
        for attempt in range(rule["tries"]):
            used_seed = base_seed + attempt
            raw = model.edit(guide, restyle, used_seed, steps, size=size).resize(size)
            candidate, candidate_layer, bg_noise = extract_text_layer(plate, raw, boxes)
            if bg_noise > rule["max_shift_noise"]:
                wrong = f"(배경 이동 {bg_noise:.0f})"
                misreads.append(wrong)
                final, text_layer = candidate, candidate_layer
                continue
            final, text_layer = candidate, candidate_layer
            wrong = wrong_lettering(ai, final, texts, rule)
            if wrong is None:
                break
            misreads.append(wrong)

    folder.mkdir(parents=True, exist_ok=True)
    final.save(folder / "ad.png")
    plate.save(folder / "plate.png")
    text_layer.save(folder / "text_layer.png")
    (folder / "poster.json").write_text(json.dumps(
        {"concept": concept, "texts": texts, "prompt": prompt, "seed": used_seed, "steps": steps,
         "text_ok": wrong is None, "repaired": repaired, "misreads": misreads, "boxes": boxes},
        ensure_ascii=False, indent=2), encoding="utf-8")
    return wrong is None


def main() -> None:
    from ..fast_image_generation.qwen_image_model import QwenImageModel
    from ..photo_retouch.interpret import Interpreter
    from .creative_brief import plan_copy
    from .scene_ad import TracedAI

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("items", type=Path, help="파일명, 장면 한 줄, 상품 정보를 담은 JSON (scene_ad와 같은 형식)")
    parser.add_argument("photos", type=Path, help="제품 사진 폴더")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    settings = load_settings()
    size = (settings["canvas"]["width"], settings["canvas"]["height"])
    ai = TracedAI(Interpreter())

    works = []  # 기획을 먼저 모두 끝내고 모델을 올립니다
    for index, item in enumerate(json.loads(args.items.read_text(encoding="utf-8")), 1):
        folder = args.output / f"{index:02d}_{Path(item['file']).stem}"
        folder.mkdir(parents=True, exist_ok=True)
        ai.path = folder / "trace.jsonl"
        with Image.open(args.photos / item["file"]) as source:
            photo = ImageOps.exif_transpose(source).convert("RGB")
        if not (folder / "plan.json").is_file():
            try:
                brief = plan_copy(ai, photo, item["fields"], item.get("idea", ""))
                plan = {"brief": brief, "concepts": plan_concepts(ai, photo, item["fields"], brief, settings["poster"])}
            except ValueError as error:  # 한 상품이 실패해도 나머지 상품은 만듭니다
                print(f"실패 {folder.name}: {error}", flush=True)
                continue
            (folder / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
        works.append((folder, photo, item["fields"], json.loads((folder / "plan.json").read_text(encoding="utf-8"))))

    model = QwenImageModel()
    model.use_lora(None, 0)
    for folder, photo, fields, plan in works:
        ai.path = folder / "trace.jsonl"
        for number, concept in enumerate(plan["concepts"], 1):
            if (folder / f"c{number}" / "ad.png").is_file():
                continue
            ok = make_poster(model, ai, photo, concept, poster_texts(fields, plan["brief"]["headline"]), size, settings,
                             folder / f"c{number}")
            print(folder / f"c{number}" / "ad.png", "" if ok else "(글자 확인 실패)", flush=True)


if __name__ == "__main__":
    main()
