"""언어모델이 상품군에 맞는 실제 상업 포스터 콘셉트를 짜고, Qwen-Image 2.1이 실사 장면(plate)과
디자인 레터링 글자 층(text_layer)을 분리 생성해 합성합니다.

    python -m models.generative_ai.ad_layers.poster_ad items.json 사진폴더 출력폴더

상품마다 출력폴더/NN_이름/ 아래에 plan.json(기획과 콘셉트)과 c1/, c2/ ...(ad.png, plate.png,
text_layer.png, guide.png, poster.json)을 만듭니다. 이미 있는 기획과 포스터는 다시 만들지 않습니다.

복잡한 실사 배경에서 초안의 글자를 나중에 지우면 뭉개지거나 덜 지워져 오타가 남았습니다(12/7 poster5).
그래서 처음부터 글자 없는 깨끗한 실사 상업 사진(plate)을 먼저 만든 뒤, 그 위 여백에 정확한 한글 밑그림을
올려 제목·제품명·가격 전체를 디자인 레터링으로 스타일링하고 글자 영역만 투명 층으로 뽑아 합성합니다.
"""

import argparse
import json
from itertools import permutations
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

from .layers import load_settings, to_float
from .text_render import font_file

GUIDE_FONTS = {
    "gasoek_one": ("gasoek_one", None),
    "do_hyeon": ("do_hyeon", None),
    "black_han_sans": ("black_han_sans", None),
    "nanum_brush": ("nanum_brush", None),
    "gowun_batang": ("gowun_batang", None),
    "nanum_myeongjo": ("nanum_myeongjo", None),
    "noto_serif_kr": ("noto_serif_kr", "Bold"),
    "noto_sans_kr": ("noto_sans_kr", "Bold"),
    "pretendard_light": ("pretendard", "Light"),
    "pretendard_bold": ("pretendard", "Bold"),
    "pretendard": ("pretendard", "Bold"),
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


def plate_request(concept: dict, rule: dict) -> str:
    return rule["plate_prompt"].format(
        backdrop=concept.get("backdrop", ""),
        scene_layout=concept.get("scene_layout") or concept.get("layout", ""),
        accents=concept.get("accents", "none"),
    )


def read_lettering(ai, poster: Image.Image, rule: dict) -> list[str] | None:
    """포스터의 글자를 판독해 문자열 목록을 돌려줍니다. 응답 파싱 실패나 스키마 오류면 None."""
    from ..photo_retouch.interpret import parse_json

    try:
        parsed = parse_json(ai.ask("poster_lettering", [to_float(poster)], rule["check_prompt"],
                                   model=rule["check_model"]))
    except ValueError:
        return None
    if not isinstance(parsed, dict) or "lettering" not in parsed:
        return None
    lettering = parsed["lettering"]
    if not isinstance(lettering, list) or not all(isinstance(entry, str) for entry in lettering):
        return None
    return lettering


def lettering_matches(seen: list[str], texts: list[str]) -> bool:
    """역할(제목·상품명·가격) 간 읽기 순서 차이는 허용하되, 각 역할 내부 글자·숫자·'원'의 정확한 순서를 검사합니다."""
    joined = squeeze("".join(seen))
    targets = [squeeze(text) for text in texts]
    return any(joined == "".join(order) for order in permutations(targets))


def _check_lettering(ai, poster: Image.Image, texts: list[str], rule: dict) -> tuple[str | None, list[str] | None]:
    seen = read_lettering(ai, poster, rule)
    if seen is None:
        return "(판독 응답 오류)", None
    if lettering_matches(seen, texts):
        return None, seen
    return " / ".join(seen), seen


def wrong_lettering(ai, poster: Image.Image, texts: list[str], rule: dict) -> str | None:
    """그려진 글자가 정해진 문구와 다르면 사유·읽힌 글자를 돌려줍니다. 맞으면 None."""
    wrong, _ = _check_lettering(ai, poster, texts, rule)
    return wrong


def _fallback_boxes(concept: dict, texts: list[str]) -> list[dict]:
    lines = concept.get("headline_lines") or [texts[0]]
    items = [
        {"role": "product", "text": texts[1], "box": [0.28, 0.04, 0.72, 0.10], "align": "center",
         "angle": 0, "color": "#FFF9EE", "font": "pretendard_bold", "badge": "pill", "bg_color": "#262220"},
    ]
    for index, line in enumerate(lines):
        y1 = 0.12 + index * 0.12
        items.append({"role": "headline", "text": line, "box": [0.08, y1, 0.92, y1 + 0.11], "align": "center",
                      "angle": 0, "color": "#FFF6E5", "font": "do_hyeon", "badge": "none"})
    items.append({"role": "price", "text": texts[2], "box": [0.60, 0.85, 0.93, 0.94], "align": "right",
                  "angle": 0, "color": "#FFF9EE", "font": "pretendard_bold", "badge": "pill", "bg_color": "#262220"})
    return items


def _typography_summary(concept: dict) -> str:
    parts = [f"{k}: {concept[k]}" for k in ("headline_style", "product_style", "price_style", "lettering") if concept.get(k)]
    return "\n".join(parts)


def _split_multiline_items(items: list[dict]) -> list[dict]:
    """모델이 한 항목 안에 줄바꿈(\\n)을 넣은 경우 세로 상자를 등분해 단행 항목으로 쪼갭니다."""
    expanded: list[dict] = []
    for item in items:
        raw_text = str(item.get("text", ""))
        parts = [line.strip() for line in raw_text.splitlines() if line.strip()]
        if len(parts) <= 1:
            clean = dict(item)
            clean["text"] = parts[0] if parts else raw_text.strip()
            if clean["text"]:
                expanded.append(clean)
            continue
        x1, y1, x2, y2 = [float(v) for v in item["box"]]
        step = (y2 - y1) / len(parts)
        for idx, part in enumerate(parts):
            sub = dict(item)
            sub["text"] = part
            sub["box"] = [x1, round(y1 + idx * step, 4), x2, round(y1 + (idx + 1) * step, 4)]
            expanded.append(sub)
    return expanded


def plan_guide_boxes(ai, plate: Image.Image, concept: dict, texts: list[str], rule: dict) -> list[dict]:
    """글자 없는 깨끗한 실사 사진(plate)을 보고, 맞는 한글 밑그림을 올릴 자리·크기·색을 정합니다."""
    from ..photo_retouch.interpret import parse_json

    fallback = _fallback_boxes(concept, texts)
    fb_by_role = {
        role: [dict(item, fallback=True) for item in fallback if item.get("role") == role]
        for role in ("headline", "product", "price")
    }
    try:
        parsed = parse_json(ai.ask("poster_guide_boxes", [to_float(plate)], rule["box_prompt"].format(
            headline=texts[0], product=texts[1], price=texts[2],
            layout=concept.get("type_layout") or concept.get("layout", ""), style=_typography_summary(concept),
        ), model=rule["check_model"]))
        raw_items = parsed.get("items") if isinstance(parsed, dict) else []
    except ValueError:
        raw_items = []
    items = _split_multiline_items([
        item for item in (raw_items or [])
        if isinstance(item, dict) and item.get("role") in ("headline", "product", "price")
        and isinstance(item.get("box"), list) and len(item["box"]) == 4
    ])
    if not items:
        return [dict(item, fallback=True) for item in fallback]

    headline_items = [item for item in items if item.get("role") == "headline"]
    if not headline_items:
        items = list(fb_by_role["headline"]) + items
    elif squeeze("".join(item.get("text", "") for item in headline_items)) != squeeze(texts[0]):
        fallback_lines = concept.get("headline_lines") or [texts[0]]
        if len(headline_items) == len(fallback_lines):
            for item, line in zip(headline_items, fallback_lines):
                item["text"] = line
        else:
            headline_items[0]["text"] = texts[0]
            for extra in headline_items[1:]:
                items.remove(extra)

    product_items = [item for item in items if item.get("role") == "product"]
    if not product_items:
        items.append(dict(fb_by_role["product"][0]))
    else:
        product_items[0]["text"] = texts[1]
        for extra in product_items[1:]:
            items.remove(extra)

    price_items = [item for item in items if item.get("role") == "price"]
    if not price_items:
        items.append(dict(fb_by_role["price"][0]))
    else:
        price_item = price_items[0]
        price_item["text"] = texts[2]
        for extra in price_items[1:]:
            items.remove(extra)
        x1, y1, x2, y2 = [float(v) for v in price_item["box"]]
        if (x2 - x1) < 0.26:  # 가격 숫자가 좁아 0이 빠지거나 두 줄로 쪼개지지 않게 최소 너비 보장
            cx = min(max((x1 + x2) / 2.0, 0.17), 0.83)
            price_item["box"] = [round(cx - 0.13, 3), y1, round(cx + 0.13, 3), y2]
    return items


def load_guide_font(key: str, size: int) -> ImageFont.FreeTypeFont:
    font_name, weight = GUIDE_FONTS.get(key, ("black_han_sans", None))
    font = ImageFont.truetype(str(font_file(font_name)), max(12, size))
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


def _measure_styled_text(text: str, font_key: str, size: int, role: str) -> tuple[int, int, dict]:
    """가격은 숫자를 크게, '원'을 작게 맞춰 한국 상업 포스터 비례로 측정합니다."""
    text = " ".join(text.splitlines()).strip() or " "
    main_font = load_guide_font(font_key, size)
    if role == "price" and text.endswith("원") and len(text) > 1:
        num, unit = text[:-1], "원"
        unit_font = load_guide_font(font_key, max(12, round(size * 0.62)))
        nl, nt, nr, nb = main_font.getbbox(num)
        ul, ut, ur, ub = unit_font.getbbox(unit)
        gap = max(2, round(size * 0.06))
        total_w = (nr - nl) + gap + (ur - ul)
        total_h = max(nb - nt, ub - ut)
        return total_w, total_h, {
            "split": True, "num": num, "unit": unit, "main_font": main_font, "unit_font": unit_font,
            "nl": nl, "nt": nt, "nw": nr - nl, "nh": nb - nt, "ul": ul, "ut": ut, "uh": ub - ut, "gap": gap,
        }
    left, top, right, bottom = main_font.getbbox(text)
    return right - left, bottom - top, {"split": False, "main_font": main_font, "left": left, "top": top}


def _draw_styled_text(draw: ImageDraw.ImageDraw, x: int, y: int, text: str, info: dict,
                      fill: tuple[int, int, int, int], stroke_w: int = 0,
                      stroke_fill: tuple[int, int, int, int] | None = None) -> None:
    kwargs = {"stroke_width": stroke_w, "stroke_fill": stroke_fill} if stroke_w else {}
    if info["split"]:
        draw.text((x - info["nl"], y - info["nt"]), info["num"], font=info["main_font"], fill=fill, **kwargs)
        unit_y = y + max(0, info["nh"] - info["uh"] - max(1, round(info["nh"] * 0.04)))
        draw.text((x + info["nw"] + info["gap"] - info["ul"], unit_y - info["ut"]),
                  info["unit"], font=info["unit_font"], fill=fill, **kwargs)
    else:
        draw.text((x - info["left"], y - info["top"]), text, font=info["main_font"], fill=fill, **kwargs)


def render_guide_layer(plate: Image.Image, items: list[dict]) -> tuple[Image.Image, list[np.ndarray]]:
    """정해진 자리·정렬·2D 그래픽 배지(pill/ribbon/outline)에 맞는 한글 밑그림을 투명 층으로 그립니다."""
    width, height = plate.size
    plate_arr = np.asarray(plate.convert("RGB"), dtype=np.float32)
    canvas = Image.new("RGBA", plate.size, (0, 0, 0, 0))
    item_masks: list[np.ndarray] = []
    for item in items:
        text = item["text"]
        role = item.get("role", "headline")
        badge = (item.get("badge") or "none").strip().lower()
        x1, y1, x2, y2 = [float(v) for v in item["box"]]
        bw = max(24, int((x2 - x1) * width))
        bh = max(16, int((y2 - y1) * height))
        pad_x_ratio = 0.82 if badge in ("pill", "ribbon") else 0.96
        pad_y_ratio = 0.68 if badge in ("pill", "ribbon") else 0.92
        font_key = item.get("font", "do_hyeon")
        lo, hi, best = 12, min(bh * 2, 260), 24
        while lo <= hi:
            mid = (lo + hi) // 2
            tw, th, _ = _measure_styled_text(text, font_key, mid, role)
            if tw <= bw * pad_x_ratio and th <= bh * pad_y_ratio:
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1
        tw, th, info = _measure_styled_text(text, font_key, best, role)
        rgba = _hex_to_rgba(item.get("color", "#FFFFFF"))
        fg_luma = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]

        rx1, ry1 = max(0, int(x1 * width)), max(0, int(y1 * height))
        rx2, ry2 = min(width, max(rx1 + 1, int(x2 * width))), min(height, max(ry1 + 1, int(y2 * height)))
        bg_mean = plate_arr[ry1:ry2, rx1:rx2].mean(axis=(0, 1))
        bg_luma = 0.299 * bg_mean[0] + 0.587 * bg_mean[1] + 0.114 * bg_mean[2]

        pad_x = max(16, round(best * 0.48)) if badge in ("pill", "ribbon") else max(12, round(28 * width / 1024))
        pad_y = max(10, round(best * 0.28)) if badge in ("pill", "ribbon") else max(12, round(28 * width / 1024))
        extra = max(8, round(14 * width / 1024)) if badge == "outline" else 4
        stamp_w, stamp_h = tw + (pad_x + extra) * 2, th + (pad_y + extra) * 2
        stamp = Image.new("RGBA", (stamp_w, stamp_h), (0, 0, 0, 0))
        text_only = Image.new("RGBA", (stamp_w, stamp_h), (0, 0, 0, 0))
        draw_stamp = ImageDraw.Draw(stamp)
        tx, ty = pad_x + extra, pad_y + extra

        if badge in ("pill", "ribbon"):
            bg_hex = item.get("bg_color") or ("#22201E" if fg_luma >= 128 else "#FAF4E8")
            bg_rgba = _hex_to_rgba(bg_hex)
            rect = [extra, extra, stamp_w - extra - 1, stamp_h - extra - 1]
            radius = (stamp_h - extra * 2) // 2 if badge == "pill" else max(3, round(5 * width / 1024))
            draw_stamp.rounded_rectangle(rect, radius=radius, fill=bg_rgba)
            _draw_styled_text(draw_stamp, tx, ty, text, info, rgba)
        elif badge == "outline":
            out_hex = item.get("bg_color") or ("#1E1B18" if fg_luma >= 128 else "#FFFDF8")
            out_rgba = _hex_to_rgba(out_hex)
            stroke_w = max(4, round(9 * width / 1024))
            sh_dx, sh_dy = max(2, round(4 * width / 1024)), max(3, round(6 * width / 1024))
            _draw_styled_text(draw_stamp, tx + sh_dx, ty + sh_dy, text, info, out_rgba, stroke_w=stroke_w, stroke_fill=out_rgba)
            _draw_styled_text(draw_stamp, tx, ty, text, info, rgba, stroke_w=stroke_w, stroke_fill=out_rgba)
        else:
            stroke_w = max(2, round(4 * width / 1024)) if abs(fg_luma - bg_luma) < 70 else 0
            stroke_fill = (250, 245, 235, 255) if fg_luma < 128 else (25, 20, 18, 255)
            _draw_styled_text(draw_stamp, tx, ty, text, info, rgba, stroke_w=stroke_w, stroke_fill=stroke_fill if stroke_w else None)

        _draw_styled_text(ImageDraw.Draw(text_only), tx, ty, text, info, rgba)

        angle = float(item.get("angle", 0.0) or 0.0)
        if abs(angle) > 0.5:
            stamp = stamp.rotate(-angle, resample=Image.Resampling.BICUBIC, expand=True)
            text_only = text_only.rotate(-angle, resample=Image.Resampling.BICUBIC, expand=True)

        align = (item.get("align") or "center").strip().lower()
        cy = int(((y1 + y2) / 2.0) * height)
        if align == "left":
            px = int(x1 * width) - extra
        elif align == "right":
            px = int(x2 * width) - stamp.width + extra
        else:
            px = int(((x1 + x2) / 2.0) * width) - stamp.width // 2
        px = max(0, min(width - stamp.width, px))
        py = max(0, min(height - stamp.height, cy - stamp.height // 2))

        canvas.alpha_composite(stamp, (px, py))
        single_text = Image.new("RGBA", plate.size, (0, 0, 0, 0))
        single_text.alpha_composite(text_only, (px, py))
        item_masks.append(np.asarray(single_text.getchannel("A"), dtype=np.uint8) > 20)
    return canvas, item_masks


def extract_text_layer(plate: Image.Image, styled: Image.Image, boxes: list[dict],
                       guide_alpha: Image.Image,
                       item_masks: list[np.ndarray]) -> tuple[Image.Image, Image.Image, float, float]:
    """원본 실사 바탕(plate)과 레터링 결과(styled)의 차이로 투명 글자 층과 합성본을 만듭니다.

    - bg_noise(p92): 글자 밖 배경 차이. 크면 모델이 배경·제품 위치를 밀어 버린 신호입니다.
    - min_cov: 각 밑그림 글자 영역에 살아남은 불투명도 최소 평균. 작으면 글자 일부가 깎인 신호입니다.
    """
    width, height = plate.size
    plate_arr = np.asarray(plate.convert("RGB"), dtype=np.float32)
    styled_arr = np.asarray(styled.convert("RGB").resize(plate.size, Image.Resampling.LANCZOS), dtype=np.float32)
    diff = np.linalg.norm(styled_arr - plate_arr, axis=-1)

    band = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(band)
    mx, my = max(2, round(96 * width / 1024)), max(2, round(60 * height / 1024))
    for item in boxes:
        x1, y1, x2, y2 = [float(v) for v in item["box"]]
        draw.rectangle([max(0, int(x1 * width) - mx), max(0, int(y1 * height) - my),
                        min(width, int(x2 * width) + mx), min(height, int(y2 * height) + my)], fill=255)
    blur = max(1, round(12 * width / 1024))
    zone_soft = np.asarray(band.filter(ImageFilter.GaussianBlur(blur)), dtype=np.float32) / 255.0

    outside = zone_soft < 0.05
    bg_noise = float(np.percentile(diff[outside], 92)) if outside.any() else 35.0
    p85 = float(np.percentile(diff[outside], 85)) if outside.any() else 30.0
    # 실사 질감(대리석·나무)에서 문턱이 너무 높아 얇은 어두운 숫자가 깎이지 않게 상한을 낮춥니다
    low = float(np.clip(p85 * 1.1, 24.0, 58.0))
    high = low + 42.0

    core = ((diff > high) & (zone_soft > 0.1)).astype(np.uint8) * 255
    core_clean = Image.fromarray(core).filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(5))
    near_stroke = np.asarray(core_clean.filter(ImageFilter.MaxFilter(11)).filter(ImageFilter.GaussianBlur(2)),
                             dtype=np.float32) / 255.0

    edge_alpha = np.clip((diff - low) / (high - low), 0.0, 1.0) * near_stroke
    core_alpha = np.clip((diff - high) / 25.0, 0.0, 1.0) * (np.asarray(core_clean, dtype=np.float32) / 255.0)

    # 밑그림 글자·배지 주변 근접 마스크를 만들어, 붓꼬리·세리프 끝은 살리면서 멀리 떨어진 배경 얼룩만 차단합니다
    guide_bin = guide_alpha.resize(plate.size).point(lambda v: 255 if v > 20 else 0)
    guide_near = np.asarray(guide_bin.filter(ImageFilter.MaxFilter(9)).filter(ImageFilter.GaussianBlur(2)),
                            dtype=np.float32) / 255.0
    reach = guide_bin
    for _ in range(3):
        reach = reach.filter(ImageFilter.MaxFilter(max(5, round(35 * width / 1024) | 1)))
    proximity = np.asarray(reach.filter(ImageFilter.GaussianBlur(max(2, round(6 * width / 1024)))),
                           dtype=np.float32) / 255.0
    guide_floor = max(20.0, low * 0.65)
    guide_boost = np.clip((diff - guide_floor) / 30.0, 0.0, 1.0) * guide_near

    alpha = np.clip(np.maximum(np.maximum(edge_alpha, core_alpha), guide_boost) * zone_soft * proximity, 0.0, 1.0)

    coverages = []
    pad_px = max(8, round(40 * width / 1024))
    for item, mask in zip(boxes, item_masks):
        guide_count = int(mask.sum())
        if guide_count <= 0:
            continue
        x1, y1, x2, y2 = [float(v) for v in item["box"]]
        rx1, ry1 = max(0, int(x1 * width) - pad_px), max(0, int(y1 * height) - pad_px)
        rx2, ry2 = min(width, int(x2 * width) + pad_px), min(height, int(y2 * height) + pad_px)
        solid = int((alpha[ry1:ry2, rx1:rx2] > 0.45).sum())
        coverages.append(min(1.0, solid / guide_count))
    min_cov = min(coverages) if coverages else 1.0

    comp = plate_arr * (1.0 - alpha[..., None]) + styled_arr * alpha[..., None]
    final = Image.fromarray(np.clip(comp, 0, 255).astype(np.uint8), "RGB")
    layer_arr = np.concatenate([np.clip(styled_arr, 0, 255).astype(np.uint8),
                                np.clip(alpha * 255, 0, 255).astype(np.uint8)[..., None]], axis=-1)
    return final, Image.fromarray(layer_arr, "RGBA"), bg_noise, min_cov


def is_exact_noop(guide: Image.Image, raw: Image.Image, guide_alpha: Image.Image) -> tuple[bool, float]:
    """리스타일 결과(raw)가 밑그림(guide)을 그대로 돌려준 무변환 상태인지 최소 검사합니다."""
    guide_arr = np.asarray(guide.convert("RGB"), dtype=np.float32)
    raw_arr = np.asarray(raw.convert("RGB").resize(guide.size, Image.Resampling.LANCZOS), dtype=np.float32)
    diff = np.linalg.norm(raw_arr - guide_arr, axis=-1)
    guide_zone = guide_alpha.resize(guide.size).filter(ImageFilter.MaxFilter(15))
    mask = np.asarray(guide_zone, dtype=np.uint8) > 20
    sample = diff[mask] if mask.any() else diff
    p99 = float(np.percentile(sample, 99))
    return p99 <= 2.0, p99


def make_plate(model, ai, photo: Image.Image, concept: dict, size: tuple[int, int],
               settings: dict) -> tuple[Image.Image, bool, list[str] | None, int]:
    """글자 없는 깨끗한 실사 상업 사진(plate)을 생성합니다. 마지막 회차까지 매번 판독해 깨끗함을 확인합니다."""
    rule, generation = settings["poster"], settings["generation"]
    prompt = plate_request(concept, rule)
    base_seed, steps = generation["seed"], generation["steps"]
    plate, seen = photo.resize(size), None
    for attempt in range(3):
        plate = model.edit(photo, prompt, base_seed + attempt, steps, size=size).resize(size)
        seen = read_lettering(ai, plate, rule)
        if seen == []:
            return plate, True, seen, attempt + 1
    return plate, False, seen, 3


def is_poster_completed(folder: Path) -> bool:
    """실패 산출물이 아니라 실제로 통과 완료된 포스터 폴더인지 poster.json과 ad.png로 확인합니다."""
    ad_path, meta_path = folder / "ad.png", folder / "poster.json"
    if not ad_path.is_file() or not meta_path.is_file():
        return False
    try:
        record = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if "ok" in record:
        return record["ok"] is True
    return record.get("text_ok") is True


def make_poster(model, ai, photo: Image.Image, concept: dict, texts: list[str], size: tuple[int, int], settings: dict,
                folder: Path) -> bool:
    rule, generation = settings["poster"], settings["generation"]
    base_seed, steps = generation["seed"], generation["steps"]
    misreads: list[str] = []
    attempts: list[dict] = []

    plate, plate_clean, plate_lettering, plate_tries = make_plate(model, ai, photo, concept, size, settings)
    boxes = plan_guide_boxes(ai, plate, concept, texts, rule)
    fallback_roles = sorted({item["role"] for item in boxes if item.get("fallback")})
    guide_layer, item_masks = render_guide_layer(plate, boxes)
    guide = Image.alpha_composite(plate.convert("RGBA"), guide_layer).convert("RGB")
    guide_alpha = guide_layer.getchannel("A")

    fallback_style = concept.get("lettering", "")
    restyle = rule["restyle_prompt"].format(
        headline_style=concept.get("headline_style") or fallback_style,
        product_style=concept.get("product_style") or "styled commercial product title matching the headline",
        price_style=concept.get("price_style") or "styled horizontal commercial price callout matching the headline",
        lines=" / ".join(f'"{item["text"]}"' for item in boxes),
    )

    folder.mkdir(parents=True, exist_ok=True)
    final, text_layer, used_seed, wrong = guide, guide_layer, base_seed, "미실행"
    for attempt in range(rule["tries"]):
        used_seed = base_seed + attempt
        raw_name = f"raw_s{used_seed}.png"
        raw = model.edit(guide, restyle, used_seed, steps, size=size).resize(size)
        raw.save(folder / raw_name)
        noop_guide, guide_diff_p99 = is_exact_noop(guide, raw, guide_alpha)
        candidate, candidate_layer, bg_noise, min_cov = extract_text_layer(plate, raw, boxes, guide_alpha, item_masks)
        final, text_layer = candidate, candidate_layer
        entry: dict = {
            "seed": used_seed,
            "raw_file": raw_name,
            "bg_noise": round(bg_noise, 2),
            "min_cov": round(min_cov, 3),
            "guide_diff_p99": round(guide_diff_p99, 2),
            "noop_guide": noop_guide,
            "ocr_checked": False,
            "ocr_lettering": None,
            "ocr_ok": False,
            "status": "failed",
            "reason": None,
        }
        if noop_guide:
            wrong = "(밑그림 무변환)"
            entry["reason"] = wrong
            misreads.append(wrong)
            attempts.append(entry)
            continue
        if bg_noise > rule["max_shift_noise"]:
            wrong = f"(배경 이동 {bg_noise:.0f})"
            entry["reason"] = wrong
            misreads.append(wrong)
            attempts.append(entry)
            continue
        if min_cov < rule["min_box_coverage"]:
            wrong = f"(글자 깎임 {min_cov:.2f})"
            entry["reason"] = wrong
            misreads.append(wrong)
            attempts.append(entry)
            continue
        wrong, ocr_seen = _check_lettering(ai, final, texts, rule)
        entry["ocr_checked"] = True
        entry["ocr_lettering"] = ocr_seen
        entry["ocr_ok"] = wrong is None
        if wrong is None:
            entry["status"] = "ok"
            attempts.append(entry)
            break
        entry["reason"] = wrong
        misreads.append(wrong)
        attempts.append(entry)

    ok = bool(plate_clean and wrong is None)
    ad_path, failed_path = folder / "ad.png", folder / "failed_ad.png"
    if ok:
        final.save(ad_path)
        failed_path.unlink(missing_ok=True)
    else:
        final.save(failed_path)
        ad_path.unlink(missing_ok=True)
    plate.save(folder / "plate.png")
    text_layer.save(folder / "text_layer.png")
    guide.save(folder / "guide.png")
    (folder / "poster.json").write_text(json.dumps(
        {"concept": concept, "texts": texts, "plate_prompt": plate_request(concept, rule), "restyle_prompt": restyle,
         "seed": used_seed, "steps": steps, "ok": ok, "status": "ok" if ok else "failed",
         "plate_clean": plate_clean, "plate_lettering": plate_lettering, "plate_tries": plate_tries,
         "text_ok": wrong is None, "style_verified": False, "fallback_roles": fallback_roles,
         "misreads": misreads, "attempts": attempts, "boxes": boxes},
        ensure_ascii=False, indent=2), encoding="utf-8")
    return ok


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
            cdir = folder / f"c{number}"
            if is_poster_completed(cdir):
                continue
            ok = make_poster(model, ai, photo, concept, poster_texts(fields, plan["brief"]["headline"]), size, settings, cdir)
            print(cdir / ("ad.png" if ok else "failed_ad.png"), "" if ok else "(실패)", flush=True)


if __name__ == "__main__":
    main()
