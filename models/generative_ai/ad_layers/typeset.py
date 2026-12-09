"""사진 위에 광고 글자를 앉히는 서체 체계 (그래픽 카드 없이 돕니다).

언어모델은 분위기(tone)와 제목 나누기만 정합니다. 크기, 위치, 색, 자간은 규칙으로 계산합니다.
1. 상품 윤곽과 결이 센 곳을 피해 글자를 놓을 빈 자리 후보를 찾습니다.
2. 후보마다 제목이 들어가는 가장 큰 크기를 브라우저로 재고, 제목이 가장 커지는 자리를 고릅니다.
3. 도입 문구와 판매 정보는 제목 크기에 정해진 비율로 따라갑니다.
4. 글자 밑 사진 밝기로 흰색·먹색을 정하고, 대비가 모자라면 그림자를 더합니다.

    python -m models.generative_ai.ad_layers.typeset 결과폴더 --out 새폴더
"""

import argparse
import colorsys
import json
import re
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation, label, uniform_filter

from .layers import UserFacingError, compose, load_layout, load_settings, save_layout
from .text_render import render_texts, typography_page

GRID = 128  # 빈 자리는 긴 변 128칸 격자에서 찾습니다
INK = {"light": (255, 255, 255), "dark": (23, 19, 15)}
SHADOW = {"light": "0 0.02em 0.16em rgba(0,0,0,0.42)", "dark": "0 0 0.6em rgba(255,255,255,0.28)"}

MEASURE = """(items) => items.map(([text, family, weight, tracking]) => {
  const s = document.createElement('span');
  s.style.cssText = `position:absolute; white-space:nowrap; font-size:100px; font-family:"${family}";
    font-weight:${weight}; letter-spacing:${tracking}em`;
  s.textContent = text;
  document.body.appendChild(s);
  const width = s.getBoundingClientRect().width;
  s.remove();
  return width / 100;
})"""

TONE_REQUEST = """You are the art director typesetting a Korean advertisement. The image is the finished ad photo
before any lettering. Product: {product}. Approved headline: "{headline}".
1. Pick the headline typeface tone that fits this product and this photo's mood:
{tones}
2. Decide whether the headline reads better as a small lead-in line followed by a large punch line, the way
posters set "집에서 먹어도" small above "맛있다" huge. The lead-in must be the first words of the headline and the
punch line the remaining words, unchanged. Use an empty lead when the headline is a single idea that should be
set big as a whole.
3. If the punch line has several words, choose where it would break if set on two lines: break_after is the
number of punch words on the first line. Break only at a natural phrase boundary, never between a modifier and
the word it modifies (keep "우디 향의" or "한 잔의" together).
Return JSON {{"tone": key, "lead": "...", "punch": "...", "break_after": number or null,
"reason": "one Korean sentence"}}."""


def relative_luminance(rgb: np.ndarray) -> np.ndarray:
    c = rgb / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return c @ np.array([0.2126, 0.7152, 0.0722])


def contrast(a, b):
    return (np.maximum(a, b) + 0.05) / (np.minimum(a, b) + 0.05)


def subject_mask(folder: Path, layout: dict) -> np.ndarray:
    """상품(피사체)이 있는 화소. foreground.png에 언어모델이 따라 그린 윤곽(동작, 그릇 같은 사진 영역) 중
    실제로 물체가 보이는 줄을 더합니다. 전경 마스크는 어두운 배경 위 검은 돌솥을 놓칩니다(비빔밥 24차: 제목이 돌솥 위).
    둘 다 없으면 디자인의 상자를 씁니다."""
    width, height = layout["size"]
    art = layout.get("artwork") or {"x": 0, "y": 0, "w": width, "h": height}
    mask = Image.new("L", (width, height))
    if (folder / "foreground.png").is_file():
        with Image.open(folder / "foreground.png") as fg:
            mask.paste(fg.convert("L").resize((art["w"], art["h"])), (art["x"], art["y"]))
    found = np.asarray(mask) > 128
    outline = Image.new("L", (width, height))
    draw = ImageDraw.Draw(outline)
    for region in (*layout.get("action_regions", ()), *layout.get("photo_regions", ())):
        draw.polygon([(art["x"] + px * art["w"] / 100, art["y"] + py * art["h"] / 100)
                      for px, py in region["points"]], fill=255)
    traced = np.asarray(outline) > 0
    if not found.any():
        found = traced
    elif traced.any() and art.get("file") and (folder / art["file"]).is_file():
        photo = Image.new("RGB", (width, height))
        with Image.open(folder / art["file"]) as image:
            photo.paste(image.convert("RGB").resize((art["w"], art["h"])), (art["x"], art["y"]))
        found = found | confirmed_outline(np.asarray(photo, float), found, traced)
    if not found.any() and (box := (layout.get("design") or {}).get("subject_box")):
        left, top, w, h = box
        ImageDraw.Draw(mask).rectangle((left * width / 100, top * height / 100,
                                        (left + w) * width / 100, (top + h) * height / 100), fill=255)
        found = np.asarray(mask) > 128
    return found


def confirmed_outline(photo: np.ndarray, found: np.ndarray, traced: np.ndarray) -> np.ndarray:
    """언어모델이 따라 그린 윤곽 중 실제로 물체가 있는 줄만. 윤곽은 위아래로 넘치기도 하므로(버블티 24차: 컵이 59%에서
    끝나는데 바닥까지 그림), 한 줄에서 윤곽 안 화소의 절반 이상이 바로 바깥 배경과 색이 다를 때만 그 줄을 막습니다.
    어두운 배경 위 검은 돌솥(비빔밥 24차)은 줄마다 64~100%가 달라 막히고, 컵 아래 탁자는 0~44%라 열립니다."""
    from scipy.ndimage import binary_dilation, uniform_filter

    smooth = np.stack([uniform_filter(photo[..., channel], 15) for channel in range(3)], -1)
    ring = binary_dilation(traced, iterations=40) & ~binary_dilation(traced, iterations=8) & ~found
    keep = np.zeros_like(traced)
    for y in np.nonzero((traced & ~found).any(1))[0]:
        inside = traced[y] & ~found[y]
        near = ring[max(0, y - 20):y + 21]
        if near.sum() < 20:
            continue
        background = np.median(smooth[max(0, y - 20):y + 21][near], 0)
        differs = inside & (np.abs(smooth[y] - background).max(1) > 4)
        if differs.sum() >= 0.5 * inside.sum():
            keep[y] = inside
    return keep


def free_grid(base: Image.Image, subject: np.ndarray, rule: dict) -> tuple[np.ndarray, np.ndarray, float]:
    """글자를 놓을 수 없는 칸(상품 주변, 결이 센 곳)과 칸마다의 결 세기. 세 번째 값은 칸 하나의 화소 크기."""
    width, height = base.size
    cell = max(width, height) / GRID
    gw, gh = round(width / cell), round(height / cell)
    light = relative_luminance(np.asarray(base.convert("RGB").resize((gw * 2, gh * 2), Image.Resampling.BOX),
                                          np.float32))
    gy, gx = np.gradient(uniform_filter(light, 2))
    texture = uniform_filter(np.hypot(gx, gy), 3).reshape(gh, 2, gw, 2).mean(axis=(1, 3))
    texture = uniform_filter(texture, 5)
    # 사진과 색면의 경계처럼 밝기가 한 번에 크게 바뀌는 선은 글자가 넘지 않게 막습니다.
    gy, gx = np.gradient(light ** (1 / 3))
    edges = binary_dilation(np.hypot(gx, gy).reshape(gh, 2, gw, 2).max(axis=(1, 3)) > rule["edge"])
    # 쿠션 윤곽 같은 작은 경계 조각은 막지 않습니다(향초 16차: 8칸짜리 점 하나가 오른쪽 위 빈 자리를 통째로 막음).
    pieces, _ = label(edges, np.ones((3, 3)))
    edges &= np.bincount(pieces.ravel())[pieces] >= rule["edge_min"] * gw * gh
    short = min(width, height)
    # 참/거짓 그림은 PIL이 줄일 때 가장 가까운 화소만 골라 가는 선이 사라지므로 0~255로 바꿔 평균을 냅니다.
    taken = np.asarray(Image.fromarray(subject.astype(np.uint8) * 255).resize((gw, gh), Image.Resampling.BOX)) > 0
    taken = binary_dilation(taken, iterations=max(1, round(rule["gap"] * short / cell)))
    return taken | edges | (texture > rule["busy"]), texture, cell


def zones(blocked: np.ndarray, margin: int) -> list[dict]:
    """가장자리에 붙은 빈 직사각형 후보. 위·아래 띠와 왼쪽·오른쪽 기둥."""
    gh, gw = blocked.shape
    spans = {"center": [(margin, gw - margin)],
             "left": [(margin, round(gw * f)) for f in (0.45, 0.58, 0.72)],
             "right": [(gw - round(gw * f), gw - margin) for f in (0.45, 0.58, 0.72)]}
    # 색면이나 빈 벽처럼 사진이 정한 기둥 폭도 후보로 씁니다. 절반 넘게 막힌 열에서 멈춥니다.
    open_column = blocked[margin:gh - margin].mean(axis=0) < 0.5
    x = margin
    while x < gw - margin and open_column[x]:
        x += 1
    if x - margin >= gw * 0.2:
        spans["left"].append((margin, x))
    x = gw - margin
    while x > margin and open_column[x - 1]:
        x -= 1
    if gw - margin - x >= gw * 0.2:
        spans["right"].append((x, gw - margin))
    found = []

    def slide(x0, x1, align, row):
        """정렬한 쪽 끝이 막대 같은 장식에 막혀 있으면, 그 장식 바로 옆에서 띠를 시작합니다."""
        while x1 - x0 > gw * 0.3 and blocked[row, x0 if align == "left" else x1 - 1]:
            x0, x1 = (x0 + 1, x1) if align == "left" else (x0, x1 - 1)
        return x0, x1

    for align, options in spans.items():
        for x0, x1 in options:
            for anchor, row in (("top", margin), ("bottom", gh - margin - 1)):
                bx0, bx1 = slide(x0, x1, align, row) if align != "center" else (x0, x1)
                rows = blocked[:, bx0:bx1].any(axis=1)
                if anchor == "top":
                    y = margin
                    while y < gh - margin and not rows[y]:
                        y += 1
                    found.append({"anchor": "top", "align": align, "box": (bx0, margin, bx1, y)})
                else:
                    y = gh - margin
                    while y > margin and not rows[y - 1]:
                        y -= 1
                    found.append({"anchor": "bottom", "align": align, "box": (bx0, y, bx1, gh - margin)})
            rows = blocked[:, x0:x1].any(axis=1)
            if align != "center":
                best, start = (0, 0), None
                for row in range(margin, gh - margin + 1):
                    if row < gh - margin and not rows[row]:
                        start = row if start is None else start
                    elif start is not None:
                        best = max(best, (start, row), key=lambda run: run[1] - run[0])
                        start = None
                found.append({"anchor": "middle", "align": align, "box": (x0, best[0], x1, best[1])})
    return [z for z in found if z["box"][3] > z["box"][1]]


def headline_options(text: str) -> list[list[str]]:
    """한 줄, 또는 어절 경계에서 두 줄. 한 글자만 남는 줄은 만들지 않습니다."""
    words = text.split()
    options = [[text]]
    for cut in range(1, len(words)):
        lines = [" ".join(words[:cut]), " ".join(words[cut:])]
        if min(len(line.replace(" ", "")) for line in lines) >= 2:
            options.append(lines)
    return options


def fit(zone_w, zone_h, widths, lines, tone, rule, short, has_lead, with_info):
    """이 빈 자리에 넣을 수 있는 가장 큰 제목 크기. with_info면 판매 정보(widths["rows"]줄)까지 제목 아래에 넣습니다."""
    head = tone["headline"]
    size = min(zone_w / max(widths["head"][line] for line in lines), rule["headline_max"] * short * head["scale"])
    for _ in range(6):
        lead = size * rule["lead_ratio"] / head["scale"] if has_lead else 0
        info = float(np.clip(size * rule["info_ratio"] / head["scale"], rule["info_min"] * short, rule["info_max"] * short))
        head_h = ((lead * 1.3 + size * rule["lead_gap"]) if has_lead else 0) + len(lines) * size * head["line_height"]
        need = head_h + ((size * rule["info_gap"] + info * 1.3 * widths["rows"]) if with_info else 0)
        wide = max(widths["lead"] * lead, widths["info"] * info if with_info else 0)
        shrink = min(1.0, zone_h / need, zone_w / wide if wide else 1.0)
        if shrink > 0.995:
            break
        size *= shrink
    if size < rule["headline_min"] * short * head["scale"] or (with_info and widths["info"] * info > zone_w):
        return None
    return {"size": size, "lead": lead, "info": info, "head_height": head_h, "height": need}


def info_edge(candidates, cell, info_w, info_h, align):
    """제목이 위에 있을 때 판매 정보를 놓을 아래쪽 빈 띠: (위쪽 y, 왼쪽 x, 오른쪽 x, 정렬). 없으면 None.
    제목과 같은 정렬의 띠를 먼저 찾고, 글자는 찾은 띠 안에만 놓습니다."""
    for zone in sorted(candidates, key=lambda z: z["align"] != align):
        zx0, zy0, zx1, zy1 = (v * cell for v in zone["box"])
        if zone["anchor"] == "bottom" and zx1 - zx0 >= info_w and zy1 - zy0 >= info_h:
            return zy1 - info_h, zx0, zx1, zone["align"]
    return None


def measure(texts: list[tuple[str, str, int, float]]) -> list[float]:
    """글자 크기 1px일 때의 폭."""
    fonts = load_settings()["fonts"]
    # 페이지는 넘긴 글자만 담은 폰트를 받으므로 잴 글자를 모두 넘깁니다. "가"만 넘기자 나머지 글자가 다른 폰트로 재져
    # 본명조 제목 폭이 달라지고 색만 바꿔도 배치가 바뀌었습니다(12/7 향초).
    dummy = [{"text": "".join(text for text, font, _, _ in texts if font == key), "font": key, "x": 0, "y": 0,
              "w": 10, "h": 10, "color": "#000"} for key in {font for _, font, _, _ in texts}]
    with typography_page(dummy, (400, 400)) as page:
        return page.evaluate(MEASURE, [[text, fonts[font]["file"], weight, tracking]
                                       for text, font, weight, tracking in texts])


def palette_inks(base: np.ndarray) -> dict:
    """흰 글자는 사진의 가장 밝은 빛 색으로, 먹색 글자는 가장 어두운 그림자 색으로 살짝 물들입니다.
    순백과 순흑은 사진 위에서 오려 붙인 것처럼 떠 보이기 때문입니다."""
    pixels = base.reshape(-1, 3)[:: max(1, base.size // 3 // 60000)].astype(np.float32)
    light = relative_luminance(pixels)
    highlight = pixels[light >= np.percentile(light, 97)].mean(axis=0)
    shadow = pixels[light <= np.percentile(light, 5)].mean(axis=0)
    tinted_light = np.array(INK["light"]) * 0.84 + highlight * 0.16
    tinted_dark = shadow * min(1.0, 40 / max(1.0, shadow.max()))  # 색은 그림자에서, 밝기는 먹색 수준으로
    tinted_dark = np.array(INK["dark"]) * 0.5 + tinted_dark * 0.5
    return {"light": tuple(int(v) for v in tinted_light.round()), "dark": tuple(int(v) for v in tinted_dark.round())}


def ink(base: np.ndarray, box, inks: dict, fixed: str | None = None, prefer: str | None = None) -> tuple[str, bool]:
    """글자 밑 사진에서 더 잘 읽히는 쪽(밝은 글자/어두운 글자)과 그림자가 필요한지.
    prefer 색도 작은 글자 기준으로 충분히 읽히면(대비 4.5 이상) 그 색을 써서 묶음끼리 글자색이 갈라지지 않게 합니다."""
    x0, y0, x1, y1 = (round(v) for v in box)
    under = relative_luminance(base[max(0, y0):y1, max(0, x0):x1].reshape(-1, 3).astype(np.float32))
    scores = {name: np.median(contrast(relative_luminance(np.array(rgb, np.float32)), under))
              for name, rgb in inks.items()}
    name = fixed or (prefer if prefer and scores[prefer] >= 4.5 else max(scores, key=scores.get))
    weak = np.percentile(contrast(relative_luminance(np.array(inks[name], np.float32)), under), 10) < 3.0
    return name, bool(weak)


def accent(base: np.ndarray, subject: np.ndarray, box, fallback: str) -> str:
    """상품에서 가장 많이 보이는 진한 색을 글자 밑 바탕과 대비가 나도록 밝기만 바꿔 씁니다."""
    pixels = base[subject].reshape(-1, 3).astype(np.float32) / 255
    if not len(pixels):
        return fallback
    hls = np.array([colorsys.rgb_to_hls(*p) for p in pixels[:: max(1, len(pixels) // 4000)]])
    vivid = hls[(hls[:, 2] > 0.45) & (hls[:, 1] > 0.2) & (hls[:, 1] < 0.8)]
    if len(vivid) < 50:
        return fallback
    hue = np.median(vivid[:, 0])
    saturation = min(0.85, float(np.median(vivid[:, 2])))
    x0, y0, x1, y1 = (round(v) for v in box)
    under = np.median(relative_luminance(base[y0:y1, x0:x1].reshape(-1, 3).astype(np.float32)))
    for lightness in (np.linspace(0.6, 0.85, 6) if under < 0.2 else np.linspace(0.45, 0.15, 7)):
        rgb = np.array(colorsys.hls_to_rgb(hue, lightness, saturation)) * 255
        if contrast(relative_luminance(rgb), under) >= 4.5:
            return "#%02X%02X%02X" % tuple(round(v) for v in rgb)
    return fallback


def css(rgb, alpha=1.0):
    return f"rgba({rgb[0]},{rgb[1]},{rgb[2]},{alpha})"


def typeset(base: Image.Image, subject: np.ndarray, copy: dict, tone_key: str,
            intent: dict | None = None) -> tuple[list[dict], dict]:
    """글자 레이어 목록(render_texts 형식)과 고른 자리 정보를 돌려줍니다.

    copy: {"lead": 작은 도입 문구(없으면 ""), "punch": 큰 제목, "product_name": ..., "price": "6,500원"}
    intent: 디자인 단계가 계획한 제목 {"align", "center": (x, y)}. 색 막대 같은 장식이 이 자리에 맞춰 그려지므로,
    크기가 비슷하면 같은 정렬과 자리를 고릅니다.
    """
    settings = load_settings()
    rule, tone = settings["type"], settings["type"]["tones"][tone_key]
    head, lead_style, info_style = tone["headline"], tone["lead"], tone["info"]
    fonts = settings["fonts"]
    width, height = base.size
    short = min(width, height)

    options = headline_options(copy["punch"])
    if cut := copy.get("break_after"):
        # 언어모델이 고른 의미 단위 줄바꿈만 씁니다("은은한 우디 / 향의 저녁"처럼 꾸밈말을 가르지 않게).
        words = copy["punch"].split()
        natural = [" ".join(words[:cut]), " ".join(words[cut:])]
        options = [option for option in options if len(option) == 1 or option == natural] or options
        if copy.get("lines") == 2:  # 사장님이 이 자리에서 나눠 달라고 한 줄바꿈
            options = [natural]
    if copy.get("lines") == 1:
        options = [[copy["punch"]]]
    lines = {line for option in options for line in option}
    head_weight = head.get("weight", fonts[head["font"]]["weight"])
    keys = [(line, head["font"], head_weight, head["tracking"]) for line in lines]
    keys += [(copy["lead"] or "가", lead_style["font"], lead_style["weight"], lead_style["tracking"]),
             (copy["product_name"], info_style["font"], info_style["weight"], info_style["tracking"]),
             (copy["price"], info_style["font"], 800, info_style["tracking"])]
    measured = dict(zip(keys, measure(keys), strict=True))
    space = 0.6  # 상품명과 가격 사이, 판매 정보 글자 크기 기준
    name_w, price_w = measured[keys[-2]], measured[keys[-1]]
    widths = {"head": {line: measured[(line, head["font"], head_weight, head["tracking"])] for line in lines},
              "lead": measured[keys[-3]] if copy["lead"] else 0}
    # 판매 정보는 한 줄(상품명 가격)이 기본이고, 좁은 기둥에서는 상품명 아래 가격을 두 줄로 쌓습니다.
    info_layouts = [widths | {"info": name_w + space + price_w, "rows": 1}, widths | {"info": max(name_w, price_w), "rows": 2}]

    pixels = np.asarray(base.convert("RGB"))
    inks = palette_inks(pixels)
    step = 4
    lum = relative_luminance(pixels[::step, ::step].astype(np.float32))
    ink_lum = {name: relative_luminance(np.array(rgb, np.float32)) for name, rgb in inks.items()}

    def worst_line(value, rects):
        """한 글자색으로 줄마다 그 줄이 실제로 덮는 폭의 대비(중앙값)를 재서 가장 나쁜 줄의 값."""
        def line(bx0, by0, bx1, by1):
            region = lum[max(0, round(by0 / step)):round(by1 / step) + 1, max(0, round(bx0 / step)):round(bx1 / step) + 1]
            return float(np.median(contrast(value, region))) if region.size else 21.0
        return min(line(*rect) for rect in rects)

    def legibility(rects):
        """한 가지 글자색으로 묶음의 모든 줄이 읽히는 정도(0.3~1). 대비 4.5 이상이면 1입니다.
        위는 어둡고 아래는 밝은 자리처럼 어느 색도 모든 줄에서 읽히지 않으면 낮아집니다."""
        worst = max(worst_line(value, rects) for value in ink_lum.values())
        return float(np.clip(worst / 4.5, 0.3, 1.0))

    best = in_plan = nearest = None
    preference = {"top": 1.0, "middle": 0.94, "bottom": 0.9}
    for relax in (1, 1.6, 2.5, 1000):  # 빈 자리가 없으면 결이 센 곳 기준을 단계적으로 완화합니다
        # 사진과 색면의 경계는 마지막 단계에서만 넘을 수 있습니다.
        blocked, texture, cell = free_grid(base, subject, rule | {"busy": rule["busy"] * relax,
                                                                  "edge": rule["edge"] * (relax if relax > 100 else 1)})
        candidates = zones(blocked, max(1, round(rule["margin"] * short / cell)))
        for zone in candidates:
            x0, y0, x1, y1 = (v * cell for v in zone["box"])
            if zone["anchor"] == "middle" and y1 - y0 < height * 0.5:
                continue  # 물건 사이 틈이 아니라 화면 한쪽을 세로로 차지하는 기둥만 씁니다
            gx0, gy0, gx1, gy1 = zone["box"]
            calm = 1 - min(1.0, texture[gy0:gy1, gx0:gx1].mean() / rule["busy"])
            for option in options:
                # 판매 정보는 제목 바로 아래에 붙이거나, 제목이 위에 있을 때만 아래쪽 빈 띠로 뗍니다(읽는 순서).
                has_lead = bool(copy["lead"])
                placements = []
                for layout in info_layouts:
                    placements.append(("stacked", layout, fit(x1 - x0, y1 - y0, layout, option, tone, rule, short,
                                                              has_lead, True)))
                    if zone["anchor"] == "top":
                        alone = fit(x1 - x0, y1 - y0, layout, option, tone, rule, short, has_lead, False)
                        if alone:
                            edge = info_edge(candidates, cell, layout["info"] * alone["info"],
                                             alone["info"] * 1.3 * layout["rows"], zone["align"])
                            if edge is not None and edge[0] > y0 + alone["head_height"]:
                                placements.append((edge, layout, alone))
                    if zone["anchor"] in ("top", "bottom") and zone["align"] != "center":
                        # 낮은 위·아래 띠: 제목은 한쪽, 판매 정보는 같은 띠의 반대쪽 끝에 제목의 바닥선을 맞춥니다.
                        # 이 띠와 겹쳐 이어지는, 이만큼 높은 같은 쪽 빈 띠들을 합쳐 판매 정보를 반대쪽 끝까지 보냅니다.
                        bottom = zone["anchor"] == "bottom"
                        reach = [z["box"] for z in candidates if z["anchor"] == zone["anchor"]
                                 and (z["box"][1] * cell <= y0 if bottom else z["box"][3] * cell >= y1)
                                 and z["box"][0] * cell <= x1 and z["box"][2] * cell >= x0]
                        sx0 = x0 if zone["align"] == "left" else min([x0] + [b[0] * cell for b in reach])
                        sx1 = x1 if zone["align"] == "right" else max([x1] + [b[2] * cell for b in reach])
                        aside = layout["info"] * rule["info_max"] * short + rule["gap"] * short
                        beside = fit(min(x1 - x0, sx1 - sx0 - aside), y1 - y0, layout, option, tone, rule, short,
                                     has_lead, False)
                        other = "right" if zone["align"] == "left" else "left"
                        # 판매 정보는 화면 여백선에 붙을 때만 반대쪽 끝에 둡니다. 띠가 중간에서 끊기면 정보가 화면
                        # 가운데에 떠 보입니다(향초 19차: 이불에 막힌 띠 끝에 놓인 가격).
                        far = sx0 if other == "left" else width - sx1
                        if beside and far <= rule["margin"] * short + cell:
                            used = max(max(widths["head"][line] for line in option) * beside["size"],
                                       widths["lead"] * beside["lead"])
                            if used + layout["info"] * beside["info"] + rule["gap"] * short <= sx1 - sx0:
                                floor = y1 if bottom else y0 + beside["head_height"]
                                placements.append(((floor - beside["info"] * 1.3 * layout["rows"], sx0, sx1, other),
                                                   layout, beside))
                line_widths = [widths["head"][line] for line in option]
                balance = 1.0 if min(line_widths) >= 0.45 * max(line_widths) else 0.88
                for info_at, layout, fitted in placements:
                    if not fitted:
                        continue
                    # 같은 크기면 줄 수가 적은 쪽, 위쪽 자리를 고릅니다.
                    aligned = 1.08 if intent and zone["align"] == intent["align"] else 1.0
                    together = info_at == "stacked"
                    tall = fitted["height"] if together else fitted["head_height"]
                    ty = {"top": y0, "bottom": y1 - tall, "middle": (y0 + y1 - tall) / 2}[zone["anchor"]]
                    spans = []  # 글자 레이어를 실제로 놓는 순서와 같게 줄마다 (폭, 높이, 다음 줄까지)
                    if has_lead:
                        spans.append((widths["lead"] * fitted["lead"], fitted["lead"] * 1.3,
                                      fitted["lead"] * 1.3 + fitted["size"] * rule["lead_gap"]))
                    spans += [(widths["head"][line] * fitted["size"], fitted["size"] * head["line_height"],
                               fitted["size"] * head["line_height"]) for line in option]
                    if together:
                        spans[-1] = (*spans[-1][:2], spans[-1][2] + fitted["size"] * rule["info_gap"])
                        spans.append((layout["info"] * fitted["info"], fitted["info"] * 1.3 * layout["rows"], 0))
                    rects, cursor = [], ty
                    for span_w, span_h, advance in spans:
                        left = {"left": x0, "right": x1 - span_w, "center": (x0 + x1 - span_w) / 2}[zone["align"]]
                        rects.append((left, cursor, left + span_w, cursor + span_h))
                        cursor += advance
                    score = (fitted["size"] * aligned * preference[zone["anchor"]] * (0.85 + 0.15 * calm)
                             * legibility(rects)
                             * (1 - 0.04 * (len(option) - 1)) * (1 - 0.04 * (layout["rows"] - 1)) * balance)
                    found = {"score": score, "zone": zone, "lines": option, "box": (x0, y0, x1, y1),
                             "head_rects": rects[:-1] if together else rects,
                             "info_at": info_at, "rows": layout["rows"], "info_w": layout["info"]} | fitted
                    if best is None or score > best["score"]:
                        best = found
                    # 사장님이 고른 자리(strict)는 그 쪽 정렬 영역을 먼저 씁니다. 왼쪽 위를 골랐는데 위쪽 전체 띠의
                    # 오른쪽 정렬 배치가 점수로 이겨 제목이 오른쪽 위로 갔습니다(12/6 세럼 줄바꿈).
                    rank = (not intent or not intent.get("strict") or zone["align"] == intent["align"], score)
                    if intent and x0 <= intent["center"][0] <= x1 and y0 <= intent["center"][1] <= y1 and (
                            in_plan is None or rank > in_plan["rank"]):
                        in_plan = found | {"rank": rank}
                    if intent and intent.get("strict"):  # 후수정으로 고른 자리: 그 점에 가장 가까운 영역
                        gap = np.hypot((x0 + x1) / 2 - intent["center"][0], (y0 + y1) / 2 - intent["center"][1])
                        if nearest is None or gap < nearest[0] - cell or (gap <= nearest[0] + cell
                                                                          and score > nearest[1]["score"]):
                            nearest = (gap, found)
        if best:
            break
    # 디자인이 계획한 자리(장식 막대·색면이 맞춰진 곳)에 제목이 충분히 크게 들어가면 그 자리를 씁니다.
    # 사장님이 후수정으로 고른 자리(strict)는 작아지더라도 그 자리를 씁니다.
    if in_plan and (intent.get("strict") or in_plan["size"] >= 0.6 * best["size"]):
        best = {key: value for key, value in in_plan.items() if key != "rank"}
    elif nearest and nearest[1]["size"] >= 0.35 * best["size"]:
        best = nearest[1]
    if best is None:
        raise UserFacingError("사진에 제목을 읽히게 놓을 빈 자리가 없습니다")

    x0, y0, x1, y1 = best["box"]
    align, anchor, info = best["zone"]["align"], best["zone"]["anchor"], best["info"]
    top = {"top": y0, "bottom": y1 - best["height"], "middle": (y0 + y1 - best["height"]) / 2}[anchor]
    stacked = best["info_at"] == "stacked"
    rows = best["rows"]
    info_h = info * 1.3 * rows
    info_y, info_x0, info_x1, info_align = ((top + best["head_height"] + best["size"] * rule["info_gap"], x0, x1, align)
                                            if stacked else best["info_at"])
    # 제목 색은 영역 전체가 아니라 줄마다 실제로 덮는 폭에서 가장 나쁜 줄이 가장 잘 읽히는 색입니다
    # (향초: 왼쪽 정렬 제목인데 영역 오른쪽의 밝은 벽까지 섞여 어두운 글자가 대비 3으로 찍혔습니다).
    head_tone = max(inks, key=lambda name: worst_line(ink_lum[name], best["head_rects"]))
    _, head_weak = ink(pixels, (x0, top, x1, top + best["head_height"]), inks, head_tone)
    info_tone, info_weak = ink(pixels, (info_x0, info_y, info_x1, info_y + info_h), inks, prefer=head_tone)

    def layer(role, text, size, style, line_height, y, weight=None, alpha=1.0):
        font_weight = weight or style.get("weight", fonts[style["font"]]["weight"])
        text_width = measured[(text, style["font"], font_weight, style["tracking"])]
        pad = round(size * 0.25)
        box_h = round(max(size * line_height, size / 0.9 + 1)) + 2 * pad
        box_w = round(text_width * size) + 2 * pad + 4
        left = {"left": x0 - pad, "center": (x0 + x1) / 2 - box_w / 2, "right": x1 + pad - box_w}[align]
        # 색은 묶음 전체로 정하고, 그림자는 줄마다 바로 밑 배경으로 판단합니다.
        _, weak = ink(pixels, (left + pad, y, left + box_w - pad, y + size * line_height), inks, head_tone)
        return {"role": role, "text": text, "font": style["font"], "weight": font_weight, "tracking": style["tracking"],
                "line_height": line_height, "color": css(inks[head_tone], alpha),
                "shadow": SHADOW[head_tone] if weak else "none", "align": align, "pad": pad,
                "x": round(left), "y": round(y + size * line_height / 2 - box_h / 2), "w": box_w, "h": box_h,
                "max_font_size": round(size), "min_font_size": max(6, round(size * 0.9)), "max_lines": 1,
                "file": f"text_{role}.png"}

    texts, y = [], top
    if copy["lead"]:
        texts.append(layer("lead", copy["lead"], best["lead"], lead_style, 1.3, y, alpha=0.88))
        y += best["lead"] * 1.3 + best["size"] * rule["lead_gap"]
    for index, line in enumerate(best["lines"], 1):
        texts.append(layer(f"headline_{index}", line, best["size"], head, head["line_height"], y, weight=head_weight))
        y += best["size"] * head["line_height"]

    info_box = (info_x0, info_y, info_x1, info_y + info_h)
    accent_hex = accent(pixels, subject, info_box, "")
    price_rgb = tuple(int(accent_hex[i:i + 2], 16) for i in (1, 3, 5)) if accent_hex else inks[info_tone]
    def row_start(text_w):
        return {"left": info_x0, "center": (info_x0 + info_x1 - text_w) / 2, "right": info_x1 - text_w}[info_align]

    if rows == 1:
        start = row_start(best["info_w"] * info)
        spots = [(start, info_y), (start + (name_w + space) * info, info_y)]
    else:
        spots = [(row_start(name_w * info), info_y), (row_start(price_w * info), info_y + info * 1.3)]
    for (role, text, weight, rgb, text_w), (left_edge, row_y) in zip((
            ("product_name", copy["product_name"], info_style["weight"], inks[info_tone], name_w * info),
            ("price", copy["price"], 800, price_rgb, price_w * info)), spots):
        pad = round(info * 0.25)
        box_h = round(max(info * 1.3, info / 0.9 + 1)) + 2 * pad
        texts.append({"role": role, "text": text, "font": info_style["font"], "weight": weight,
                      "tracking": info_style["tracking"], "line_height": 1.3,
                      "color": css(rgb, 0.92 if role == "product_name" else 1),
                      "shadow": SHADOW[info_tone] if info_weak else "none", "align": "left", "pad": pad,
                      "x": round(left_edge - pad), "y": round(row_y + info * 1.3 / 2 - box_h / 2),
                      "w": round(text_w) + 2 * pad + 4, "h": box_h,
                      "max_font_size": round(info), "min_font_size": max(6, round(info * 0.9)), "max_lines": 1,
                      "file": f"text_{role}.png"})
    chosen = {"tone": tone_key, "anchor": anchor, "align": align, "headline_px": round(best["size"]),
              "lines": best["lines"], "zone": [round(v) for v in best["box"]], "info": "stacked" if stacked else "edge", "info_rows": rows,
              "shadow": head_weak}
    return texts, chosen


def type_space(headline: str, product_name: str, price: str, size: tuple[int, int], target: float = 0.09,
               span: float = 0.7, largest: float = 0.16, band_limit: float = 0.35) -> dict:
    """사진을 만들기 전에 알려 줄 글자 공간(캔버스 %). 분위기는 나중에 고르므로 서체 폭은 중앙값입니다.

    목표 광고들처럼 제목 한 줄이 캔버스 폭의 span만큼 차도록 크기를 정합니다(짧은 변의 target~largest).
    짧은 제목은 크게 한 줄, 긴 제목은 더 크게 들어가는 쪽으로 두 줄에 나눕니다. 위·아래 글자 띠는 사진을
    너무 많이 덮지 않게 캔버스 높이의 band_limit 안에 들어가는 크기까지만 씁니다. 서체 체계는 나중에 앞쪽 단어를
    작은 도입 문구로 떼고 나머지를 크게 놓을 수 있으므로, 앞 절반까지 떼는 경우도 띠 크기 계산에 넣습니다. 그 크기로 앉힐 때 필요한
    위·아래 띠 높이(도입 문구+제목)를 돌려줍니다. 옆 기둥은 목표 광고의 제목 폭(55~85%)을 낼 수 없어 계획하지 않습니다."""
    settings = load_settings()
    rule, fonts = settings["type"], settings["fonts"]
    tones = list(rule["tones"].values())
    width, height = size
    short = min(size)
    words = headline.split()
    band_options = [option for k in range(len(words) // 2 + 1) for option in headline_options(" ".join(words[k:]))]
    lines = sorted({line for option in band_options for line in option})
    keys = [(line, t["headline"]["font"], t["headline"].get("weight", fonts[t["headline"]["font"]]["weight"]),
             t["headline"]["tracking"]) for t in tones for line in lines]
    info_style = tones[0]["info"]
    keys += [(product_name, info_style["font"], info_style["weight"], info_style["tracking"]),
             (price, info_style["font"], 800, info_style["tracking"])]
    measured = measure(keys)
    scaled = [
        measured[i * len(lines) + j] * tone["headline"]["scale"] for i, tone in enumerate(tones) for j in range(len(lines))]
    per_line = {line: float(np.median(scaled[j::len(lines)])) for j, line in enumerate(lines)}
    name_w, price_w = measured[-2:]
    edge = (rule["margin"] + rule["gap"]) * short  # 캔버스 가장자리 여백 + 사진 속 물건과의 간격
    lead_block = rule["lead_ratio"] * 1.3 + rule["lead_gap"]  # 제목 크기에 대한 도입 문구 한 줄의 높이

    def planned(option):
        wide = span * width / max(per_line[line] for line in option)
        tall = (band_limit * height - edge) / (lead_block + 1.15 * len(option))
        return float(min(max(wide, target * short), largest * short, tall))

    band = max(band_options, key=lambda option: (planned(option) * (1 - 0.04 * (len(option) - 1)), -len(option)))
    s = planned(band)
    info = float(np.clip(s * rule["info_ratio"], rule["info_min"] * short, rule["info_max"] * short))
    group = s * lead_block  # 도입 문구 한 줄

    def pct(value, side):
        return int(np.ceil(100 * value / side))

    return {"headline_size": pct(s, width),
            "band": {"lines": band, "height": pct(group + len(band) * s * 1.15 + edge, height)},
            "info_line": {"height": pct(info * 1.3 + edge, height), "width": pct((name_w + 0.6 + price_w) * info, width)}}



def headline_room(base: Image.Image, subject: np.ndarray, headline: str, product_name: str, price: str) -> tuple[float, float]:
    """이 사진에 제목을 도입 문구 없이 앉혔을 때의 (제목 폭, 글자 크기)를 캔버스 폭·높이 대비로 돌려줍니다."""
    copy = {"lead": "", "punch": headline, "product_name": product_name, "price": price}
    try:
        texts, chosen = typeset(base, subject, copy, "bold")
    except ValueError:
        return 0.0, 0.0
    heads = [text for text in texts if text["role"].startswith("headline_")]
    width, height = base.size
    return max(text["w"] - 2 * text.get("pad", 0) for text in heads) / width, chosen["headline_px"] / height
def choose_tone(ai, base: Image.Image, headline: str, product: str) -> dict:
    """언어모델이 서체 분위기와 제목 나누기를 고릅니다. 나눈 문구가 원문과 다르면 나누지 않습니다."""
    from ..photo_retouch.interpret import parse_json
    from .creative_brief import MODEL

    tones = load_settings()["type"]["tones"]
    listing = "\n".join(f"- {key}: {tone['label']}" for key, tone in tones.items())
    answer = parse_json(ai.ask("ad_type_tone", [np.asarray(base.convert("RGB"), np.float32) / 255],
                               TONE_REQUEST.format(product=product, headline=headline, tones=listing), model=MODEL))
    tone = answer.get("tone") if answer.get("tone") in tones else next(iter(tones))
    lead, punch = str(answer.get("lead") or "").strip(), str(answer.get("punch") or "").strip()
    if not punch or " ".join(f"{lead} {punch}".split()) != " ".join(headline.split()):
        lead, punch = "", headline
    cut = answer.get("break_after")
    cut = cut if type(cut) is int and 0 < cut < len(punch.split()) else None
    return {"tone": tone, "lead": lead, "punch": punch, "break_after": cut, "reason": str(answer.get("reason", ""))}


def grouped(texts: list[dict], headline: str) -> list[dict]:
    """도입 문구와 제목 줄을 'headline' 레이어 하나의 lines로 묶습니다. 게시 규격 변환이 headline 역할을 찾습니다."""
    lines = [t for t in texts if t["role"] == "lead" or t["role"].startswith("headline_")]
    left, top = min(t["x"] for t in lines), min(t["y"] for t in lines)
    right, bottom = max(t["x"] + t["w"] for t in lines), max(t["y"] + t["h"] for t in lines)
    main = next(t for t in lines if t["role"] == "headline_1")
    parent = {key: main[key] for key in ("font", "weight", "tracking", "color", "align", "max_font_size")}
    parent |= {"role": "headline", "text": headline, "x": left, "y": top, "w": right - left, "h": bottom - top,
               "lines": lines}
    return [parent] + [t for t in texts if t not in lines]


PLACES = {"top": (0.5, 0.12, "center"), "bottom": (0.5, 0.88, "center"), "left": (0.15, 0.5, "left"),
          "right": (0.85, 0.5, "right"), "center": (0.5, 0.5, "center"), "top_left": (0.15, 0.12, "left"),
          "top_right": (0.85, 0.12, "right"), "bottom_left": (0.15, 0.88, "left"), "bottom_right": (0.85, 0.88, "right")}


def apply_typeset(layout: dict, folder: Path, ai=None, choice: dict | None = None, *, position: str | None = None,
                  render: bool = True, keep_lead: bool = False) -> dict:
    """folder의 사진 레이어는 그대로 두고 글자 레이어만 서체 체계로 다시 그립니다. layout을 고쳐 돌려줍니다.

    position(PLACES의 키)을 주면 디자인이 계획한 자리 대신 그 자리에 제목을 우선 놓습니다(후수정의 글자 위치).
    render=False면 글자 그림은 그리지 않고 배치만 계산합니다(뒤에서 더 고친 뒤 한 번에 그릴 때).
    keep_lead=True면 도입 문구가 들어가는 한 제목에 합치지 않습니다(후수정: 사장님이 본 큰 제목·작은 도입 문구 구성을
    지킵니다. 고등어 12/7: 배경을 바꾸자 108px "저녁"이 폭 기준만 넘긴 69px 두 줄 제목으로 바뀌었습니다)."""
    base = compose(layout | {"texts": []}, folder)
    fields = layout["fields"]
    headline = fields.get("headline") or next(t["text"] for t in layout["texts"] if t["role"] == "headline")
    if choice is None:
        choice = (layout.get("typeset") or {}) if ai is None else choose_tone(ai, base, headline, fields["product_name"])
    choice = {"tone": choice.get("tone", "bold"), "lead": choice.get("lead", ""),
              "punch": choice.get("punch", headline), "break_after": choice.get("break_after"),
              "lines": choice.get("lines"), "reason": choice.get("reason", "")}
    copy = {"lead": choice["lead"], "punch": choice["punch"], "break_after": choice["break_after"],
            "lines": choice["lines"], "product_name": fields["product_name"],
            "price": f"{fields['price_krw']:,}원"}
    # 디자인 단계가 처음 계획한 제목 자리(캔버스 %). 장식 막대나 색면이 이 자리에 맞춰져 있습니다.
    design = layout.get("design") or {}
    box = (design.get("boxes") or {}).get("headline")
    align = ((design.get("styles") or {}).get("headline") or {}).get("align")
    width, height = layout["size"]
    intent = ({"align": align, "center": ((box[0] + box[2] / 2) * width / 100, (box[1] + box[3] / 2) * height / 100)}
              if box and align else None)
    if position:
        px, py, align = PLACES[position]
        intent = {"align": align, "center": (px * width, py * height), "strict": True}
    subject = subject_mask(folder, layout)
    art = layout.get("artwork")
    if art:
        # 액자처럼 놓인 사진의 테두리는 밝기 차이가 없어도 글자가 넘지 않게 상품처럼 막습니다.
        x0, y0 = max(0, art["x"]), max(0, art["y"])
        x1, y1 = min(width, art["x"] + art["w"]), min(height, art["y"] + art["h"])
        for edge, inside in (((slice(y0, y1), x0), x0 > 0), ((slice(y0, y1), x1 - 1), x1 < width),
                             ((y0, slice(x0, x1)), y0 > 0), ((y1 - 1, slice(x0, x1)), y1 < height)):
            if inside:
                subject[edge] = True
    try:
        texts, placed = typeset(base, subject, copy, choice["tone"], intent)
    except ValueError:
        if not copy["lead"]:
            raise
        texts = placed = None  # 도입 문구까지 두 단으로 쌓을 높이가 없습니다(치킨 16차: 그릇 위 띠 88px)
    from .evaluate_ads import HEADLINE_SIZE, HEADLINE_WIDTH

    def strong(texts, placed):  # 목표 광고 기준: 제목 폭 45% 이상 또는 글자 11% 이상
        heads = [text for text in texts if text["role"].startswith("headline_")]
        return (max(text["w"] - 2 * text.get("pad", 0) for text in heads) >= HEADLINE_WIDTH * width
                or placed["headline_px"] >= HEADLINE_SIZE * height)

    if copy["lead"] and (placed is None or (not keep_lead and not strong(texts, placed))):
        # 작은 도입 문구 때문에 제목이 기준에 못 미치면(치킨 13차 8.1%, 세럼 14차 폭 37%) 도입 문구를 제목 첫 줄로
        # 올려 봅니다. 올린 쪽이 기준을 넘거나 더 크면 씁니다. 줄은 언어모델이 고른 의미 경계에서 바꿉니다.
        whole = copy | {"lead": "", "punch": headline, "break_after": len(copy["lead"].split())}
        try:
            whole_texts, whole_placed = typeset(base, subject, whole, choice["tone"], intent)
        except ValueError:
            if placed is None:
                raise
            whole_placed = None  # 합친 긴 제목은 좁은 자리에 안 들어갑니다(세럼 20차). 도입 문구를 뗀 배치를 씁니다.
        if whole_placed is not None and (placed is None or strong(whole_texts, whole_placed)
                                         or whole_placed["headline_px"] > placed["headline_px"]):
            texts, placed = whole_texts, whole_placed
            choice = choice | {"lead": "", "punch": headline, "break_after": whole["break_after"]}
    if intent is not None and not position and not strong(texts, placed):  # 사장님이 고른 자리는 지킵니다
        # 디자인이 고른 자리에서 기준에 못 미치면(치킨 23차: 젓가락 왼쪽 좁은 자리, 폭 45% 미만) 자리를 정하지 않고
        # 다시 앉혀 봅니다. 기준을 넘거나 제목이 더 크면 그 배치를 씁니다.
        tries = [{key: choice[key] for key in ("lead", "punch", "break_after")}]
        if choice["lead"] and not keep_lead:
            tries.append({"lead": "", "punch": headline, "break_after": len(choice["lead"].split())})
        for option in tries:
            try:
                free_texts, free_placed = typeset(base, subject, copy | option, choice["tone"])
            except ValueError:
                continue
            if strong(free_texts, free_placed) or free_placed["headline_px"] > placed["headline_px"]:
                texts, placed, choice = free_texts, free_placed, choice | option
                if strong(texts, placed):
                    break
    if render:
        for old in folder.glob("text_*.png"):
            old.unlink()
        render_texts(texts, tuple(layout["size"]), folder)
    layout["texts"] = grouped(texts, headline)
    layout["typeset"] = choice | placed
    return layout


def retypeset(folder: Path, out: Path, ai=None, tone: str | None = None, choice: dict | None = None) -> dict:
    """저장된 광고 폴더의 사진은 그대로 두고 글자만 새 서체 체계로 다시 앉혀 out에 저장합니다."""
    layout = load_layout(folder)
    out.mkdir(parents=True, exist_ok=True)
    for path in folder.glob("*.png"):
        if not path.name.startswith(("text_", "ad", "before", "after", "preview")):
            shutil.copy2(path, out / path.name)
    if tone:
        choice = (choice or {}) | {"tone": tone}
    layout = apply_typeset(layout, out, ai, choice)
    save_layout(layout, out)
    compose(layout, out).save(out / "ad.png")
    return layout["typeset"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True, help="폴더마다 이 아래에 같은 이름으로 저장")
    p.add_argument("--tone", help="언어모델 대신 이 분위기로 고정 (비교용)")
    p.add_argument("--no-ai", action="store_true", help="저장된 typeset 선택을 다시 씀")
    args = p.parse_args()
    ai = None
    if not args.no_ai and not args.tone:
        from ..photo_retouch.interpret import Interpreter

        ai = Interpreter()
    # 반복 비교에서는 바뀌는 것이 서체 체계뿐이도록 언어모델의 선택을 저장해 다시 씁니다.
    saved = args.out.parent / "choices.json"
    choices = json.loads(saved.read_text(encoding="utf-8")) if saved.is_file() else {}
    for folder in args.folders:
        name = re.sub(r"[\\/]+", "_", str(folder).split("ad-iterate")[-1]).strip("_") or folder.name
        result = retypeset(folder, args.out / name, ai, args.tone, None if args.tone else choices.get(name))
        choices[name] = {key: result.get(key) for key in ("tone", "lead", "punch", "break_after", "reason")}
        saved.write_text(json.dumps(choices, ensure_ascii=False, indent=1), encoding="utf-8")
        print(name, json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
