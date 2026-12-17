"""후수정 글자 분기. 사진 레이어는 건드리지 않고 글자 레이어만 다시 그립니다.

글자 수정은 모두 layout["post_edit_text"]에 기록합니다. 수정할 때마다 서체 체계(typeset)로 기본 배치를 다시 계산하고,
기록을 정해진 순서(숨기기 → 옮기기 → 크기 → 정렬 → 색 → 강조 → 새 글자)로 다시 얹습니다.
그래서 폰트를 바꾼 뒤에도 앞서 고친 색이나 크기가 남고, 수정끼리 서로 덮어쓰지 않습니다.
"""

import colorsys
import re
from math import ceil

import numpy as np
from PIL import ImageColor

from ...photo_retouch.adjustments import luminance, srgb_to_linear
from ..creative_brief import MAX_HEADLINE_LENGTH, ask_stage, required_text
from ..layers import compose, load_settings
from ..text_render import render_texts
from ..type_contrast import color_lightness, ink_contrast, legible_tone
from .. import typeset
from ..typeset import INK, PLACES, SHADOW, apply_typeset, css, free_grid, subject_mask

REWRITE = f"""Rewrite one line of a Korean product ad poster as the owner asked.
Keep the product facts. Do not invent discounts, prices, ingredients or certifications.
A headline stays within {MAX_HEADLINE_LENGTH} Korean characters and reads naturally.
The product name and price are printed on their own line below, so a headline does not repeat the product name.
Return JSON {{"text": "new Korean line"}}."""

DEFAULT_PLACE = "bottom"  # 위치를 말하지 않은 새 글자는 아래쪽 빈 자리부터 찾습니다


def overrides(layout: dict) -> dict:
    return layout.setdefault("post_edit_text", {"position": None, "hidden": [], "moves": {}, "scale": {},
                                                "align": None, "color": {}, "emphasis": None, "extras": []})


def lines_of(texts: list[dict], role: str) -> list[dict]:
    if role == "all":
        return [line for text in texts for line in text.get("lines", (text,))]
    return [line for text in texts if text["role"] == role for line in text.get("lines", (text,))]


def bounds(lines: list[dict]) -> tuple[int, int, int, int]:
    return (min(l["x"] for l in lines), min(l["y"] for l in lines),
            max(l["x"] + l["w"] for l in lines), max(l["y"] + l["h"] for l in lines))


def ink_box(line: dict) -> tuple[int, int, int, int]:
    pad = line.get("pad", 0)
    return line["x"] + pad, line["y"] + pad, line["x"] + line["w"] - pad, line["y"] + line["h"] - pad


def edge_margin(layout: dict) -> float:
    """글자가 넘으면 안 되는 화면 가장자리 여백. 서체 체계 여백의 절반까지는 봐줍니다."""
    return load_settings()["type"]["margin"] * min(layout["size"]) * 0.5


def collides(lines: list[dict], subject: np.ndarray, others: list[dict], margin: float = 0) -> bool:
    height, width = subject.shape
    for line in lines:
        x0, y0, x1, y1 = ink_box(line)
        if x0 < margin or y0 < margin or x1 > width - margin or y1 > height - margin:
            return True
        if subject[y0:y1, x0:x1].mean() > 0.01:
            return True
        for other in others:
            ox0, oy0, ox1, oy1 = ink_box(other)
            if max(x0, ox0) < min(x1, ox1) and max(y0, oy0) < min(y1, oy1):
                return True
    return False


def scale_lines(lines: list[dict], factor: float, anchor: tuple[float, float]) -> None:
    ax, ay = anchor
    for line in lines:
        line.update(x=round(ax + (line["x"] - ax) * factor), y=round(ay + (line["y"] - ay) * factor),
                    w=round(line["w"] * factor), h=round(line["h"] * factor), pad=round(line.get("pad", 0) * factor),
                    max_font_size=round(line["max_font_size"] * factor),
                    min_font_size=max(6, round(line["min_font_size"] * factor)))


def anchor_point(lines: list[dict], height: int) -> tuple[float, float]:
    """정렬한 쪽 끝과 가까운 화면 가장자리를 고정점으로 둡니다. 위에 있는 글자는 아래로, 아래 글자는 위로 커집니다."""
    x0, y0, x1, y1 = bounds(lines)
    align = lines[0].get("align", "center")
    ax = {"left": x0, "right": x1}.get(align, (x0 + x1) / 2)
    return ax, (y0 if (y0 + y1) / 2 < height / 2 else y1)


def resize(texts: list[dict], layout: dict, subject: np.ndarray, role: str, factor: float) -> str:
    """제품이나 다른 글자를 가리지 않는 가장 큰 배율(요청 이하)로 키우거나 줄입니다."""
    height = layout["size"][1]
    original = {id(line): dict(line) for line in lines_of(texts, "all")}
    targets = lines_of(texts, role)
    info = [line for line in lines_of(texts, "all") if line["role"] in ("product_name", "price")]
    stacked = role == "headline" and (layout.get("typeset") or {}).get("info") == "stacked"
    anchor = anchor_point(targets, height)
    for attempt in range(8):
        tried = 1 + (factor - 1) * 0.75 ** attempt
        for line in lines_of(texts, "all"):
            line.update(original[id(line)])
        before = bounds(targets)
        scale_lines(targets, tried, anchor)
        moved = list(targets)
        if stacked:  # 제목 바로 아래 붙은 판매 정보는 제목 바닥선을 따라 내려갑니다
            shift = bounds(targets)[3] - before[3]
            for line in info:
                line["y"] += shift
            moved += info
        if role == "product_name":  # 같은 줄 오른쪽의 가격을 상품명 끝에 맞춰 밉니다
            name = targets[0]
            for line in info:
                if line["role"] == "price" and line["x"] > name["x"] and abs(line["y"] - name["y"]) < name["h"]:
                    line["x"] += (name["x"] + name["w"]) - (original[id(name)]["x"] + original[id(name)]["w"])
                    moved.append(line)
        others = [line for line in lines_of(texts, "all") if line not in moved]
        if factor < 1 or not collides(moved, subject, others, edge_margin(layout)):
            return "" if attempt == 0 else f"제품이나 다른 글자를 가리지 않게 {factor:.2g}배 대신 {tried:.2g}배로 맞췄어요."
    for line in lines_of(texts, "all"):
        line.update(original[id(line)])
    return "제품이나 다른 글자를 가려서 크기를 바꾸지 못했어요."


def free_spot(base, subject: np.ndarray, taken: list[dict], w: int, h: int,
              position: str | tuple[float, float], pad: int = 0) -> tuple[int, int] | None:
    """제품, 결이 센 곳, 다른 글자를 피한 w×h 자리의 왼쪽 위. 말한 위치(PLACES 키 또는 화면 비율 점)에 가장 가까운 곳.
    자리는 둘레 여백 pad를 뺀 잉크 크기로 잽니다. 여백까지 재자 상품명 위 빈 곳이 5화소 차로 막혔습니다(12/7 과일)."""
    w, h = w - 2 * pad, h - 2 * pad
    rule = load_settings()["type"]
    width, height = base.size
    blocked_text = np.zeros_like(subject)
    for line in taken:
        x0, y0, x1, y1 = ink_box(line)
        blocked_text[max(0, y0):y1, max(0, x0):x1] = True
    px, py = position if isinstance(position, tuple) else PLACES[position][:2]
    margin = rule["margin"] * min(width, height)
    for relax in (1, 1.6, 2.5, 1000):
        blocked, _, cell = free_grid(base, subject | blocked_text, rule | {"busy": rule["busy"] * relax})
        gh, gw = blocked.shape
        need_w, need_h = ceil(w / cell), ceil(h / cell)
        if need_w > gw or need_h > gh:
            return None
        busy = np.pad(blocked.astype(int).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        window = busy[need_h:, need_w:] - busy[:-need_h, need_w:] - busy[need_h:, :-need_w] + busy[:-need_h, :-need_w]
        ys, xs = np.nonzero(window == 0)
        lefts, tops = xs * cell, ys * cell
        inside = (lefts >= margin) & (tops >= margin) & (lefts + w <= width - margin) & (tops + h <= height - margin)
        if inside.any():
            distance = np.hypot(lefts[inside] + w / 2 - px * width, tops[inside] + h / 2 - py * height)
            best = int(np.argmin(distance))
            return round(lefts[inside][best]) - pad, round(tops[inside][best]) - pad
    return None


def beside(lines: list[dict], anchor: list[dict], subject: np.ndarray, others: list[dict], short: int):
    """anchor 바로 오른쪽, 같은 높이의 자리가 비어 있으면 그 왼쪽 위. 격자로 찾으면 8화소 칸에 맞춰져 가격보다
    조금 떠 보였습니다(12/7 치킨)."""
    rule = load_settings()["type"]
    x0, y0, x1, y1 = bounds(lines)
    ax0, ay0, ax1, ay1 = bounds(anchor)
    left, top = round(ax1 + 0.3 * (ay1 - ay0)), round((ay0 + ay1 - (y1 - y0)) / 2)
    moved = [dict(line, x=line["x"] + left - x0, y=line["y"] + top - y0) for line in lines]
    return (left, top) if clear(moved, subject, others, short) else None


def ink_bounds(lines: list[dict]) -> tuple[int, int, int, int]:
    boxes = [ink_box(line) for line in lines]
    return min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)


def clear(lines: list[dict], subject: np.ndarray, others: list[dict], short: int) -> bool:
    """화면 안이고, 다른 글자와 겹치지 않고, 제품과 서체 체계의 간격 이상 떨어졌는지."""
    rule = load_settings()["type"]
    gap = round(rule["gap"] * short)
    x0, y0, x1, y1 = ink_bounds(lines)
    return not collides(lines, subject, others, rule["margin"] * short * 0.5) and         not subject[max(0, y0 - gap):y1 + gap, max(0, x0 - gap):x1 + gap].any()


def snap_left(lines: list[dict], anchor: list[dict], subject: np.ndarray, others: list[dict], short: int) -> None:
    """바로 위나 아래에 놓였으면 왼쪽 끝을 anchor 묶음에 맞춥니다. 격자로 찾은 자리가 상품명보다 16화소
    안쪽에서 시작해 어긋나 보였습니다(12/7 과일)."""
    group = [line for line in others if abs(ink_box(line)[0] - ink_bounds(anchor)[0]) < 2] or anchor
    gx0, gy0, _, gy1 = ink_bounds(group)
    x0, y0, x1, y1 = ink_bounds(lines)
    ax1 = ink_bounds(anchor)[2]
    if x0 >= ax1 or y0 > gy1 + (y1 - y0) or y1 < gy0 - (y1 - y0):  # 같은 줄 옆이거나 멀리 놓였음
        return
    # 묶음 왼쪽 끝에, 안 되면 anchor 오른쪽 끝에 맞춥니다('상품명 가격'이 한 줄인 광고).
    for shift in (gx0 - x0, ax1 - x1):
        moved = [dict(line, x=line["x"] + shift) for line in lines]
        if abs(shift) <= 0.2 * short and clear(moved, subject, others, short):
            for line, new in zip(lines, moved):
                line["x"] = new["x"]
            return


def recenter_row(texts: list[dict], added: dict, y0: int, y1: int, base, subject: np.ndarray) -> None:
    """가운데에 있던 판매 정보 줄 옆에 글자를 붙였으면 줄 전체를 다시 가운데로 옮깁니다. 그대로 두자 줄이 오른쪽으로
    치우쳐 보였습니다(12/7 케이크 '무료배송')."""
    row = [line for line in lines_of(texts, "all") if line is not added and y0 <= line["y"] + line["h"] / 2 <= y1]
    if not row:
        return
    rx0, _, rx1, _ = ink_bounds(row)
    if abs((rx0 + rx1) / 2 - base.width / 2) > 0.05 * base.width:  # 원래 가운데 줄이 아니면 그대로
        return
    row.append(added)
    rx0, _, rx1, _ = ink_bounds(row)
    shift = round(base.width / 2 - (rx0 + rx1) / 2)
    moved = [dict(line, x=line["x"] + shift) for line in row]
    rest = [line for line in lines_of(texts, "all") if all(line is not other for other in row)]
    if clear(moved, subject, rest, min(base.size)):
        for line in row:
            line["x"] += shift


def place(texts: list[dict], base, subject: np.ndarray, lines: list[dict], position: str, *,
          shrink: bool = False) -> None:
    """lines를 말한 위치에 가까운 빈 자리로 옮깁니다. shrink면 자리가 없을 때 판매 정보 크기까지 줄여 봅니다."""
    others = [line for line in lines_of(texts, "all") if line not in lines]
    smallest = load_settings()["type"]["info_min"] * min(base.size)
    pad = min(line.get("pad", 0) for line in lines)
    while True:
        x0, y0, x1, y1 = bounds(lines)
        target = position or DEFAULT_PLACE
        if target.startswith("next_to_"):  # "가격 옆에": 그 글자 바로 오른쪽에서 가장 가까운 빈 자리(12/7 과일)
            anchor = lines_of(texts, target.removeprefix("next_to_"))
            if anchor and (spot := beside(lines, anchor, subject, others, min(base.size))):
                break
            if anchor:
                ax0, ay0, ax1, ay1 = bounds(anchor)
                gap = 0.3 * (ay1 - ay0)
                target = ((ax1 + gap + (x1 - x0) / 2) / base.width, (ay0 + ay1) / 2 / base.height)
            else:
                target = DEFAULT_PLACE
        spot = free_spot(base, subject, others, x1 - x0, y1 - y0, target, pad)
        if spot is not None:
            break
        if not shrink or max(line["max_font_size"] for line in lines) * 0.85 < smallest:
            raise ValueError("글자를 놓을 빈 자리가 없어요. 글자를 줄이거나 다른 위치를 말해 주세요")
        scale_lines(lines, 0.85, (x0, y0))
    for line in lines:
        line["x"] += spot[0] - x0
        line["y"] += spot[1] - y0
    if (position or "").startswith("next_to_") and (anchor := lines_of(texts, position.removeprefix("next_to_"))):
        snap_left(lines, anchor, subject, others, min(base.size))


def extra_layer(text: str, role: str, layout: dict, pixels: np.ndarray) -> dict:
    """새 글자 한 줄. 서체 분위기의 도입 문구 글씨로, 제목의 절반쯤 크기입니다."""
    settings = load_settings()
    style = settings["type"]["tones"][layout["typeset"]["tone"]]["lead"]
    short = min(layout["size"])
    size = float(np.clip(layout["typeset"]["headline_px"] * 0.45, settings["type"]["info_max"] * short, 0.07 * short))
    width = typeset.measure([(text, style["font"], style["weight"], style["tracking"])])[0] * size
    pad = round(size * 0.25)
    return {"role": role, "text": text, "font": style["font"], "weight": style["weight"], "tracking": style["tracking"],
            "line_height": 1.3, "color": css(INK["dark"]), "shadow": "none", "align": "left", "pad": pad,
            "x": 0, "y": 0, "w": round(width) + 2 * pad + 4, "h": round(size * 1.3) + 2 * pad,
            "max_font_size": round(size), "min_font_size": max(6, round(size * 0.9)), "max_lines": 1,
            "file": f"text_{role}.png"}


def photo_tuned(color: str, pixels: np.ndarray) -> str:
    """말한 색과 색상이 비슷한 색이 사진에 있으면 색상을 그쪽으로 반만 옮깁니다(빨강 → 딸기 쪽 빨강).
    채도와 밝기는 말한 대로 둡니다. 사진의 채도까지 빌리면 양념치킨에서 빨강이 갈색이 되었습니다(12/6 점검)."""
    hue, lightness, saturation = colorsys.rgb_to_hls(*(np.array(ImageColor.getrgb(color)[:3]) / 255))
    if saturation < 0.2 or lightness < 0.08 or lightness > 0.92:
        return color  # 흰색·검정·회색은 그대로
    sample = pixels.reshape(-1, 3)[:: max(1, pixels.size // 3 // 20000)] / 255
    hls = np.array([colorsys.rgb_to_hls(*p) for p in sample])
    near = hls[(np.minimum(abs(hls[:, 0] - hue), 1 - abs(hls[:, 0] - hue)) < 0.04) & (hls[:, 2] > 0.3)]
    if len(near) < 0.005 * len(hls):
        return color
    shift = (float(np.median(near[:, 0])) - hue + 0.5) % 1 - 0.5  # 색상환에서 가까운 쪽으로
    rgb = colorsys.hls_to_rgb((hue + shift / 2) % 1, lightness, saturation)
    return "#%02X%02X%02X" % tuple(round(v * 255) for v in rgb)


def rgb_of(color: str) -> np.ndarray:
    """#RRGGBB, 색 이름, 서체 체계가 쓰는 rgba(r,g,b,a) 모두 받습니다(PIL은 rgba()를 못 읽음)."""
    if found := re.fullmatch(r"rgba?\((\d+),\s*(\d+),\s*(\d+)(?:,\s*[\d.]+)?\)", color.replace(" ", "")):
        return np.array([int(v) for v in found.groups()])
    return np.array(ImageColor.getrgb(color)[:3])


def contrast_of(color: str, under: np.ndarray) -> float:
    return ink_contrast(color_lightness(rgb_of(color)), under)


def keep_hue_legible(color: str, under: np.ndarray, minimum: float) -> str:
    """색상과 채도는 그대로 두고 밝기만 옮겨 대비를 맞춥니다. 흰색·검정을 섞으면 빨강이 검붉은 갈색이 되었습니다."""
    if not under.size or contrast_of(color, under) >= minimum:
        return color
    hue, lightness, saturation = colorsys.rgb_to_hls(*(rgb_of(color) / 255))
    for step in range(1, 21):
        for target in (1.0, 0.0):
            rgb = colorsys.hls_to_rgb(hue, lightness + (target - lightness) * step / 20, saturation)
            shade = "#%02X%02X%02X" % tuple(round(v * 255) for v in rgb)
            if contrast_of(shade, under) >= minimum:
                return shade
    plain = "#%02X%02X%02X" % tuple(rgb_of(color))
    return legible_tone(plain, under, minimum) or plain


def under_ink(line: dict, pixels: np.ndarray) -> np.ndarray:
    x0, y0, x1, y1 = ink_box(line)
    return luminance(srgb_to_linear(pixels[max(0, y0):y1, max(0, x0):x1].reshape(-1, 3) / 255)) + 0.05


def recolor(line: dict, color: str, pixels: np.ndarray) -> str:
    """글자 밑 사진과 대비가 3 미만이면 밝기만 옮기고, 4.5 미만이면 은은한 그림자를 더합니다. 실제로 쓴 색을 돌려줍니다."""
    return recolor_lines([line], color, pixels)


def recolor_lines(lines: list[dict], color: str, pixels: np.ndarray) -> str:
    """여러 줄을 한 색으로 맞춥니다. 줄마다 따로 맞추자 흰 제목이 윗줄은 회색, 아랫줄은 검정이 되었습니다(12/7 향초).
    색은 모든 줄 밑 사진을 함께 보고 정하고, 그림자는 줄마다 정합니다."""
    color = keep_hue_legible(color, np.concatenate([under_ink(line, pixels) for line in lines]), 3.0)
    lightness = color_lightness(rgb_of(color))
    for line in lines:
        under = under_ink(line, pixels)
        line["color"] = color
        if under.size and ink_contrast(lightness, under) < 4.5:
            line["shadow"] = SHADOW["light" if lightness > 0.5 else "dark"]
    return color


def shift_note(asked: str, used: str) -> str | None:
    """고른 색이 글자를 읽히게 하느라 크게 밝아지거나 진해졌으면 알립니다. 주황 강조가 말없이 진한 갈색이 되었습니다(12/7 향초)."""
    before, after = color_lightness(rgb_of(asked)), color_lightness(rgb_of(used))
    if max(before, after) / min(before, after) > 1.5:
        return f"고른 색은 사진 위에서 잘 안 읽혀 같은 색 계열에서 더 {'밝게' if after > before else '진하게'} 바꿨어요."
    return None


def apply_overrides(layout: dict, stage, base, subject: np.ndarray) -> list[str]:
    o = overrides(layout)
    pixels = np.asarray(base.convert("RGB"))
    notes = []
    texts = [text for text in layout["texts"] if text["role"] not in o["hidden"]]
    for role, position in o["moves"].items():
        if lines := lines_of(texts, role):
            place(texts, base, subject, lines, position)
    for role, factor in o["scale"].items():
        if lines_of(texts, role) and abs(factor - 1) > 0.01:
            notes.append(resize(texts, layout, subject, role, factor))
    if o["align"] and (heads := lines_of(texts, "headline")):
        # 상자가 아니라 잉크 끝을 맞춥니다. 줄마다 둘레 여백이 달라 상자 끝을 맞추자 도입 문구가 제목보다 30화소
        # 왼쪽으로 나왔습니다(12/7 고등어).
        x0, _, x1, _ = ink_bounds(heads)
        for line in heads:
            pad, ink = line.get("pad", 0), line["w"] - 2 * line.get("pad", 0)
            line["x"] = {"left": x0, "right": x1 - ink}.get(o["align"], round((x0 + x1 - ink) / 2)) - pad
            line["align"] = o["align"]
    for role, color in o["color"].items():
        if lines := lines_of(texts, role):
            notes.append(shift_note(color, recolor_lines(lines, photo_tuned(color, pixels), pixels)))
    if o["emphasis"]:
        phrase, color = o["emphasis"]["phrase"], photo_tuned(o["emphasis"]["color"], pixels)
        holder = next((line for line in lines_of(texts, "headline") if phrase in line["text"]), None)
        if holder is None:
            raise ValueError(f"제목 한 줄 안에 '{phrase}'가 없어요")
        holder["emphasis"] = {"phrase": phrase, "color": recolor(dict(holder), color, pixels)}
        notes.append(shift_note(o["emphasis"]["color"], holder["emphasis"]["color"]))
    for extra in o["extras"]:
        line = extra_layer(extra["text"], extra["role"], layout, pixels)
        position = extra["position"] or ""
        anchor = lines_of(texts, position.removeprefix("next_to_")) if position.startswith("next_to_") else []
        if anchor:
            # 가격 옆 문구는 가격과 같은 크기로 둡니다. 제목 절반 크기로는 가격 옆 좁은 자리에 못 들어가 그릇 너머
            # 오른쪽 위에 놓였습니다(12/7 과일 '무료배송').
            scale_lines([line], anchor[0]["max_font_size"] / line["max_font_size"], (line["x"], line["y"]))
        texts.append(line)
        place(texts, base, subject, [line], extra["position"], shrink=True)
        centered = (layout.get("typeset") or {}).get("align", "center") == "center"  # 가격 줄은 늘 left라 광고 정렬을 봅니다
        if anchor and position.startswith("next_to_"):
            _, ay0, _, ay1 = bounds(anchor)
            if not ay0 <= line["y"] + line["h"] / 2 <= ay1:
                name = {"next_to_price": "가격", "next_to_product_name": "상품명"}.get(position, "그 글자")
                notes.append(f"{name} 바로 옆에는 빈 자리가 없어 가장 가까운 빈 곳에 두었어요.")
            elif centered:
                recenter_row(texts, line, ay0, ay1, base, subject)
        others = [other for other in lines_of(texts, "all") if other is not line]
        if centered and extra["position"] in ("top", "bottom", "center", ""):  # 가운데 정렬 광고면 줄을 맞춥니다
            moved = dict(line, x=round((base.width - line["w"]) / 2))
            if not collides([moved], subject, others, edge_margin(layout)):
                line.update(x=moved["x"], align="center")
        # 새 글자는 판매 정보와 같은 잉크에서 시작해 자리의 대비에 맞춥니다(흰 글자가 밝은 바탕에 놓였던 문제)
        info = next((other for other in others if other["role"] in ("product_name", "price")), others[0])
        line["color"] = recolor(line, info["color"], pixels)
    for text in texts:  # 묶음 상자를 줄에 맞춰 다시 잽니다
        if "lines" in text:
            x0, y0, x1, y1 = bounds(text["lines"])
            text.update(x=x0, y=y0, w=x1 - x0, h=y1 - y0)
    layout["texts"] = texts
    return list(dict.fromkeys(note for note in notes if note))


def retext(stage, layout: dict) -> list[str]:
    """기본 배치를 다시 계산하고 기록된 수정을 얹어 글자 레이어를 그립니다. 사장님께 알릴 말을 돌려줍니다."""
    if "typeset" not in layout:
        raise ValueError("이 광고는 서체 체계로 만든 광고가 아니라서 글자만 다시 앉힐 수 없어요")
    layout = apply_typeset(layout, stage, None, layout["typeset"], position=overrides(layout)["position"],
                           render=False, keep_lead=True)
    base = compose(layout | {"texts": []}, stage)
    notes = apply_overrides(layout, stage, base, subject_mask(stage, layout))
    for old in stage.glob("text_*.png"):
        old.unlink()
    render_texts(layout["texts"], tuple(layout["size"]), stage)
    return notes


# ── 분기별 실행기: (단계 폴더, layout, 인자, 도구) → 사장님께 알릴 말 목록 ─────────────

def headline_text(layout: dict) -> str:
    return layout["fields"].get("headline") or next(t["text"] for t in layout["texts"] if t["role"] == "headline")


def rewrite(stage, layout, arguments, tools):
    role, text = arguments["role"], arguments["text"].strip()
    current = {t["role"]: t["text"] for t in layout["texts"]} | {e["role"]: e["text"] for e in overrides(layout)["extras"]}
    if role not in current:
        raise ValueError("고칠 글자를 찾지 못했어요")
    if not text:
        if tools.ai is None:
            raise ValueError("새 문구를 직접 알려 주세요")
        facts = {key: layout["fields"].get(key) for key in ("product_name", "unit", "price_krw", "usage_example")}
        text = required_text(ask_stage(tools.ai, "post_edit_rewrite", REWRITE,
                                       {"role": role, "current": current[role], "instruction": arguments["instruction"],
                                        "product": facts}), "text", "문구 다시 쓰기")
    fields = layout["fields"]
    if role == "headline":
        fields["headline"] = text
        layout["typeset"] |= {"lead": "", "punch": text, "break_after": None, "lines": None}
        emphasis = overrides(layout)["emphasis"]
        if emphasis and emphasis["phrase"] not in text:
            overrides(layout)["emphasis"] = None
    elif role == "product_name":
        fields["product_name"] = text
    elif role == "price":
        digits = re.sub(r"\D", "", text)
        if not digits:
            raise ValueError("가격은 숫자로 알려 주세요")
        fields["price_krw"] = int(digits)
    else:
        next(extra for extra in overrides(layout)["extras"] if extra["role"] == role)["text"] = text
    # 판매 정보 한 항목만 바꾸는 경우 기존 지면과 다른 타일을 그대로 유지한다.
    item = next((t for t in layout["texts"] if t["role"] == role and t.get("guide")), None)
    if item and role in ("price", "product_name"):
        from ..campaign import offer_tile

        item["text"] = f"{fields['price_krw']:,}원" if role == "price" else text
        tile, x, y = offer_tile(compose(layout | {"texts": []}, stage), item)
        item.update(x=x, y=y, w=tile.width, h=tile.height)
        tile.save(stage / item["file"])
        return []
    return retext(stage, layout)


def add_remove(stage, layout, arguments, tools):
    o = overrides(layout)
    if arguments["action"] == "add":
        if not arguments["text"].strip():
            raise ValueError("넣을 문구를 알려 주세요")
        number = max([int(e["role"].split("_")[1]) for e in o["extras"]] or [0]) + 1
        o["extras"].append({"role": f"extra_{number}", "text": arguments["text"].strip(), "position": arguments["position"]})
    else:
        role = arguments["role"]
        if role == "headline":
            raise ValueError("제목은 지울 수 없어요. 문구를 바꾸거나 줄여 보세요")
        if role.startswith("extra_"):
            o["extras"] = [extra for extra in o["extras"] if extra["role"] != role]
        elif role in ("product_name", "price"):
            o["hidden"] = sorted(set(o["hidden"]) | {role})
        else:
            raise ValueError("지울 글자를 찾지 못했어요")
    return retext(stage, layout)


def pin_place(layout: dict) -> str | None:
    """자리를 말하지 않은 수정에서 제목이 지금 자리에 머물게 합니다. 줄 수나 서체가 바뀌면 배치를 새로 계산해
    왼쪽 위 제목이 오른쪽 위로 옮겨 갔습니다(12/6 세럼 줄바꿈). 정렬 기준점(왼쪽·가운데·오른쪽 끝)이 가장 가까운 자리."""
    o = overrides(layout)
    if o["position"]:
        return None
    x0, y0, x1, y1 = bounds(lines_of(layout["texts"], "headline"))
    width, height = layout["size"]

    def gap(key):
        px, py, anchor = PLACES[key]
        return np.hypot({"left": x0, "right": x1}.get(anchor, (x0 + x1) / 2) - px * width, (y0 + y1) / 2 - py * height)

    o["position"] = min(PLACES, key=gap)
    return o["position"]


def retext_in_place(stage, layout: dict) -> list[str]:
    """제목을 지금 자리에 두고 다시 앉힙니다. 들어가지 않아 멀리 옮겨졌으면 알리고 고정을 풉니다."""
    place = pin_place(layout)
    notes = retext(stage, layout)
    if place and far_from(lines_of(layout["texts"], "headline"), place, layout["size"]):
        overrides(layout)["position"] = None
        notes.append("바뀐 제목이 원래 자리에 들어가지 않아 가장 가까운 빈 곳으로 옮겼어요.")
    return notes


def font(stage, layout, arguments, tools):
    layout["typeset"]["tone"] = arguments["tone"]
    return retext_in_place(stage, layout)


def size(stage, layout, arguments, tools):
    factor = arguments["scale"]
    if type(factor) not in (int, float) or not 0.3 <= factor <= 3:
        raise ValueError("크기 배율을 알 수 없어요")
    scale = overrides(layout)["scale"]
    scale[arguments["role"]] = float(np.clip(scale.get(arguments["role"], 1.0) * factor, 0.4, 2.5))
    return retext(stage, layout)


def far_from(lines: list[dict], place: str, size) -> bool:
    """고른 자리가 글자 묶음에서 화면 짧은 변의 25% 넘게 떨어졌는지. 가운데끼리 재면 넓은 제목은 왼쪽 위에
    놓여도 멀다고 나왔습니다(12/6 라테). 묶음 상자에서 가장 가까운 점까지 잽니다."""
    x0, y0, x1, y1 = bounds(lines)
    px, py = PLACES[place][0] * size[0], PLACES[place][1] * size[1]
    return np.hypot(max(x0 - px, 0, px - x1), max(y0 - py, 0, py - y1)) > 0.25 * min(size)


def position(stage, layout, arguments, tools):
    o, role = overrides(layout), arguments["role"]
    if role in ("headline", "all"):
        o["position"] = arguments["position"]
        o["moves"].pop("product_name", None)
        o["moves"].pop("price", None)
    elif role.startswith("extra_"):
        next(extra for extra in o["extras"] if extra["role"] == role)["position"] = arguments["position"]
    else:
        o["moves"][role] = arguments["position"]
    target = "headline" if role == "all" else role
    before = bounds(lines_of(layout["texts"], target)) if lines_of(layout["texts"], target) else None
    old_size = max((line["max_font_size"] for line in lines_of(layout["texts"], target)), default=0)
    notes = retext(stage, layout)
    new_size = max((line["max_font_size"] for line in lines_of(layout["texts"], target)), default=0)
    if (lines := lines_of(layout["texts"], target)) and far_from(lines, arguments["position"], layout["size"]):
        notes.append(("고른 자리에는 글자가 들어갈 빈 곳이 없어 그대로 두었어요. "
                      "'구도' 수정으로 사진을 조금 줄이면 자리가 생길 수 있어요.") if bounds(lines) == before
                     else "고른 자리에는 글자가 들어갈 빈 곳이 없어 가장 가까운 빈 곳에 두었어요.")
    if old_size and new_size < 0.9 * old_size:  # 옮기면서 말없이 3분의 1 작아졌습니다(12/7 버거)
        notes.append(f"고른 자리에 맞추느라 글자를 {round(100 * (1 - new_size / old_size))}% 줄였어요.")
    return notes


def break_align(stage, layout, arguments, tools):
    if arguments["role"] != "headline":
        raise ValueError("줄바꿈과 정렬은 제목에만 쓸 수 있어요")
    headline, first = headline_text(layout), " ".join(arguments["first_line"].split())
    if first:
        prefix, lead = first.split(), layout["typeset"].get("lead") or ""
        # 작은 머리말("퇴근 후,")이 있으면 사장님은 큰 제목만 보고 첫 줄을 말합니다(12/7 향초). 머리말은 두고 나눕니다.
        bodies = ([(lead, headline[len(lead):].strip())] if lead and headline.startswith(lead) else []) + [("", headline)]
        for kept, body in bodies:
            words = body.split()
            if words[:len(prefix)] == prefix:
                whole = prefix == words
                layout["typeset"] |= {"lead": kept, "punch": body, "break_after": None if whole else len(prefix),
                                      "lines": 1 if whole else 2}
                break
        else:
            raise ValueError("첫 줄은 제목의 앞부분 그대로여야 해요")
    if arguments["align"]:
        overrides(layout)["align"] = arguments["align"]
    return retext_in_place(stage, layout)


def color(stage, layout, arguments, tools):
    ImageColor.getrgb(arguments["color"])  # 잘못된 색 이름이면 여기서 멈춥니다
    colors = overrides(layout)["color"]
    if arguments["role"] == "all":
        colors.clear()
    colors[arguments["role"]] = arguments["color"]
    return retext(stage, layout)


def emphasis(stage, layout, arguments, tools):
    phrase = arguments["phrase"].strip()
    if phrase:
        if phrase not in headline_text(layout):
            raise ValueError(f"제목에 '{phrase}'가 없어요")
        ImageColor.getrgb(arguments["color"])
    overrides(layout)["emphasis"] = {"phrase": phrase, "color": arguments["color"]} if phrase else None
    return retext(stage, layout)


EDITS = {"text_rewrite": rewrite, "text_add_remove": add_remove, "text_font": font, "text_size": size,
         "text_layout": position, "text_break_align": break_align, "text_color": color, "text_emphasis": emphasis}
