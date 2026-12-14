"""상품의 실제 윤곽에 맞춰 활자와 판매 정보를 함께 배치하는 대안입니다."""

import hashlib
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageColor, ImageFilter, ImageChops

from .layers import to_float
from .poster_depth import _stroke_radius, share_margin, source_ink, title_sample


def _curve(profile, valid):
    """상품 표면의 작은 요철을 따로 따라가지 않도록 전체 기울기와 휨만 추정합니다."""
    x = np.flatnonzero(valid)
    if len(x) < 3:
        return None
    return np.polynomial.Polynomial.fit(x, profile[x], 2)


def _fit(crop, ink, surface, radius, *, cross):
    """상품의 꼭대기와 원래 제목의 아랫선을 대조해 두 곡선의 차이만 반영합니다."""
    h, w = surface.shape
    columns = np.nonzero(surface)[1]
    center = (columns.max() + columns.min() + 1) / 2
    cap = surface.argmax(axis=0)
    valid = surface.any(axis=0)
    body = _curve(cap, valid)
    bottom = ink.shape[0] - 1 - ink[::-1].argmax(axis=0)
    occupied = ink.any(axis=0)
    baseline = _curve(bottom, occupied)
    if body is None or baseline is None:
        return None
    # 좌우 가장자리에도 상단과 같은 호흡 여백을 남겨 끝 글자가 프레임에 붙지 않게 합니다.
    side_margin = max(radius * 2, round(np.sqrt(radius * crop.height)))
    available = int(min(w - side_margin * 2, max(crop.width, np.ptp(columns))))
    # 원본 활자 폭과 실제 피사체 폭에 맞춰 처음으로 화면에 들어가는 안을 만듭니다.
    for width in range(available, radius * 2, -radius):
        scale = width / crop.width
        space = np.sqrt(radius * crop.height) * scale
        margin = max(radius * 2, int(np.ceil(space)))
        if width + 2 * margin > w:
            continue
        left = max(margin, min(w - margin - width, round(center - width / 2)))
        xs = np.arange(width) + left
        u = (np.arange(width) + 0.5) / scale - 0.5
        profile = body(xs)
        old = baseline(u) * scale
        # 좌우 끝 자모가 세로로 잡아 늘어지지 않게 경사가 가파를수록 덜 휩니다.
        delta = profile - old
        steepness = np.max(np.abs(np.diff(delta)))
        shift = delta / (1 + np.ptp(profile) / crop.height + steepness)
        offset = shift - shift.min()
        height = int(np.ceil(offset.max() + scale * crop.height))
        if height > h:
            continue
        idx = np.clip(np.rint(u).astype(int), 0, crop.width-1)
        shared = valid[xs] & occupied[idx]
        if not shared.any():
            return None
        gap = cap[xs] - offset - bottom[idx] * scale
        pad = -radius * scale if cross else space
        top = int(np.floor(gap[shared].min() - pad))
        if top >= space and top + height <= h:
            return left, top, width, height, u, offset, old, scale
    return None


def _contour_title(crop, ink, surface, radius, *, cross=False, source=None):
    from scipy.ndimage import map_coordinates

    fit = _fit(crop, ink, surface, radius, cross=cross)
    if fit is None:
        return None
    left, top, width, height, u, offset, old, scale = fit
    yy, xx = np.mgrid[:height, :width]
    coords = [(yy - offset[xx] + 0.5) / scale - 0.5, u[xx]]
    # 곡선을 보간할 때 투명 가장자리에 검은 선이 끼지 않도록 미리 알파를 곱합니다.
    if scale > 1 and source is not None and source.width > crop.width:
        coords = [(x + 0.5) * original / small - 0.5
                  for x, original, small in zip(coords, source.size[::-1], crop.size[::-1])]
        crop = source
    pixels = np.asarray(crop.convert("RGBa"))
    channels = [map_coordinates(pixels[:, :, i], coords, order=1, mode="constant") for i in range(4)]
    layer = Image.fromarray(np.stack(channels, axis=2), "RGBa").convert("RGBA")
    new = Image.new("RGBA", surface.shape[::-1])
    new.alpha_composite(layer, (left, top))
    hit = (np.asarray(new.getchannel("A")) > 127) & surface
    if cross != bool(hit.any()):
        return None
    contact = Image.fromarray(hit).getbbox()
    if contact:
        mask = Image.fromarray(surface).convert("L").filter(ImageFilter.GaussianBlur(0.6))
        new.putalpha(ImageChops.multiply(new.getchannel("A"), ImageChops.invert(mask)))
    rows, cols = np.nonzero(np.asarray(new.getchannel("A")) > 127)
    if not rows.size:
        return None
    path = _curve(old + offset + top, np.ones(width, dtype=bool))
    if path is None:
        return None
    curve = path(np.arange(new.width) - left)
    curve += np.max(rows - curve[cols])
    info = {"placed_xyxy": list(new.getbbox()), "depth_behind_applied": bool(contact),
            "contact_xyxy": list(contact) if contact else None, "contour_scale": scale}
    return new, info, curve


def _extend(plate, surface, title, curve, radius, palette, direction):
    """제목에서 상품을 향하는 쪽의 글자 윤곽과 주조색을 따라갑니다."""
    from scipy.ndimage import distance_transform_edt

    pixels = np.asarray(plate.convert("RGB"), dtype=np.float32)
    pigment = np.array(ImageColor.getrgb(palette.get("vivid", palette["accent"])))
    alpha = np.asarray(title.getchannel("A")) > 127
    ink = np.median(np.asarray(title.convert("RGB"))[alpha], axis=0)
    rows, columns = np.ogrid[:plate.height, :plate.width]
    xs = np.nonzero(surface)[1]
    center = (xs.min() + xs.max()) / 2
    edge = np.abs(columns - center) / max(1, np.ptp(xs)/2)
    delta = direction * (rows - curve) - radius * 2
    width = radius * (2 + edge * 3)
    strength = np.clip(0.5 + delta, 0, 1) * np.clip(0.5 + width - delta, 0, 1)
    strength *= np.clip(edge - 0.15, 0, 1)
    strength *= np.clip(distance_transform_edt(~surface) / radius, 0, 1)
    wash = pixels * 0.10 + pigment * 0.64 + ink * 0.26
    return Image.fromarray(np.uint8(np.clip(np.rint(pixels + (wash-pixels) * strength[:, :, None]), 0, 255)))


def _flank_title(crop, ink, surface, radius, source):
    """옆의 빈자리로 옮길 때는 글줄의 크기를 지키면서 실제 획과 상품 사이에 여백을 남깁니다."""
    from scipy.ndimage import distance_transform_edt

    h, w = surface.shape
    cy = int(np.nonzero(surface)[0].mean())
    distance = distance_transform_edt(~surface)
    margin = np.sqrt(radius * crop.height)
    edges = []
    for side, shape in ((surface, ink), (surface[:, ::-1], ink[:, ::-1])):
        cap = np.where(side.any(axis=1), side.argmax(axis=1), w)
        ends = crop.width - shape[:, ::-1].argmax(axis=1)
        edges.append((cap, ends))
    occupied = ink.any(axis=1)
    # 좌우 중 더 넓게 열리는 쪽을 찾습니다. 제목의 세로 구간 안에 상품의 중심이 오게 합니다.
    for width in range(w, crop.width - 1, -radius):
        scale = width / crop.width
        height = round(crop.height * scale)
        gap = round(margin * scale)
        if min(w - width, h - height) < 2 * gap:
            continue
        tops = np.arange(max(gap, cy - height), min(h - gap - height, cy) + 1, radius)
        sample = ((np.arange(height) + 0.5) / scale).astype(int).clip(0, crop.height - 1)
        rows = np.flatnonzero(occupied[sample])
        if not tops.size or not rows.size:
            continue
        for right, (cap, ends) in enumerate(edges):
            room = (cap[tops[:, None] + rows] - np.rint(ends[sample[rows]] * scale)).min(axis=1)
            fits = np.flatnonzero(room >= 2 * gap)
            if not fits.size:
                continue
            index = fits[np.argmin(abs(tops[fits] + height / 2 - cy))]
            left = min(round(room[index] / 2), w - width - gap)
            if right:
                left = w - left - width
            base = source if source is not None and source.width > crop.width else crop
            layer = Image.new("RGBA", (w, h))
            layer.alpha_composite(base.resize((width, height), Image.Resampling.LANCZOS), (left, int(tops[index])))
            strokes = np.asarray(layer.getchannel("A")) > 127
            if strokes.any() and not (distance[strokes] < gap).any():
                return layer, {"placed_xyxy": list(layer.getbbox()), "contour_scale": scale,
                               "depth_behind_applied": False, "contact_xyxy": None}
    return None


def contour_options(plate, title, subject, placement, palette, *, source=None):
    if subject is None or not placement.get("placed_xyxy") or not palette.get("accent"):
        return
    mask = Image.fromarray(np.asarray(subject, dtype=bool)).resize(title.size, Image.Resampling.NEAREST)
    surface = np.asarray(mask)
    if not surface.any():
        return
    x1, y1, x2, y2 = placement["placed_xyxy"]
    below = (y1 + y2) / 2 > np.nonzero(surface)[0].mean()
    crop = title.crop((x1, y1, x2, y2))
    ink = np.asarray(crop.getchannel("A")) > 127
    if not ink.any():
        return
    radius = _stroke_radius(ink)
    # 가려진 글자를 다른 자리로 옮길 때 잘린 획 조각이 드러나지 않게 합니다.
    clipped = placement.get("depth_behind_applied") or placement.get("graphic_behind_applied")
    flank = None if clipped else _flank_title(crop, ink, surface, radius, source)
    if below:
        ink = ink[::-1]
        crop = crop.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        if source is not None:
            source = source.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    edge = surface[::-1] if below else surface
    for cross in (False, True):
        result = _contour_title(crop, ink, edge, radius, cross=cross, source=source)
        if result:
            lettering, info, curve = result
            if below:
                lettering = lettering.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
                info["placed_xyxy"] = list(lettering.getbbox())
                if info["contact_xyxy"]:
                    a, b, c, d = info["contact_xyxy"]
                    info["contact_xyxy"] = [a, plate.height - d, c, plate.height - b]
                curve = plate.height - 1 - curve
            if cross:
                yield "cross", plate, lettering, info
            else:
                opened = share_margin(lettering, surface, info, "top" if below else "bottom")
                if opened:
                    lettering, info = opened
                    curve += info["margin_offset"][1]
                yield "follow", plate, lettering, info
                surface_plate = _extend(plate, surface, lettering, curve, radius, palette, -1 if below else 1)
                if surface_plate.tobytes() != plate.tobytes():
                    yield "sweep", surface_plate, lettering, info
    if flank:
        yield "side", plate, flank[0], flank[1]


def _comparison_order(previews):
    """어느 쪽이 원안인지 알려 주지 않고 같은 시안에서는 재현 가능한 순서로 섞습니다."""
    order = list(previews)
    digest = hashlib.sha256(previews["base"].tobytes()).digest()
    random.Random(digest).shuffle(order)
    return order


def choose_contour(ai, plate, title, subject, placement, concept, texts, rule, previous, review,
                   folder: Path, seed, *, plan, draw, read, normalize, raw_alpha=None, reink=None):
    """원안과 연결성이 개선된 조판을 비교합니다. 판독과 전체 재검수 이전에는 채택하지 않습니다."""
    from ..photo_retouch.interpret import parse_json
    from .studio import phone_preview
    from .poster_layout import sales_context

    palette = concept.get("product_palette") or {}
    source = source_ink(raw_alpha, placement)
    options = list(contour_options(plate, title, subject, placement, palette, source=source))
    record = {"pick": "base", "files": {}}
    if not options:
        record["reason"] = "제목과 상품의 윤곽을 맞출 자리 없음"
        return None, record
    request = rule["contour_layout_prompt"] + review["observation"]
    sales = {}
    choices = {"base": previous}
    for i, (name, scene, layer, info) in enumerate(options):
        if reink:
            layer, info["inks"] = reink(scene, layer, placement.get("inks"))
            options[i] = name, scene, layer, info
        # 측면으로 옮긴 제목에는 위아래 시안의 판매 정보가 맞지 않아, 실제 위치에서 다시 조판합니다.
        group = "side" if name == "side" else "curve"
        if group not in sales:
            layout = request if group == "side" else request + "\n" + review.get("fix", "")
            context = sales_context(concept, layer, layout)
            if info.get("inks"):
                context["planned_inks"] = info["inks"]
            fixed = Image.alpha_composite(scene.convert("RGBA"), layer).convert("RGB")
            proposed = plan(ai, fixed, context, texts, rule, previous=previous)
            labels = [b for b in proposed if b["role"] in ("price", "product") and not b.get("fallback")]
            complete = len(labels) == 2 and {b["role"] for b in labels} == {"price", "product"}
            sales[group] = draw(labels) if complete else None
        if sales[group] is None:
            continue
        boxes, support, masks = sales[group]
        record["side_boxes" if group == "side" else "support_boxes"] = boxes
        actual = Image.alpha_composite(layer, support)
        choices[name] = Image.alpha_composite(scene.convert("RGBA"), actual).convert("RGB")
    if len(choices) == 1:
        record["reason"] = "새 조판에서 판매 정보를 받지 못함"
        return None, record
    previews = {}
    for name, image in choices.items():
        preview = phone_preview([image])
        file = f"contour_s{seed}_{name}.png"
        preview.save(folder / file)
        record["files"][name] = file
        previews[name] = preview
    order = _comparison_order(previews)
    record["order"] = order

    def compare(step, names, prompt, *, tie=False):
        try:
            result = parse_json(ai.ask(step, [to_float(previews[name]) for name in names],
                                       prompt, model=rule["check_model"]))
        except ValueError:
            return None
        if (not isinstance(result, dict) or type(result.get("pick")) is not int
                or not (0 if tie else 1) <= result["pick"] <= len(names)
                or type(result.get("usable")) is not bool
                or not all(isinstance(result.get(k), str) and result[k].strip()
                           for k in ("reason", "relationship", "concern"))):
            return None
        return {k: result[k] for k in ("pick", "usable", "relationship", "concern", "reason")}

    result = compare("poster_contour", order, rule["contour_compare_prompt"])
    if not result:
        record["reason"] = "시안 비교 근거가 불명확함"
        return None, record
    preferred = order[result["pick"] - 1]
    # 같은 글줄과 판매 정보를 둔 채, 맞닿는 부분의 여백을 분리해서 비교합니다.
    pair = [name for name in order if name in ("follow", "cross")]
    if not result["usable"] and preferred in pair and len(pair) == 2:
        prompt = rule["contour_contact_prompt"].replace("{concern}", result["concern"])
        check = compare("poster_contact", pair, prompt, tie=True)
        record["contact_check"] = {"first": result, "order": pair, "decision": check}
        if check and check["pick"] and check["usable"]:
            preferred = pair[check["pick"] - 1]
            result = check
    record.update(preferred=preferred, usable=result["usable"], relationship=result["relationship"],
                  concern=result["concern"], reason=result["reason"])
    for name, scene, layer, info in options:
        if preferred != name:
            continue
        boxes, support, masks = sales["side" if name == "side" else "curve"]
        sample = title_sample(choices[name], support, info["placed_xyxy"], info["contact_xyxy"])
        seen = read(ai, sample, rule)
        record.update(proposed=name, lettering=seen)
        if not seen or normalize("".join(seen)) != normalize(texts[0]):
            record["discarded"] = "새로 배치한 제목 판독 불일치"
            break
        record.update(pick=name, previous_placement=placement)
        updated = {**placement, **info, "graphic_behind_applied": False}
        updated.pop("actual_placed_contrast_gap", None)
        if updated.get("scale"):
            updated["scale"] *= info["contour_scale"]
        return (scene, layer, updated, boxes, support, masks), record
    return None, record
