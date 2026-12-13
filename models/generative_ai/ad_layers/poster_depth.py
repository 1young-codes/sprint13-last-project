"""완성된 제목을 상품 윤곽에 걸쳐 보는 비교안. 실제 획과 합성본을 보고 선택합니다."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageFilter

from .layers import to_float


def _stroke_radius(ink):
    """제목 자체에서 획의 굵기를 읽어 접점을 찾는 단위로만 씁니다."""
    from scipy.ndimage import distance_transform_edt, maximum_filter

    distance = distance_transform_edt(np.pad(ink, 1))[1:-1, 1:-1]
    ridge = ink & (distance == maximum_filter(distance, 3))
    return max(1, round(float(np.median(distance[ridge]))))


def _contact_offset(ink, surface, left):
    """열마다 가장 아래의 획과 가장 위의 상품이 만나는 첫 위치를 찾습니다."""
    columns = surface[:, left:left + ink.shape[1]]
    shared = columns.any(axis=0) & ink.any(axis=0)
    if not shared.any():
        return None
    top = columns[:, shared].argmax(axis=0)
    bottom = ink.shape[0] - 1 - ink[::-1, shared].argmax(axis=0)
    return int((top - bottom).min())


def share_margin(title, surface, placement, edge):
    """분리된 글줄을 바깥 여백 쪽으로 옮기는 대안을 만듭니다. 의도한 겹침은 유지합니다."""
    if any(placement.get(k) for k in ("depth_behind_applied", "graphic_behind_applied", "contact_xyxy")):
        return None
    ink = np.asarray(title.getchannel("A")) > 127
    horizontal = edge in ("left", "right")
    reverse = edge in ("left", "top")
    if horizontal:
        ink, surface = ink.T, surface.T
    if reverse:
        ink, surface = ink[::-1], surface[::-1]
    if not ink.any() or not surface.any():
        return None
    start = int(ink.any(axis=1).argmax())
    contact = _contact_offset(ink, surface, 0)
    if contact is None or contact <= 0:
        return None
    shift = (start - contact) // 2
    if shift <= 0:
        return None
    distance = shift if reverse else -shift
    offset = (distance, 0) if horizontal else (0, distance)
    moved = Image.new("RGBA", title.size)
    moved.paste(title, offset)
    if not moved.getbbox() or moved.crop(moved.getbbox()).size != title.crop(title.getbbox()).size:
        return None
    return moved, {**placement, "placed_xyxy": list(moved.getbbox()), "margin_offset": list(offset)}


def _fit_gap(ink, surface, x, y, radius):
    """가까운 글자 사이의 빈 곳을 찾아 사진의 돌출부가 자연스럽게 드나들 여지를 줍니다."""
    width = surface.shape[1]
    top = surface.argmax(axis=0)
    actual = surface.any(axis=0)
    bottom = ink.shape[0] - 1 - ink[::-1].argmax(axis=0)
    strokes = ink.any(axis=0)
    # 높이가 모두 같은 막대나 평면은 끼워 볼 틈이 없습니다.
    if not strokes.any() or not actual.any() or np.ptp(top[actual]) == 0:
        return None
    spans = np.flatnonzero(strokes)
    candidates = []
    margin = max(0, min(x, width - x - len(bottom), radius))
    for left in range(margin, width - len(bottom) - margin + 1):
        shared = actual[left + spans]
        if not shared.any():
            continue
        used = spans[shared]
        edge = top[left + used]
        anchor = int((edge - bottom[used]).min())
        target = anchor + max(1, radius // 2)
        if target < 0 or target + ink.shape[0] > surface.shape[0]:
            continue
        # 글자 양옆의 획을 보존하면서 윤곽이 가장 깊이 들어갈 곳을 후보로 냅니다.
        start, end = left + spans[0], left + spans[-1] + 1
        cap = top[start:end][actual[start:end]].min()
        nesting = target + bottom.max() - cap
        crest = np.flatnonzero(actual[start:end] & (top[start:end] == cap))
        inset = min(crest[0], end - start - 1 - crest[-1])
        if inset <= 0:
            continue
        fit = min(nesting, inset) - abs(left - x) * radius / ink.shape[0]
        candidates.append((fit, -abs(target - y), left, target))
    if not candidates:
        return None
    _, _, left, target = max(candidates)
    return left, target


def _flourish(title, crop, x1, y1, radius, surface, foreground):
    """제목 마지막 획 옆에서 상품 뒤로 이어지는 붓선을 그립니다."""
    from PIL import ImageDraw

    ink = np.asarray(crop)[:, :, 3] > 127
    rows, cols = np.nonzero(ink)
    low = rows > (rows.min() + rows.max()) / 2
    if not low.any():
        return None
    x, y = cols[low], rows[low]
    colours, counts = np.unique(np.asarray(crop)[y, x, :3], axis=0, return_counts=True)
    pigment = tuple(int(v) for v in colours[counts.argmax()])
    lower = y1 + y.max() + radius
    sx, ex = x1 + x.min(), x1 + x.max()
    shared = surface[:, sx:ex]
    if ex <= sx or lower >= title.height or not shared.any():
        return None
    # 글줄 양 끝의 기울기와 상품 윤곽에 맞춰 곡선을 잡습니다.
    first, last = np.quantile(x, (0.2, 0.8))
    ya = y1 + y[x <= first].max() + radius * 2
    yb = y1 + y[x >= last].max() + radius * 2
    span = ex - sx
    contour = shared[:, shared.any(axis=0)].argmax(axis=0)
    if np.ptp(contour) == 0:
        return None
    peak = contour.min()
    y_to = min(title.height - radius, max(lower, peak) + 0.5 * (y.max() - y.min()))
    t = np.linspace(0, 1, 200)
    xs = sx + t * span
    ys = ya * (1 - t) + yb * t + 4 * (y_to - (ya + yb) / 2) * t * (1 - t)
    thickness = radius * (1.5 - t) * np.power(np.sin(np.pi * t), 0.5)
    border = np.column_stack((np.r_[xs, xs[::-1]], np.r_[ys - thickness, (ys + thickness)[::-1]]))
    stroke = Image.new("L", (title.width * 3, title.height * 3))
    ImageDraw.Draw(stroke).polygon(np.rint(border * 3).astype(int).ravel().tolist(), fill=255)
    stroke = stroke.resize(title.size, Image.Resampling.LANCZOS)
    hidden = ImageChops.multiply(stroke, foreground).getbbox()
    if not hidden or not (surface & (np.asarray(stroke) > 127)).any():
        return None
    visible = ImageChops.multiply(stroke, ImageChops.invert(foreground))
    touched = (np.asarray(visible) > 0) & (np.asarray(title.getchannel("A")) > 0)
    if not visible.getbbox() or touched.any():
        return None
    brush = Image.new("RGBA", title.size, pigment)
    brush.putalpha(visible)
    # 투명 영역의 원본 RGB까지 보존합니다. 독립된 붓선만 추가합니다.
    result = title.copy()
    result.paste(brush, (0, 0), visible.point(lambda value: 255 if value else 0))
    return result, hidden


def cover_options(title, subject, placement):
    """원래 비례를 유지하고, 실제 상품의 가장자리가 제목 앞에 오는 배치를 제안합니다."""
    if subject is None or not placement.get("placed_xyxy"):
        return
    width, height = title.size
    mask = Image.fromarray(np.asarray(subject, dtype=bool)).resize(title.size, Image.Resampling.NEAREST)
    surface = np.asarray(mask)
    if not surface.any():
        return
    x1, y1, x2, y2 = placement["placed_xyxy"]
    crop = title.crop((x1, y1, x2, y2))
    original = np.asarray(crop.getchannel("A")) > 127
    if not original.any():
        return
    contact = _contact_offset(original, surface, x1)
    if contact is None:
        return
    # 좌우 여백, 피사체와의 거리에서 확장할 공간을 계산합니다.
    radius = _stroke_radius(original)
    space = max(0, contact - y1)
    max_width = width - 2 * max(radius, min(x1, width - x2) // 2)
    target_width = min(max_width, round(crop.width * (1 + space / crop.height)))
    resized = crop
    left = x1
    if target_width > crop.width:
        resized = crop.resize((target_width, round(crop.height * target_width / crop.width)),
                              Image.Resampling.LANCZOS)
        left = max(radius, min(width - target_width - radius, (x1 + x2 - target_width) // 2))
    foreground = mask.convert("L").filter(ImageFilter.GaussianBlur(0.6))
    produced = set()
    alternatives = [("touch", crop, x1, 1), ("wrap", resized, left, 2)]
    gap = _fit_gap(original, surface, x1, y1, radius)
    if gap:
        alternatives.append(("tuck", crop, gap[0], None))
    for label, form, x, steps in alternatives:
        ink = np.asarray(form.getchannel("A")) > 127
        base = _contact_offset(ink, surface, x)
        if base is None:
            continue
        y = gap[1] if label == "tuck" else base + steps * _stroke_radius(ink)
        rect = (x, y, x + form.width, y + form.height)
        if y < 0 or rect[3] > height or rect in produced:
            continue
        produced.add(rect)
        flat = Image.new("RGBA", title.size)
        flat.alpha_composite(form, (x, y))
        alpha = flat.getchannel("A")
        visible = ImageChops.multiply(alpha, ImageChops.invert(foreground))
        hidden = ImageChops.subtract(alpha, visible).getbbox()
        if not hidden or not visible.getbbox():
            continue
        flat.putalpha(visible)
        yield label, flat, rect, hidden

    # 받침을 보존하면서 추가 획만 피사체 뒤로 넘기는 안도 따로 두고 구별해 기록합니다.
    flourish = _flourish(title, crop, x1, y1, radius, surface, foreground)
    if flourish:
        yield "swash", flourish[0], (x1, y1, x2, y2), flourish[1]


def _field_edge(plate, title, surface, radius):
    """피사체 마스크에 잡히지 않는 받침과 소품을 포함한 바탕의 경계도 조판 기준으로 제안합니다."""
    pixels = np.asarray(plate.convert("RGB").filter(ImageFilter.GaussianBlur(radius)), dtype=np.float32)
    behind = (np.asarray(title.getchannel("A")) > 127) & ~surface
    if not behind.any():
        return surface
    reference = np.median(pixels[behind], axis=0)
    distance = np.linalg.norm(pixels - reference, axis=2)
    values = Image.fromarray(np.uint8(np.rint(distance / np.sqrt(3))))
    tone = np.asarray(values.quantize(colors=2).convert("L"))
    return surface | (tone > np.median(tone[behind]))


def source_ink(raw_alpha, placement):
    """작게 배치한 단색 제목을 키울 때 처음 판독한 크기의 획을 복원합니다."""
    inks = placement.get("inks") or []
    if raw_alpha is None or len(inks) != 1 or not placement.get("source_crop_xyxy"):
        return None
    alpha = raw_alpha.getchannel("A").crop(placement["source_crop_xyxy"])
    source = Image.new("RGBA", alpha.size, inks[0])
    source.putalpha(alpha)
    return source


def spread_options(title, support, subject, placement, plate=None, *, opposite=False, source=None):
    """상품 윤곽과 주변 여백에 맞춰 제목을 키우거나 간격을 벌린 후보를 만듭니다."""
    from scipy.ndimage import distance_transform_edt

    if subject is None or not placement.get("placed_xyxy"):
        return
    mask = Image.fromarray(np.asarray(subject, dtype=bool)).resize(title.size, Image.Resampling.NEAREST)
    surface = np.asarray(mask)
    if not surface.any():
        return
    x1, y1, x2, y2 = placement["placed_xyxy"]
    cy, cx = (float(axis.mean()) for axis in np.nonzero(surface))
    centered = x1 <= cx <= x2
    crop = title.crop((x1, y1, x2, y2))
    ink = np.asarray(crop.getchannel("A")) > 127
    if not ink.any():
        return
    width, height = title.size
    left = x2 < cx
    above = (y1 + y2 < 2 * cy) != opposite
    radius = _stroke_radius(ink)
    outer = min(x1, width - x2) if centered else (x1 if left else width - x2)
    margin = max(radius, min(outer, (width * crop.height // crop.width if opposite else crop.height) // 2))
    sample_ink = source if source is not None and source.width > crop.width else crop

    def anchor(w):
        if centered:
            return max(margin, min(width - w - margin, (x1 + x2 - w) // 2))
        return margin if left else width - margin - w

    lettering = ink if above else ink[::-1]
    occupied = np.asarray(support.getchannel("A")) > 0
    clearance = distance_transform_edt(~occupied) if occupied.any() else None
    # 실제 활자 아랫선과 피사체 윗선을 비교해 확대 가능한 폭을 먼저 탐색합니다.
    lower = crop.height - 1 - lettering[::-1].argmax(axis=0)
    columns = lettering.any(axis=0)
    spacing = np.sqrt(radius * crop.height)
    treatments = (("across", spacing), ("outer", spacing)) if opposite else (("spread", spacing), ("weave", -radius))
    enlarged = None
    for name, clearance_px in treatments:
        field = surface
        # 반대편으로 옮긴 글자가 받침에 걸리면 그 자리에 보이는 바탕으로도 한 번 맞춰 봅니다.
        if name == "outer":
            if plate is None or enlarged is None:
                continue
            field = _field_edge(plate, enlarged, surface, radius)
            if not (field & (np.asarray(enlarged.getchannel("A")) > 127)).any():
                continue
        front = field if above else field[::-1]
        distance = distance_transform_edt(~front) if clearance_px > 0 else None
        last_pad = None
        for w in range(width - margin * 2, crop.width, -radius):
            scale = w / crop.width
            h = round(crop.height * scale)
            if h + margin > height:
                continue
            x = anchor(w)
            sample = ((np.arange(w) + 0.5) / scale).astype(int)
            pad = round(scale * clearance_px)
            if pad != last_pad:
                # 옆으로 가까이 온 획도 띄웁니다. 의도적으로 뒤에 거는 후보는 원래 윤곽을 씁니다.
                boundary = front if distance is None else distance <= pad
                limits = boundary.argmax(axis=0)
                valid = boundary.any(axis=0)
                last_pad = pad
            shared = valid[x:x+w] & columns[sample]
            if not shared.any():
                continue
            gap = limits[x:x+w] - lower[sample] * scale
            if gap[shared].min() - min(pad, 0) < margin:
                continue
            form = sample_ink.resize((w, h), Image.Resampling.LANCZOS)
            mark = np.asarray(form.getchannel("A")) > 127
            bound = _contact_offset(mark if above else mark[::-1], boundary, x)
            if bound is None:
                continue
            offset = bound - (1 if pad > 0 else pad)
            y = offset if above else height - offset - h
            if min(y, height - y - h) < margin:
                continue
            # 확대안은 기존 판매 정보와 주 획 하나가 들어갈 간격을 두고 그립니다.
            if clearance is not None and np.any(clearance[y:y+h, x:x+w][mark] < 2 * radius * scale):
                continue
            hit = mark & field[y:y+h, x:x+w]
            if (name == "weave") != bool(hit.any()):
                continue
            contact = None
            if hit.any():
                a, b, c, d = Image.fromarray(hit).getbbox()
                contact = (x+a, y+b, x+c, y+d)
                alpha = mask.crop((x, y, x+w, y+h)).convert("L").filter(ImageFilter.GaussianBlur(0.6))
                form.putalpha(ImageChops.multiply(form.getchannel("A"), ImageChops.invert(alpha)))
            layer = Image.new("RGBA", title.size)
            layer.alpha_composite(form, (x, y))
            enlarged = layer
            yield name, layer, (x, y, x+w, y+h), contact
            break

    if opposite or plate is None:
        return
    # 용기나 받침이 마스크 밖에 있으면 제목 뒤의 바탕을 기준으로 원래 행 위치에서도 키워 봅니다.
    edge = _field_edge(plate, title, surface, radius)
    room = distance_transform_edt(~edge)
    if clearance is not None:
        np.minimum(room, clearance, out=room)
    iy, ix = np.nonzero(ink)
    space = room[y1:y2, x1:x2]
    can_reduce = (space.shape == ink.shape and space[ink].min() < spacing
                  and not any(placement.get(k) for k in ("contact_xyxy", "depth_behind_applied", "graphic_behind_applied")))
    for w in range(width - 2 * margin, radius if can_reduce else crop.width, -radius):
        scale = w / crop.width
        h = round(crop.height * scale)
        if h < 1 or w == crop.width:
            continue
        if w < crop.width:
            # 폭을 줄일 때는 바깥쪽을 잡아 두어 상품 쪽에 여백을 내고, 의도된 가림은 그대로 둡니다.
            x = {"left": x1, "right": x2 - w}.get(placement.get("align"), (x1 + x2 - w) // 2)
            y = y1 if above else y2 - h
        else:
            if h > height - 2 * margin:
                continue
            x = anchor(w)
            y = max(margin, min(height - margin - h, (y1 + y2 - h) // 2))
        ys = y + ((iy + 0.5) * h / crop.height).astype(int)
        xs = x + ((ix + 0.5) * scale).astype(int)
        if room[ys, xs].min() < spacing * scale:
            continue
        layer = Image.new("RGBA", title.size)
        layer.alpha_composite(sample_ink.resize((w, h), Image.Resampling.LANCZOS), (x, y))
        yield "field", layer, (x, y, x+w, y+h), None
        break


def _proof(image, contact, line_height):
    left, top, right, bottom = contact
    box = (max(0, left-line_height), max(0, top-line_height),
           min(image.width, right+line_height), min(image.height, bottom+line_height))
    return image.crop(box)


def title_sample(image, support, rect, contact):
    """가린 제목은 접점을 그대로 보고, 나머지는 판매 글씨가 끼지 않는 배경까지 읽습니다."""
    margin = 0 if contact else max(1, (rect[3] - rect[1]) // 4)
    while margin and _proof(support, rect, margin).getbbox():
        margin //= 2
    return _proof(image, rect, margin)


def choose_cover(ai, plate, title, support, subject, placement, headline, rule, folder: Path, seed,
                 read_lettering, squeeze, *, layered=True, raw_alpha=None, reread=None, reink=None):
    """가림 없는 원안과 실물 크기 비교. 합성 후 무힌트 판독이 틀리면 원안을 유지합니다."""
    from ..photo_retouch.interpret import parse_json
    from .studio import phone_preview

    def compose(layer):
        text = Image.alpha_composite(layer, support)
        return Image.alpha_composite(plate.convert("RGBA"), text).convert("RGB")

    options = list(cover_options(title, subject, placement)) if layered else []
    source = source_ink(raw_alpha, placement)
    options.extend(spread_options(title, support, subject, placement, plate, source=source))
    options.extend(spread_options(title, support, subject, placement, plate, opposite=True, source=source))
    if not options:
        return title, placement, {"pick": "base", "reason": "제목과 상품이 만나는 위치가 없음"}
    choices = {"base": compose(title)}
    prior = placement["placed_xyxy"]
    proofs = [_proof(choices["base"], placement.get("contact_xyxy") or prior, prior[3] - prior[1])]
    inks = {}
    for i, (label, layer, rect, contact) in enumerate(options):
        if reink:
            layer, inks[label] = reink(plate, layer, placement.get("inks"))
            options[i] = label, layer, rect, contact
        choices[label] = compose(layer)
        proofs.append(_proof(choices[label], contact or rect, rect[3] - rect[1]))
    record = {"pick": "base", "files": {}}
    for label, poster in choices.items():
        name = f"cover_s{seed}_{label}.png"
        poster.save(folder / name)
        record["files"][label] = name
    phones = [phone_preview([image]) for image in choices.values()]
    prompt = rule["cover_prompt"] + ", ".join(choices)
    try:
        verdict = parse_json(ai.ask("poster_cover", [to_float(im) for im in phones + proofs],
                                    prompt, model=rule["check_model"]))
    except ValueError:
        verdict = {}
    if not isinstance(verdict, dict) or not isinstance(verdict.get("reason"), str) or not verdict["reason"].strip():
        record["reason"] = "비교 근거를 확인하지 못함"
        return title, placement, record
    record["reason"] = verdict["reason"]
    for label, layer, rect, contact in options:
        if verdict.get("pick") != label:
            continue
        sample = title_sample(choices[label], support, rect, contact)
        seen = read_lettering(ai, sample, rule)
        record.update(proposed=label, lettering=seen)
        if reread and not contact and seen and squeeze("".join(seen)) != squeeze(headline):
            seen = reread(ai, choices[label], layer, [headline], rule, seen, record, "cover")
            if seen:
                record["lettering"] = seen
        if not seen or squeeze("".join(seen)) != squeeze(headline):
            record["discarded"] = "가림 뒤 제목 판독 불일치" if contact else "재배치한 제목 판독 불일치"
            if not contact and seen and not reread:
                record["unmasked_mismatch"] = True
            break
        record["pick"] = label
        record["mode"] = {"swash": "flourish", "spread": "open", "field": "open", "across": "open",
                          "outer": "open"}.get(label, "lettering")
        result = {**placement, "depth_behind_applied": record["mode"] == "lettering",
                  "graphic_behind_applied": label == "swash", "placed_xyxy": list(rect),
                  "before_cover_xyxy": prior, "contact_xyxy": list(contact) if contact else None}
        if inks.get(label):
            result["inks"] = inks[label]
        if result.get("scale"):
            result["scale"] *= (rect[2] - rect[0]) / (prior[2] - prior[0])
        return layer, result, record
    return title, placement, record
