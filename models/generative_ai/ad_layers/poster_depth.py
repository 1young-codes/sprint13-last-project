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
    for label, form, x, steps in (("touch", crop, x1, 1), ("wrap", resized, left, 2)):
        ink = np.asarray(form.getchannel("A")) > 127
        base = _contact_offset(ink, surface, x)
        if base is None:
            continue
        y = base + steps * _stroke_radius(ink)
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


def _proof(image, contact, line_height):
    left, top, right, bottom = contact
    box = (max(0, left-line_height), max(0, top-line_height),
           min(image.width, right+line_height), min(image.height, bottom+line_height))
    return image.crop(box)


def choose_cover(ai, plate, title, support, subject, placement, headline, rule, folder: Path, seed,
                 read_lettering, squeeze):
    """가림 없는 원안과 실물 크기 비교. 합성 후 무힌트 판독이 틀리면 원안을 유지합니다."""
    from ..photo_retouch.interpret import parse_json
    from .studio import phone_preview

    def compose(layer):
        text = Image.alpha_composite(layer, support)
        return Image.alpha_composite(plate.convert("RGBA"), text).convert("RGB")

    options = list(cover_options(title, subject, placement))
    if not options:
        return title, placement, {"pick": "base", "reason": "제목과 상품이 만나는 위치가 없음"}
    choices = {"base": compose(title)}
    proofs = []
    for label, layer, rect, contact in options:
        choices[label] = compose(layer)
        proofs.append(_proof(choices[label], contact, rect[3] - rect[1]))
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
        # 실제로 상품이 앞을 가린 합성본을 읽습니다. 원래 제목 정보는 판독자에게 주지 않습니다.
        seen = read_lettering(ai, choices[label].crop(rect), rule)
        record.update(proposed=label, lettering=seen)
        if not seen or squeeze("".join(seen)) != squeeze(headline):
            record["discarded"] = "가림 뒤 제목 판독 불일치"
            break
        record["pick"] = label
        result = {**placement, "depth_behind_applied": True, "placed_xyxy": list(rect),
                  "before_cover_xyxy": placement["placed_xyxy"], "contact_xyxy": list(contact)}
        return layer, result, record
    return title, placement, record
