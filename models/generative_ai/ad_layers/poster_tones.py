"""상품색으로 조정한 활자와 배경 조명을 합성 화면에서 비교합니다."""

import numpy as np
from PIL import Image, ImageColor

from .layers import to_float


def _colour(hex_value):
    return np.array(ImageColor.getrgb(hex_value), dtype=np.float32)


def _light_field(plate, subject, ink, wash):
    """제목에서 상품 중심으로 감쇠하는 면 조명입니다. 상품 픽셀은 건드리지 않습니다."""
    if not subject.any():
        return plate
    center = np.array(np.nonzero(subject)).mean(axis=1)
    origin = np.array(np.nonzero(ink)).mean(axis=1)
    axis = center - origin
    span = float(axis @ axis)
    if not span:
        return plate
    y, x = np.ogrid[:plate.height, :plate.width]
    along = ((y-origin[0])*axis[0] + (x-origin[1])*axis[1]) / span
    amount = np.clip(1 - along, 0, 1).astype(np.float32)
    amount = amount * amount * (3 - 2 * amount)
    amount[subject] = 0
    rgb = np.asarray(plate, dtype=np.float32)
    adjusted = rgb + (wash - rgb) * amount[:, :, None]
    return Image.fromarray(np.uint8(np.clip(np.rint(adjusted), 0, 255)))


def ink_groups(opacity, colours, inks):
    # 축소 과정에서 생긴 가장자리 중간색은 원래 안료에 묶되 알파는 유지합니다.
    ys, xs = np.nonzero(opacity)
    samples = colours[ys, xs].astype(np.float32)
    solid = opacity[ys, xs] > 127
    swatches = np.stack([_colour(v) for v in inks])
    group = np.argmin(((samples[:, None] - swatches) ** 2).sum(axis=2), axis=1)
    return ys, xs, solid, swatches, group


def tone_options(plate, title, subject, palette):
    """한글의 자형과 상품은 고정하고, 현재 색·상품 안료의 명암·배경광을 비교합니다."""
    yield "base", plate, title
    if subject is None or not {"ink", "paper"}.issubset(palette):
        return
    opacity = np.asarray(title.getchannel("A"))
    ink = opacity > 127
    mask = Image.fromarray(np.asarray(subject, dtype=bool)).resize(plate.size, Image.Resampling.NEAREST)
    surface = np.asarray(mask)
    if not ink.any() or not surface.any():
        return
    light, dark = _colour(palette["paper"]), _colour(palette["ink"])
    colours = np.asarray(title.convert("RGB"))
    adjusted = np.array(title)
    luminance = np.asarray(plate.convert("L"))
    # 원래 획의 안료와 상품색에서 가져온 명암을 섞어 색상의 관계를 보존합니다.
    weights = np.array([0.299, 0.587, 0.114])
    pixels = colours[ink]
    background = luminance[ink]
    ys, xs, solid, swatches, group = ink_groups(opacity, colours, dict.fromkeys(palette.values()))
    for idx in np.unique(group[solid]):
        colour = swatches[idx]
        line = group[solid] == idx
        luminance_here = np.median(background[line])
        target = max((light, dark), key=lambda c: abs(c @ weights - luminance_here))
        original = colour @ weights
        # 밝고 어두운 방향이 반대일 때 중간색을 섞으면 획이 바탕색에 묻힙니다.
        goal = target @ weights - luminance_here
        distance = (original - luminance_here) * np.sign(goal)
        blend = np.clip(1 - distance / max(1, abs(goal)), 0, 1)
        chosen = colour + blend * (target - colour)
        selected = group == idx
        if blend:
            adjusted[ys[selected], xs[selected], :3] = np.uint8(np.rint(chosen))
    if not np.array_equal(adjusted[:, :, :3], colours):
        yield "pigment", plate, Image.fromarray(adjusted)
    # 역광·측광 연출은 상품에서 얻은 명암으로만 제안합니다.
    gap = pixels @ weights - background
    target = dark if np.median(gap) >= 0 else light
    available = np.abs(pixels @ weights - target @ weights)
    blend = np.clip(1 - np.abs(gap) / np.maximum(1, available), 0, 1)
    strength = float(np.median(blend))
    if strength:
        rgb = np.asarray(plate, dtype=np.float32)
        wash = rgb + strength * (target - rgb)
        lit = _light_field(plate, surface, ink, wash)
        if lit.tobytes() != plate.tobytes():
            yield "light", lit, title


def choose_tones(ai, plate, title, support, subject, palette, rule, folder, seed):
    """다른 배색을 실제로 합성해 비교하고, 근거가 없으면 원안을 본 검수로 넘깁니다."""
    from ..photo_retouch.interpret import parse_json
    from .studio import phone_preview

    options = {label: (scene, lettering) for label, scene, lettering in
               tone_options(plate, title, subject, palette)}
    record = {"pick": "base", "files": {}}
    if len(options) == 1:
        return plate, title, record
    phones = []
    for label, (scene, lettering) in options.items():
        text = Image.alpha_composite(lettering, support)
        poster = Image.alpha_composite(scene.convert("RGBA"), text).convert("RGB")
        preview = phone_preview([poster])
        name = f"tone_s{seed}_{label}.png"
        preview.save(folder / name)
        record["files"][label] = name
        phones.append(preview)
    mono = [im.convert("L").convert("RGB") for im in phones]
    try:
        verdict = parse_json(ai.ask("poster_tones", [to_float(image) for image in phones + mono],
                                    rule["tone_prompt"] + ", ".join(options), model=rule["check_model"]))
    except ValueError:
        verdict = {}
    if (isinstance(verdict, dict) and isinstance(verdict.get("pick"), str)
            and verdict["pick"] in options and isinstance(verdict.get("reason"), str)
            and verdict["reason"].strip()):
        record.update(pick=verdict["pick"], reason=verdict["reason"])
    else:
        record["reason"] = "배색 비교 응답이 불명확해 원안 검수"
    chosen_plate, chosen_title = options[record["pick"]]
    return chosen_plate, chosen_title, record


def sales_lighting(plate, support, masks, boxes, subject, palette):
    """보조 문구의 뒤쪽 면만 조정합니다. 서로 다른 방향의 문구를 한 영역으로 묶지 않습니다."""
    if subject is None:
        return plate
    from scipy.ndimage import distance_transform_edt

    surface = np.asarray(Image.fromarray(np.asarray(subject, dtype=bool)).resize(plate.size, Image.Resampling.NEAREST))
    if not surface.any():
        return plate
    rgb = np.asarray(plate, dtype=np.float32)
    values = np.asarray(plate.convert("L"))
    actual = np.asarray(support.convert("L"))
    alpha = np.asarray(support.getchannel("A"))
    center = np.array(np.nonzero(surface)).mean(axis=1)
    weight = np.zeros(surface.shape, dtype=np.float32)
    change = np.zeros_like(rgb)
    edge = None
    for item, mask in zip(boxes, masks):
        if item.get("badge") in ("ribbon", "pill", "circle"):
            continue
        ink = np.asarray(mask, dtype=bool) & (alpha > 127)
        if not ink.any():
            continue
        y, x = np.nonzero(ink)
        origin = np.array([y.mean(), x.mean()])
        axis = center - origin
        length = np.linalg.norm(axis)
        if not length:
            continue
        width = min(np.ptp(x) + 1, np.ptp(y) + 1)
        # 가까운 면을 같은 재질의 그늘/빛으로 연결하고 피사체 주위에서 부드럽게 감쇠합니다.
        rows, columns = np.ogrid[:plate.height, :plate.width]
        along = ((rows-origin[0])*axis[0] + (columns-origin[1])*axis[1]) / length
        distance = np.clip(1 - along / length, 0, 1)
        field = distance * distance * (3 - 2 * distance)
        if edge is None:
            edge = distance_transform_edt(~surface)
        field *= np.minimum(1, edge / width)
        ink_tone = float(np.median(actual[ink]))
        opposite = _colour(palette["paper"] if ink_tone < np.median(values[ink]) else palette["ink"])
        field *= np.clip(1 - abs(ink_tone - np.median(values[ink])) / 255, 0, 1)
        greater = field > weight
        change[greater] = opposite - rgb[greater]
        weight[greater] = field[greater]
    if not weight.any():
        return plate
    return Image.fromarray(np.uint8(np.rint(rgb + weight[:, :, None] * change)))


def choose_sales_surface(ai, plate, title, support, masks, boxes, subject, palette, rule, folder, stem):
    from ..photo_retouch.interpret import parse_json
    from .studio import phone_preview

    alternative = sales_lighting(plate, support, masks, boxes, subject, palette)
    if alternative is plate or alternative.tobytes() == plate.tobytes():
        return plate, None
    layers = Image.alpha_composite(title, support)
    proposals = [plate, alternative]
    posters = [Image.alpha_composite(im.convert("RGBA"), layers).convert("RGB") for im in proposals]
    previews = [phone_preview([poster]) for poster in posters]
    # 바탕과 글자를 같은 위치에서 보게 하여 밑줄과 배경 무늬를 구분할 수 있게 합니다.
    for mask in masks:
        bounds = Image.fromarray(mask).getbbox()
        if bounds:
            x1, y1, x2, y2 = bounds
            pad = min(x2-x1, y2-y1) // 2
            rect = max(0, x1-pad), max(0, y1-pad), min(plate.width, x2+pad), min(plate.height, y2+pad)
            previews.extend(im.crop(rect) for im in (plate, *posters))
    try:
        verdict = parse_json(ai.ask("poster_sales_surface", [to_float(im) for im in previews],
                                    rule["sales_prompt"], model=rule["check_model"]))
    except ValueError:
        verdict = {}
    record = {"pick": "base", "files": {}}
    for label, preview in zip(("base", "lit"), previews[:2]):
        filename = f"{stem}_sales_{label}.png"
        preview.save(folder / filename)
        record["files"][label] = filename
    if (verdict.get("pick") in ("base", "lit", "product", "price", "support")
            and isinstance(verdict.get("reason"), str) and verdict["reason"].strip()):
        record.update(pick=verdict["pick"], reason=verdict["reason"])
        if verdict["pick"] == "lit":
            return alternative, record
    return plate, record
