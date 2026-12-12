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
    # 축소 과정에서 생긴 가장자리 중간색은 원래 안료에 묶되 알파는 유지합니다.
    ys, xs = np.nonzero(opacity)
    samples = colours[ys, xs].astype(np.float32)
    solid = opacity[ys, xs] > 127
    swatches = np.stack([_colour(v) for v in dict.fromkeys(palette.values())])
    group = np.argmin(((samples[:, None] - swatches) ** 2).sum(axis=2), axis=1)
    for idx in np.unique(group[solid]):
        colour = swatches[idx]
        line = group[solid] == idx
        luminance_here = np.median(background[line])
        target = max((light, dark), key=lambda c: abs(c @ weights - luminance_here))
        original = colour @ weights
        distance = abs(original - luminance_here)
        possible = abs(target @ weights - luminance_here)
        blend = max(0, 1 - distance / max(1, possible))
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
