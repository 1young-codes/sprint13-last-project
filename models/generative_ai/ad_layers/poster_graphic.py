"""실제 사진 위에서 제품의 물성과 여백에 맞춘 색면과 조명을 비교합니다."""

import hashlib
import json
import random

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFilter

from .layers import to_float


def _numbers(row, count, low=-1000, high=2000):
    if (not isinstance(row, list) or len(row) != count
            or not all(type(n) in (int, float) and low <= n <= high for n in row)):
        raise ValueError("잘못된 좌표나 농도")
    return np.array(row, dtype=float)


def _shape(data, size, palette):
    start = _numbers(data.get("start"), 2)
    segments = data.get("segments")
    if not isinstance(segments, list) or not 1 <= len(segments) <= 8:
        raise ValueError("경로를 그릴 수 없습니다")
    scale = np.array(size) * 2 / 1000
    points = [tuple(start * scale)]
    t = np.linspace(0, 1, 80)[:, None]
    for row in segments:
        a, b, end = _numbers(row, 6).reshape((3, 2))
        arc = (1 - t)**3 * start + 3 * (1 - t)**2 * t * a + 3 * (1 - t) * t**2 * b + t**3 * end
        points.extend(map(tuple, arc * scale))
        start = end
    mask = Image.new("L", (size[0] * 2, size[1] * 2))
    ImageDraw.Draw(mask).polygon(points, fill=255)
    mask = mask.resize(size, Image.Resampling.LANCZOS)
    blur = _numbers([data.get("blur", 0)], 1, 0, 120)[0]
    if blur:
        mask = mask.filter(ImageFilter.GaussianBlur(float(blur * min(size) / 1000)))
    pos, stop = _numbers(data.get("axis"), 4).reshape((2, 2))
    vec = stop - pos
    y, x = np.ogrid[:size[1], :size[0]]
    d = (x * 1000 / size[0] - pos[0]) * vec[0] + (y * 1000 / size[1] - pos[1]) * vec[1]
    ratio = np.clip(d / max(1, vec @ vec), 0, 1).astype(np.float32)
    low, high = _numbers(data.get("opacity"), 2, 0, 1)
    alpha = (np.asarray(mask, dtype=np.float32) / 255) * (low + (high - low) * ratio)
    keys = data.get("from"), data.get("to")
    if not all(isinstance(key, str) and key in palette for key in keys):
        raise ValueError("계획에 없는 색")
    c1, c2 = (np.array(ImageColor.getrgb(palette[key]), dtype=np.float32) for key in keys)
    pigment = c1 + (c2 - c1) * ratio[:, :, None]
    return pigment, alpha


def apply_layers(plate, subject, palette, layers):
    """좌표와 실제 팔레트 키만 받아 상품 이외 영역에 합성합니다. 입력 이미지는 유지합니다."""
    if (subject is None or not isinstance(layers, list) or not 1 <= len(layers) <= 4
            or not all(isinstance(item, dict) for item in layers)):
        return None
    mask = Image.fromarray(np.asarray(subject, dtype=bool)).resize(plate.size, Image.Resampling.NEAREST)
    if not mask.getbbox():
        return None
    surface = np.asarray(mask)
    pixels = np.asarray(plate.convert("RGB"), dtype=np.float32)
    result = pixels.copy()
    # 실제 그림자의 명암은 제작한 색면 아래에도 남깁니다. 물체 바깥에 원래 바탕색의 띠를 남기지 않습니다.
    light = plate.convert("L")
    sample = Image.fromarray(np.where(surface, 0, np.asarray(light)).astype(np.uint8))
    sample.thumbnail((96, 96))
    peak = sample.filter(ImageFilter.MaxFilter(9)).filter(ImageFilter.GaussianBlur(1))
    background = np.asarray(peak.resize(light.size, Image.Resampling.BILINEAR), dtype=np.float32)
    shade = np.minimum(1, (np.asarray(light, dtype=np.float32) + 1) / (background + 1))
    visible = (~surface).astype(np.float32)
    for item in layers:
        colour, amount = _shape(item, plate.size, palette)
        # 원본 바탕과 안료의 기하평균으로 반사광을 근사해 주변과 떨어져 보이는 불투명한 띠를 피합니다.
        reflected = np.sqrt((pixels + 1) * (colour * shade[:, :, None] + 1)) - 1
        result += (reflected - result) * (amount * visible)[:, :, None]
    scene = Image.fromarray(np.uint8(np.clip(np.rint(result), 0, 255)))
    return scene if scene.tobytes() != plate.tobytes() else None


def _print_field(photo, size, palette, plan):
    """한쪽으로 이어지는 지면을 만듭니다. 원본에 없던 상품 부분을 그리지 않습니다."""
    from PIL import ImageOps

    edge, key = plan.get("edge"), plan.get("paper")
    if edge not in ("left", "right", "top", "bottom") or not isinstance(key, str) or key not in palette:
        raise ValueError("지면 방향이나 바탕색을 확인할 수 없습니다")
    center = _numbers(plan.get("center"), 2, 0, 1)
    clean, span = _numbers([plan.get("clean"), plan.get("span")], 2, 0, 1)
    curve, slant = _numbers([plan.get("curve"), plan.get("slant")], 2, -1, 1)
    if not span or clean + span > 1:
        raise ValueError("색이 이어지는 공간이 없습니다")
    w, h = size
    y, x = np.ogrid[0:1:complex(h), 0:1:complex(w)]
    vertical = edge in ("left", "right")
    distance, t = (x, y) if vertical else (y, x)
    if edge in ("right", "bottom"):
        distance = 1 - distance
    start = clean + 4 * t * (1 - t) * curve + slant * (t - 0.5)
    # 무지 영역만 제외하고 원본을 맞추어 사진의 실제 화각을 최대한 남깁니다.
    inset = round(max(0, float(start.min())) * (w if vertical else h))
    left = inset if edge == "left" else 0
    top = inset if edge == "top" else 0
    rect = (left, top, w - inset if edge == "right" else w, h - inset if edge == "bottom" else h)
    alpha = np.clip((distance - start) / span, 0, 1)
    if not (alpha == 1).any() or inset >= (w if vertical else h):
        raise ValueError("원본이 그대로 드러나는 부분이 없습니다")
    alpha = alpha * alpha * (3 - 2 * alpha)
    image = Image.new("RGB", size, palette[key])
    crop = ImageOps.fit(photo, (rect[2] - left, rect[3] - top), Image.Resampling.LANCZOS,
                        centering=tuple(center))
    image.paste(crop, rect, Image.fromarray(np.uint8(np.rint(255 * alpha))).crop(rect))
    return image


def original_print(ai, photo, rejected, texts, palette, issue, rule):
    """다시 찍어도 상품이 달라진 경우 원본을 그대로 살릴 수 있는 한 가지 방안을 받습니다."""
    from ..photo_retouch.interpret import parse_json

    data = {"texts": texts, "palette": palette, "issue": issue["observation"]}
    prompt = rule["detail_print_prompt"] + json.dumps(data, ensure_ascii=False)
    try:
        plan = parse_json(ai.ask("poster_detail_print", [to_float(photo), to_float(rejected)], prompt,
                                 model=rule["check_model"]))
        if (not isinstance(plan, dict)
                or not all(isinstance(plan.get(k), str) and plan[k].strip() for k in ("type_layout", "idea"))):
            return None
        return _print_field(photo, rejected.size, palette, plan), plan
    except ValueError:
        return None


def propose(ai, plate, previous, subject, concept, rule):
    from ..photo_retouch.interpret import parse_json
    from .studio import phone_preview

    palette = concept.get("product_palette") or {}
    if not palette or subject is None or not np.any(subject):
        return None, {"reason": "분리된 상품이나 원본 배색 없음"}
    matte = Image.fromarray(np.asarray(subject, dtype=bool)).convert("RGB")
    views = [to_float(phone_preview([im])) for im in (previous, plate, matte)]
    request = {"swatches": palette, "intent": concept.get("big_idea")}
    try:
        raw = parse_json(ai.ask("poster_graphic", views,
                               rule["graphic_prompt"] + json.dumps(request, ensure_ascii=False),
                               model=rule["check_model"]))
        if not isinstance(raw, dict) or not isinstance(raw.get("observation"), str) or not raw["observation"].strip():
            raise ValueError("연출 근거가 없습니다")
        layers = raw.get("layers")
        if layers == []:
            return None, {"reason": raw["observation"]}
        scene = apply_layers(plate, subject, palette, layers)
        if scene is not None:
            return scene, {"intent": raw["observation"], "layers": layers}
    except ValueError:
        pass
    return None, {"reason": "색면 설계를 확인할 수 없어 기존 사진으로 계속 검수"}


def compare(ai, photo, base, changed, rule):
    """순서를 가린 채 새 배경이 실제로 도움이 되는지 원본, 두 포스터 순으로 대조합니다."""
    from ..photo_retouch.interpret import parse_json
    from .studio import phone_preview

    posters = {"base": base, "graphic": changed}
    order = list(posters)
    random.Random(hashlib.sha256(base.tobytes()).digest()).shuffle(order)
    views = [to_float(phone_preview([photo]))] + [to_float(phone_preview([posters[k]])) for k in order]
    record = {"pick": "base", "order": order}
    try:
        answer = parse_json(ai.ask("poster_graphic_review", views, rule["graphic_review_prompt"],
                                   model=rule["check_model"]))
    except ValueError:
        answer = None
    if (not isinstance(answer, dict) or type(answer.get("pick")) is not int
            or answer["pick"] not in (0, 1, 2) or type(answer.get("preserved")) is not bool
            or not all(isinstance(answer.get(k), str) and answer[k].strip()
                       for k in ("reason", "integrity", "reading"))):
        return {**record, "reason": "새 바탕의 이점과 보존 근거가 없어 원안 유지"}
    record.update({k: answer[k] for k in ("reason", "integrity", "reading", "preserved")})
    if answer["pick"] and answer["preserved"]:
        record["pick"] = order[answer["pick"] - 1]
    return record


def choose_graphic(ai, photo, plate, current, layer, subject, concept, rule, folder, filename, *, validate):
    """기존 글자와 상품은 고정하고, 원안과의 비교 및 새 완성본 검수까지 통과한 안만 돌려줍니다."""
    scene, record = propose(ai, plate, current, subject, concept, rule)
    record["pick"] = "base"
    if scene is None:
        return None, record
    candidate = Image.alpha_composite(scene.convert("RGBA"), layer).convert("RGB")
    candidate.save(folder / filename)
    record["candidate_file"] = filename
    comparison = compare(ai, photo, current, candidate, rule)
    record["comparison"] = comparison
    record["reason"] = comparison["reason"]
    if comparison["pick"] != "graphic":
        return None, record
    checks = validate(scene, candidate)
    record["checks"] = checks
    if (not checks.get("lettering") or any(checks.get(k, {}).get("finding") != "ready"
                                           for k in ("poster", "phone", "art"))):
        record["discarded"] = "새 배경을 적용한 완성본 재검수에서 보류"
        return None, record
    record["pick"] = "graphic"
    return (scene, candidate), record
