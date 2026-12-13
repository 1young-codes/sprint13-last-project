"""판매 정보 주변에 공간이 부족할 때 원래 연출과 제목을 보존한 채 여백을 다시 잡습니다."""

import numpy as np
from PIL import Image


def _sales_edge(size, boxes, masks, requested):
    """글자가 실제로 찍힌 방향과 활자 크기에서 필요한 여백을 제안합니다."""
    width, height = size
    visible = {}
    for box, mask in zip(boxes, masks):
        bounds = Image.fromarray(mask).getbbox()
        if bounds:
            visible[box["role"]] = bounds
    points = [v for key, v in visible.items() if key in requested]
    if not points:
        return None
    x1, y1, x2, y2 = np.mean(points, axis=0)
    offset = ((x1 + x2) / width - 1, (y1 + y2) / height - 1)
    axis = int(np.argmax(np.abs(offset)))
    end = bool(offset[axis] > 0)
    side = (("left", "right"), ("top", "bottom"))[axis][int(end)]
    group = [box for box in visible.values()
             if (box[axis] + box[axis + 2] > size[axis]) == end] or points
    span = max(b[axis+2] for b in group) - min(b[axis] for b in group)
    # 크기 기준은 기존 글자입니다. 통과 여부는 수정 전후 이미지를 보고 별도로 결정합니다.
    space = int(np.median([b[3]-b[1] for b in group]))
    # 다른 높이에 흩어진 두 상자 사이의 빈 칸까지 필요한 활자로 오인하지 않습니다.
    stacked = sum(b[axis+2] - b[axis] for b in group) + space * (len(group) - 1)
    return axis, end, side, min(span, stacked) + 2 * space


def _project_background(plate, bounds, target):
    """피사체 사각형 안은 등비 축소하고, 바깥의 실제 바탕을 늘려 빈 부분을 잇습니다."""
    from scipy.ndimage import map_coordinates

    axes = []
    for axis, length in enumerate(plate.size):
        a, b = bounds[axis], bounds[axis+2]
        c, d = target[axis], target[axis+2]
        # 양 끝까지 잘린 상품은 양옆으로 늘리지 않습니다.
        if (a == 0 and c > 0) or (b == length and d < length):
            return None
        coordinates = np.arange(length, dtype=np.float32) + 0.5
        axes.append(np.interp(coordinates, [0, c, d, length], [0, a, b, length]) - 0.5)
    sample = np.meshgrid(axes[1], axes[0], indexing="ij")
    pixels = np.asarray(plate.convert("RGB"))
    channels = [map_coordinates(pixels[:, :, i], sample, mode="nearest", order=1) for i in range(3)]
    return Image.fromarray(np.stack(channels, axis=2))


def reframe(plate, title, subject, placement, boxes, masks, requested):
    """영역이 생기는 안만 반환합니다. 배경을 움직여도 글자와 상품의 상대 위치는 고정합니다."""
    option = _sales_edge(plate.size, boxes, masks, requested)
    if not option or subject is None:
        return None
    mask = Image.fromarray(np.asarray(subject, dtype=bool)).resize(plate.size, Image.Resampling.NEAREST)
    bounds = mask.getbbox()
    if not bounds or not placement.get("placed_xyxy"):
        return None
    axis, end, side, space = option
    length = plate.size[axis]
    occupied = bounds[axis+2] if end else length - bounds[axis]
    if not occupied:
        return None
    scale = (length - space) / occupied
    if not 0 < scale < 1:
        return None
    other = 1 - axis
    span = plate.size[other]
    start, stop = bounds[other], span - bounds[other+2]
    if not start + stop:
        return None
    anchor = [0.0, 0.0]
    anchor[axis] = 0 if end else length
    anchor[other] = span * start / (start + stop)

    offset = [(1 - scale) * value for value in anchor]
    return _move_scene(plate, title, mask, placement, bounds, scale, offset, {"edge": side, "margin": space})


def _move_scene(plate, title, mask, placement, bounds, scale, offset, detail):
    def transform(box):
        return [value * scale + offset[i % 2] for i, value in enumerate(box)]

    target = transform(bounds)
    if any(target[i] < 0 or target[i+2] > plate.size[i] for i in (0, 1)):
        return None
    scene = _project_background(plate, bounds, target)
    if scene is None:
        return None
    inverse = (1/scale, 0, -offset[0]/scale, 0, 1/scale, -offset[1]/scale)
    adjusted = title.transform(title.size, Image.Transform.AFFINE, inverse, Image.Resampling.BICUBIC)
    new_mask = mask.transform(title.size, Image.Transform.AFFINE, inverse, Image.Resampling.NEAREST)
    info = dict(placement)
    for name in ("placed_xyxy", "contact_xyxy"):
        if info.get(name):
            info[name] = [round(v) for v in transform(info[name])]
    info.pop("actual_placed_contrast_gap", None)
    if "scale" in info:
        info["scale"] *= scale
    if not adjusted.getbbox() or not new_mask.getbbox():
        return None
    # 보간으로 늘어난 얇은 획까지 반영하되 별도 붓선은 글자 상자에 넣지 않습니다.
    if not info.get("graphic_behind_applied") and not info.get("depth_behind_applied"):
        info["placed_xyxy"] = list(adjusted.getbbox())
    detail = {**detail, "scale": scale, "old_bounds": list(mask.getbbox()),
              "new_bounds": list(new_mask.getbbox()), "previous_placement": placement}
    return scene, adjusted, np.asarray(new_mask), info, detail


def propose_frame(ai, plate, title, subject, placement, boxes, masks, targets, concept, texts, rule,
                  previous, *, plan):
    """기존 위치를 미세 조정해도 풀리지 않을 때만 새 여백에 판매 정보를 다시 설계합니다."""
    result = reframe(plate, title, subject, placement, boxes, masks, targets)
    if not result:
        return None
    scene, title, mask, info, detail = result
    context = {k: concept[k] for k in ("product_palette", "planned_inks") if k in concept}
    context["type_layout"] = rule["reframe_prompt"].format(
        edge=detail["edge"], margin=detail["margin"], size=scene.size)
    fixed = Image.alpha_composite(scene.convert("RGBA"), title).convert("RGB")
    proposed = plan(ai, fixed, context, texts, rule, previous=previous)
    by_role = {item["role"]: item for item in proposed if not item.get("fallback")}
    if any(role not in by_role for role in ("product", "price")):
        return None
    return scene, title, mask, info, detail, [by_role[b["role"]] for b in boxes]


def distribute(plate, title, subject, placement, boxes, masks, targets, *, render, plain=False):
    """여백을 판매 활자 크기로 나누는 후보입니다. 글자 간격과 상품 앞뒤 관계를 유지합니다."""
    option = _sales_edge(plate.size, boxes, masks, targets)
    if not option or subject is None or not placement.get("placed_xyxy"):
        return None
    mask = Image.fromarray(np.asarray(subject, dtype=bool)).resize(plate.size, Image.Resampling.NEAREST)
    bounds = mask.getbbox()
    if not bounds or not title.getbbox():
        return None
    axis, end, side, _ = option
    length = plate.size[axis]
    labels = [dict(item) for item in boxes]
    if plain:
        for item in labels:
            item.update(badge="none", divider="none")
            if item["role"] == "price":
                item["unit_style"] = "aligned"
    extents = [render(plate, [item])[0].getbbox() for item in labels]
    if not extents or not all(extents):
        return None

    def near(box):
        return length - box[axis+2] if end else box[axis]

    def far(box):
        return box[axis] if end else length - box[axis+2]

    # 맞은쪽에 있는 문구는 같은 띠로 묶지 않습니다.
    if any(near(b) >= far(b) for b in extents):
        return None
    content = [bounds, title.getbbox(), placement["placed_xyxy"]]
    opposite = min(map(far, content))
    span = length - min(map(near, content)) - opposite
    aligned = max(b[axis] for b in extents) < min(b[axis+2] for b in extents)
    band = (max(b[axis+2]-b[axis] for b in extents) if aligned
            else length - min(map(far, extents)) - min(map(near, extents)))
    # 글자 높이만큼의 여백을 제안합니다. 기존 크기로 공간을 나눌 수 있으면 확대·축소하지 않습니다.
    unit = max(min(b[3] - b[1], b[2] - b[0]) for b in extents)
    scale = min(1, (length - band - 3 * unit) / span)
    if scale <= 0:
        return None
    margin = unit
    if scale == 1:
        near_edge = min(map(near, extents))
        surplus = opposite - near_edge
        if surplus // 2 <= 0 or min(map(near, content)) <= near_edge:
            return None
        gap = min(surplus // 3, unit)
        margin = near_edge + (surplus - gap) // 2
    offset = [round(size * (1 - scale) / 2) for size in plate.size]
    offset[axis] = round(margin - opposite * scale if end else length * (1 - scale) + opposite * scale - margin)
    moves = []
    for item, b in zip(labels, extents):
        prior = near(b) + (b[axis+2]-b[axis])/2 if aligned else min(map(near, extents))
        target = margin + band/2 if aligned else margin
        step = round(target - prior) * (-1 if end else 1)
        moves.append(step)
        item["box"] = [v + step / length if i % 2 == axis else v for i, v in enumerate(item["box"])]
        if not all(0 <= v <= 1 for v in item["box"]):
            return None
    protected = content + extents
    limits = [fn(b[i] for b in protected) for i, fn in enumerate((min, min, max, max))]
    detail = {"edge": side, "shift": offset, "label_shifts": moves, "plain": plain}
    moved = _move_scene(plate, title, mask, placement, limits, scale, offset, detail)
    return (*moved, labels) if moved else None


def choose_spacing(ai, plate, title, subject, placement, boxes, masks, targets, palette, rule, previous,
                   folder, seed, *, render, ink):
    """판매 정보 수정을 반복한 뒤에도 비좁으면 실제 크기로 옮겨 본 시안을 비교합니다."""
    from .poster_depth import share_margin
    from .poster_layout import compare_layouts

    choices = {}
    views = {"base": previous}
    for plain in (False, True):
        proposal = distribute(plate, title, subject, placement, boxes, masks, targets, render=render, plain=plain)
        if proposal is None:
            continue
        scene, moved, mask, info, detail, labels = proposal
        labels = ink(scene, labels, palette)
        support, changed = render(scene, labels)
        options = {"plain" if plain else "balanced": (moved, info)}
        if plain:
            opened = share_margin(moved, mask, info, detail["edge"])
            if opened:
                options["open"] = opened
        for key, (mark, location) in options.items():
            layer = Image.alpha_composite(mark, support)
            final = Image.alpha_composite(scene.convert("RGBA"), layer).convert("RGB")
            if any(final.tobytes() == v.tobytes() for v in views.values()):
                continue
            views[key] = final
            choices[key] = scene, mark, mask, location, detail, labels, support, changed
    record = compare_layouts(ai, views, boxes, rule, folder, f"spacing_s{seed}")
    selected = record["pick"]
    if selected not in choices or record.get("finding") != "ready" or not record.get("verified_reading"):
        record["pick"] = "base"
        return None, record
    return choices[selected], record
