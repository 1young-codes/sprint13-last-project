"""판매 정보의 조판을 완성한 포스터 위에서 비교합니다."""

import hashlib
import json
import random

from PIL import Image

from ..photo_retouch.interpret import parse_json
from .layers import to_float
from .studio import phone_preview


def sales_context(concept, title, layout):
    """고정된 활자와 배색을 넘기고 촬영 전의 여백·조판 지시를 제거합니다."""
    context = {k: concept[k] for k in ("product_palette", "planned_inks") if k in concept}
    bounds = title.getbbox()
    if bounds:
        rect = [round(v / size, 4) for v, size in zip(bounds, title.size * 2)]
        layout += (f"\nThe fixed title on image 1 occupies [x1, y1, x2, y2] = {rect} in normalized coordinates."
                   " This includes any flourish. Follow the visible strokes and open corners.")
    return {**context, "type_layout": layout}


def _alternative(ai, fixed, current, title, boxes, concept, texts, rule, plan):
    """이전 기획이 가격표 모양까지 고정하지 않도록 실제로 보이는 제목과 사진에서 다시 출발합니다."""
    layout = rule["alternative_layout_prompt"] + json.dumps(boxes, ensure_ascii=False)
    items = plan(ai, fixed, sales_context(concept, title, layout), texts, rule, previous=current)
    by_role = {item["role"]: item for item in items if not item.get("fallback")}
    if not all(item["role"] in by_role for item in boxes):
        return None
    return [by_role[item["role"]] for item in boxes]


def _read_choice(ai, previews, rule, fixed):
    sheet = list(previews)
    prompt = rule["layout_comparison_prompt"]
    if fixed is not None:
        sheet.append(phone_preview([fixed.convert("RGB")]))
        prompt = rule["layout_reference_prompt"] + prompt
    try:
        response = parse_json(ai.ask("poster_lockup", [to_float(im) for im in sheet], prompt, model=rule["check_model"]))
    except ValueError:
        return None
    if not isinstance(response, dict) or type(response.get("pick")) is not int:
        return None
    if not 1 <= response["pick"] <= len(previews):
        return None
    if not isinstance(response.get("reason"), str) or not response["reason"].strip():
        return None
    return response


def choose_layout(ai, plate, title, initial, planned, concept, texts, rule, folder, seed, *, plan, draw):
    """원래 조판, 충돌을 조정한 안, 다른 조판을 실제 화면 크기로 비교합니다."""
    fixed = Image.alpha_composite(plate.convert("RGBA"), title)
    current = Image.alpha_composite(fixed, initial[1]).convert("RGB")
    candidates = {"base": initial}

    def add(key, entries):
        if not entries:
            return
        drawn = draw(entries)
        if not any(drawn[1].tobytes() == x[1].tobytes() for x in candidates.values()):
            candidates[key] = drawn

    # 상자나 마스크의 겹침은 구도를 더 만들어 볼 이유입니다. 원안도 동등하게 비교합니다.
    if any(a["box"] != b["box"] for a, b in zip(planned, initial[0])):
        add("planned", planned)
    other = _alternative(ai, fixed.convert("RGB"), current, title, initial[0], concept, texts, rule, plan)
    add("alternative", other)
    images = {key: Image.alpha_composite(fixed, layer).convert("RGB")
              for key, (_, layer, _) in candidates.items()}
    record = compare_layouts(ai, images, initial[0], rule, folder, f"layout_s{seed}", fixed=fixed)
    record["boxes"] = {key: item[0] for key, item in candidates.items()}
    return candidates[record["pick"]], record


def compare_layouts(ai, images, labels, rule, folder, prefix, *, fixed=None):
    """완성본을 같은 크기와 무작위 순서로 제시하고, 정답을 주지 않은 판매 문구 판독을 기록합니다."""
    record = {"pick": "base", "files": {}}
    if len(images) == 1:
        record["reason"] = "비교 가능한 조판이 없어 원안 검수"
        return record
    order = list(images)
    random.Random(hashlib.sha256(images["base"].tobytes()).digest()).shuffle(order)
    previews = []
    record["order"] = order
    for key in order:
        preview = phone_preview([images[key]])
        path = folder / f"{prefix}_{key}.png"
        preview.save(path)
        previews.append(preview)
        record["files"][key] = path.name
    result = _read_choice(ai, previews, rule, fixed)
    if not result:
        record["reason"] = "조판 비교 응답이 불명확해 원안 검수"
        return record
    chosen = order[result["pick"] - 1]
    readings = {role: result.get(f"{role}_reading") for role in ("product", "price")}
    wanted = {item["role"]: item["text"] for item in labels}
    verified = readings.keys() == wanted.keys() and all(
        isinstance(v, str) and v.strip() and "".join(v.split()) == "".join(wanted[k].split())
        for k, v in readings.items())
    record.update(pick=chosen, preferred=chosen, reason=result["reason"].strip(), finding=result.get("finding"),
                  reading=readings, verified_reading=verified)
    finding = result.get("finding")
    if (finding in ("price", "product", "support", "headline", "ground", "hold")
            and isinstance(result.get("fix"), str) and result["fix"].strip()):
        # 유지할 장점이 생략되어도 구체적인 결함과 수정 방법을 버리지 않습니다.
        keep = result.get("keep")
        if not isinstance(keep, str) or not keep.strip():
            keep = "Preserve the merchandise, exact copy and unaffected design elements."
        record["issue"] = {"finding": finding, "observation": record["reason"],
                           "fix": result["fix"].strip(), "keep": keep.strip()}
    return record


def compare_title_move(ai, plate, original, moved, selected, layout, rule, folder, seed, *, render):
    """제목을 옮기면 이전에 제외한 판매 정보 배치도 새 제목과 조합해 비교합니다."""
    pairs = {"base": (original, selected), "moved": (moved, selected)}
    for name, boxes in layout["boxes"].items():
        if name != layout["pick"]:
            pairs[f"moved_{name}"] = (moved, (boxes, *render(plate, boxes)))
    images = {}
    for name, ((title, _), (_, support, _)) in pairs.items():
        lettering = Image.alpha_composite(title, support)
        images[name] = Image.alpha_composite(plate.convert("RGBA"), lettering).convert("RGB")
    prompt = rule["moved_layout_prompt"] + "\n" + rule["layout_comparison_prompt"]
    vote = compare_layouts(ai, images, selected[0], {**rule, "layout_comparison_prompt": prompt},
                           folder, f"moved_s{seed}")
    return pairs[vote["pick"]], vote
