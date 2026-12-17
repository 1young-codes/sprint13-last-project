"""선택한 글자 원본을 보고 제안하고, 승인한 항목만 별도 시안에 적용한다."""
import hashlib
import json
import re

import numpy as np
from PIL import Image, ImageColor

from . import campaign
from .creative_brief import ask_stage, required_text
from .layers import to_float

SCOPES = ("color", "shape", "effect", "size")


def propose(master, headline, request):
    from ..photo_retouch.interpret import Interpreter

    result = ask_stage(Interpreter(), "poster_proof_plan", """You are a Korean lettering designer.
Examine the actual title image. In Korean briefly describe the existing layout, ink, font and finish.
Offer four independent, specific edits, one per scope, in short Korean sentences.
color changes the whole title to ONE base hex colour preserving shading, or a specific word if requested.
shape changes glyph geometry only. effect changes surface, depth or lighting only.
size increases only the exact contiguous substring target, which must be in headline.
Respect explicit instructions and exclusions. Select ONLY explicitly requested scopes in recommended.
If ambiguous or no request, recommend nothing. Never change wording or line order.
All four suggestions are required even if not requested, but recommend only requested scopes.
Return JSON {"analysis":"...","color":"...","shape":"...","effect":"...","size":"...",
"hex":"#RRGGBB","target":"...","color_target":"","recommended":[]}.
hex is #RRGGBB. color_target is an exact substring or empty for global. recommended is a list of keys.
No marketing copy. No markdown.""", dict(headline=headline, request=request), [to_float(campaign.on_white(master))])
    plan = {key: required_text(result, key, "글자 분석") for key in (*SCOPES, "analysis", "hex")}
    plan["target"] = result.get("target") or ""
    plan["color_target"] = result.get("color_target") or ""
    if (not re.fullmatch(r"#[a-fA-F0-9]{6}", plan["hex"])
            or not isinstance(plan["color_target"], str) or plan["color_target"] not in headline):
        raise ValueError("글자 분석 결과를 확인할 수 없어요.")
    plan["recommended"] = [k for k in SCOPES if k in (result.get("recommended") or [])]
    if not plan["target"] or not isinstance(plan["target"], str) or plan["target"] not in headline:
        if "size" in plan["recommended"]:
            raise ValueError("확대할 글자를 확인해 주세요.")
        plan["target"] = headline.split()[-1]
        plan["size"] = f"‘{plan['target']}’ 글자만 크게 강조합니다."
    return plan


def recolor(master, color):
    # 원래 명암의 중앙값을 새 기준색에 맞추고, 반사광과 그림자는 흰색과 검정까지 보간한다.
    pixels = np.asarray(master)
    light = pixels[:, :, :3] @ np.array([.299, .587, .114])
    mid = np.clip(np.median(light[pixels[:, :, 3] > 190]), 1, 254)
    base = np.array(ImageColor.getrgb(color))
    shade = np.minimum(light / mid, 1)[..., None]
    shine = np.maximum((light - mid) / (255 - mid), 0)[..., None]
    rgb = base * shade + (255 - base) * shine
    return Image.fromarray(np.dstack([rgb.round(), pixels[:, :, 3]]).astype("uint8"))


def word_box(master, text, target):
    """글자 사이보다 넓은 투명 여백이 실제 어절 수와 맞을 때만 자른다."""
    words = text.split()
    if words.count(target) != 1:
        return None

    def spans(used, gap):
        indices = np.flatnonzero(used)
        if indices.size:
            for part in np.split(indices, np.flatnonzero(np.diff(indices) > gap) + 1):
                yield int(part[0]), int(part[-1]) + 1

    alpha = np.asarray(master.getchannel("A"))
    boxes = []
    for y, bottom in spans(alpha.any(axis=1), max(3, master.height * .025)):
        for x, right in spans(alpha[y:bottom].any(axis=0), (bottom-y) * .20):
            boxes.append((x, y, right, bottom))
    if len(boxes) == len(words):
        return boxes[words.index(target)]


def enlarge(master, box, increase=.25):
    x, y, right, bottom = box
    word = master.crop(box)
    dx, dy = max(1, round(word.width * increase)), max(1, round(word.height * increase))
    out = Image.new("RGBA", (master.width + dx, master.height + dy))
    out.paste(master.crop((0, 0, master.width, y)), (0, 0))
    out.paste(master.crop((0, bottom, master.width, master.height)), (0, bottom + dy))
    out.paste(master.crop((0, y, x, bottom)), (0, y + dy//2))
    out.paste(master.crop((right, y, master.width, bottom)), (right + dx, y + dy//2))
    out.paste(word.resize((word.width + dx, word.height + dy), Image.Resampling.LANCZOS), (x, y))
    return out


def revise(draft, state, ai):
    plan = state["revision_plan"]
    source = json.loads((draft / f"{plan['selected']}.json").read_text(encoding="utf-8"))
    text = source["headline"]
    if text != state["headline"] or plan["selected"] not in state["proofs"]:
        raise ValueError("원본 글자 시안이 달라졌어요.")
    master = Image.open(draft / source["info"]["master"]).convert("RGBA")
    changes = {k: plan[k] for k in plan["scopes"]}
    if "size" in changes:
        changes["size"] += f" 확대 대상 ‘{plan['target']}’"
    if "color" in changes:
        changes["color"] += " " + plan["hex"]
        if plan["color_target"]:
            changes["color"] += f" 대상 ‘{plan['color_target']}’만"
    instruction = json.dumps(changes, ensure_ascii=False)
    info = {}
    ai.index = ai.count = 1
    ai.lettering = True
    ai.report("typeset", step="poster_proof_edit")
    tile = None
    if plan["scopes"] == ["color"]:
        target = plan["color_target"]
        if not target:
            tile = recolor(master, plan["hex"])
        elif box := word_box(master, text, target):
            tile = master.copy()
            tile.paste(recolor(master.crop(box), plan["hex"]), box)
    elif plan["scopes"] == ["size"] and (box := word_box(master, text, plan["target"])):
        percent = re.search(r"(\d+(?:\.\d+)?)\s*%", plan["size"])
        increase = float(percent[1]) / 100 if percent else .25
        if 0 < increase <= 1 and not re.search(r"축소|줄이|작게|배로", plan["size"]):
            tile = enlarge(master, box, increase)
    if tile is not None:
        key = hashlib.sha256(tile.tobytes()).hexdigest()[:20]
        info.update(master=f"master_{key}.png", raw=f"proof_{key}.png", check={"rgb": campaign.ink_colour(tile)})
        tile.save(draft / info["master"])
        campaign.on_white(tile).save(draft / info["raw"])
    else:
        from ..fast_image_generation.qwen_image_model import QwenImageModel

        model = QwenImageModel()
        model.use_lora(None, 0)
        campaign.letter(model, master, text, "Preserve the reference except for the approved edits.",
                        state["revision"], ai=ai, request=instruction, master=master, folder=draft,
                        info=info, edit=instruction)
        tile = Image.open(draft / info["master"]).convert("RGBA")
    if plan["scopes"] != ["color"] or plan["color_target"]:
        verdict = ask_stage(ai, "poster_proof_verify", """Compare original and edited Korean lettering.
Require visible completion of ALL approved changes and retention of unrequested features including
line breaks, spelling, relative sizes, shapes, colour and finish. Ignore global scaling.
Return JSON {accepted:boolean, reason:string}.""", changes, [to_float(campaign.on_white(t)) for t in (master, tile)])
        if verdict.get("accepted") is not True:
            raise ValueError("수정 범위 검수 실패")
        info["revision_check"] = verdict
    number = -3 * state["revision"]
    art = dict(source["art"], material=source["art"]["material"] + " / " + instruction)
    proof = dict(headline=text, info=info, art=art, style=instruction, parent=plan["selected"])
    (draft / f"{number}.json").write_text(json.dumps(proof, ensure_ascii=False), encoding="utf-8")
    return dict(headline=text, proofs=[number])
