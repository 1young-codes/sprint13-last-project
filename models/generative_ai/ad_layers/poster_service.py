"""검수한 포스터를 그대로 저장하고 시안마다 독립된 후수정 레이어를 보관한다."""
import argparse
import json
import shutil
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from . import campaign, poster_ad
from .generate import FAILED, die_with_parent, load_fields, validate_output
from .layers import UserFacingError, compose, load_settings, save_layout
from .post_edit.run import ORIGINAL, save_history, version_folder


class Progress:
    def __init__(self, ai, count):
        self.ai = ai
        self.count = count
        self.index = 0
        self.started = time.monotonic()
        self.calls = {}
        self.percent = 0

    def report(self, stage, **details):
        # 부분 수정으로 앞 단계에 돌아가도 이미 끝낸 작업의 진행률을 되돌리지 않는다.
        within = {"scene": 0.05, "typeset": 0.35, "review": 0.68, "mobile": 0.85}
        if stage == "brief":
            value = min(9, len(self.calls) * 2)
        elif stage == "compose":
            value = 99
        else:
            late = {"poster_material": .88, "poster_commercial": .91, "poster_recompose": .93,
                    "poster_blind_review": .96}
            fraction = late.get(details.get("step"), within[stage])
            if details.get("finding") in ("accepted", "failed", "rejected"):
                fraction = 1
            value = 10 + 87 * (self.index - 1 + fraction) / self.count
        self.percent = max(self.percent, round(value))
        print(json.dumps(dict(stage=stage, candidate=self.index, total=self.count, percent=self.percent,
                              elapsed=round(time.monotonic() - self.started), **details),
                         ensure_ascii=False), flush=True)

    def ask(self, step, images, request, *, model):
        key = (self.index, step)
        self.calls[key] = attempt = self.calls.get(key, 0) + 1
        stage = "review"
        if not self.index:
            stage = "brief"
        elif step.startswith(("plate_", "poster_plate", "poster_ground", "poster_scene")):
            stage = "scene"
        elif step == "poster_material":
            stage = "typeset"
        elif "phone" in step:
            stage = "mobile"
        elif "letter" in step or "glyph" in step or step in ("poster_guide_boxes", "poster_tones"):
            stage = "typeset"
        self.report(stage, step=step, attempt=attempt, model=model)
        response = self.ai.ask(step, images, request, model=model)
        try:
            result = json.loads(response)
        except ValueError:
            result = {}
        if isinstance(result, dict) and result.get("finding"):
            self.report(stage, step=step, attempt=attempt, finding=str(result["finding"])[:48])
        return response


def editable_layout(folder, photo, fields, meta):
    """승인된 글자를 다시 조판하지 않고 투명 레이어별로 잘라 저장한다."""
    plate = Image.open(folder / "plate.png").convert("RGB")
    width, height = plate.size
    photo.save(folder / "input.png")
    Image.new("RGB", plate.size).save(folder / "background.png")
    shutil.copyfile(folder / "subject_mask.png", folder / "foreground.png")
    lines = []
    for role, text in zip(("headline", "product_name", "price"), meta["texts"], strict=True):
        part = Image.open(folder / f"layer_{role}.png").convert("RGBA")
        bounds = part.getbbox()
        if not bounds:
            raise ValueError(f"빈 문구 레이어: {role}")
        tile = part.crop(bounds)
        name = f"text_{role}.png"
        tile.save(folder / name)
        pixels = np.asarray(tile)
        ink = pixels[pixels[:, :, 3] > 127, :3]
        if not ink.size:
            raise ValueError(f"확인할 수 없는 문구 레이어: {role}")
        rgb = np.median(ink, axis=0).astype(int)
        lines.append(dict(role=role, text=text, file=name, x=bounds[0], y=bounds[1],
                          w=tile.width, h=tile.height, font="pretendard", weight=800,
                          color="rgba(%d,%d,%d,1)" % tuple(rgb), align="left", pad=0,
                          tracking=0, line_height=1, max_lines=1,
                          max_font_size=tile.height, min_font_size=max(1, tile.height // 2)))
    layout = dict(size=[width, height], fields=fields, created=datetime.now().isoformat(timespec="seconds"),
                  background={"file": "background.png"}, artwork=dict(file="plate.png", x=0, y=0, w=width, h=height),
                  texts=lines, typeset=dict(tone="bold", info="edge", lead="", punch=meta["texts"][0],
                                           headline_px=lines[0]["h"], align="left"))
    save_layout(layout, folder)
    validate_output(folder)
    if compose(layout, folder).tobytes() != Image.open(folder / "ad.png").convert("RGB").tobytes():
        raise ValueError("검수본과 다시 합친 레이어가 다릅니다.")
    return layout


def run(photo_path, fields_path, output, idea="", count=3, ratio="1:1"):
    from openai import OpenAIError
    from ..photo_retouch.interpret import Interpreter

    settings = campaign.configure(load_settings(), ratio, count)
    size = campaign.SIZES[ratio]
    rule = settings["poster"]
    rule["owner_direction"] = idea
    fields = load_fields(fields_path)
    photo = ImageOps.exif_transpose(Image.open(photo_path)).convert("RGB")
    stage = output.parent / ".tmp" / f"{output.name}.staging"
    stage.mkdir(parents=True)
    ai = Progress(Interpreter(), count)
    ai.report("brief")
    brief = poster_ad.plan_poster_copy(ai, photo, fields, idea, rule)
    texts = poster_ad.poster_texts(fields, brief["headline"])
    concepts = poster_ad.plan_concepts(ai, photo, fields, brief, rule)
    accepted = stage / "accepted"
    history = {"current": ORIGINAL, "versions": []}
    renderers = None
    previous = []
    for index, concept in enumerate(concepts[:count], 1):
        ai.index = index
        ai.report("scene")
        folder = stage / f"c{index}"
        if poster_ad._matching_conflict(concept, photo, texts):
            raise UserFacingError("사진과 상품 정보가 일치하는지 확인해 주세요.")
        try:
            if renderers is None:
                renderers = poster_ad._load_renderers()
            model, mask = renderers
            approved = False
            protected = {}
            for revision in range(2):
                ok = poster_ad.make_poster(model, ai, photo, concept, texts, size, settings, folder, mask_model=mask)
                if not ok or not poster_ad.is_poster_completed(folder):
                    break
                meta = json.loads((folder / "poster.json").read_text(encoding="utf-8"))
                last = meta["attempts"][-1]
                phone = last.get("phone_reviews", [])
                if not phone or phone[-1]["finding"] != "ready" or phone[-1]["file"] != last.get("candidate_file"):
                    # 배색 정보가 없거나 비교 검수에서 원안이 채택돼도 최종 파일을 확인한다.
                    with Image.open(folder / "ad.png") as image:
                        mobile = poster_ad._review_phone(ai, image, rule)
                    last.setdefault("phone_reviews", []).append({"file": "ad.png", **mobile})
                    if mobile["finding"] != "ready":
                        ai.report("mobile", finding="rejected")
                        break
                layout = editable_layout(folder, photo, fields, meta)
                direction = concept["campaign"]
                try:
                    decision = campaign.finish(folder, layout, model, ai, direction, idea, previous,
                                               seed=index * 10 + revision, protected=protected)
                except ValueError as exc:
                    decision = {"finding": "redesign", "fix": str(exc)}
                ai.report("review", step="commercial_gate", attempt=revision+1,
                          finding=decision["finding"], reason=str(decision.get("fix", ""))[:500])
                if decision["finding"] == "ready":
                    save_layout(layout, folder)
                    validate_output(folder)
                    previous.append(poster_ad.to_float(Image.open(folder / "ad.png").convert("RGB")))
                    approved = True
                    break
                if revision:
                    break
                folder.rename(stage / f"redesign-{index}")
                retry = {**rule, "concepts": 1, "directions": [direction]}
                revised = {**brief, "message": brief.get("message", "") + " Redesign: " + str(decision.get("fix"))}
                concept = poster_ad.plan_concepts(ai, photo, fields, revised, retry, diversity_seed=index+100,
                                                  avoid_layout=concept["creative_axes"]["macro_layout"])[0]
            if not approved:
                ai.report("review", finding="rejected")
                continue
        except (ValueError, OSError, OpenAIError):
            traceback.print_exc()
            ai.report("review", finding="failed")
            continue
        (folder / "poster.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        version = f"v{len(history['versions']) + 1}" if accepted.exists() else ORIGINAL
        dest = version_folder(accepted, version)
        dest.parent.mkdir(parents=True, exist_ok=True)
        folder.rename(dest)
        if version != ORIGINAL:
            history["versions"].append(dict(id=version, parent=ORIGINAL, request=f"디자인 시안 {index}",
                                            notes=[], steps=[], created=layout["created"], candidate=index))
        else:
            history["first_candidate"] = index
        ai.report("review", finding="accepted", version=version)
    if not accepted.exists():
        raise UserFacingError("검수를 통과한 시안이 없습니다. 사진이나 강조할 특징을 바꿔 다시 시도해 주세요.")
    ai.report("compose")
    history["ratio"] = ratio
    history["requested"] = count
    history["generation_seconds"] = round(time.monotonic() - ai.started)
    save_history(accepted, history)
    (accepted / "plan.json").write_text(json.dumps(brief, ensure_ascii=False), encoding="utf-8")
    accepted.rename(output)
    print('{"status":"ready"}', flush=True)


if __name__ == "__main__":
    die_with_parent()
    parser = argparse.ArgumentParser()
    for arg in ("photo", "fields", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--ratio", choices=campaign.SIZES, default="1:1")
    parser.add_argument("--idea", default="")
    parser.add_argument("--count", type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args()
    try:
        run(args.photo, args.fields, args.output, args.idea, args.count, args.ratio)
    except UserFacingError as error:
        print(FAILED + str(error), flush=True)
        sys.exit(2)
