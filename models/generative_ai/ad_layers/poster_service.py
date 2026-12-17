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
        self.lettering = False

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
            if self.lettering:
                fraction = within[stage]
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


LETTER_STYLES = (
    ("black_han_sans", "Chunky rounded inflated lettering, glossy translucent gel. "
     "Use the brand colour above and a distinct bright analogous accent on the lower line."),
    ("noto_serif_kr", "Sculpted high-contrast serif lettering with sharp flared terminals. "
     "Use rich deep enamel and contrasting warm metallic gold bevels, especially on the final word."),
    ("do_hyeon", "Dynamic forward-swept ribbon strokes with dramatic tapered curves and folded ends. "
     "Use bold complementary colour blocking between words and layered cut-paper depth."),
)


def title_guide(text, font, variant):
    words = text.split()
    lines = [text]
    if len(words) > 1:
        split = min(range(1, len(words)), key=lambda k: abs(len(" ".join(words[:k])) - len(" ".join(words[k:]))))
        if variant == 1:
            split = len(words) - 1
        lines = [" ".join(words[:split]), " ".join(words[split:])]
    if variant == 2 and len(words) >= 3:
        lines = [" ".join(words[:-2]), *words[-2:]]
    items = []
    for j, line in enumerate(lines):
        x = .04 if variant != 2 else .04 + j * .08
        right = .96 if variant != 2 else .96 - (len(lines)-1-j) * .08
        items.append(dict(role="headline", box=[x, (j+.04)/len(lines), right, (j+.96)/len(lines)],
                          text=line, align="left" if variant == 2 else "center", font=font,
                          angle=0, color="#111111"))
    guide, _ = poster_ad.render_guide_layer(Image.new("RGB", (1024, 768), "white"), items)
    # 긴 행을 글자 폭에 맞춰 축소할 때 생기는 빈 공간만 밑그림에서 걷어낸다.
    rows = []
    height = guide.height // len(lines)
    for j in range(len(lines)):
        band = guide.crop((0, j * height, guide.width, (j + 1) * height))
        bounds = band.getbbox()
        if not bounds:
            raise ValueError("제목을 배치할 수 없어요. 문구를 줄여 주세요.")
        rows.append(band.crop((0, bounds[1], band.width, bounds[3])))
    gap = round(min(row.height for row in rows) * .22)
    title = Image.new("RGBA", (guide.width, sum(row.height for row in rows) + gap * (len(rows)-1)))
    y = 0
    for row in rows:
        title.paste(row, (0, y))
        y += row.height + gap
    return title.crop(title.getbbox())


def prepare_step(draft, state, photo, fields, ai, rule):
    """승인 대기 중에는 생성 프로세스를 남기지 않는다."""
    phase, revision = state["phase"], state["revision"]
    if phase == "slogan":
        brief = poster_ad.plan_poster_copy(ai, photo, fields, state["idea"], rule)
        options = [brief["headline"], *brief.get("copy_choice", {}).get("options", [])]
        result = {"slogans": list(dict.fromkeys(options))[:5]}
    elif state.get("revision_plan"):
        from .proof_edit import revise

        result = revise(draft, state, ai)
    else:
        from ..fast_image_generation.qwen_image_model import QwenImageModel

        text = state["headline"]
        model = QwenImageModel()
        model.use_lora(None, 0)
        ai.lettering = True
        ai.count = len(LETTER_STYLES)
        # 기존 양수 단계 번호와 파일이 겹치지 않게 시안별로 음수 번호를 쓴다.
        proofs = []
        for i, (font, treatment) in enumerate(LETTER_STYLES):
            ai.index = i + 1
            number = -(revision * ai.count + i)
            direction = campaign.DIRECTIONS[i % len(campaign.DIRECTIONS)] + " " + treatment
            request = state["idea"] + " " + state["style"]
            art = campaign.design(ai, photo, [text], direction, request)
            guide = title_guide(text, font, i)
            art["material"] = treatment + " " + art["material"]
            for attempt in range(2):
                info = {}
                try:
                    campaign.letter(model, guide, text, art["material"], -number + attempt * 10000,
                                    folder=draft, info=info, ai=ai, request=state["style"])
                    if any(info["master"] == proof["info"]["master"] for proof in proofs):
                        raise ValueError("중복된 글자 시안입니다.")
                    proofs.append(dict(headline=text, info=info, art=art, style=state["style"], number=number))
                    break
                except ValueError as exc:
                    ai.report("review", step="poster_title_check", finding="rejected", reason=str(exc)[:180])
        if not proofs:
            raise UserFacingError("글자 검수를 통과한 시안이 없어요. 다시 시도해 주세요.")
        for proof in proofs:
            (draft / f"{proof['number']}.json").write_text(json.dumps(proof, ensure_ascii=False), encoding="utf-8")
        result = {"headline": text, "proofs": [proof["number"] for proof in proofs]}
    (draft / f"{revision}.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")


def approved_title(draft, state):
    selected = state["selected"]
    result = json.loads((draft / f"{selected}.json").read_text(encoding="utf-8"))
    text = result["headline"]
    if selected not in state["proofs"] or text != state["headline"]:
        raise UserFacingError("승인한 제목과 시안이 일치하지 않습니다.")
    info = result["info"]
    return dict(locked=True, text=text, art=result["art"], info=info, style=result.get("style", ""),
                files={info[k]: (draft / info[k]).read_bytes() for k in ("raw", "master")})


def approved_scene(model, mask, ai, photo, concept, texts, size, settings, folder, title):
    """승인한 글자를 위한 사진만 만든다. 기존 자동 생성용 제목 재작업은 생략한다."""
    folder.mkdir(parents=True)
    plate, attempts = poster_ad.make_plate(model, ai, photo, concept, size, settings, texts, folder=folder)
    last = attempts[-1]
    if last.get("lettering") != [] or last.get("review", {}).get("finding") != "ready":
        return None, last.get("review", {}).get("fix") or "Reframe the complete product and keep clear copy space."
    subject = poster_ad._compute_subject_mask(mask, plate)
    if subject is None or not subject.any():
        return None, "Keep the product silhouette distinct."
    Image.fromarray(subject).convert("L").save(folder / "subject_mask.png")
    plate.save(folder / "plate.png")
    ai.report("typeset")
    # 이 자리표는 제목을 기준으로 전체 구도를 잡기 위한 초안이다.
    image = plate.convert("RGBA")
    for role, text, box in zip(("headline", "product_name", "price"), texts,
                               ([.07,.06,.93,.29], [.09,.31,.44,.39], [.46,.31,.91,.39]), strict=True):
        if role == "headline":
            tile = campaign.fit_title(title, (round(size[0]*.86), round(size[1]*.23)))
            layer = Image.new("RGBA", size)
            layer.alpha_composite(tile, ((size[0]-tile.width)//2, round(size[1]*.06)))
        else:
            layer, _ = poster_ad.render_guide_layer(plate, [dict(role="product" if role == "product_name" else role,
                text=text, box=box, align="center", font="pretendard_bold", angle=0, color="#26160E")])
        layer.save(folder / f"layer_{role}.png")
        image.alpha_composite(layer)
    image.convert("RGB").save(folder / "ad.png")
    return dict(concept=concept, texts=texts, plate_attempts=attempts, product_verified=True), None


def make_title(model, ai, photo, text, direction, idea, folder, steps=20):
    """1단계 고속 생성에서 쓸 맞춤 제목 레터링 마스터를 한 번만 만든다."""
    folder.mkdir(parents=True, exist_ok=True)
    font, treatment = LETTER_STYLES[0]
    art = campaign.design(ai, photo, [text], direction + " " + treatment, idea)
    art["material"] = treatment + " " + art["material"]
    guide = title_guide(text, font, 0)
    info = {}
    for attempt in range(2):
        info = {}
        try:
            master = campaign.letter(model, guide, text, art["material"], 100 + attempt * 100,
                                     inset=96 if attempt else 48, steps=steps, folder=folder,
                                     info=info, ai=ai, request=idea)
            break
        except ValueError as exc:
            if attempt:
                raise
            ai.report("review", step="poster_title_check", finding="rejected", reason=str(exc)[:180])
    files = {info[k]: (folder / info[k]).read_bytes() for k in ("raw", "master") if k in info and (folder / info[k]).is_file()}
    return master, dict(locked=True, text=text, art=art, info=info, style=idea, files=files)


def run(photo_path, fields_path, output, idea="", count=1, ratio="1:1", draft=None):
    from openai import OpenAIError
    from ..photo_retouch.interpret import Interpreter

    settings = campaign.configure(load_settings(), ratio, count)
    settings["generation"] = {**settings["generation"], "steps": 20}
    size = campaign.SIZES[ratio]
    rule = settings["poster"]
    rule.update(owner_direction=idea, copy_proof_tries=2, plate_tries=2, replan=False)
    fields = load_fields(fields_path)
    photo = ImageOps.exif_transpose(Image.open(photo_path)).convert("RGB")
    stage = output.parent / ".tmp" / f"{output.name}.staging"
    ai = Progress(Interpreter(), count)
    ai.report("brief")
    locked_title = None
    title = None
    if draft:
        state = json.loads((draft / "state.json").read_text(encoding="utf-8"))
        if state["phase"] != "poster":
            try:
                return prepare_step(draft, state, photo, fields, ai, rule)
            except ValueError as error:
                print(f"{state['phase']} 검수 보류: {error}", flush=True)
                raise UserFacingError("시안을 확인하지 못했어요. 같은 단계에서 다시 시도해 주세요.") from error
        locked_title = approved_title(draft, state)
        with Image.open(draft / locked_title["info"]["master"]) as source:
            title = source.convert("RGBA")
        rule["approved_title"] = campaign.on_white(title)
        brief = dict(headline=locked_title["text"], message=idea + " " + locked_title["style"] + " " + locked_title["art"]["material"])
    else:
        brief = poster_ad.plan_poster_copy(ai, photo, fields, idea, rule)
    stage.mkdir(parents=True)
    texts = poster_ad.poster_texts(fields, brief["headline"])
    concepts = poster_ad.plan_concepts(ai, photo, fields, brief, rule)
    accepted = stage / "accepted"
    history = {"current": ORIGINAL, "versions": []}
    renderers = None
    previous = []
    fallback = None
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
            direction = concept["campaign"]
            if locked_title is None:
                title, locked_title = make_title(model, ai, photo, brief["headline"], direction, idea,
                                                 stage / "title", settings["generation"]["steps"])
                rule["approved_title"] = campaign.on_white(title)
            meta, issue = approved_scene(model, mask, ai, photo, concept, texts, size, settings, folder, title)
            if meta is None:
                decision = {"finding": "redesign", "fix": issue}
                layout = None
            else:
                layout = editable_layout(folder, photo, fields, meta)
                try:
                    decision = campaign.finish(folder, layout, model, ai, direction, idea, previous,
                                               seed=index * 10, protected=locked_title, fast=True)
                except ValueError as exc:
                    decision = {"finding": "redesign", "fix": str(exc)}
            ai.report("review", step="commercial_gate", attempt=1,
                      finding=decision["finding"], reason=str(decision.get("fix", ""))[:500])
            if decision["finding"] == "ready":
                save_layout(layout, folder)
                validate_output(folder)
                previous.append(poster_ad.to_float(Image.open(folder / "ad.png").convert("RGB")))
            else:
                if (fallback is None and layout is not None and decision.get("product_preserved") is not False
                        and (folder / "ad.png").is_file()):
                    save_layout(layout, folder)
                    validate_output(folder)
                    (folder / "poster.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
                    fallback = (index, folder)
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
    if not accepted.exists() and fallback is not None:
        fb_index, fb_folder = fallback
        dest = version_folder(accepted, ORIGINAL)
        dest.parent.mkdir(parents=True, exist_ok=True)
        fb_folder.rename(dest)
        history["first_candidate"] = fb_index
        ai.report("review", finding="accepted", version=ORIGINAL)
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
    parser.add_argument("--draft", type=Path)
    parser.add_argument("--idea", default="")
    parser.add_argument("--count", type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args()
    try:
        run(args.photo, args.fields, args.output, args.idea, args.count, args.ratio, args.draft)
    except UserFacingError as error:
        print(FAILED + str(error), flush=True)
        sys.exit(2)
