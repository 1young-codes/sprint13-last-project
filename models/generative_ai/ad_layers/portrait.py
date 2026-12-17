"""인물 포스터의 참조 사진과 배경, 문구를 생성한다. 셀카 합성은 브라우저에서 한다."""
from .reference_moss import NEGATIVE_PROMPT
from .creative_brief import ask_stage, required_text, MAX_HEADLINE_LENGTH


PERSON_NEGATIVE = (
    "distorted face, duplicate face, misaligned eyes, malformed pupils, unnatural teeth, waxy skin, "
    "unnatural body proportions, elongated neck, dislocated shoulders, extra arms, missing limbs, "
    "broken wrists, distorted hands, extra fingers, missing fingers, fused fingers, duplicated thumbs"
)


def copy_options(ai, fields, brief):
    answer = ask_stage(ai, "portrait_copy", """Plan an app launch campaign in Korean.
Return JSON with slogans (five distinct natural Korean headlines, each at most 24 characters)
and caption (a short first-person Instagram post in Korean). Use only given features.
Do not invent prices, links, numbers or testimonials.""",
                       {"name": fields["product_name"], "features": fields["usage_example"], "brief": brief})
    options = answer.get("slogans")
    if not isinstance(options, list):
        raise ValueError("슬로건이 없습니다.")
    slogans = list(dict.fromkeys(" ".join(s.split()) for s in options
                                 if isinstance(s, str) and 0 < len(s.strip()) <= MAX_HEADLINE_LENGTH))
    if not slogans:
        raise ValueError("슬로건을 다시 만들어 주세요.")
    return {"slogans": slogans[:5], "caption": required_text(answer, "caption", "게시글")[:2000]}


def generate_image(ai, draft, state):
    import torch
    from ..fast_image_generation.moss_image_model import MossImageModel, encode_prompts

    from ..usage_examples.generate import lora_file
    from ..usage_examples.settings import load_settings

    kind = state["phase"]
    generates_person = kind == "reference"
    condition = load_settings()["serving"] if generates_person else {}
    weights = lora_file(condition)
    if generates_person:
        scene = ask_stage(ai, "portrait_reference", """Translate the requested presenter into an English studio
photography prompt under 90 words. Return JSON with prompt only. Exactly one adult, waist up,
facing the camera, both shoulders in frame, looking straight ahead, unobstructed face, natural smile.
They hold one smartphone upright beside the chest with the entire blank display facing the viewer,
fingers behind the screen. Plain neutral backdrop, soft light. Respect requested outfit and styling.""",
                          {"brief": state["scene"]})
        prompt = required_text(scene, "prompt", "참조 사진") + ". Photorealistic, sharp face, front-facing phone display."
        negative = (f"{PERSON_NEGATIVE}, multiple people, cropped head, profile, phone back, "
                    "fingers covering the display, fingers fused with phone, text, logos")
    else:
        scene = ask_stage(ai, "portrait_scene", """Describe an empty vertical 4:5 background for an app ad.
    Return JSON with prompt in English, under 90 words. Honor the requested light and colors.
    Leave negative space where the person and headline will go. No lettering, people, devices or logos.""",
                          {"brief": state["scene"], "app": state["fields"]["product_name"]})
        prompt = required_text(scene, "prompt", "배경") + ". Empty setting, no people, no letters or logos."
        negative = "portrait, face, people, hands, text, captions, letters, smartphone"
    negative = f"{NEGATIVE_PROMPT}, {negative}"
    ai.index = ai.count = 1
    ai.report("scene", step="portrait_encode", percent=10, generates_person=generates_person, prompt=prompt, negative=negative)
    files = encode_prompts([prompt, negative], draft / "embeddings")
    ai.report("scene", step="portrait_load", percent=24)
    model = MossImageModel(weights, condition.get("strength", 1.0))
    if weights and not model.merged_layers:
        raise ValueError("참조 사진 LoRA를 적용하지 못했습니다.")
    ai.report("scene", step="portrait_draw", percent=40, iteration=0, iterations=30,
              lora=model.name, strength=condition.get("strength"), merged_layers=model.merged_layers)

    def progress(done, total):
        ai.report("scene", step="portrait_draw", percent=40 + 55 * done / total,
                  iteration=done, iterations=total)

    image = model.generate(*(torch.load(files[s], map_location="cpu", weights_only=True)
                             for s in (prompt, negative)), 896, 1120, int(state["ad_id"][-6:], 16) + state["revision"],
                           30, 3., on_step=progress)
    ai.report("compose", step="portrait_save", percent=97)
    image.save(draft / f"scene_{state['revision']}.png")
    ai.report("compose", step="portrait_finish", percent=99)
    return {kind: state["revision"]}
