"""상품을 보존한 배경 보완과 원안 복귀를 실제 합성 이미지로 확인합니다."""

import json

import numpy as np
from PIL import Image, ImageDraw
import pytest

from models.generative_ai.ad_layers import poster_ad
from models.generative_ai.ad_layers.layers import load_settings
from models.generative_ai.ad_layers.poster_graphic import apply_layers, choose_graphic


PALETTE = {"swatch": "#C07B21", "light": "#F4BA53"}
RAY = {"start": [-20, 0], "segments": [[180, 10, 540, 120, 1010, 15], [1000, 1000, 800, 990, -10, 930]],
       "from": "swatch", "to": "light", "axis": [80, 200, 830, 780], "opacity": [0.5, 1], "blur": 3}
PROMPT = {"observation": "크림의 기울기를 따라간다.", "layers": [RAY]}
VOTE = {"preserved": True, "reason": "메시지와 사진이 연결된다.",
        "integrity": "모서리와 바닥의 그림자를 지켰다.", "reading": "판매 정보는 편하게 읽힌다."}
READY = {"finding": "ready", "observation": "잘 보인다.", "keep": "Keep the item"}
TEXTS = ["바삭한 한 입", "크래커", "3,000원"]


def frames():
    plate = Image.new("RGB", (240, 150), "#F4EEE4")
    ImageDraw.Draw(plate).ellipse([35, 64, 188, 89], fill="#A3A09E")
    subject = Image.new("1", plate.size)
    ImageDraw.Draw(subject).ellipse((95, 27, 177, 79), fill=1)
    plate.paste("#884D2C", mask=subject)
    layer = Image.new("RGBA", plate.size)
    layer.paste("#321008", (12, 10, 94, 27))
    merged = Image.alpha_composite(plate.convert("RGBA"), layer).convert("RGB")
    return plate, merged, layer, np.asarray(subject)


def test_translucent_graphic_keeps_real_shadow_and_each_foreground_pixel():
    scene, _, _, subject = frames()
    before = np.array(scene)
    updated = apply_layers(scene, subject, PALETTE, [RAY])
    result = np.array(updated)
    assert np.array_equal(np.asarray(scene), before)
    assert np.array_equal(before[subject], result[subject])
    assert np.any(result[~subject] != before[~subject])
    assert result[77, 69].mean() < result[52, 69].mean()
    assert apply_layers(scene, None, PALETTE, [RAY]) is None
    assert apply_layers(scene, subject, PALETTE, []) is None


class Critic:
    def __init__(self, current, *, plan=PROMPT, vote=VOTE, prefer_new=True, rechecks=()):
        self.current = current
        self.plan, self.vote, self.prefer_new = plan, vote, prefer_new
        self.rechecks = iter(rechecks)
        self.steps = []

    def ask(self, step, images, text, **kwargs):
        from models.generative_ai.ad_layers.layers import to_float
        from models.generative_ai.ad_layers.studio import phone_preview

        self.steps.append(step)
        if step == "poster_graphic":
            assert len(images) == 3
            return json.dumps(self.plan)
        if step == "poster_graphic_review":
            assert len(images) == 3 and not np.array_equal(images[1], images[2])
            assert "크림의 기울기" not in text
            base = to_float(phone_preview([self.current]))
            index = 1 if np.array_equal(images[1], base) else 2
            return json.dumps({"pick": 3-index if self.prefer_new else index, **self.vote})
        return json.dumps(next(self.rechecks))


def render(tmp_path, **kwargs):
    scene, current, layer, subject = frames()
    critic = Critic(current, **kwargs)
    settings = load_settings()["poster"]
    before = scene.tobytes(), current.tobytes(), layer.tobytes()
    concept = {"product_palette": PALETTE}

    def validate(plate, composed):
        return poster_ad._review_graphic(critic, scene, plate, composed, layer, [], concept, TEXTS, settings,
                                         previous=current, issue=READY, proof=[], lettering_rule=settings)

    result, log = choose_graphic(critic, scene, scene, current, layer, subject, concept, settings, tmp_path,
                                 "alternative.png", validate=validate)
    assert (scene.tobytes(), current.tobytes(), layer.tobytes()) == before
    return result, log, critic.steps


@pytest.mark.parametrize("plan", [
    {}, {"observation": "유지", "layers": []}, {**PROMPT, "layers": [RAY] * 5},
    *({**PROMPT, "layers": [{**RAY, **bad}]} for bad in
      ({"start": ["x", 23]}, {"segments": [[]]}, {"segments": [[True]*6]}, {"from": "#FFFFFF"},
       {"opacity": [0, 12]}, {"blur": float("nan")}, {"to": None}, {"axis": [1e8, 0, 3, 4]})),
])
def test_invalid_graphic_is_not_rendered_and_the_original_is_retained(tmp_path, plan):
    result, log, steps = render(tmp_path, plan=plan)
    assert result is None and log["pick"] == "base" and steps == ["poster_graphic"]
    assert not (tmp_path / "alternative.png").exists()


@pytest.mark.parametrize("choice", [
    {"prefer_new": False}, {"vote": {**VOTE, "preserved": False}}, {"vote": {**VOTE, "pick": 0}},
    {"vote": {**VOTE, "pick": True}}, {"vote": {**VOTE, "integrity": ""}}, {"vote": {}},
])
def test_tie_unclear_decision_or_better_original_retains_the_base(tmp_path, choice):
    result, log, steps = render(tmp_path, **choice)
    assert result is None and log["pick"] == "base"
    assert steps == ["poster_graphic", "poster_graphic_review"]
    assert (tmp_path / "alternative.png").is_file()


@pytest.mark.parametrize("failed", [None, "text", "poster", "phone", "art"])
def test_visual_win_needs_unprompted_reading_and_all_independent_checks(tmp_path, failed):
    answers = [{"lettering": TEXTS}, READY, READY, READY]
    order = ["text", "poster", "phone", "art"]
    if failed:
        answers[order.index(failed)] = ({"lettering": TEXTS[:-1]} if failed == "text"
                                        else {**READY, "finding": "price", "fix": "restore price contrast"})
    result, log, steps = render(tmp_path, rechecks=answers)
    if failed:
        assert result is None and log["pick"] == "base" and log["discarded"]
        assert len(steps) == 3 + order.index(failed)
    else:
        assert steps[-4:] == ["poster_lettering", "poster_review", "poster_phone", "poster_art"]
        plate, final = result
        _, _, layer, _ = frames()
        assert final.tobytes() == Image.alpha_composite(plate.convert("RGBA"), layer).convert("RGB").tobytes()
        assert Image.open(tmp_path / log["candidate_file"]).tobytes() == final.tobytes()
        assert log["pick"] == "graphic"

def test_blank_ocr_string_is_not_a_pass(tmp_path):
    result, log, steps = render(tmp_path, rechecks=[{"lettering": [""]}])
    assert result is None and log["pick"] == "base"
    assert steps[-1] == "poster_lettering"
