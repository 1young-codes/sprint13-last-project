import json

import numpy as np
import pytest
from PIL import Image

from models.generative_ai.ad_layers import ideogram_ad, scene_ad, typeset
from models.generative_ai.ad_layers.layers import load_layout
from models.generative_ai.ad_layers.post_edit import run
from models.generative_ai.photo_retouch import cleanup



def fake_render(texts, size, folder):  # 브라우저 없이 글자 층 자리만 채웁니다 (test_post_edit와 같은 방식)
    for text in texts:
        for line in text.get("lines", (text,)):
            Image.new("RGBA", (line["w"], line["h"]), "white").save(folder / line["file"])


HEADLINE = "바삭한 저녁"


def answer(headline=HEADLINE, summary="Grilled mackerel on a dark table."):
    return {"aspect_ratio": "1:1", "high_level_description": summary, "extra": 1,
            "compositional_deconstruction": {"elements": [
                {"desc": "A grilled mackerel on a plate.", "bbox": [400, 200, 900, 800], "type": "obj"},
                {"desc": "Large white brush lettering, upper left.", "text": headline, "type": "text", "bbox": [50, 50, 300, 800]},
                {"type": "text", "text": "고등어구이", "desc": "Small white sans-serif."}],
                "background": "A dark wooden table."}}


def test_caption_is_rebuilt_in_the_official_key_order_without_ratio_and_boxes():
    caption = ideogram_ad.clean_caption(answer(), HEADLINE)

    assert list(caption) == ["high_level_description", "compositional_deconstruction"]
    assert list(caption["compositional_deconstruction"]) == ["background", "elements"]
    assert [list(element) for element in caption["compositional_deconstruction"]["elements"]] == [
        ["type", "desc"], ["type", "text", "desc"], ["type", "text", "desc"]]
    with pytest.raises(ValueError, match="제목"):
        ideogram_ad.clean_caption(answer("바삭한 점심"), HEADLINE)
    with pytest.raises(ValueError, match="배경"):
        ideogram_ad.clean_caption({"compositional_deconstruction": {"elements": []}}, HEADLINE)


def test_captions_ask_luna_with_the_source_prompt_and_retry_a_rejected_answer():
    requests = []
    replies = iter([answer("틀린 제목"), answer(summary="plate-centred"), answer(summary="hand-held")])

    class AI:
        def ask(self, step, images, text, *, model):
            assert (step, model, len(images)) == ("ideogram_caption", "gpt-6-luna", 1)
            requests.append(text)
            return json.dumps(next(replies), ensure_ascii=False)

    brief = {"headline": HEADLINE, "message": "crisp skin", "scene": "A dinner table."}
    art = {"lighting": "soft window light", "photo_device": "steam"}
    captions = ideogram_ad.write_captions(AI(), Image.new("RGB", (8, 8)), brief, art,
                                          {"product_name": "고등어구이", "price_krw": 6500}, (1024, 1024), 2)

    assert [caption["high_level_description"] for caption in captions] == ["plate-centred", "hand-held"]
    assert requests[0].startswith(ideogram_ad.SOURCE["system"]) and "ADVERTISING RULES" in requests[0]
    assert 'TARGET IMAGE ASPECT RATIO: 1:1 (width:height).' in requests[0]
    assert '"바삭한 저녁", "고등어구이", "6,500원"' in requests[0]
    assert "rejected" in requests[1] and "제목" in requests[1]
    assert "plate-centred" in requests[2] and "plate-centred" not in requests[0]


def test_headline_place_follows_the_largest_drawn_line_and_the_hole_covers_every_line():
    big = [(100, 80), (500, 80), (500, 200), (100, 200)]
    small = [(600, 900), (900, 900), (900, 940), (600, 940)]

    box, align = ideogram_ad.headline_place([big, small], (1000, 1000))
    hole = ideogram_ad.text_hole([big, small], (1000, 1000), 0.25)

    assert box == [10, 8, 40, 12] and align == "left"
    assert hole[60, 300] and hole[205, 300] and hole[920, 750] and not hole[500, 500]
    assert ideogram_ad.headline_place([], (1000, 1000)) is None


def test_a_draft_becomes_an_ad_folder_that_post_edit_can_change(tmp_path, monkeypatch):
    monkeypatch.setattr(typeset, "render_texts", fake_render)
    size = (400, 400)
    holes = []
    monkeypatch.setattr(cleanup, "inpaint", lambda model, image, hole, long_side: holes.append(hole) or image)
    foreground = np.zeros(size[::-1], bool)
    foreground[240:360, 140:260] = True
    monkeypatch.setattr(scene_ad, "find_foreground", lambda scene, model, threshold: foreground)

    class Detected:  # 둘째 상자는 제품 위라서 글자로 보지 않습니다
        boxes = np.array([[[40, 30], [300, 30], [300, 90], [40, 90]], [[150, 250], [250, 250], [250, 350], [150, 350]]],
                         np.float32)

    class Qwen:
        def edit_with_reference(self, reference, image, prompt, seed, steps):
            assert "first image shows the real product: A grilled mackerel on a plate." in prompt
            assert image.size[0] < 400 * 1024 / 120 and max(image.size) == 1024  # 제품 둘레만 키워서 넘깁니다
            return Image.new("RGB", (1024, 1024), "blue")  # Qwen은 16의 배수 크기로 돌려줍니다

    class Tone:
        def ask(self, step, images, text, *, model):
            return json.dumps({"tone": "bold", "lead": "", "punch": HEADLINE})

    models = {"ocr": lambda image, **options: Detected, "inpaint": None, "generation": Qwen(), "mask": None, "ai": Tone()}
    fields = {"product_name": "고등어구이", "price_krw": 6500}
    caption = ideogram_ad.clean_caption(answer(), HEADLINE)
    folder = tmp_path / "c1_V4_DEFAULT_20"

    layout = ideogram_ad.make_ideogram_ad(Image.new("RGB", (64, 64), "red"), fields, {"headline": HEADLINE}, caption,
                                          Image.new("RGB", size, (40, 30, 20)), models, folder, {"preset": "V4_DEFAULT_20", "seed": 1})

    assert holes[0][60, 170] and not holes[0][300, 200]  # 그려진 글자 자리만 지웁니다
    assert layout["design"]["boxes"]["headline"] == [10, 7.5, 65, 15]
    assert {path.name for path in folder.iterdir()} >= {"ad.png", "draft.png", "scene.png", "foreground.png", "layout.json"}
    saved = load_layout(folder)
    assert saved["size"] == [400, 400] and saved["ideogram"]["caption"] == caption
    assert next(text for text in saved["texts"] if text["role"] == "headline")["text"] == HEADLINE
    scene = Image.open(folder / "scene.png")
    assert scene.size == size
    assert scene.getpixel((200, 300)) == (0, 0, 255) and scene.getpixel((20, 20)) == (40, 30, 20)  # 제품 둘레만 바뀝니다
    retext = run.needs_retext(folder, saved, ["image_tone"])  # 후수정이 이 폴더의 글자와 피사체를 읽습니다
    assert retext is None or isinstance(retext, str)
