import json

import numpy as np
from PIL import Image, ImageDraw

from models.generative_ai.ad_layers import poster_ad
from models.generative_ai.ad_layers.layers import load_settings

FIELDS = {"product_name": "딸기 생크림 케이크", "price_krw": 6500}
BRIEF = {"headline": "커피 곁의 딸기 달콤함", "message": "A slice for the coffee break."}
TEXTS = poster_ad.poster_texts(FIELDS, BRIEF["headline"])
CONCEPT = {
    "name": "Berry Stack",
    "archetype": "Twosome luxury cafe seasonal poster",
    "layout": "cake low right, open space upper left",
    "backdrop": "sunlit pale marble cafe table with soft bokeh",
    "palette": ["warm sunlit cream", "strawberry red", "champagne gold"],
    "headline_style": "champagne gold foil editorial serif",
    "product_style": "embossed cream tracked serif with thin gold rule",
    "price_style": "oversized gold numerals with smaller won unit",
    "headline_lines": ["커피 곁의", "딸기 달콤함"],
}


class FakeAI:
    def __init__(self, *answers):
        self.answers, self.requests, self.models = list(answers), [], []

    def ask(self, step, images, text, *, model=None):
        self.requests.append(text)
        self.models.append(model)
        return json.dumps(self.answers.pop(0), ensure_ascii=False)


class FakeModel:
    def __init__(self, outputs=None):
        self.seeds, self.prompts = [], []
        self.outputs = list(outputs) if outputs else []

    def edit(self, image, prompt, seed, steps, *, size=None):
        self.seeds.append(seed)
        self.prompts.append(prompt)
        if self.outputs:
            return self.outputs.pop(0).resize(size)
        return Image.new("RGB", size, "red")


def test_concepts_keep_the_headline_characters():
    ai = FakeAI({"concepts": [{"name": "a", "headline_lines": ["커피 곁의", "딸기 달콤함"]},
                              {"name": "b", "headline_lines": ["커피 옆의", "딸기"]}]})
    concepts = poster_ad.plan_concepts(ai, Image.new("RGB", (8, 8)), FIELDS, BRIEF, load_settings()["poster"])

    assert concepts[0]["headline_lines"] == ["커피 곁의", "딸기 달콤함"]
    assert concepts[1]["headline_lines"] == [BRIEF["headline"]]
    assert '"6,500원"' in ai.requests[0]


def test_wrong_or_extra_lettering_is_caught():
    rule, poster = load_settings()["poster"], Image.new("RGB", (8, 8))

    def read(*lines):
        return poster_ad.wrong_lettering(FakeAI({"lettering": list(lines)}), poster, TEXTS, rule)

    assert read("커피", "곁의 딸기", "달콤함", "딸기 생크림 케이크", "6,500원") is None
    assert read("딸기 생크림 케이크", "6,500원", "커피 곁의", "딸기 달콤함") is None  # 읽는 순서는 상관없습니다
    assert read("커피 겹의", "딸기 달콤함", "딸기 생크림 케이크", "6,500원") is not None
    assert read("커피 곁의 딸기 달콤함", "딸기 생크림 케이크", "6,500원", "SALE") is not None


def test_plate_first_pipeline_styles_all_roles_and_rejects_shifted_or_eroded(tmp_path, monkeypatch):
    settings = load_settings()
    plate = Image.new("RGB", (64, 64), (160, 20, 20))
    shifted = Image.new("RGB", (64, 64), (20, 20, 200))  # 배경이 통째로 밀린 실패 출력
    eroded = plate.copy()  # 글자가 거의 안 그려져 깎인 실패 출력
    aligned = plate.copy()
    ImageDraw.Draw(aligned).rectangle([6, 4, 58, 26], fill=(255, 250, 235))
    ImageDraw.Draw(aligned).rectangle([6, 48, 58, 60], fill=(255, 240, 180))

    def fake_guide(im, items):
        layer = Image.new("RGBA", im.size, (0, 0, 0, 0))
        ImageDraw.Draw(layer).rectangle([8, 6, 56, 20], fill=(255, 250, 235, 255))
        ImageDraw.Draw(layer).rectangle([8, 50, 56, 58], fill=(255, 240, 180, 255))
        masks = [
            np.asarray(layer.getchannel("A"), dtype=np.uint8) > 20,
        ]
        return layer, masks

    monkeypatch.setattr(poster_ad, "render_guide_layer", fake_guide)
    boxes = {"items": [
        {"role": "headline", "text": "커피 겹의", "box": [0.1, 0.08, 0.9, 0.22], "angle": 0, "color": "#FFF5E0", "font": "noto_serif_kr"},
        {"role": "headline", "text": "딸기 달콤함", "box": [0.1, 0.24, 0.9, 0.36], "angle": 0, "color": "#FFF5E0", "font": "noto_serif_kr"},
        {"role": "product", "text": "오타 제품", "box": [0.1, 0.78, 0.50, 0.90], "angle": 0, "color": "#FFF5E0", "font": "noto_serif_kr"},
        {"role": "price", "text": "0원", "box": [0.76, 0.80, 0.90, 0.90], "angle": 0, "color": "#FFF5E0", "font": "noto_serif_kr"},
    ]}
    ai = FakeAI(
        {"lettering": ["SALE"]},  # 첫 번째 바탕에 엉뚱한 글자 → 바탕 재시도
        {"lettering": []},        # 두 번째 바탕 깨끗함 확인
        boxes,                    # 깨끗한 바탕 위 밑그림 배치 (오타·좁은 가격 상자 자동 보정 확인)
        {"lettering": TEXTS},     # 시드 2 검수 통과 (시드 0 배경 이동, 시드 1 글자 깎임으로 건너뜀)
    )
    model = FakeModel([plate, plate, shifted, eroded, aligned])

    assert poster_ad.make_poster(model, ai, Image.new("RGB", (8, 8)), CONCEPT, TEXTS, (64, 64), settings, tmp_path / "c1")
    record = json.loads((tmp_path / "c1" / "poster.json").read_text(encoding="utf-8"))
    assert record["text_ok"] and record["seed"] == settings["generation"]["seed"] + 2
    assert any("배경 이동" in reason for reason in record["misreads"])
    assert any("글자 깎임" in reason for reason in record["misreads"])
    assert [item["text"] for item in record["boxes"]] == ["커피 곁의", "딸기 달콤함", FIELDS["product_name"], "6,500원"]
    price_box = [item["box"] for item in record["boxes"] if item["role"] == "price"][0]
    assert (price_box[2] - price_box[0]) >= 0.259
    assert "Berry Stack" not in record["plate_prompt"] and "Twosome" not in record["plate_prompt"]
    assert "oversized gold numerals" in record["restyle_prompt"] and "embossed cream tracked serif" in record["restyle_prompt"]
    assert (tmp_path / "c1" / "ad.png").is_file()
    assert (tmp_path / "c1" / "plate.png").is_file()
    assert (tmp_path / "c1" / "guide.png").is_file()
    layer = Image.open(tmp_path / "c1" / "text_layer.png")
    assert layer.mode == "RGBA" and layer.getchannel("A").getextrema()[1] > 200


def test_multiline_box_splits_and_distant_smudge_is_blocked():
    ai = FakeAI({"items": [
        {"role": "headline", "text": "커피 곁의\n딸기 달콤함", "box": [0.1, 0.10, 0.9, 0.30], "font": "do_hyeon"},
        {"role": "product", "text": FIELDS["product_name"], "box": [0.3, 0.02, 0.7, 0.08], "font": "pretendard_bold"},
        {"role": "price", "text": "6,500원", "box": [0.6, 0.85, 0.9, 0.93], "font": "pretendard_bold"},
    ]})
    items = poster_ad.plan_guide_boxes(ai, Image.new("RGB", (64, 64)), CONCEPT, TEXTS, load_settings()["poster"])
    assert [it["text"] for it in items if it["role"] == "headline"] == ["커피 곁의", "딸기 달콤함"]
    assert all("\n" not in it["text"] for it in items)

    plate = Image.new("RGB", (256, 256), (220, 210, 200))
    guide_layer = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    ImageDraw.Draw(guide_layer).rectangle([70, 24, 186, 56], fill=(180, 20, 20, 255))
    styled = plate.copy()
    ImageDraw.Draw(styled).rectangle([70, 24, 186, 56], fill=(180, 20, 20))
    # 글자에서 멀리 떨어진 벽 그림자 얼룩 (proximity 게이트로 차단되어야 함)
    ImageDraw.Draw(styled).rectangle([2, 2, 24, 80], fill=(80, 60, 40))
    boxes = [{"role": "headline", "text": "테스트", "box": [0.27, 0.09, 0.73, 0.22]}]
    masks = [np.asarray(guide_layer.getchannel("A"), dtype=np.uint8) > 20]
    _, text_layer, _, min_cov = poster_ad.extract_text_layer(plate, styled, boxes, guide_layer.getchannel("A"), masks)
    alpha = np.asarray(text_layer.getchannel("A"))
    assert min_cov > 0.9
    assert int(alpha[10:40, 4:20].max()) == 0
