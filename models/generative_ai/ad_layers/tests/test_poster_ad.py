import json

from PIL import Image, ImageDraw

from models.generative_ai.ad_layers import poster_ad
from models.generative_ai.ad_layers.layers import load_settings

FIELDS = {"product_name": "딸기 생크림 케이크", "price_krw": 6500}
BRIEF = {"headline": "커피 곁의 딸기 달콤함", "message": "A slice for the coffee break."}
TEXTS = poster_ad.poster_texts(FIELDS, BRIEF["headline"])
CONCEPT = {
    "name": "Berry Stack",
    "archetype": "Twosome luxury cafe seasonal poster",
    "layout": "cake low",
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


def test_clean_draft_saves_plate_and_text_layer(tmp_path):
    settings = load_settings()
    draft = Image.new("RGB", (64, 64), (160, 20, 20))
    ImageDraw.Draw(draft).rectangle([10, 6, 54, 22], fill=(255, 250, 235))
    plate = Image.new("RGB", (64, 64), (160, 20, 20))
    ai = FakeAI({"lettering": TEXTS})
    model = FakeModel([draft, plate])

    assert poster_ad.make_poster(model, ai, Image.new("RGB", (8, 8)), CONCEPT, TEXTS, (64, 64), settings, tmp_path / "c1")
    record = json.loads((tmp_path / "c1" / "poster.json").read_text(encoding="utf-8"))
    assert record["text_ok"] and not record["repaired"]
    assert "Berry Stack" not in record["prompt"] and "Twosome" not in record["prompt"]
    assert "cake low" in record["prompt"] and "oversized gold numerals" in record["prompt"]
    assert any("oversized gold numerals" in p and "embossed cream tracked serif" in p for p in model.prompts)
    assert (tmp_path / "c1" / "ad.png").is_file()
    assert (tmp_path / "c1" / "plate.png").is_file()
    layer = Image.open(tmp_path / "c1" / "text_layer.png")
    assert layer.mode == "RGBA" and layer.getchannel("A").getextrema()[1] > 200


def test_misspelled_draft_repairs_via_guide_and_rejects_shifted_background(tmp_path, monkeypatch):
    settings = load_settings()
    plate = Image.new("RGB", (64, 64), (160, 20, 20))
    draft = plate.copy()
    shifted = Image.new("RGB", (64, 64), (20, 20, 200))  # 배경이 통째로 밀린 실패 출력
    aligned = plate.copy()
    ImageDraw.Draw(aligned).rectangle([8, 6, 56, 20], fill=(255, 250, 235))

    monkeypatch.setattr(poster_ad, "render_guide_layer", lambda im, items: Image.new("RGBA", im.size, (0, 0, 0, 0)))
    boxes = {"items": [
        {"role": "headline", "text": "커피 겹의", "box": [0.1, 0.08, 0.9, 0.22], "angle": 0, "color": "#FFF5E0", "font": "black_han_sans"},
        {"role": "headline", "text": "딸기 달콤함", "box": [0.1, 0.24, 0.9, 0.36], "angle": 0, "color": "#FFF5E0", "font": "black_han_sans"},
        {"role": "product", "text": "오타 제품", "box": [0.1, 0.78, 0.55, 0.9], "angle": 0, "color": "#FFF5E0", "font": "noto_sans_kr"},
        {"role": "price", "text": "0원", "box": [0.6, 0.8, 0.9, 0.9], "angle": 0, "color": "#FFF5E0", "font": "noto_sans_kr"},
    ]}
    ai = FakeAI(
        {"lettering": ["커피 겹의 딸기 달콤함"]},  # 초안 검수 실패
        boxes,                                    # 밑그림 배치 응답 (오타 포함 → 자동 보정 확인)
        {"lettering": TEXTS},                     # 시드 1 검수 통과 (시드 0은 배경 이동으로 건너뜀)
    )
    model = FakeModel([draft, plate, shifted, aligned])

    assert poster_ad.make_poster(model, ai, Image.new("RGB", (8, 8)), CONCEPT, TEXTS, (64, 64), settings, tmp_path / "c1")
    record = json.loads((tmp_path / "c1" / "poster.json").read_text(encoding="utf-8"))
    assert record["text_ok"] and record["repaired"]
    assert record["seed"] == settings["generation"]["seed"] + 1
    assert any("배경 이동" in reason for reason in record["misreads"])
    assert [item["text"] for item in record["boxes"]] == ["커피 곁의", "딸기 달콤함", FIELDS["product_name"], "6,500원"]
    assert ai.models == [settings["poster"]["check_model"]] * 3
    assert any("oversized gold numerals" in p and "embossed cream tracked serif" in p for p in model.prompts)
    assert (tmp_path / "c1" / "ad.png").is_file()
    assert (tmp_path / "c1" / "plate.png").is_file()
    assert (tmp_path / "c1" / "text_layer.png").is_file()
