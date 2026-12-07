import json

from PIL import Image

from models.generative_ai.ad_layers import poster_ad
from models.generative_ai.ad_layers.layers import load_settings

FIELDS = {"product_name": "딸기 생크림 케이크", "price_krw": 6500}
BRIEF = {"headline": "커피 곁의 딸기 달콤함", "message": "A slice for the coffee break."}
TEXTS = poster_ad.poster_texts(FIELDS, BRIEF["headline"])


class FakeAI:
    def __init__(self, *answers):
        self.answers, self.requests, self.models = list(answers), [], []

    def ask(self, step, images, text, *, model=None):
        self.requests.append(text)
        self.models.append(model)
        return json.dumps(self.answers.pop(0), ensure_ascii=False)


class FakeModel:
    def __init__(self):
        self.seeds = []

    def edit(self, image, prompt, seed, steps, *, size=None):
        self.seeds.append(seed)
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
    read = lambda *lines: poster_ad.wrong_lettering(FakeAI({"lettering": list(lines)}), poster, TEXTS, rule)

    assert read("커피", "곁의 딸기", "달콤함", "딸기 생크림 케이크", "6,500원") is None
    assert read("딸기 생크림 케이크", "6,500원", "커피 곁의", "딸기 달콤함") is None  # 읽는 순서는 상관없습니다
    assert read("커피 겹의", "딸기 달콤함", "딸기 생크림 케이크", "6,500원") is not None
    assert read("커피 곁의 딸기 달콤함", "딸기 생크림 케이크", "6,500원", "SALE") is not None


def test_poster_is_redrawn_with_a_new_seed_until_the_lettering_is_right(tmp_path):
    settings = load_settings()
    ai = FakeAI({"lettering": ["커피 겹의 딸기 달콤함"]}, {"lettering": TEXTS})
    model = FakeModel()

    assert poster_ad.make_poster(model, ai, Image.new("RGB", (8, 8)), {"name": "Berry Stack", "layout": "cake low", "headline_lines": ["커피 곁의", "딸기 달콤함"]},
                                 TEXTS, (64, 64), settings, tmp_path / "c1")
    record = json.loads((tmp_path / "c1" / "poster.json").read_text(encoding="utf-8"))
    assert ai.models == [settings["poster"]["check_model"]] * 2
    assert model.seeds == [settings["generation"]["seed"], settings["generation"]["seed"] + 1]
    assert record["text_ok"] and record["seed"] == model.seeds[-1] and len(record["misreads"]) == 1
    assert "Berry Stack" not in record["prompt"] and "cake low" in record["prompt"]
    assert "커피 곁의 / 딸기 달콤함" in record["prompt"] and (tmp_path / "c1" / "ad.png").is_file()
