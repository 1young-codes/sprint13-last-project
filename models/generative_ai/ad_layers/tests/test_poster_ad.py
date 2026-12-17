import json

import numpy as np
import pytest
from PIL import Image, ImageDraw

from models.generative_ai.ad_layers import poster_ad
from models.generative_ai.ad_layers.layers import load_settings

FIELDS = {"product_name": "딸기 생크림 케이크", "price_krw": 6500}
BRIEF = {"headline": "커피 곁의 딸기 달콤함", "message": "A slice for the coffee break."}
TEXTS = poster_ad.poster_texts(FIELDS, BRIEF["headline"])
READY = {"finding": "ready", "observation": "딸기와 크림 층이 선명하다", "keep": "berry and cream"}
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
        self.calls = []

    def ask(self, step, images, text, *, model=None):
        self.calls.append((step, images))
        self.requests.append(text)
        self.models.append(model)
        ans = self.answers.pop(0)
        return ans if isinstance(ans, str) else json.dumps(ans, ensure_ascii=False)


class FakeModel:
    def __init__(self, outputs=None):
        self.seeds, self.prompts, self.images = [], [], []
        self.outputs = list(outputs) if outputs else []

    def edit(self, image, prompt, seed, steps, *, size=None):
        self.seeds.append(seed)
        self.prompts.append(prompt)
        self.images.append(image)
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
    assert read("딸기 생크림 케이크", "6,500원", "커피 곁의", "딸기 달콤함") is None  # 역할 간 읽기 순서는 달라도 통과
    assert read("6,500원", "커피 곁의 딸기 달콤함", "딸기 생크림 케이크") is None
    assert read("커피 겹의", "딸기 달콤함", "딸기 생크림 케이크", "6,500원") is not None
    assert read("커피 의곁", "딸기 달콤함", "딸기 생크림 케이크", "6,500원") is not None  # 역할 내 글자 순서 바뀜 차단
    assert read("커피 곁의 딸기 달콤함", "딸기 생크림 케이크", "5,600원") is not None  # 가격 숫자 순서 바뀜 차단
    assert read("커피 곁의 딸기 달콤함", "딸기 생크림 케이크", "6,500") is not None  # '원' 누락 차단
    assert read("커피 곁의 딸기 달콤함", "딸기 생크림 케이크", "6,500원", "SALE") is not None
    assert poster_ad.wrong_lettering(FakeAI("not json"), poster, TEXTS, rule) == "(판독 응답 오류)"
    assert poster_ad.wrong_lettering(FakeAI({"wrong_key": []}), poster, TEXTS, rule) == "(판독 응답 오류)"


def test_two_columns_accept_only_intact_printed_lines_in_role_order():
    title, product, price = TEXTS
    first, last = "커피 곁의", "딸기 달콤함"
    printed = [[first, last], [product], [price]]
    across = [product, first, price, last]
    assert not poster_ad.lettering_matches(across, TEXTS)
    ai = FakeAI({"lettering": across})
    wrong, seen = poster_ad._check_lettering(
        ai, Image.new("RGB", (8, 8)), TEXTS, load_settings()["poster"], printed_lines=printed)
    assert wrong is None and seen == across
    assert all(part not in ai.requests[0] for part in across)
    for misread in ([product, last, price, first], [product, first, "6,500", last],
                    [product, first, "5,600원", last], [product, first, price, "딸기 달콤항"],
                    [product, "커피", price, "곁의 딸기 달콤함"], across + ["SALE"]):
        assert not poster_ad.lettering_matches(misread, TEXTS, printed_lines=printed)
    printed[1] = ["딸기 생크림", "케이크"]
    both = [first, "딸기 생크림", last, "케이크", price]
    assert poster_ad.lettering_matches(both, TEXTS, printed_lines=printed)
    assert not poster_ad.lettering_matches(both, [title, "딸기 케이크", price], printed_lines=printed)


def test_plate_first_pipeline_highcontrast_headline_and_rejects_polluted_or_empty(tmp_path, monkeypatch):
    settings = load_settings()
    plate = Image.new("RGB", (64, 64), (160, 20, 20))
    polluted_bg = Image.new("RGB", (64, 64), (120, 120, 120))  # 순수 검정 바탕이 오염된 실패 출력
    empty_black = Image.new("RGB", (64, 64), (0, 0, 0))        # 글자가 사라진 빈 출력
    styled_headline = Image.new("RGB", (64, 64), (0, 0, 0))
    ImageDraw.Draw(styled_headline).rectangle([10, 18, 54, 46], fill=(255, 245, 225))

    def fake_blueprint(hboxes, size, bg_is_black, gap_ratio=0.14, target_aspect=None, blueprint_font="pretendard_medium"):
        bp = Image.new("RGB", size, (0, 0, 0) if bg_is_black else (255, 255, 255))
        ImageDraw.Draw(bp).rectangle([12, 20, 52, 44], fill=(255, 245, 225) if bg_is_black else (30, 25, 20))
        return bp, {"blueprint_font": "pretendard_bold", "bg_rgb": [0, 0, 0] if bg_is_black else [255, 255, 255]}

    def fake_support(im, items):
        layer = Image.new("RGBA", im.size, (0, 0, 0, 0))
        ImageDraw.Draw(layer).rectangle([8, 50, 56, 58], fill=(255, 240, 180, 255))
        return layer, [np.asarray(layer.getchannel("A"), dtype=np.uint8) > 20]

    monkeypatch.setattr(poster_ad, "render_headline_blueprint", fake_blueprint)
    monkeypatch.setattr(poster_ad, "render_guide_layer", fake_support)
    boxes = {"items": [
        {"role": "headline", "text": "커피 겹의", "box": [0.1, 0.08, 0.9, 0.22], "angle": 0, "color": "#FFF5E0", "font": "noto_serif_kr"},
        {"role": "headline", "text": "딸기 달콤함", "box": [0.1, 0.24, 0.9, 0.36], "angle": 0, "color": "#FFF5E0", "font": "noto_serif_kr"},
        {"role": "product", "text": "오타 제품", "box": [0.1, 0.78, 0.50, 0.90], "angle": 0, "color": "#FFF5E0", "font": "noto_serif_kr"},
        {"role": "price", "text": "0원", "box": [0.76, 0.80, 0.90, 0.90], "angle": 0, "color": "#FFF5E0", "font": "noto_serif_kr"},
    ]}
    ai = FakeAI(
        {"lettering": ["SALE"]},  # 첫 번째 바탕에 엉뚱한 글자 → 바탕 재시도
        {"lettering": []},        # 두 번째 바탕 깨끗함 확인
        READY,
        boxes,                    # 깨끗한 바탕 위 밑그림 배치 (문구 보정과 가격 상자 위치 보존 확인)
        {"lettering": ["커피 곁의", "딸기 달콤함"]},  # 시드 2 원본 고해상도 제목 OCR 통과
        {"lettering": TEXTS},     # 시드 2 검수 통과 (시드 0 바탕 오염, 시드 1 빈 제목으로 건너뜀)
        READY,
    )
    model = FakeModel([plate, plate, polluted_bg, empty_black, styled_headline])

    assert poster_ad.make_poster(model, ai, Image.new("RGB", (8, 8)), CONCEPT, TEXTS, (64, 64), settings, tmp_path / "c1")
    record = json.loads((tmp_path / "c1" / "poster.json").read_text(encoding="utf-8"))
    assert record["ok"] and record["status"] == "ok" and record["plate_clean"] is True
    assert record["product_verified"] and record["style_verified"]
    assert record["headline_render_mode"] == "qwen_highcontrast_block"
    assert record["headline_input"] == "guide" and len(model.images[-1].getcolors()) > 1
    assert record["support_render_mode"] == "pil_raster_2d"
    assert record["bg_mode"] == "pure_black"
    assert record["text_ok"] and record["seed"] == settings["generation"]["seed"] + 2
    assert len(record["attempts"]) == 3
    assert [a["raw_file"] for a in record["attempts"]] == ["raw_s0.png", "raw_s1.png", "raw_s2.png"]
    assert all((tmp_path / "c1" / a["raw_file"]).is_file() for a in record["attempts"])
    assert record["attempts"][0]["raw_ocr_checked"] is False and record["attempts"][0]["ocr_checked"] is False
    assert record["attempts"][2]["raw_ocr_checked"] is True and record["attempts"][2]["raw_ocr_ok"] is True
    assert record["attempts"][2]["ocr_checked"] is True
    assert any("바탕 오염" in reason for reason in record["misreads"])
    assert any("제목 추출 부족" in reason for reason in record["misreads"])
    assert [item["text"] for item in record["boxes"]] == ["커피 곁의", "딸기 달콤함", FIELDS["product_name"], "6,500원"]
    price_box = [item["box"] for item in record["boxes"] if item["role"] == "price"][0]
    assert price_box == boxes["items"][-1]["box"]
    assert "Berry Stack" not in record["plate_prompt"] and "Twosome" not in record["plate_prompt"]
    assert "champagne gold foil editorial serif" in record["headline_prompt"]
    assert (tmp_path / "c1" / "ad.png").is_file()
    assert not (tmp_path / "c1" / "failed_ad.png").is_file()
    assert poster_ad.is_poster_completed(tmp_path / "c1")
    assert (tmp_path / "c1" / "plate.png").is_file()
    assert (tmp_path / "c1" / "guide.png").is_file()
    layer = Image.open(tmp_path / "c1" / "text_layer.png")
    assert layer.mode == "RGBA" and layer.getchannel("A").getextrema()[1] > 200


def test_noop_guide_return_is_rejected_and_not_marked_completed(tmp_path, monkeypatch):
    settings = load_settings()
    plate = Image.new("RGB", (64, 64), (40, 30, 30))

    def fake_blueprint(hboxes, size, bg_is_black, gap_ratio=0.14, target_aspect=None, blueprint_font="pretendard_medium"):
        bp = Image.new("RGB", size, (0, 0, 0))
        ImageDraw.Draw(bp).rectangle([10, 18, 54, 46], fill=(255, 250, 235))
        return bp, {"blueprint_font": "pretendard_bold"}

    def fake_support(im, items):
        layer = Image.new("RGBA", im.size, (0, 0, 0, 0))
        ImageDraw.Draw(layer).rectangle([8, 50, 56, 58], fill=(255, 250, 235, 255))
        return layer, [np.asarray(layer.getchannel("A"), dtype=np.uint8) > 20]

    class NoOpModel:
        def edit(self, image, prompt, seed, steps, *, size=None):
            if "Transform this photograph" in prompt:
                return plate.resize(size)
            return image.resize(size)  # guide 그대로 반환(무변환)

    monkeypatch.setattr(poster_ad, "render_headline_blueprint", fake_blueprint)
    monkeypatch.setattr(poster_ad, "render_guide_layer", fake_support)
    boxes = {"items": [
        {"role": "headline", "text": BRIEF["headline"], "box": [0.1, 0.1, 0.9, 0.25], "font": "do_hyeon"},
        {"role": "product", "text": FIELDS["product_name"], "box": [0.2, 0.3, 0.8, 0.4], "font": "pretendard_bold"},
        {"role": "price", "text": "6,500원", "box": [0.5, 0.8, 0.9, 0.9], "font": "pretendard_bold"},
    ]}
    ai = FakeAI({"lettering": []}, READY, boxes)

    ok = poster_ad.make_poster(NoOpModel(), ai, plate, CONCEPT, TEXTS, (64, 64), settings, tmp_path / "noop")
    assert ok is False
    record = json.loads((tmp_path / "noop" / "poster.json").read_text(encoding="utf-8"))
    assert record["ok"] is False and record["status"] == "failed" and record["text_ok"] is False
    assert len(record["attempts"]) == settings["poster"]["tries"]
    assert all(a["noop_guide"] is True and a["ocr_checked"] is False for a in record["attempts"])
    assert all((tmp_path / "noop" / a["raw_file"]).is_file() for a in record["attempts"])
    assert not (tmp_path / "noop" / "ad.png").is_file()
    assert (tmp_path / "noop" / "failed_ad.png").is_file()
    assert not poster_ad.is_poster_completed(tmp_path / "noop")

    # 작은 획 변화(4x4 픽셀)는 exact no-op로 오판하지 않아야 함
    guide_img = Image.new("RGB", (128, 128), (0, 0, 0))
    ImageDraw.Draw(guide_img).rectangle([30, 30, 70, 70], fill=(255, 255, 255))
    edited_img = guide_img.copy()
    ImageDraw.Draw(edited_img).rectangle([30, 30, 33, 33], fill=(0, 0, 0))
    assert poster_ad.is_exact_noop(guide_img, guide_img.copy()) == (True, 0.0)
    is_noop, max_diff = poster_ad.is_exact_noop(guide_img, edited_img)
    assert is_noop is False and max_diff == 255.0


def test_plan_guide_boxes_recovers_missing_headline_without_duplicating_product():
    ai = FakeAI({"items": [
        {"role": "product", "text": FIELDS["product_name"], "box": [0.2, 0.05, 0.8, 0.12], "font": "pretendard_bold"},
        {"role": "price", "text": "6,500원", "box": [0.6, 0.85, 0.92, 0.93], "font": "pretendard_bold"},
    ]})
    items = poster_ad.plan_guide_boxes(ai, Image.new("RGB", (64, 64)), CONCEPT, TEXTS, load_settings()["poster"])
    roles = [it["role"] for it in items]
    assert roles.count("headline") == len(CONCEPT["headline_lines"])
    assert roles.count("product") == 1
    assert roles.count("price") == 1
    assert poster_ad.squeeze("".join(it["text"] for it in items if it["role"] == "headline")) == poster_ad.squeeze(TEXTS[0])
    assert all(it.get("fallback") is True for it in items if it["role"] == "headline")
    assert all(not it.get("fallback") for it in items if it["role"] in ("product", "price"))


def test_make_plate_checks_third_attempt_and_rejects_parse_error(tmp_path):
    settings = load_settings()
    plate = Image.new("RGB", (64, 64), (160, 20, 20))
    # 3회 모두 판독 호출(마지막 3회차도 미검사하지 않음), 파싱 실패는 깨끗한 배경으로 취급하지 않음
    ai_dirty = FakeAI({"lettering": ["SALE"]}, {"lettering": ["NEW"]}, "broken json")
    model_dirty = FakeModel([plate, plate, plate])
    ok = poster_ad.make_poster(model_dirty, ai_dirty, plate, CONCEPT, TEXTS, plate.size, settings, tmp_path / "dirty_plate")
    assert ok is False
    assert len(model_dirty.seeds) == len(ai_dirty.requests) == 3
    rec = json.loads((tmp_path / "dirty_plate" / "poster.json").read_text(encoding="utf-8"))
    assert rec["plate_clean"] is False and rec["plate_tries"] == 3 and rec["ok"] is False
    assert rec["plate_lettering"] is None and rec["attempts"] == []
    assert not (tmp_path / "dirty_plate" / "ad.png").is_file()
    assert (tmp_path / "dirty_plate" / "failed_ad.png").is_file()
    assert not poster_ad.is_poster_completed(tmp_path / "dirty_plate")


def test_missing_component_retries_photo_with_evidence_before_lettering():
    original = Image.new("RGB", (90, 80), "red")
    missing = Image.new("RGB", (64, 64), "white")
    restored = Image.new("RGB", missing.size, "green")
    problem = {"finding": "photo", "observation": "곁들임이 사라졌다",
               "keep": "the pan", "fix": "restore both side dishes"}
    ai = FakeAI({"lettering": []}, problem, {"lettering": []}, READY)
    model = FakeModel([missing, restored])
    texts = ["깍두기와 단무지 곁들인 한 상", "로제 떡볶이", "9,500원"]
    result, checks = poster_ad.make_plate(model, ai, original, {}, missing.size, load_settings(), texts)
    assert result.getpixel((0, 0)) == restored.getpixel((0, 0))
    assert [c["review"]["finding"] for c in checks] == ["photo", "ready"]
    assert texts[0] in ai.requests[1] and texts[1] in ai.requests[1]
    source, candidate = ai.calls[1][1]
    assert source.shape[:2] == (80, 90) and candidate.shape[:2] == (64, 64)
    assert problem["fix"] in model.prompts[1] and problem["keep"] in model.prompts[1]


@pytest.mark.parametrize("review", [
    "broken", {"finding": "ready", "observation": " ", "keep": "cake"},
    {**READY, "finding": "support", "fix": "change price"},
    {**READY, "finding": "hold", "fix": "verify claim"},
    {**READY, "finding": "photo", "fix": "restore the missing berry"},
])
def test_unverified_product_never_reaches_lettering(tmp_path, review):
    plate = Image.new("RGB", (64, 64))
    count = 3 if isinstance(review, dict) and review.get("finding") == "photo" else 1
    ai = FakeAI(*([{"lettering": []}, review] * count))
    model = FakeModel()
    assert not poster_ad.make_poster(model, ai, plate, CONCEPT, TEXTS, plate.size, load_settings(), tmp_path)
    meta = json.loads((tmp_path / "poster.json").read_text(encoding="utf-8"))
    assert meta["plate_clean"] and not meta["product_verified"] and not meta["ok"]
    assert len(model.seeds) == count and not (tmp_path / "ad.png").exists()


@pytest.mark.parametrize("finding", ["ready", "price", "support", "headline", "hold", "error", "strokes", "price_ocr", "dark_edge", "refine", "unresolved", "next_role"])
def test_visual_review_routes_only_the_affected_layer(tmp_path, monkeypatch, finding):
    plate = Image.new("RGB", (400, 400), "#222222")
    styled = Image.new("RGB", plate.size, "black")
    ImageDraw.Draw(styled).rectangle([45, 30, 350, 140], fill="white")
    boxes = {"items": [
        {"role": "headline", "text": TEXTS[0], "box": [0.1, 0.1, 0.9, 0.35], "color": "#FFFFFF"},
        {"role": "product", "text": TEXTS[1], "box": [0.1, 0.6, 0.9, 0.7]},
        {"role": "price", "text": TEXTS[2], "box": [0.1, 0.8, 0.5, 0.9]},
    ]}
    def blueprint(*args, blueprint_font, **kwargs):
        return (styled if blueprint_font == "pretendard_bold" else Image.new("RGB", plate.size)), {}

    monkeypatch.setattr(poster_ad, "render_headline_blueprint", blueprint)
    monkeypatch.setattr(poster_ad, "_has_support_overlap", lambda *a: True)

    def render(image, items):
        layer = Image.new("RGBA", image.size)
        x = int(items[-1]["box"][0] * image.width)
        if finding == "next_role":
            px = int(items[0]["box"][0] * image.width)
            ImageDraw.Draw(layer).rectangle([px, 200, px + 30, 240], fill="white")
        ImageDraw.Draw(layer).rectangle([x, 320, x + 40, 350], fill="white")
        return layer, []

    monkeypatch.setattr(poster_ad, "render_guide_layer", render)
    review = {**READY, "finding": finding, "fix": "increase contrast"} if finding != "error" else {}
    answers = [{"lettering": []}, READY, boxes, {"lettering": TEXTS[:1]}, {"lettering": TEXTS}, review]
    if finding in ("refine", "unresolved", "next_role"):
        answers[-1] = {**review, "finding": "price"}
        moved = {**boxes["items"][-1], "box": [0.4, 0.8, 0.9, 0.9], "color": "#440022"}
        refine = {**review, "finding": "price", "fix": "move it left"}
        shift = {**moved, "move_only": True, "box": [0.2, 0.8, 0.3, 0.9], "color": "#FFFFFF"}
        answers.extend([{"items": [moved]}, {"lettering": TEXTS}, refine,
                        {"items": [shift]}, {"items": boxes["items"]},
                        {"pick": "local" if finding == "refine" else "joint", "reason": "가격 여백"},
                        {"lettering": TEXTS}, READY if finding == "refine" else refine])
    if finding == "next_role":
        answers[-1] = {**review, "finding": "product", "fix": "Reposition the product name"}
        other = {**boxes["items"][1], "box": [0.3, 0.55, 0.7, 0.6]}
        answers.extend([{"items": [other]}, {"lettering": TEXTS}, READY])
    if finding == "price_ocr":
        answers[-2:] = [{"lettering": [*TEXTS[:2], "6,800원"]}]
    if finding == "dark_edge":
        answers.extend([{"lettering": TEXTS}, READY])
    if finding in ("price", "support", "price_ocr"):
        moved = {**boxes["items"][-1], "box": [0.5, 0.8, 0.9, 0.9]}
        other = {**boxes["items"][1], "box": [0.3, 0.5, 0.7, 0.6]}
        answers.extend([{"items": [other, moved]}, {"lettering": TEXTS}, READY])
    if finding in ("headline", "strokes"):
        answers.extend([{"lettering": TEXTS[:1]}, {"lettering": TEXTS}, READY])
    ai = FakeAI(*answers)
    model = FakeModel([plate, styled, styled])
    ok = poster_ad.make_poster(model, ai, plate, CONCEPT, TEXTS, plate.size, load_settings(), tmp_path)
    meta = json.loads((tmp_path / "poster.json").read_text(encoding="utf-8"))
    assert ok == (finding not in ("hold", "error", "unresolved")) == meta["style_verified"]
    assert meta["text_ok"] and meta["support_overlap_unresolved"]
    assert (tmp_path / "ad.png").exists() == ok
    assert len(model.seeds) == (3 if finding == "headline" else 2)
    assert not ai.answers and ai.calls[-1][1][2].shape[:2] == (360, 360)
    if finding in ("refine", "unresolved", "next_role"):
        attempt = meta["attempts"][0]
        assert attempt["before_support"]["candidate_file"] == "candidate_s0.png"
        assert attempt["support_history"][1]["candidate_file"] == "candidate_s0_support.png"
        if finding != "next_role":
            assert attempt["candidate_file"] == "candidate_s0_support_refined.png"
        if finding == "next_role":
            history = attempt["support_history"]
            assert [step["review"]["finding"] for step in history] == ["price", "price", "product"]
            assert attempt["support_boxes"][0] == other
            assert all((tmp_path / step["candidate_file"]).is_file() for step in history)
            return
        if finding == "refine":
            assert attempt["support_boxes"][-1]["box"] == pytest.approx([0.2, 0.8, 0.7, 0.9])
            assert attempt["support_boxes"][-1]["color"] == "#440022"
        else:
            assert attempt["support_boxes"][-1]["box"] == boxes["items"][-1]["box"]
            assert attempt["support_comparison"]["pick"] == "joint"
        assert [len(ims) for step, ims in ai.calls if step == "poster_guide_boxes"] == [1, 2, 2, 2]
        assert "move it left" in ai.requests[-5]
        assert "Earlier labels" in ai.requests[-5] and "Earlier labels" not in ai.requests[-8]
        assert "Recompose product and price" in ai.requests[-4]
        assert ai.calls[-3][0] == "poster_support_options" and len(ai.calls[-3][1]) == 3
    if finding in ("price", "support", "headline"):
        assert len(ai.calls[-1][1]) == 6 and review["fix"] in ai.requests[-1]
        assert review["fix"] in (model.prompts[-1] if finding == "headline" else ai.requests[-3])
    if finding in ("price", "support"):
        attempt = meta["attempts"][0]
        before = attempt["before_support"]
        assert before["review"]["finding"] == finding
        assert (before["support_boxes"][0] == attempt["support_boxes"][0]) == (finding == "price")
        assert (tmp_path / "candidate_s0_support.png").exists()
        assert (tmp_path / "candidate_s0.png").read_bytes() != (tmp_path / "ad.png").read_bytes()
    if finding == "strokes":
        assert meta["attempts"][0]["lettering_mismatch"] and meta["attempts"][0]["ocr_ok"]
        assert meta["headline_render_mode"] == "typeset_repair"
        assert [len(images) for step, images in ai.calls if step == "poster_review"] == [5, 6]
    if finding == "dark_edge":
        assert meta["attempts"][0]["before_edge"]["review"]["finding"] == finding
        old, new = (np.asarray(Image.open(tmp_path / f"candidate_s0{x}.png")) for x in ("", "_edge"))
        assert np.any(old != new)
        assert np.array_equal(old[np.all(old == 34, axis=2)], new[np.all(old == 34, axis=2)])
    if finding == "price_ocr":
        before = meta["attempts"][0]["before_support"]
        assert not before["ocr_ok"] and before["review"]["finding"] == "price"
        assert meta["attempts"][0]["ocr_ok"]


def test_is_poster_completed_rejects_stale_ad_with_failed_metadata(tmp_path):
    cdir = tmp_path / "stale"
    cdir.mkdir()
    Image.new("RGB", (8, 8)).save(cdir / "ad.png")
    for raw_meta in ("null", "[]", "123", '"ok"', "{bad json"):
        (cdir / "poster.json").write_text(raw_meta, encoding="utf-8")
        assert poster_ad.is_poster_completed(cdir) is False
    (cdir / "poster.json").write_text(json.dumps({"text_ok": False}), encoding="utf-8")
    assert poster_ad.is_poster_completed(cdir) is False
    (cdir / "poster.json").write_text(json.dumps({"ok": False, "text_ok": True}), encoding="utf-8")
    assert poster_ad.is_poster_completed(cdir) is False
    (cdir / "poster.json").write_text(json.dumps({"ok": True, "text_ok": True}), encoding="utf-8")
    assert poster_ad.is_poster_completed(cdir) is False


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


def test_extract_headline_bw_preserves_multicolor_and_interior_opacity():
    # 순수 검정 바탕: 밝은 크림 + 빨간 포인트 모두 추출, 테두리 alpha=0, 내부 alpha=255
    black_canvas = Image.new("RGB", (128, 128), (0, 0, 0))
    draw = ImageDraw.Draw(black_canvas)
    draw.rectangle([20, 40, 60, 88], fill=(255, 243, 220))
    draw.rectangle([72, 40, 108, 88], fill=(214, 38, 42))
    rgba_b, meta_b = poster_ad.extract_headline_bw(black_canvas, bg_is_black=True)
    ab = np.asarray(rgba_b.getchannel("A"))
    assert meta_b["bg_mode"] == "pure_black" and meta_b["border_p99"] == 0.0
    assert int(ab[0, 0]) == 0 and int(ab[64, 40]) == 255 and int(ab[64, 90]) == 255

    # 순수 흰 바탕: 어두운 에스프레소 + 버건디 모두 추출, 내부 코어 불투명 유지
    white_canvas = Image.new("RGB", (128, 128), (255, 255, 255))
    draw_w = ImageDraw.Draw(white_canvas)
    draw_w.rectangle([20, 40, 60, 88], fill=(53, 36, 28))
    draw_w.rectangle([72, 40, 108, 88], fill=(155, 28, 42))
    rgba_w, meta_w = poster_ad.extract_headline_bw(white_canvas, bg_is_black=False)
    aw = np.asarray(rgba_w.getchannel("A"))
    assert meta_w["bg_mode"] == "pure_white" and meta_w["border_p99"] == 0.0
    assert int(aw[0, 0]) == 0 and int(aw[64, 40]) == 255 and int(aw[64, 90]) == 255

    # 테두리 모서리(0,0)에 border_max=10 잡음이 있어도 floor가 border_max+2로 차단해 crop이 [0,0,...]으로 붕괴하지 않아야 함
    white_noisy = Image.new("RGB", (128, 128), (255, 255, 255))
    white_noisy.putpixel((0, 0), (245, 245, 245))  # border_max = 10
    ImageDraw.Draw(white_noisy).rectangle([40, 48, 88, 80], fill=(35, 30, 28))
    rgba_n, meta_n = poster_ad.extract_headline_bw(white_noisy, bg_is_black=False)
    assert meta_n["border_max"] == 10.0 and meta_n["floor"] >= 12.0
    assert int(np.asarray(rgba_n.getchannel("A"))[0, 0]) == 0
    _, pinfo = poster_ad.place_headline_block(rgba_n, [{"box": [0.1, 0.1, 0.9, 0.3], "align": "center"}], (128, 128))
    assert pinfo["source_crop_xyxy"][0] >= 35 and pinfo["source_crop_xyxy"][1] >= 40

    # 회귀 (Codex 독립 반례): 모서리 1px 극단 이상치(255, 검정 점)가 전역 floor를 폭등시켜 본문 전체를 지우지 않아야 함
    white_outlier = Image.new("RGB", (128, 128), (255, 255, 255))
    white_outlier.putpixel((0, 0), (0, 0, 0))  # border_max = 255, border_p99 = 0
    ImageDraw.Draw(white_outlier).rectangle([40, 48, 88, 80], fill=(35, 30, 28))
    rgba_o, meta_o = poster_ad.extract_headline_bw(white_outlier, bg_is_black=False)
    assert meta_o["border_max"] == 255.0 and meta_o["floor"] <= 24.0 and meta_o["fg_ratio"] > 0.05
    _, pinfo_o = poster_ad.place_headline_block(rgba_o, [{"box": [0.1, 0.1, 0.9, 0.3], "align": "center"}], (128, 128))
    assert pinfo_o["source_crop_xyxy"][0] >= 35 and pinfo_o["source_crop_xyxy"][1] >= 40

    # 회귀 (Codex 독립 반례): 본문 위 2px 높이 분리 획(y=15..16)은 고립 1px 필터에서 누락되지 않고 크롭에 포함되어야 함
    thin_stroke = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
    draw_t = ImageDraw.Draw(thin_stroke)
    draw_t.rectangle([40, 40, 88, 80], fill=(255, 255, 255, 255))
    draw_t.rectangle([50, 15, 78, 16], fill=(255, 255, 255, 255))
    thin_stroke.putpixel((0, 0), (255, 255, 255, 255))  # 고립 1px 점만 제외
    _, pinfo_t = poster_ad.place_headline_block(thin_stroke, [{"box": [0.1, 0.1, 0.9, 0.4], "align": "center"}], (128, 128))
    assert pinfo_t["source_crop_xyxy"][1] <= 15 and pinfo_t["source_crop_xyxy"][0] >= 35


def test_resolve_support_overlaps_pushes_colliding_product_below_headline():
    support = [
        {"role": "product", "text": "상품명", "box": [0.2, 0.16, 0.8, 0.21]},
        {"role": "price", "text": "6,500원", "box": [0.2, 0.85, 0.8, 0.92]},
    ]
    adjusted, unresolved = poster_ad._resolve_support_overlaps(support, [200, 40, 800, 200], (1024, 1024))
    assert unresolved is False
    # 제목 하단(200px) + 여백(12px) 아래로 밀려야 하며, 안 겹치는 가격은 유지
    assert adjusted[0]["box"][1] * 1024 >= 211.0
    assert adjusted[1]["box"] == support[1]["box"]

    # 회귀 1 (Codex 독립 재현): product가 아래로 밀려도 price와 포개지지 않아야 함
    stacked = [
        {"role": "product", "text": "제품명", "box": [0.2, 0.15, 0.8, 0.25]},
        {"role": "price", "text": "6,500원", "box": [0.2, 0.32, 0.8, 0.42]},
    ]
    res_stacked, unres_stacked = poster_ad._resolve_support_overlaps(stacked, [20, 10, 80, 30], (100, 100))
    assert unres_stacked is False
    assert res_stacked[0]["box"][1] >= 0.339
    assert res_stacked[1]["box"][1] >= res_stacked[0]["box"][3] + 0.039

    # 회귀 2 (Codex 독립 재현): 하단 제목과 겹치는 price는 하단 클램프로 다시 겹치지 않고 위로 이동해야 함
    bottom_case = [{"role": "price", "text": "6,500원", "box": [0.2, 0.88, 0.8, 0.94]}]
    res_bottom, unres_bottom = poster_ad._resolve_support_overlaps(bottom_case, [20, 85, 80, 93], (100, 100))
    assert unres_bottom is False
    assert res_bottom[0]["box"][3] <= 0.811

    # 회귀 3: 위/아래 모두 빈자리가 없으면 unresolved=True로 솔직히 기록
    impossible = [{"role": "price", "text": "6,500원", "box": [0.2, 0.10, 0.8, 0.25]}]
    _, unres_imp = poster_ad._resolve_support_overlaps(impossible, [10, 5, 90, 92], (100, 100))
    assert unres_imp is True


def test_lettering_accepts_decomposed_hangul_but_not_missing_strokes():
    assert poster_ad.lettering_matches(["듬뿍 올려"], ["듬뿍 올려"])
    assert not poster_ad.lettering_matches(["듬뿍 을려"], ["듬뿍 올려"])


def test_isolated_reading_hides_copy_and_confirms_suspected_strokes():
    alpha = Image.new("RGBA", (120, 48))
    draw = ImageDraw.Draw(alpha)
    for x in (10, 70):
        draw.rectangle((x, 5, x + 39, 40), fill="white")
    rule = load_settings()["poster"]
    for actual in ("올", "을"):
        ai = FakeAI({"lettering": ["려", "을"]}, {"glyph": actual})
        result = poster_ad._check_strokes(ai, alpha, ["올려"], rule)
        assert (result is None) == (actual == "올")
        assert "올려" not in ai.requests[0]
        assert ai.calls[1][1][0].shape == (176, 176, 3)
    # 획이 붙어 경계를 알 수 없으면 억지로 잘라서 오독을 유도하지 않습니다.
    draw.rectangle((35, 10, 80, 20), fill="white")
    assert poster_ad._isolated_letters(alpha, ["올려"]) is None


def test_raw_headline_ocr_rejects_typo_before_full_poster_ocr(tmp_path, monkeypatch):
    settings = load_settings()
    settings["poster"]["tries"] = 2
    plate = Image.new("RGB", (64, 64), (30, 30, 30))
    styled_bad = Image.new("RGB", (64, 64), (0, 0, 0))
    ImageDraw.Draw(styled_bad).rectangle([10, 18, 54, 46], fill=(255, 245, 225))
    styled_ok = Image.new("RGB", (64, 64), (0, 0, 0))
    ImageDraw.Draw(styled_ok).rectangle([10, 16, 54, 48], fill=(255, 245, 225))

    def fake_blueprint(hboxes, size, bg_is_black, gap_ratio=0.14, target_aspect=None, blueprint_font="pretendard_medium"):
        bp = Image.new("RGB", size, (0, 0, 0))
        ImageDraw.Draw(bp).rectangle([12, 20, 52, 44], fill=(255, 245, 225))
        return bp, {"blueprint_font": "pretendard_light"}

    def fake_support(im, items):
        layer = Image.new("RGBA", im.size, (0, 0, 0, 0))
        ImageDraw.Draw(layer).rectangle([8, 50, 56, 58], fill=(255, 245, 225, 255))
        return layer, [np.asarray(layer.getchannel("A"), dtype=np.uint8) > 20]

    monkeypatch.setattr(poster_ad, "render_headline_blueprint", fake_blueprint)
    monkeypatch.setattr(poster_ad, "render_guide_layer", fake_support)
    boxes = {"items": [
        {"role": "headline", "text": "커피 곁의", "box": [0.1, 0.08, 0.9, 0.22], "color": "#FFF5E0", "font": "noto_serif_kr"},
        {"role": "headline", "text": "딸기 달콤함", "box": [0.1, 0.24, 0.9, 0.36], "color": "#FFF5E0", "font": "noto_serif_kr"},
        {"role": "product", "text": FIELDS["product_name"], "box": [0.1, 0.72, 0.5, 0.80], "color": "#FFF5E0", "font": "noto_serif_kr"},
        {"role": "price", "text": "6,500원", "box": [0.6, 0.82, 0.9, 0.90], "color": "#FFF5E0", "font": "noto_serif_kr"},
    ]}
    ai = FakeAI(
        {"lettering": []},                       # plate clean
        READY,
        boxes,
        {"lettering": ["커피 겹의", "딸기 달콤함"]},  # seed 0: 원본 고해상도 raw OCR에서 오타 적발 → 최종 OCR 생략 후 재시도
        {"lettering": ["커피 곁의", "딸기 달콤함"]},  # seed 1: raw OCR 통과
        {"lettering": TEXTS},                    # seed 1: 최종 포스터 OCR 통과
        READY,
    )
    model = FakeModel([plate, styled_bad, styled_ok])
    assert poster_ad.make_poster(model, ai, plate, CONCEPT, TEXTS, (64, 64), settings, tmp_path / "raw_ocr")
    rec = json.loads((tmp_path / "raw_ocr" / "poster.json").read_text(encoding="utf-8"))
    assert rec["ok"] is True and len(rec["attempts"]) == 2
    assert rec["attempts"][0]["raw_ocr_checked"] is True and rec["attempts"][0]["raw_ocr_ok"] is False
    assert rec["attempts"][0]["ocr_checked"] is False and "원본 제목 오독" in rec["attempts"][0]["reason"]
    assert rec["attempts"][1]["raw_ocr_ok"] is True and rec["attempts"][1]["ocr_ok"] is True
    assert rec["headline_render_mode"] == "typeset_repair"
    assert rec["attempts"][1]["repair_font"] == "pretendard_bold"
    assert len(model.prompts) == 2  # 사진과 첫 제목만 모델을 호출합니다.


def test_outline_surrounds_every_component_of_a_syllable():
    title, _ = poster_ad.render_headline_blueprint(
        [{"text": "녹아내린", "color": "#E93924", "outline_color": "#321A12"}],
        (1024, 1024), False, blueprint_font="black_han_sans",
    )
    red = np.array(title)[:, :, 0]
    fill = (red > 200) & (np.array(title)[:, :, 1] < 90)
    assert fill.any()
    assert not (fill[:, :-1] & (red[:, 1:] == 255)).any()


def test_blueprint_uses_medium_weight_and_outline_badge_is_flat_2d_frame():
    hboxes = [{"role": "headline", "text": "두툼한 차슈", "color": "#FFFFFF", "align": "center"}]
    bp_med, geom = poster_ad.render_headline_blueprint(hboxes, (512, 512), bg_is_black=True)
    assert geom["blueprint_font"] == "pretendard_medium"
    # Medium 가변 축이 실제로 적용되어 Light보다 잉크 픽셀이 많아야 함
    med_img = Image.new("L", (256, 128), 0)
    light_img = Image.new("L", (256, 128), 0)
    ImageDraw.Draw(med_img).text((16, 16), "두툼한", font=poster_ad.load_guide_font("pretendard_medium", 64), fill=255)
    ImageDraw.Draw(light_img).text((16, 16), "두툼한", font=poster_ad.load_guide_font("pretendard_light", 64), fill=255)
    assert (np.asarray(med_img) > 128).sum() > (np.asarray(light_img) > 128).sum() * 1.2

    # badge="outline"은 두꺼운 9px 그림자 버블 외곽선 대신 얇은 평면 2D 테두리 프레임이어야 함
    plate = Image.new("RGB", (512, 512), (20, 45, 55))
    layer, _ = poster_ad.render_guide_layer(plate, [{
        "role": "product", "text": "수제 마카롱 4구", "box": [0.25, 0.72, 0.75, 0.80],
        "align": "center", "color": "#FFF9EE", "bg_color": "#E86F5C", "badge": "outline", "font": "pretendard_bold",
    }])
    arr = np.asarray(layer)
    coral_px = (arr[..., 3] > 200) & (arr[..., 0] > 200) & (arr[..., 1] < 140)
    cream_px = (arr[..., 3] > 200) & (arr[..., 0] > 220) & (arr[..., 1] > 220)
    assert coral_px.sum() > 200 and cream_px.sum() > 200
    # 얇은 테두리 프레임이므로 코랄 면적이 글자 면적의 2.5배를 넘지 않고, 프레임 내부 빈 공간(alpha=0)이 존재해야 함
    assert coral_px.sum() < cream_px.sum() * 2.5
    ys, xs = np.nonzero(coral_px)
    box_alpha = arr[ys.min() + 4:ys.max() - 4, xs.min() + 4:xs.max() - 4, 3]
    assert (box_alpha == 0).mean() > 0.35

    # headline_block_prompt는 시각 청사진 기반 스타일 전환을 위해 한글 목표 문구 문자열을 반복 삽입하지 않아야 함
    rule = load_settings()["poster"]
    rendered_prompt = rule["headline_block_prompt"].format(
        headline_style="Editorial serif", lines_formatted='Line 1: "초록빛과 흙빛의 조화"', bg_name="black",
    )
    assert "흙빛" not in rendered_prompt and "Editorial serif" in rendered_prompt
    # 기본 check_prompt는 plate/raw에 공유되므로 장식선 무시 문구가 전역 포함되지 않아야 함
    assert "divider" not in rule["check_prompt"].lower() and "accent bar" not in rule["check_prompt"].lower()


def test_avoid_subject_mask_nudges_colliding_price_and_keeps_calm_boxes():
    subj = np.zeros((256, 256), dtype=bool)
    subj[76:208, 64:192] = True  # 중앙 제품 실루엣 (y≈0.30..0.81)
    support = [
        {"role": "product", "text": "상품명", "box": [0.20, 0.835, 0.80, 0.875], "align": "center"},
        {"role": "price", "text": "7,800원", "box": [0.30, 0.75, 0.70, 0.81], "align": "center"},
    ]
    nudged, report = poster_ad._avoid_subject_mask(support, [50, 12, 206, 56], subj, (256, 256))
    assert report[0]["moved"] is False and nudged[0]["box"] == support[0]["box"]
    assert report[1]["moved"] is True and report[1]["orig_ov"] > 0.5 and report[1]["new_ov"] == 0.0
    # 가격은 제품명(y=0.835..0.875) 아래의 빈 바닥(y>=0.885)으로 이동해 제품과 제품명 둘 다 피해야 함
    assert nudged[1]["box"][1] >= 0.885

    # 회귀 1 (Codex 독립 반례): 먼저 이동하는 product가 아직 처리 전인 price 자리를 점유해 새 문구 충돌을 만들면 안 됨
    subj_full = np.ones((256, 256), dtype=bool)
    subj_full[128:154, 30:226] = False
    pair = [
        {"role": "product", "text": "상품명", "box": [0.20, 0.40, 0.80, 0.44], "align": "center"},
        {"role": "price", "text": "7,800원", "box": [0.20, 0.51, 0.80, 0.59], "align": "center"},
    ]
    nudged_pair, _ = poster_ad._avoid_subject_mask(pair, [20, 10, 236, 40], subj_full, (256, 256))
    assert poster_ad._has_support_overlap(nudged_pair, [20, 10, 236, 40], (256, 256)) is False

    # 회귀 2 (Codex 독립 지적): 실제 렌더되지 않는 badge='pill'의 divider나 price의 divider로는 OCR 예외가 켜지면 안 됨
    assert poster_ad._draws_product_divider({"role": "product", "badge": "none", "divider": "left_bar"}) is True
    assert poster_ad._draws_product_divider({"role": "product", "badge": "pill", "divider": "left_bar"}) is False
    assert poster_ad._draws_product_divider({"role": "price", "badge": "none", "divider": "underline"}) is False


def test_bottom_stack_order_joint_subject_nudge_and_local_contrast():
    # 1) 하단 product + price가 약간 가까울 때 max_y 여유(0.97)로 아래로 밀어 순서를 보존(위로 뒤집히지 않음)
    bottom_stack = [
        {"role": "product", "text": "바닐라 밀크 아이스크림", "box": [0.24, 0.887, 0.76, 0.912], "align": "center"},
        {"role": "price", "text": "4,800원", "box": [0.29, 0.917, 0.71, 0.950], "align": "center"},
    ]
    adj, unres = poster_ad._resolve_support_overlaps(bottom_stack, [150, 40, 874, 240], (1024, 1024))
    assert unres is False
    assert adj[1]["box"][1] > adj[0]["box"][3]  # price가 product 아래 순서를 그대로 유지

    # 2) product가 피사체 끝단과 살짝 겹치고 바로 아래 price에 막혀 단독 이동 불가할 때, 묶음 수직 이동으로 둘 다 회피
    subj = np.zeros((256, 256), dtype=bool)
    subj[80:220, 64:192] = True  # y≈0.31..0.86 (dilation +3px -> ~0.875)
    tight_pair = [
        {"role": "product", "text": "상품명", "box": [0.24, 0.86, 0.76, 0.89], "align": "center"},
        {"role": "price", "text": "4,800원", "box": [0.29, 0.91, 0.71, 0.945], "align": "center"},
    ]
    nudged, rep = poster_ad._avoid_subject_mask(tight_pair, [30, 10, 226, 50], subj, (256, 256))
    assert poster_ad._has_support_overlap(nudged, [30, 10, 226, 50], (256, 256)) is False
    assert rep[0]["orig_ov"] > 0.05 and rep[0]["new_ov"] == 0.0 and rep[1]["new_ov"] == 0.0
    assert nudged[1]["box"][1] > nudged[0]["box"][3]

    # 3) 국소 대비 검사: (a) 우측 '원' 배경이 어두워 accent_color가 묻히면 주 숫자색으로 폴백
    mid_plate = Image.new("RGB", (512, 256), (155, 155, 155))
    ImageDraw.Draw(mid_plate).rectangle([340, 0, 512, 256], fill=(95, 70, 65))  # 우측 '원' 배경 (luma≈76)
    layer_u, _ = poster_ad.render_guide_layer(mid_plate, [{
        "role": "price", "text": "4,800원", "box": [0.20, 0.35, 0.85, 0.65],
        "align": "center", "color": "#FFF8E9", "accent_color": "#783D36", "badge": "none", "font": "pretendard_bold",
    }])
    right_arr = np.asarray(layer_u)[:, 340:, :]
    right_ink = right_arr[right_arr[..., 3] > 200]
    assert len(right_ink) > 50 and float(right_ink[:, :3].mean()) > 220.0  # 어두운 갈색 대신 밝은 숫자색 사용

    # (b) 좌측 1/3이 어두운 그림자인 배경 위 어두운 무배지 글자는 그림자 쪽만 밝은 잉크로 교체
    plate = Image.new("RGB", (512, 256), (220, 220, 220))
    ImageDraw.Draw(plate).rectangle([0, 0, 190, 256], fill=(25, 25, 25))     # 좌측 어두운 그림자
    layer_s, _ = poster_ad.render_guide_layer(plate, [{
        "role": "price", "text": "34,000원", "box": [0.22, 0.35, 0.72, 0.65],
        "align": "left", "color": "#29211B", "badge": "none", "font": "pretendard_bold",
    }])
    s_arr = np.asarray(layer_s)
    bright_stroke_px = (s_arr[..., 3] > 200) & (s_arr[..., 0] > 220) & (s_arr[..., 1] > 220)
    assert int(bright_stroke_px[:, :190].sum()) > 100

    # (c) 균일하게 밝은 배경에서는 불필요한 외곽선을 추가하지 않음
    clean_plate = Image.new("RGB", (512, 256), (235, 232, 225))
    layer_c, _ = poster_ad.render_guide_layer(clean_plate, [{
        "role": "price", "text": "34,000원", "box": [0.22, 0.35, 0.72, 0.65],
        "align": "left", "color": "#29211B", "badge": "none", "font": "pretendard_bold",
    }])
    c_arr = np.asarray(layer_c)
    assert np.array_equal(s_arr[..., 3], c_arr[..., 3])
    bright_on_clean = (c_arr[..., 3] > 200) & (c_arr[..., 0] > 200)
    assert int(bright_on_clean.sum()) == 0

    # (d) badge='pill'에서는 사진 배경이 아니라 불투명 pill 배경색 대비로 accent_color 허용 여부를 결정
    dark_plate = Image.new("RGB", (512, 256), (20, 20, 20))
    layer_p, _ = poster_ad.render_guide_layer(dark_plate, [{
        "role": "price", "text": "4,800원", "box": [0.20, 0.35, 0.80, 0.65],
        "align": "center", "color": "#1E1B18", "bg_color": "#FAF4E8", "accent_color": "#FFFDF8",
        "badge": "pill", "font": "pretendard_bold",
    }])
    # 밝은 pill(#FAF4E8) 위 밝은 accent(#FFFDF8)는 대비 부족으로 기각되어 어두운 숫자색(#1E1B18)으로 그려져야 함
    p_arr = np.asarray(layer_p)
    dark_glyph_right = (p_arr[:, 290:, 3] > 200) & (p_arr[:, 290:, 0] < 80)
    assert int(dark_glyph_right.sum()) > 50

    # 회귀 (poster32 smoothie/c2 실측 반례): 1024px에서 4자리 반올림(0.89371875 -> 0.8937) 오차로 거짓 겹침 판정이 나면 안 됨
    smoothie_boxes = [
        {"role": "product", "text": "생딸기 요거트 스무디", "box": [0.28, 0.845, 0.72, 0.882], "align": "center"},
        {"role": "price", "text": "6,500원", "box": [0.31, 0.892, 0.69, 0.949], "align": "center"},
    ]
    s_adj, s_unres = poster_ad._resolve_support_overlaps(smoothie_boxes, [250, 60, 770, 250], (1024, 1024))
    assert s_unres is False
    assert poster_ad._has_support_overlap(s_adj, [250, 60, 770, 250], (1024, 1024)) is False

    # 회귀 (poster33 tteokbokki/c1 실측 반례): 단독 이동으로 완전히 못 피할 때 우측 부분 이동(dx=+0.06)을 먼저 확정하지 않고
    # 원래 중앙 정렬(dx=0)을 유지한 묶음 수직 이동으로 둘 다 회피해야 함
    subj_pot = np.zeros((256, 256), dtype=bool)
    subj_pot[80:212, 48:180] = True  # 중앙~좌측 냄비 실루엣 (오른쪽으로 비켜도 일부 겹치지만 아래로 묶음 이동 시 완전 회피)
    pot_pair = [
        {"role": "product", "text": "로제 국물 떡볶이", "box": [0.36, 0.87, 0.64, 0.91], "align": "center"},
        {"role": "price", "text": "11,000원", "box": [0.34, 0.79, 0.66, 0.85], "align": "center"},
    ]
    p_nudged, p_rep = poster_ad._avoid_subject_mask(pot_pair, [40, 10, 216, 40], subj_pot, (256, 256))
    assert p_rep[1]["new_ov"] == 0.0 and p_rep[0]["new_ov"] == 0.0
    assert p_nudged[1]["box"][0] == pot_pair[1]["box"][0] and p_nudged[1]["box"][2] == pot_pair[1]["box"][2]

    # 설정 회귀: plate_prompt는 다품목 개수 보존을 명시하고, headline_block_prompt는 특정 치즐 세리프 편향을 강요하지 않아야 함
    rule = load_settings()["poster"]
    assert "exact item count" in rule["plate_prompt"]
    assert "chisel serifs" not in rule["headline_block_prompt"]
    assert "solid strokes" in rule["headline_block_prompt"]


def test_style_selection_keeps_assigned_layout_without_generating_extra_posters():
    rule = {**load_settings()["poster"], "concepts": 1}
    ai = FakeAI({"concepts": [{"style_slot": 3}]})
    concept, = poster_ad.plan_concepts(ai, Image.new("RGB", (8, 8)), FIELDS, BRIEF, rule)
    choices = poster_ad.sample_creative_directions(3, f"{FIELDS['product_name']}|{BRIEF['message']}|{BRIEF['headline']}|0")
    axes = concept["creative_axes"]
    assert axes["macro_layout"] == choices[0]["macro_layout"]
    assert axes["type_voice"] == choices[2]["type_voice"]
    assert axes["outlined_pop"] == choices[2]["outlined_pop"]


def test_combinatorial_directions_non_repeating_and_balanced():
    for seed_i in range(40):
        dirs = poster_ad.sample_creative_directions(3, f"샘플 상품|메시지|{seed_i}")
        assert len(dirs) == 3
        for axis in ("backdrop_world", "macro_layout", "type_voice", "color_strategy", "support_treatment"):
            assert len({d[axis] for d in dirs}) == 3
        for d in dirs:
            assert not d["outlined_pop"] and d["type_voice"] != "outlined_2d_pop_sticker"
            assert d["color_strategy"] != "outlined_pop_contrast"

    # 서로 다른 diversity_seed는 다른 조합 탐색
    dirs_s1 = poster_ad.sample_creative_directions(3, "딸기 케이크|달콤한 휴식|1")
    dirs_s2 = poster_ad.sample_creative_directions(3, "딸기 케이크|달콤한 휴식|2")
    assert dirs_s1 != dirs_s2


def test_headline_presence_expansion_and_target_aspect_blueprint():
    # 1) 여유 있는 하단 보조 문구 사례
    shallow_hl = [
        {"role": "headline", "text": "한 번의 터치로", "box": [0.10, 0.06, 0.90, 0.135], "align": "center", "color": "#FFF9EE"},
        {"role": "headline", "text": "완성하는 존재감", "box": [0.10, 0.14, 0.90, 0.217], "align": "center", "color": "#FFE055"},
    ]
    support = [
        {"role": "product", "text": "벨벳 매트 립스틱", "box": [0.25, 0.82, 0.75, 0.86], "align": "center"},
        {"role": "price", "text": "24,000원", "box": [0.30, 0.88, 0.70, 0.94], "align": "center"},
    ]
    expanded, _ = poster_ad._ensure_headline_presence(shallow_hl, support)
    uh = max(b["box"][3] for b in expanded) - min(b["box"][1] for b in expanded)
    assert uh >= 0.219
    assert max(b["box"][3] for b in expanded) < support[0]["box"][1]

    # 2) 회귀 (Codex 독립 반례 — poster33 lipstick/c1 실제 원본 boxes 그대로: product/price 간격 0.007)
    lip_hl = [
        {"role": "headline", "text": "선명한 레드의", "box": [0.10, 0.008, 0.90, 0.084], "align": "center", "color": "#FFF8EB"},
        {"role": "headline", "text": "존재감", "box": [0.10, 0.089, 0.90, 0.165], "align": "center", "color": "#FFF8EB"},
    ]
    lip_sup = [
        {"role": "product", "text": "벨벳 매트 레드 립스틱", "box": [0.19, 0.172, 0.81, 0.205], "align": "center"},
        {"role": "price", "text": "32,000원", "box": [0.30, 0.212, 0.70, 0.255], "align": "center"},
    ]
    # 피사체 마스크가 없어도(mask=None) 기존 0.007 간격 때문에 묶음 이동이 자가 거부되지 않고 확장되어야 함
    exp_lip_hl, exp_lip_sup = poster_ad._ensure_headline_presence(lip_hl, lip_sup)
    lip_h_after = max(b["box"][3] for b in exp_lip_hl) - min(b["box"][1] for b in exp_lip_hl)
    assert lip_h_after >= 0.215
    assert max(b["box"][3] for b in exp_lip_hl) < exp_lip_sup[0]["box"][1]
    assert exp_lip_sup[0]["box"][3] < exp_lip_sup[1]["box"][1]

    # 3) 회귀 (poster39 shrimp/c1 실측 반례): 높이가 충분해도 uy1=0.01처럼 상단 가장자리에 붙은 제목은 >=0.035 여백 안쪽으로 내림
    tight_top_hl = [
        {"role": "headline", "text": "탱글한 식감이", "box": [0.10, 0.01, 0.90, 0.128], "align": "center", "color": "#262220"},
        {"role": "headline", "text": "기대돼요", "box": [0.10, 0.13, 0.90, 0.25], "align": "center", "color": "#262220"},
    ]
    bottom_sup = [
        {"role": "product", "text": "산지 직송 생새우 500g", "box": [0.13, 0.825, 0.80, 0.865], "align": "left"},
        {"role": "price", "text": "16,900원", "box": [0.13, 0.88, 0.65, 0.96], "align": "left"},
    ]
    exp_top_hl, _ = poster_ad._ensure_headline_presence(tight_top_hl, bottom_sup)
    assert min(b["box"][1] for b in exp_top_hl) >= 0.0349
    assert max(b["box"][3] for b in exp_top_hl) - min(b["box"][1] for b in exp_top_hl) >= 0.239

    # 넓은 2줄 상자(target_aspect=3.4)는 줄간격 축소(0.08)로 더 꽉 찬 청사진 비율을 만들어야 함
    _, geom_wide = poster_ad.render_headline_blueprint(expanded, (512, 512), bg_is_black=True, target_aspect=3.4)
    _, geom_default = poster_ad.render_headline_blueprint(expanded, (512, 512), bg_is_black=True)
    assert geom_wide["gap_ratio"] <= 0.08 and geom_default["gap_ratio"] == 0.14


def test_choose_blueprint_bg_and_plate_contrast_rescue():
    # 1) 회귀 (Codex 독립 반례): 상단 흰 plate(#1A1A1A) + 하단 검정 plate(#FFFFFF) 혼합 극성에서
    #    _choose_blueprint_bg가 상단 색을 밝은 색으로 덮어써 대비를 깨지 않고 줄별 안전 극성을 부여해야 함
    split_plate = Image.new("RGB", (256, 256), "white")
    ImageDraw.Draw(split_plate).rectangle((0, 128, 255, 255), fill="black")
    mixed = [
        {"role": "headline", "text": "첫째줄", "box": [0.1, 0.10, 0.9, 0.30], "color": "#1A1A1A"},
        {"role": "headline", "text": "둘째줄", "box": [0.1, 0.65, 0.9, 0.85], "color": "#FFFFFF"},
    ]
    rescued_m = poster_ad._rescue_headline_plate_contrast(split_plate, mixed)
    fixed, _ = poster_ad._choose_blueprint_bg(rescued_m)
    assert fixed[0]["color"] == "#1A1A1A" and fixed[0]["_bg_is_black"] is False
    assert fixed[1]["color"] == "#FFFFFF" and fixed[1]["_bg_is_black"] is True
    assert (255.0 - poster_ad._hex_luma(fixed[0]["color"])) > 200.0

    # 2) 밝은 노랑 필 + 어두운 2D 외곽선 팝 제목은 pure_white 캔버스에서 둘 다 강한 신호(>=110)로 추출
    outlined = [
        {"role": "headline", "text": "상큼 팝", "box": [0.1, 0.08, 0.9, 0.24], "color": "#FFE45C", "outline_color": "#1E1815"},
    ]
    fixed_out, out_is_black = poster_ad._choose_blueprint_bg(outlined)
    assert out_is_black is False
    bp, geom = poster_ad.render_headline_blueprint(fixed_out, (512, 512), bg_is_black=out_is_black)
    assert geom["has_outline"] is True
    rgba_ext, meta_ext = poster_ad.extract_headline_bw(bp, bg_is_black=out_is_black)
    assert meta_ext["fg_ratio"] > 0.03
    assert int(np.asarray(rgba_ext.getchannel("A")).max()) == 255

    # 3) 배경(plate)과 밝기+색상 모두 비슷한 무외곽선 제목은 고대비 잉크로 자동 구제하되,
    #    회귀 (poster38 beef/c1 실측 반례): 중립 회색(#8A8A8A) 위 선명한 코랄(#F14F40)처럼 색대비가 뚜렷한 색은 덮어쓰지 않아야 함
    pale_plate = Image.new("RGB", (256, 256), (236, 232, 224))
    blended_hl = [{"role": "headline", "text": "안보임", "box": [0.1, 0.1, 0.9, 0.25], "color": "#ECE6DC"}]
    rescued = poster_ad._rescue_headline_plate_contrast(pale_plate, blended_hl)
    assert rescued[0].get("contrast_rescued") is True
    assert poster_ad._hex_luma(rescued[0]["color"]) < 60.0

    gray_plate = Image.new("RGB", (256, 256), (138, 138, 138))
    coral_hl = [{"role": "headline", "text": "마블링과", "box": [0.1, 0.1, 0.9, 0.25], "color": "#F14F40"}]
    kept_coral = poster_ad._rescue_headline_plate_contrast(gray_plate, coral_hl)
    assert not kept_coral[0].get("contrast_rescued") and kept_coral[0]["color"] == "#F14F40"

    # 4) 회귀 (poster35 japchae/c2 + Codex check_ff724f9_outline_fill 반례):
    #    어두운 테두리 + 밝은 채움이 pure_white에서 인접 테두리(m_local) 때문에 반투명(alpha≈143)으로 깎이지 않고
    #    단일 pure_white 캔버스에서 채움 내부 alpha=255(100% 불투명)로 추출되며, 원래 색조도 보존되어야 함
    jap_hl = [
        {"role": "headline", "text": "탱글한 당면,", "box": [0.1, 0.08, 0.9, 0.20], "color": "#FFE040", "outline_color": "#124020"},
        {"role": "headline", "text": "표고와 채소의 조화", "box": [0.1, 0.21, 0.9, 0.34], "color": "#FFF8E6", "outline_color": "#124020"},
    ]
    fixed_jap, jap_is_black = poster_ad._choose_blueprint_bg(jap_hl)
    assert jap_is_black is False
    assert len({it["_bg_is_black"] for it in fixed_jap}) == 1
    assert fixed_jap[1].get("outlined_fill_adjusted") is True
    # 파스텔 핑크(#FFE8EE)는 고정 노랑이 아니라 핑크 색조(R > B > G)를 보존하며 깊어져야 함
    pink_hl = [{"role": "headline", "text": "딸기", "box": [0.1, 0.1, 0.9, 0.3], "color": "#FFE8EE", "outline_color": "#201818"}]
    fixed_pink, _ = poster_ad._choose_blueprint_bg(pink_hl)
    pr, pg, pb, _ = poster_ad._hex_to_rgba(fixed_pink[0]["color"])
    assert pr > pb > pg and max(255 - pr, 255 - pg, 255 - pb) >= 88
    # 실제 render_headline_blueprint -> extract_headline_bw 연쇄에서 채움 내부 3x3 침식 코어가 불투명(median=255)
    from PIL import ImageFilter
    fr, fg, fb, _ = poster_ad._hex_to_rgba(fixed_jap[1]["color"])
    for bp_font in ("pretendard_medium", "do_hyeon"):
        guide_j, _ = poster_ad.render_headline_blueprint(fixed_jap, (512, 512), jap_is_black, blueprint_font=bp_font)
        rgb_j = np.asarray(guide_j)
        layer_j, _ = poster_ad.extract_headline_bw(guide_j, jap_is_black)
        alpha_j = np.asarray(layer_j.getchannel("A"))
        fill_j = (rgb_j == np.array([fr, fg, fb])).all(axis=-1)
        core_j = np.asarray(Image.fromarray(fill_j.astype(np.uint8) * 255).filter(ImageFilter.MinFilter(3))) > 0
        assert int(core_j.sum()) > 1000
        assert float(np.median(alpha_j[core_j])) == 255.0
        assert float((alpha_j[core_j] < 250).mean()) == 0.0

    # 5) 보이스별 청사진 서체 전략 검증: 세리프/붓캘리는 명조 뼈대, 팝/블록/손글씨/아웃라인은 변형 여지가 큰 pretendard_medium 사용
    assert poster_ad._blueprint_font_for_voice("refined_literary_myeongjo") == "gowun_batang"
    assert poster_ad._blueprint_font_for_voice("high_contrast_editorial_serif") == "noto_serif_kr"
    assert poster_ad._blueprint_font_for_voice("ultra_heavy_blocky_poster") == "pretendard_bold"
    assert poster_ad._blueprint_font_for_voice("outlined_2d_pop_sticker") == "pretendard_medium"
    assert poster_ad._blueprint_font_for_voice("plump_rounded_pop") == "pretendard_medium"

    # 6) 회귀 (poster36 eggs/c1, kimchistew/c2 반례): 아웃라인 2줄 제목은 넓은 target_aspect에서도 줄간격 >= 0.24 보장
    _, geom_out2 = poster_ad.render_headline_blueprint(
        fixed_jap, (512, 512), jap_is_black, target_aspect=3.4, blueprint_font="pretendard_bold",
    )
    assert geom_out2["has_outline"] is True and geom_out2["gap_ratio"] >= 0.24


def test_circle_badge_and_support_contrast_rescue():
    # 1) 플랫 2D 원형 스탬프 가격 배지 렌더링 및 내부 저대비 텍스트 자동 보정
    plate = Image.new("RGB", (512, 512), (242, 238, 230))
    layer_c, _ = poster_ad.render_guide_layer(plate, [{
        "role": "price", "text": "9,900원", "box": [0.68, 0.72, 0.92, 0.94],
        "align": "center", "color": "#D93829", "bg_color": "#D62D20", "badge": "circle", "font": "pretendard_bold",
    }])
    arr = np.asarray(layer_c)
    red_circle = (arr[..., 3] > 200) & (arr[..., 0] > 180) & (arr[..., 1] < 80)
    ivory_text = (arr[..., 3] > 200) & (arr[..., 0] > 230) & (arr[..., 1] > 230)
    assert int(red_circle.sum()) > 2000 and int(ivory_text.sum()) > 150  # 빨간 원 위 빨간 글자 -> 아이보리 구제

    # 2) 회귀 (poster37 vegetables/c3 실측 반례): 밝은 배경 위 흰 원형 배지(#FFFFFF)가 배경에 묻히면 고대비 어두운 배지+아이보리 글자로 구제
    white_plate = Image.new("RGB", (512, 512), (248, 247, 242))
    layer_w, _ = poster_ad.render_guide_layer(white_plate, [{
        "role": "price", "text": "5,900원", "box": [0.10, 0.65, 0.34, 0.89],
        "align": "center", "color": "#1E1B18", "bg_color": "#FFFFFF", "badge": "circle", "font": "pretendard_bold",
    }])
    w_arr = np.asarray(layer_w)
    dark_circle = (w_arr[..., 3] > 200) & (w_arr[..., 0] < 60) & (w_arr[..., 1] < 60)
    ivory_num = (w_arr[..., 3] > 200) & (w_arr[..., 0] > 230) & (w_arr[..., 1] > 230)
    assert int(dark_circle.sum()) > 2000 and int(ivory_num.sum()) > 150

    # 3) 무배지 보조 텍스트가 배경과 동화(gap < 48)되면 고대비 잉크로 구제
    dark_plate = Image.new("RGB", (512, 256), (38, 34, 30))
    layer_r, _ = poster_ad.render_guide_layer(dark_plate, [{
        "role": "product", "text": "핸드드립 라떼", "box": [0.20, 0.35, 0.80, 0.65],
        "align": "center", "color": "#2E2925", "badge": "none", "font": "pretendard_bold",
    }])
    r_arr = np.asarray(layer_r)
    bright_ink = r_arr[r_arr[..., 3] > 200]
    assert len(bright_ink) > 100 and float(bright_ink[:, :3].mean()) > 220.0


def test_position_headline_with_subject_depth_and_nudge():
    # 1) 매거진 커버 깊이 레이어링: 전체 겹침(0.008..0.12) + 음절 전체(<=0.20) + 하단 30% 받침(<=0.18) 모두 통과할 때만 마스킹
    hl = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    ImageDraw.Draw(hl).rectangle([20, 30, 236, 90], fill=(255, 240, 120, 255))
    subj = np.zeros((256, 256), dtype=bool)
    subj[84:230, 118:134] = True  # 가느다란 소품 끝단(받침 30% 영역 가림 <= 0.15)
    pinfo = {"empty": False, "placed_xyxy": [20, 30, 236, 90]}
    out_hl, out_info = poster_ad._position_headline_with_subject(hl, pinfo, subj, (256, 256), depth_behind_subject=True)
    assert out_info["depth_behind_applied"] is True and out_info["max_glyph_occl_ratio"] <= 0.20
    assert out_info["max_batchim_occl_ratio"] <= 0.18
    out_a = np.asarray(out_hl.getchannel("A"))
    assert int(out_a[88, 126]) == 0      # 피사체 끝단 뒤쪽 제목 픽셀은 투명 처리되어 전경 피사체가 앞으로 나옴
    assert int(out_a[50, 60]) == 255     # 나머지 제목은 온전

    # 1b) 합성 기하 회귀(serum/c3·bibimbap/c3 하단 소실 패턴 모사 — 실제 포스터 사진 재현이 아닌 합성 도형 단위 검증):
    #     전체 겹침은 작아도(ov~0.015) 세그먼트 하단 30% 가림이 >0.18이면 깊이 마스킹을 차단하고 위로 밀며 이동 후 지표를 기록
    hl_bat = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    ImageDraw.Draw(hl_bat).rectangle([20, 40, 236, 100], fill=(120, 200, 90, 255))
    subj_bat = np.zeros((256, 256), dtype=bool)
    subj_bat[90:230, 108:148] = True  # 중앙 세그먼트 하단 30% 대리 구간을 크게 가림
    _, info_bat = poster_ad._position_headline_with_subject(
        hl_bat, {"empty": False, "placed_xyxy": [20, 40, 236, 100]}, subj_bat, (256, 256), depth_behind_subject=True,
    )
    assert info_bat["depth_behind_applied"] is False
    assert info_bat["placed_xyxy_before_subject"] == [20, 40, 236, 100]
    assert info_bat["max_batchim_occl_ratio"] > 0.18
    assert info_bat["headline_nudged_dy_px"] < 0
    assert info_bat["headline_subject_ov_after"] <= 0.005
    assert info_bat["max_batchim_occl_ratio_after"] <= 0.05
    assert info_bat["max_glyph_occl_ratio_after"] <= 0.05

    # 1c) 상단 안전 여백(py1=10)에 걸려 위로 못 올릴 때 전체 겹침은 작아도(ov<=0.025) 하단 30% 가림(>0.18)이 남으면
    #     상단 고정 축소(clearance_scale)로 하단 가림을 해소하고 이동 후 지표를 기록해야 함
    hl_pin = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    ImageDraw.Draw(hl_pin).rectangle([24, 10, 232, 44], fill=(120, 200, 90, 255))
    ImageDraw.Draw(hl_pin).rectangle([24, 52, 232, 90], fill=(120, 200, 90, 255))
    subj_pin = np.zeros((256, 256), dtype=bool)
    subj_pin[86:230, 56:88] = True
    subj_pin[86:230, 168:200] = True  # 좌우 대칭 2개 돌출부로 dx 단독 해소 차단; 전체 ov<=0.025지만 하단 30% 가림>0.18
    _, info_pin = poster_ad._position_headline_with_subject(
        hl_pin, {"empty": False, "align": "center", "placed_xyxy": [24, 10, 232, 90]}, subj_pin, (256, 256),
        depth_behind_subject=True,
    )
    assert info_pin["depth_behind_applied"] is False
    assert info_pin["headline_subject_ov"] <= 0.025
    assert info_pin["max_batchim_occl_ratio"] > 0.18
    assert info_pin.get("headline_clearance_scale") in (0.92, 0.85, 0.78)
    assert info_pin["max_batchim_occl_ratio_after"] <= 0.18

    # 2) 회귀 (Codex 독립 반례): 전체 겹침은 0.0833이지만 첫 음절 '한' 전체가 통째로 가려지면 깊이 합성을 거부해야 함
    size_c = (1600, 256)
    font_c = poster_ad.load_guide_font("pretendard_bold", 72)
    text_c = " ".join("한글제목은모두남아야합니다")
    hl_c = Image.new("RGBA", size_c, (0, 0, 0, 0))
    ImageDraw.Draw(hl_c).text((40, 40), text_c, font=font_c, fill=(255, 240, 120, 255), anchor="lt")
    first_end = 40 + round(font_c.getlength("한")) + 7
    subj_c = np.zeros((size_c[1], size_c[0]), dtype=bool)
    subj_c[:, :first_end] = True
    out_c, info_c = poster_ad._position_headline_with_subject(
        hl_c, {"empty": False, "placed_xyxy": list(hl_c.getbbox())}, subj_c, size_c, depth_behind_subject=True,
    )
    assert info_c["depth_behind_applied"] is False
    assert info_c["max_glyph_occl_ratio"] > 0.95
    # 깊이 마스킹으로 첫 음절 '한'을 통삭제하지 않고, 전체 음절을 살린 채(필요 시 회피 축소로) 겹침을 해소해야 함
    out_vis_px = int((np.asarray(out_c.getchannel("A")) > 32).sum())
    orig_vis_px = int((np.asarray(hl_c.getchannel("A")) > 32).sum())
    assert out_vis_px >= orig_vis_px * 0.75
    assert info_c.get("headline_subject_ov_after", 0.0) <= 0.015

    # 3) 일반 비겹침 모드: 제목이 상단 그릇/소품과 스칠 때(ov > 0.025) 위로 살짝 밀어 회피
    hl2 = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    ImageDraw.Draw(hl2).rectangle([20, 44, 236, 94], fill=(255, 255, 255, 255))
    subj2 = np.zeros((256, 256), dtype=bool)
    subj2[84:220, 40:216] = True
    pinfo2 = {"empty": False, "placed_xyxy": [20, 44, 236, 94]}
    _, out_info2 = poster_ad._position_headline_with_subject(hl2, pinfo2, subj2, (256, 256), depth_behind_subject=False)
    assert out_info2["depth_behind_applied"] is False
    assert out_info2["headline_nudged_dy_px"] < 0
    assert out_info2["headline_subject_ov_after"] < out_info2["headline_subject_ov"]

    # 4) 회귀 (poster35 salad/c2 실측 반례): 상단 여백(py1=10)이 이미 꽉 차 수직 이동만으로 그릇 테두리를 못 피할 때
    #    상단 고정 부드러운 축소(clearance_scale)로 그릇 테두리에서 깔끔하게 분리되어야 함
    hl3 = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    ImageDraw.Draw(hl3).rectangle([28, 10, 228, 72], fill=(40, 70, 50, 255))
    subj3 = np.zeros((256, 256), dtype=bool)
    subj3[62:220, 40:216] = True  # 그릇 상단 테두리가 y=62에서 제목 하단(y=72)을 10px 침범
    pinfo3 = {"empty": False, "align": "center", "placed_xyxy": [28, 10, 228, 72]}
    _, out_info3 = poster_ad._position_headline_with_subject(hl3, pinfo3, subj3, (256, 256), depth_behind_subject=True)
    assert out_info3["depth_behind_applied"] is False
    assert out_info3.get("headline_clearance_scale") in (0.92, 0.85, 0.78)
    assert out_info3["headline_subject_ov_after"] <= 0.015

    # 5) 회귀 (poster40 candle/c2 실측 반례): 대각선 우측 상단 캔들이 제목 우측 끝만 스칠 때,
    #    축소하지 않고 좌측 수평 이동(headline_nudged_dx_px < 0)으로 원래 크기를 유지한 채 겹침을 해소해야 함
    hl4 = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    ImageDraw.Draw(hl4).rectangle([64, 10, 192, 72], fill=(230, 80, 40, 255))
    subj4 = np.zeros((256, 256), dtype=bool)
    subj4[48:180, 174:235] = True  # 우측 상단 돌출 캔들
    pinfo4 = {"empty": False, "align": "center", "placed_xyxy": [64, 10, 192, 72]}
    _, out_info4 = poster_ad._position_headline_with_subject(hl4, pinfo4, subj4, (256, 256), depth_behind_subject=True)
    assert out_info4["depth_behind_applied"] is False
    assert out_info4["headline_nudged_dx_px"] < 0
    assert out_info4.get("headline_clearance_scale") is None
    assert out_info4["headline_subject_ov_after"] <= 0.015

    # 6) 회귀 (poster41 ceramics/c2, dumplings/c3 실측 반례): 중앙에 넓은 피사체가 있어 수평 이동만으로 겹침이 해소되지 않으면
    #    어색하게 옆으로 치우친 dx를 확정하지 않고(dx==0) 중앙 정렬을 유지한 채 축소 회피해야 함
    hl5 = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    ImageDraw.Draw(hl5).rectangle([44, 10, 212, 74], fill=(200, 220, 180, 255))
    subj5 = np.zeros((256, 256), dtype=bool)
    subj5[62:240, 68:188] = True  # 중앙에 넓게 선 도자기 컵
    pinfo5 = {"empty": False, "align": "center", "placed_xyxy": [44, 10, 212, 74]}
    _, out_info5 = poster_ad._position_headline_with_subject(hl5, pinfo5, subj5, (256, 256), depth_behind_subject=True)
    assert out_info5["headline_nudged_dx_px"] == 0
    assert out_info5.get("headline_clearance_scale") in (0.92, 0.85, 0.78)
    assert out_info5["headline_subject_ov_after"] <= 0.015

    # 7) 회귀 (poster41 dumplings/c1 실측 반례 + Codex 결정적 문자열 반례 3건):
    #    관사 유무·문장 시작·정화 후 빈 문자열 복구 방지까지 모두 배경색 문구를 제거해야 함
    raw_style = (
        "Lively asymmetric Korean brush-marker lettering in flat matte 2D. "
        "Use warm ivory for the first line and deep leafy green for the second, "
        "both sharply legible against the vivid persimmon backdrop."
    )
    sanitized = poster_ad._sanitize_headline_style_for_block(raw_style)
    assert "persimmon" not in sanitized.lower() and "backdrop" not in sanitized.lower()
    assert "warm ivory" in sanitized and "deep leafy green" in sanitized

    no_article = poster_ad._sanitize_headline_style_for_block("Bold ivory ink against vivid persimmon backdrop.")
    assert "persimmon" not in no_article.lower() and "Bold ivory ink" in no_article

    start_clause = poster_ad._sanitize_headline_style_for_block(
        "Against a vivid orange background, use bold ivory marker lettering."
    )
    assert "orange" not in start_clause.lower() and "bold ivory marker lettering" in start_clause

    only_bg = poster_ad._sanitize_headline_style_for_block(" against the orange background")
    assert "orange" not in only_bg.lower() and "background" not in only_bg.lower() and len(only_bg) > 0

    # 8) 회귀 (Codex 실측 반례 — poster41 dumplings/c2 price box [0.04, 0.445, 0.30, 0.53]):
    #    무배지 left/right 정렬 및 pill 배지 실제 알파 bbox가 계획 픽셀 상자 [x1, x2]를 오른쪽/왼쪽으로 넘지 않아야 함
    plate_1024 = Image.new("RGB", (1024, 1024), (235, 232, 226))
    for align_mode, badge_mode, divider_mode in (
        ("left", "none", "none"),
        ("right", "none", "none"),
        ("left", "none", "left_bar"),
        ("left", "pill", "none"),
    ):
        box_norm = [0.04, 0.445, 0.30, 0.53]
        layer_b, _ = poster_ad.render_guide_layer(plate_1024, [{
            "role": "price" if divider_mode == "none" else "product",
            "text": "7,500원" if divider_mode == "none" else "바삭 수제 군만두 6개",
            "box": box_norm, "align": align_mode, "color": "#241E1A",
            "bg_color": "#241E1A" if badge_mode == "pill" else None,
            "badge": badge_mode, "divider": divider_mode, "font": "pretendard_bold",
        }])
        bbox = layer_b.getbbox()
        assert bbox is not None
        px1_plan, px2_plan = int(round(box_norm[0] * 1024)), int(round(box_norm[2] * 1024))
        assert bbox[0] >= px1_plan - 4, f"{align_mode}/{badge_mode}/{divider_mode}: left {bbox[0]} < {px1_plan}"
        assert bbox[2] <= px2_plan + 4, f"{align_mode}/{badge_mode}/{divider_mode}: right {bbox[2]} > {px2_plan}"

    # 9) 회귀 (Codex 원형 배지 반례 — 비정사각 [0.1,0.1,0.32,0.24] 및 poster35 fruit/c2 [0.71,0.52,0.97,0.74]):
    #    원형 배지 외곽 지름이 bw뿐 아니라 bh도 함께 지켜 가로·세로 모두 계획 상자 안에 들어야 함
    for cbox in ([0.10, 0.10, 0.32, 0.24], [0.71, 0.52, 0.97, 0.74]):
        layer_cir, masks_cir = poster_ad.render_guide_layer(plate_1024, [{
            "role": "price", "text": "7,500원", "box": cbox, "align": "center",
            "color": "#FFF9EE", "bg_color": "#B8293D", "badge": "circle", "font": "pretendard_bold",
        }])
        cb = layer_cir.getbbox()
        assert cb is not None and int(masks_cir[0].sum()) > 120
        cx1, cy1, cx2, cy2 = (int(round(v * 1024)) for v in cbox)
        assert cb[0] >= cx1 - 2 and cb[2] <= cx2 + 2
        assert cb[1] >= cy1 - 2 and cb[3] <= cy2 + 2

    # 10) 회귀 (poster45 friedchicken/c1 product 실측 반례 [0.13, 0.87, 0.64, 0.93], underline 9px 하단 초과):
    #     divider="underline"은 밑줄 간격+두께를 세로 높이에 반영해 실제 알파 bbox가 [y1, y2]를 넘지 않아야 함
    ubox = [0.13, 0.87, 0.64, 0.93]
    layer_u, _ = poster_ad.render_guide_layer(plate_1024, [{
        "role": "product", "text": "단짠 깨 간장 닭강정", "box": ubox, "align": "left",
        "color": "#302019", "accent_color": "#C33721", "badge": "none", "divider": "underline",
        "font": "pretendard_bold",
    }])
    ub = layer_u.getbbox()
    assert ub is not None
    ux1, uy1, ux2, uy2 = (int(round(v * 1024)) for v in ubox)
    assert ub[0] >= ux1 - 4 and ub[2] <= ux2 + 4
    assert ub[1] >= uy1 - 4 and ub[3] <= uy2 + 4


def test_split_polarity_saves_per_group_guides_prompts_and_raw_files(tmp_path, monkeypatch):
    settings = load_settings()
    # 상단 절반 어두운 배경 + 하단 절반 밝은 배경 → 줄별 극성 분리(split_polarity=True) 유도
    plate = Image.new("RGB", (256, 256), (245, 245, 245))
    ImageDraw.Draw(plate).rectangle([0, 0, 256, 128], fill=(20, 20, 20))
    # 그룹 0(검정 바탕 위 순백 글자) & 그룹 1(흰 바탕 위 순흑 글자) 출력 모사
    raw_g0 = Image.new("RGB", (256, 256), (0, 0, 0))
    ImageDraw.Draw(raw_g0).rectangle([32, 32, 224, 96], fill=(255, 253, 248))
    raw_g1 = Image.new("RGB", (256, 256), (255, 255, 255))
    ImageDraw.Draw(raw_g1).rectangle([32, 136, 224, 196], fill=(25, 20, 18))

    def fake_blueprint(hboxes, size, bg_is_black, gap_ratio=0.14, target_aspect=None, blueprint_font="pretendard_medium"):
        bp = Image.new("RGB", size, (0, 0, 0) if bg_is_black else (255, 255, 255))
        ImageDraw.Draw(bp).rectangle([48, 48, 208, 88], fill=(255, 253, 248) if bg_is_black else (25, 20, 18))
        return bp, {"blueprint_font": blueprint_font, "lines": [b["text"] for b in hboxes], "bg_is_black": bg_is_black}

    def fake_support(im, items):
        layer = Image.new("RGBA", im.size, (0, 0, 0, 0))
        ImageDraw.Draw(layer).rectangle([24, 210, 232, 244], fill=(30, 25, 20, 255))
        return layer, [np.asarray(layer.getchannel("A"), dtype=np.uint8) > 20]

    monkeypatch.setattr(poster_ad, "render_headline_blueprint", fake_blueprint)
    monkeypatch.setattr(poster_ad, "render_guide_layer", fake_support)

    ai = FakeAI(
        {"lettering": []},  # plate OCR clean
        READY,
        {"items": [
            {"role": "headline", "text": "커피 곁의", "box": [0.10, 0.06, 0.90, 0.24], "align": "center", "color": "#FFFDF8"},
            {"role": "headline", "text": "딸기 달콤함", "box": [0.10, 0.52, 0.90, 0.68], "align": "center", "color": "#191412"},
            {"role": "product", "text": "딸기 생크림 케이크", "box": [0.10, 0.78, 0.90, 0.85], "align": "center", "color": "#191412"},
            {"role": "price", "text": "6,500원", "box": [0.20, 0.89, 0.80, 0.96], "align": "center", "color": "#191412"},
        ]},
        {"lettering": ["커피 곁의"]},      # raw group 0 OCR
        {"lettering": ["딸기 달콤함"]},    # raw group 1 OCR
        {"lettering": ["커피 곁의", "딸기 달콤함", "딸기 생크림 케이크", "6,500원"]},  # final poster OCR
        READY,
    )
    model = FakeModel(outputs=[plate, raw_g0, raw_g1])
    ok = poster_ad.make_poster(model, ai, Image.new("RGB", (256, 256), "blue"), CONCEPT, TEXTS, (256, 256), settings, tmp_path)
    assert ok is True
    assert (tmp_path / "guide.png").exists()
    assert (tmp_path / "guide_p1.png").exists()
    assert (tmp_path / "raw_s0.png").exists()
    assert (tmp_path / "raw_s0_p1.png").exists()

    meta = json.loads((tmp_path / "poster.json").read_text(encoding="utf-8"))
    groups = meta["split_polarity_groups"]
    assert len(groups) == 2
    assert groups[0]["guide_file"] == "guide.png" and groups[0]["bg_mode"] == "pure_black"
    assert groups[1]["guide_file"] == "guide_p1.png" and groups[1]["bg_mode"] == "pure_white"
    assert "#FFFDF8" in groups[0]["headline_prompt"] and "ignore any other line's color" in groups[0]["headline_prompt"]
    assert "#191412" in groups[1]["headline_prompt"] and "ignore any other line's color" in groups[1]["headline_prompt"]
    assert meta["attempts"][0]["raw_files"] == ["raw_s0.png", "raw_s0_p1.png"]
    assert meta["attempts"][0]["candidate_file"] == "candidate_s0.png"
    assert (tmp_path / "candidate_s0.png").exists()


def test_final_ocr_attempts_preserve_per_seed_candidate_images(tmp_path, monkeypatch):
    settings = load_settings()
    plate = Image.new("RGB", (128, 128), (30, 30, 30))
    raw_s0 = Image.new("RGB", (128, 128), (0, 0, 0))
    ImageDraw.Draw(raw_s0).rectangle([20, 20, 108, 56], fill=(255, 240, 200))
    raw_s1 = Image.new("RGB", (128, 128), (0, 0, 0))
    ImageDraw.Draw(raw_s1).rectangle([20, 20, 108, 56], fill=(255, 200, 120))

    def fake_blueprint(hboxes, size, bg_is_black, gap_ratio=0.14, target_aspect=None, blueprint_font="pretendard_medium"):
        bp = Image.new("RGB", size, (0, 0, 0))
        ImageDraw.Draw(bp).rectangle([28, 24, 100, 52], fill=(255, 240, 200))
        return bp, {"blueprint_font": blueprint_font}

    def fake_support(im, items):
        layer = Image.new("RGBA", im.size, (0, 0, 0, 0))
        ImageDraw.Draw(layer).rectangle([16, 92, 112, 118], fill=(255, 240, 200, 255))
        return layer, [np.asarray(layer.getchannel("A"), dtype=np.uint8) > 20]

    monkeypatch.setattr(poster_ad, "render_headline_blueprint", fake_blueprint)
    monkeypatch.setattr(poster_ad, "render_guide_layer", fake_support)

    ai = FakeAI(
        {"lettering": []},  # plate clean
        READY,
        {"items": [
            {"role": "headline", "text": "커피 곁의", "box": [0.10, 0.08, 0.90, 0.24], "align": "center", "color": "#FFF0C8"},
            {"role": "headline", "text": "딸기 달콤함", "box": [0.10, 0.25, 0.90, 0.41], "align": "center", "color": "#FFF0C8"},
            {"role": "product", "text": "딸기 생크림 케이크", "box": [0.12, 0.72, 0.88, 0.80], "align": "center", "color": "#FFF0C8"},
            {"role": "price", "text": "6,500원", "box": [0.20, 0.84, 0.80, 0.94], "align": "center", "color": "#FFF0C8"},
        ]},
        {"lettering": ["커피 곁의", "딸기 달콤함"]},  # seed0 raw OCR ok
        {"lettering": ["커피 겹의", "딸기 달콤함", "딸기 생크림 케이크", "6,500원"]},  # seed0 final OCR fail
        {"lettering": ["커피 곁의", "딸기 달콤함"]},  # seed1 raw OCR ok
        {"lettering": ["커피 곁의", "딸기 달콤함", "딸기 생크림 케이크", "6,500원"]},  # seed1 final OCR ok
        READY,
    )
    model = FakeModel(outputs=[plate, raw_s0, raw_s1])
    ok = poster_ad.make_poster(model, ai, Image.new("RGB", (128, 128), "blue"), CONCEPT, TEXTS, (128, 128), settings, tmp_path)
    assert ok is True
    meta = json.loads((tmp_path / "poster.json").read_text(encoding="utf-8"))
    assert len(meta["attempts"]) == 2
    assert meta["attempts"][0]["ocr_ok"] is False and meta["attempts"][0]["candidate_file"] == "candidate_s0.png"
    assert meta["attempts"][1]["ocr_ok"] is True and meta["attempts"][1]["candidate_file"] == "candidate_s1.png"
    assert (tmp_path / "candidate_s0.png").exists() and (tmp_path / "candidate_s1.png").exists()
    assert meta["subject_mask_file"] is None


def test_make_poster_saves_subject_mask_when_computed(tmp_path, monkeypatch):
    settings = load_settings()
    plate = Image.new("RGB", (128, 128), (30, 30, 30))
    raw_s0 = Image.new("RGB", (128, 128), (0, 0, 0))
    ImageDraw.Draw(raw_s0).rectangle([20, 20, 108, 56], fill=(255, 240, 200))
    fake_mask = np.zeros((128, 128), dtype=bool)
    fake_mask[50:88, 36:92] = True

    def fake_blueprint(hboxes, size, bg_is_black, gap_ratio=0.14, target_aspect=None, blueprint_font="pretendard_medium"):
        bp = Image.new("RGB", size, (0, 0, 0))
        ImageDraw.Draw(bp).rectangle([28, 24, 100, 52], fill=(255, 240, 200))
        return bp, {"blueprint_font": blueprint_font}

    def fake_support(im, items):
        layer = Image.new("RGBA", im.size, (0, 0, 0, 0))
        ImageDraw.Draw(layer).rectangle([16, 108, 112, 122], fill=(255, 240, 200, 255))
        return layer, [np.asarray(layer.getchannel("A"), dtype=np.uint8) > 20]

    monkeypatch.setattr(poster_ad, "_compute_subject_mask", lambda m, p: fake_mask)
    monkeypatch.setattr(poster_ad, "render_headline_blueprint", fake_blueprint)
    monkeypatch.setattr(poster_ad, "render_guide_layer", fake_support)

    ai = FakeAI(
        {"lettering": []},
        READY,
        {"items": [
            {"role": "headline", "text": "커피 곁의", "box": [0.10, 0.06, 0.90, 0.20], "align": "center", "color": "#FFF0C8"},
            {"role": "headline", "text": "딸기 달콤함", "box": [0.10, 0.21, 0.90, 0.35], "align": "center", "color": "#FFF0C8"},
            {"role": "product", "text": "딸기 생크림 케이크", "box": [0.12, 0.72, 0.88, 0.80], "align": "center", "color": "#FFF0C8"},
            {"role": "price", "text": "6,500원", "box": [0.20, 0.85, 0.80, 0.94], "align": "center", "color": "#FFF0C8"},
        ]},
        {"lettering": ["커피 곁의", "딸기 달콤함"]},
        {"lettering": ["커피 곁의", "딸기 달콤함", "딸기 생크림 케이크", "6,500원"]},
        READY,
    )
    model = FakeModel(outputs=[plate, raw_s0])
    ok = poster_ad.make_poster(model, ai, Image.new("RGB", (128, 128), "blue"), CONCEPT, TEXTS, (128, 128), settings, tmp_path)
    assert ok is True
    meta = json.loads((tmp_path / "poster.json").read_text(encoding="utf-8"))
    assert meta["subject_mask_file"] == "subject_mask.png"
    saved_mask = Image.open(tmp_path / "subject_mask.png")
    assert saved_mask.size == (128, 128) and saved_mask.mode == "L"
    assert np.array_equal(np.asarray(saved_mask) > 127, fake_mask)
    assert "placed_xyxy_before_subject" in meta["placement_1to1"]


def test_object_inks_exclude_backdrop_and_follow_actual_strokes():
    photo = Image.new("RGB", (100, 100), "#00FFFF")
    photo.paste("#B43816", (20, 20, 80, 80))
    photo.paste("#FFCC77", (30, 30, 50, 50))
    subject = np.zeros((100, 100), bool)
    subject[20:80, 20:80] = True
    palette = poster_ad._product_palette(photo, subject)
    assert palette["base"] == "#B43816" and palette["accent"] == "#FFCC77"
    assert "#00FFFF" not in palette.values()
    assert not poster_ad._product_palette(photo, ~np.ones_like(subject))
    plate = Image.new("RGB", photo.size, "#191208")
    plate.paste("#FFF1E9", (0, 50, 100, 100))
    title = Image.new("RGBA", photo.size)
    title.paste("#111111", (0, 15, 100, 40))
    title.paste("#FFFFFF", (0, 60, 100, 85))
    boxes = [{"color": "#111111"}, {"color": "#FFFFFF"}]
    result, inks = poster_ad._ink_headline(title, plate, boxes, palette)
    assert np.array_equal(result.getchannel("A"), title.getchannel("A"))
    assert set(inks) <= set(palette.values())
    assert poster_ad._hex_luma(inks[0]) > 160 and poster_ad._hex_luma(inks[1]) < 90
    items = poster_ad._ink_support(plate, [{"box": [0, 0, 1, 0.4], "badge": "pill",
                                            "bg_color": "#111111", "color": "#121212"}], palette)
    assert items[0]["color"] in palette.values()
    assert items[0]["bg_color"] in palette.values()
    assert poster_ad._hex_luma(items[0]["bg_color"]) > poster_ad._hex_luma(items[0]["color"])
    assert items[0]["palette_managed"]


def test_repair_preserves_emphasis_without_changing_guide():
    lines = [{"text": "제주의", "_line_font": "gowun_batang", "_line_scale": 0.72},
             {"text": "여름빛"}]
    result, _ = poster_ad.render_headline_blueprint(lines, (640, 640), False, blueprint_font="nanum_brush")
    rows = np.flatnonzero((np.asarray(result.convert("L")) < 128).any(axis=1))
    first, second = np.split(rows, [np.argmax(np.diff(rows)) + 1])
    assert np.ptp(first) < np.ptp(second)


def test_wordmark_follows_arch_without_clipping_or_thinning_stems():
    src = Image.new("RGB", (160, 160), "white")
    ImageDraw.Draw(src).rectangle((20, 60, 140, 100), fill="black")
    assert poster_ad._shape_wordmark(src, "straight") is src
    bent = np.asarray(poster_ad._shape_wordmark(src, "arch").convert("L")) < 128
    assert np.flatnonzero(bent[:, 80])[0] < np.flatnonzero(bent[:, 20])[0]
    assert np.all(bent[:, 20:141].sum(axis=0) == 41)


def test_display_rounding_preserves_independent_thin_strokes():
    image = Image.new("RGB", (100, 100), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((20, 20, 80, 40), fill="black")
    draw.rectangle((20, 60, 80, 61), fill="black")
    result = np.asarray(poster_ad._round_terminals(image).convert("L"))
    assert (result >= np.asarray(image.convert("L"))).all()
    assert result[20, 20] > 128 and result[20, 50] < 128
    assert (result[60:62, 20:81] < 128).all()
    assert (result[41:60] > 128).all()


def test_blind_reread_needs_an_exact_independent_transcription():
    image = Image.new("RGBA", (120, 48), "white")
    entry = {}
    rule = load_settings()["poster"]
    for response, result in [(["결들인"], None), (["곁들인"], ["곁들인"])]:
        ai = FakeAI({"lettering": response})
        assert poster_ad._reread_typeset(ai, image, image, ["곁들인"], rule, ["결들인"],
                                         entry, "headline") == result
        assert "곁들인" not in ai.requests[-1]
        assert ai.calls[-1][1][0].shape[:2] == (96, 240)
    assert len(entry["rereads"]) == 2


def test_stroke_dispute_does_not_accept_uncertainty_or_expose_prior_finding():
    raw = Image.new("RGB", (60, 60), "white")
    ImageDraw.Draw(raw).rectangle((5, 5, 55, 55), outline="black", width=5)
    finding = {"finding": "strokes", "observation": "받침이 막힘"}
    for value in ("same", "different", "uncertain"):
        ai = FakeAI({"finding": value, "evidence": "가운데가 열림"})
        result = poster_ad._confirm_stroke_issue(ai, finding, [(raw, raw)], load_settings()["poster"])
        assert bool(result) == (value == "same")
        assert finding["observation"] not in ai.requests[0]
        assert len(ai.calls[0][1]) == 2


def test_ink_adjustment_protects_a_small_dark_final_consonant():
    plate = Image.new("RGB", (400, 400), "white")
    plate.paste("black", (180, 105, 220, 400))
    layer = Image.new("RGBA", plate.size)
    layer.paste("black", (60, 50, 340, 97))
    layer.paste("black", (180, 102, 220, 110))
    adjusted, info = poster_ad._balance_ink(plate, layer, {"placed_xyxy": [60, 50, 340, 110]})
    assert adjusted.getbbox()[3] <= 105
    assert info["before_ink_adjustment"] == [60, 50, 340, 110]
    original, _ = poster_ad._balance_ink(Image.new("RGB", plate.size, "white"), layer, info)
    assert original is layer


def test_replan_changes_layout_once_preserving_copy_and_failed_evidence(tmp_path, monkeypatch):
    old = "minimal_gallery_card"
    concept = {**CONCEPT, "creative_axes": {"macro_layout": old}}
    calls = []
    def render(model, ai, photo, direction, texts, size, settings, folder, **kwargs):
        calls.append((direction["creative_axes"]["macro_layout"], texts))
        data = {"product_verified": True, "attempts": [{"review": {"finding": "product", "fix": "move label"}}]}
        (folder / "poster.json").write_text(json.dumps(data), encoding="utf8")
        (folder / "failed_ad.png").write_bytes(str(len(calls)).encode())
        return False

    ai = FakeAI({"concepts": [CONCEPT]})
    monkeypatch.setattr(poster_ad, "_render_concept", render)
    assert not poster_ad.make_poster(None, ai, Image.new("RGB", (64, 64)), concept, TEXTS,
                                     (64, 64), load_settings(), tmp_path)
    assert calls[0] == (old, TEXTS) and calls[1][0] != old and calls[1][1] == TEXTS
    assert len(calls) == 2 and "move label" in ai.requests[0]
    assert (tmp_path / "rejected" / "failed_ad.png").read_bytes() == b"1"
    assert (tmp_path / "failed_ad.png").read_bytes() == b"2"


def test_product_recheck_cannot_override_extra_text_or_a_second_mismatch():
    texts = ["함께", "모둠 초밥", "17,000원"]
    image = Image.new("RGB", (160, 160))
    mask = np.zeros((160, 160), bool)
    mask[40:60, 20:120] = True
    def check(seen, response):
        ai = FakeAI({"lettering": [response]})
        return poster_ad._verify_support_reading(ai, image, texts, seen, load_settings()["poster"],
                                                 {}, [{"role": "product"}], [mask])
    bad = ["함께", "모듬 초밥", "17,000원"]
    assert check(bad, "모둠 초밥") == texts
    assert check(bad, "모듬 초밥") is None
    assert check([*bad, "특가"], "모둠 초밥") is None
    assert check([*bad[:2], "11,000원"], "모둠 초밥") is None


def test_readable_planned_colours_survive_even_if_black_has_more_contrast():
    palette = {"base": "#A4A5A5", "accent": "#1E1E1D", "vivid_shade": "#414B55",
               "ink": "#080808", "paper": "#F7F7F7"}
    assert poster_ad._palette_ink(palette, "#414B55", [205, 230]) == "#414B55"
    assert poster_ad._palette_ink(palette, "#414B55", [15, 28]) == "#F7F7F7"
    layer = Image.new("RGBA", (200, 100))
    for x in range(200):
        dy = x // 12
        layer.paste("black", (x, 10 + dy, x + 1, 36 + dy))
        layer.paste("black", (x, 41 + dy, x + 1, 75 + dy))
    boxes = [{"color": "#1E1E1D"}, {"color": "#414B55"}]
    result, inks = poster_ad._ink_headline(layer, Image.new("RGB", layer.size, "white"), boxes, palette, "fall")
    assert inks == ["#1E1E1D", "#414B55"]
    assert np.array_equal(result.getchannel("A"), layer.getchannel("A"))


def test_price_colour_compares_real_crops_without_overwriting_label():
    price = {"role": "price", "box": [0.1, 0.1, 0.9, 0.6], "color": "#F9F5DE", "text": "5,500원"}
    plate = Image.new("RGB", (320, 320), "#602C0C")
    palette = {"ink": "#512714", "paper": "#F5EADD"}
    for choice in ("original", "paper"):
        ai = FakeAI({"pick": choice, "reason": "원 글자의 배경 확인"})
        label = dict(price, role="product", text="상품", box=[0.1, 0.7, 0.9, 0.9])
        name, out = poster_ad._choose_price(ai, plate, [label, price], palette, load_settings()["poster"])
        assert name is label
        assert len(ai.calls[0][1]) == 2 and out["text"] == price["text"]
        assert (out.get("badge") == "pill") == (choice == "paper")
        assert "badge" not in price


def test_ground_plans_from_swatches_and_replaces_conflicting_scene():
    photo = Image.new("RGB", (48, 48), "blue")
    palette = {"accent": "#405788", "paper": "#F0F1FF"}
    plan = {"scene_layout": "product at right", "inks": ["accent"], "backdrop": "new surface", "art_direction": "folded fan",
            "open_field": "pale blue at left", "accents": "light from above"}
    concept = {**CONCEPT, "product_palette": palette, "creative_axes": {"backdrop_world": "moody_chiaroscuro"}}
    rule = load_settings()["poster"]
    ai = FakeAI({**plan, "inks": ["unknown"]}, plan)
    assert poster_ad._plan_ground(ai, photo, concept, palette, rule) is concept
    new = poster_ad._plan_ground(ai, photo, concept, palette, rule)
    assert dict(poster_ad.BACKDROP_WORLDS)["moody_chiaroscuro"] in ai.requests[0]
    assert new["planned_inks"] == [palette["accent"]]
    assert palette["accent"] in ai.requests[0] and palette["accent"] in poster_ad._typography_summary(new)
    request = poster_ad.plate_request(new, rule)
    assert "pale blue at left" in request and CONCEPT["backdrop"] not in request
    assert "product at right" in request and CONCEPT["layout"] not in request
    assert palette["accent"] not in request and "planned_inks" not in concept


def test_ground_repair_rechecks_product_and_changes_set():
    settings = load_settings()
    image = Image.new("RGB", (48, 48), "yellow")
    concept = {**CONCEPT, "product_palette": {"base": "#FFDE22"}}
    plan = {"scene_layout": "product at right", "inks": ["base"], "backdrop": "dusk", "art_direction": "diagonal",
            "open_field": "deep shade on left", "accents": "light from right"}
    ai = FakeAI({"lettering": []}, {**READY, "finding": "ground", "fix": "replace bright area"},
                plan, {"lettering": []}, READY)
    model = FakeModel()
    _, checks = poster_ad.make_plate(model, ai, image, concept, image.size, settings, TEXTS)
    assert checks[-1]["review"]["finding"] == "ready"
    assert len(ai.calls[2][1]) == 2 and "replace bright area" in ai.requests[2]
    assert "deep shade on left" in model.prompts[1] and "dusk" not in model.prompts[0]
    assert concept["planned_inks"] == ["#FFDE22"]


def test_plate_retouch_is_local_and_a_repeat_replans_from_the_real_photo(tmp_path):
    image, first, second, last = [Image.new("RGB", (32, 32), c) for c in ("grey", "red", "green", "blue")]
    issue = {**READY, "finding": "retouch", "fix": "Remove the loose fragment left of the base."}
    plan = {"scene_layout": "on right", "inks": ["base"], "backdrop": "dusk", "art_direction": "diagonal",
            "open_field": "deep shade on left", "accents": "light from right"}
    ai = FakeAI({"lettering": []}, issue, {"lettering": []}, issue, plan, {"lettering": []}, READY)
    model = FakeModel([first, second, last])
    concept = {**CONCEPT, "product_palette": {"base": "#FFDE22"}}
    plate, checks = poster_ad.make_plate(model, ai, image, concept, image.size, load_settings(), TEXTS,
                                         folder=tmp_path)
    assert [a["source"] for a in checks] == ["original", "previous_plate", "original"]
    assert [a["repair"] for a in checks] == [None, "retouch", "ground"]
    assert issue["fix"] in model.prompts[1] and issue["fix"] in ai.requests[3]
    assert all(np.array_equal(v, poster_ad.to_float(im)) for v, im in
               zip(ai.calls[3][1], [image, second, first], strict=True))
    assert Image.open(tmp_path / checks[0]["candidate_file"]).tobytes() == first.tobytes()
    assert plate.tobytes() == last.tobytes() and checks[-1]["review"]["finding"] == "ready"


def test_ground_failure_keeps_design_and_supplies_previous_for_comparison(tmp_path, monkeypatch):
    concept = {**CONCEPT, "creative_axes": {"macro_layout": "framed_top_bottom_band"},
               "product_palette": {"ink": "#181818"}}
    review = {"finding": "ground", "fix": "replace the shadow", "keep": "composition"}
    photo = Image.new("RGB", (12, 12))
    calls = []

    def render(model, ai, photo, planned, texts, size, settings, folder, **kwargs):
        calls.append((planned, kwargs))
        data = {"concept": planned, "product_verified": True, "attempts": [{"review": review}]}
        (folder / "poster.json").write_text(json.dumps(data), encoding="utf8")
        photo.save(folder / "failed_ad.png")
        return False

    monkeypatch.setattr(poster_ad, "_render_concept", render)
    assert not poster_ad.make_poster(None, FakeAI(), photo, concept, TEXTS, photo.size, load_settings(), tmp_path)
    revised, kwargs = calls[1]
    assert revised["creative_axes"] == concept["creative_axes"]
    assert kwargs["issue"] == review and kwargs["previous"].tobytes() == photo.tobytes()


def test_only_untried_title_repair_gets_an_extra_comparison():
    typo = {"lettering_mismatch": True}
    request = {"review": {"finding": "headline", "typeface": "do_hyeon"}}
    assert poster_ad._pending_title_repair([typo, request])
    assert not poster_ad._pending_title_repair([typo])
    assert not poster_ad._pending_title_repair([request, request])
    assert not poster_ad._pending_title_repair([dict(typo, repair_font="do_hyeon"), request])
    assert not poster_ad._pending_title_repair([{"review": {"finding": "hold"}}])


def test_confirmed_poster_copy_never_enters_automatic_editing(monkeypatch):
    from models.generative_ai.ad_layers import creative_brief

    draft = {"headline": "향긋한  향기"}
    monkeypatch.setattr(creative_brief, "plan_copy", lambda *args: dict(draft, auto_copy={"inputs": {}}))
    ai = FakeAI()
    photo = Image.new("RGB", (8, 8))
    assert poster_ad.plan_poster_copy(ai, photo, FIELDS | draft, "", load_settings()["poster"]) == draft
    assert not ai.calls


@pytest.mark.parametrize("finding, count", [("photo", 2), ("ground", 2), ("retouch", 2), ("hold", 1), ("error", 1)])
def test_plate_replan_requires_actionable_feedback_and_checks_original_again(tmp_path, monkeypatch, finding, count):
    original = Image.new("RGB", (12, 12))
    old = "asymmetric_split_editorial"
    concept = {**CONCEPT, "creative_axes": {"macro_layout": old}}
    layouts = []

    def render(model, ai, photo, planned, texts, size, settings, folder, **kwargs):
        assert photo is original and texts == TEXTS
        layouts.append(planned["creative_axes"]["macro_layout"])
        review = {"finding": finding, "fix": "retain edges"}
        data = {"product_verified": False, "plate_attempts": [{"review": review}], "attempts": []}
        (folder / "poster.json").write_text(json.dumps(data), encoding="utf8")
        return False

    monkeypatch.setattr(poster_ad, "_render_concept", render)
    ai = FakeAI({"concepts": [CONCEPT]})
    assert not poster_ad.make_poster(None, ai, original, concept, TEXTS, original.size, load_settings(), tmp_path)
    assert len(set(layouts)) == len(layouts) == count
    assert (tmp_path / "rejected" / "poster.json").is_file() == (count == 2)


def test_single_typeset_dispute_needs_blind_proof_of_actual_strokes():
    title = Image.new("RGB", (240, 110), "white")
    draw = ImageDraw.Draw(title)
    for x in (40, 100, 160):
        draw.rectangle((x, 20, x + 44, 84), fill="black")
    shifts = []
    raw = poster_ad._shape_wordmark(title, "rise", shifts=shifts)
    alpha, _ = poster_ad.extract_headline_bw(raw, False)
    rule = load_settings()["poster"]
    for seen, glyph, accept in [("다라다", "나", True), ("다라다", "라", False), ("가라다", "나", False)]:
        ai = FakeAI({"glyph": glyph})
        entry = {"rereads": [{"detail": [seen]}]}
        assert poster_ad._verify_typeset_glyph(ai, alpha, ["다나다"], [seen], rule, entry, shifts) == accept
        if ai.calls:
            assert "다나다" not in ai.requests[-1] and "다라다" not in ai.requests[-1]
            assert ai.calls[0][1][0].shape[:2] == (176, 176)


def test_final_title_closeup_preserves_other_readings():
    final = Image.new("RGB", (320, 320))
    layer = Image.new("RGBA", final.size)
    ImageDraw.Draw(layer).rectangle((20, 90, 240, 130), fill="black")
    texts = ["오늘 한 잔", "신메뉴", "4,000원"]
    rule = load_settings()["poster"]
    for seen, expected in [(["4,000원", "오들", "한 잔", "신메뉴"], True),
                           (["4,100원", "오들 한 잔", "신메뉴"], False),
                           (["오들 한 잔", "신메뉴", "4,000원", "X"], False)]:
        ai = FakeAI({"lettering": ["오늘 한 잔"]})
        out = poster_ad._verify_title_reading(ai, final, layer, texts, seen, rule, {})
        assert bool(out) == expected
        if out:
            assert poster_ad.lettering_matches(out, texts)
            assert "오늘" not in ai.requests[0] and ai.calls[0][1][0].shape[0] < final.height


def test_placed_title_dispute_checks_new_pixels_and_never_overrides_wrong_glyph():
    image = Image.new("RGB", (320, 160), "white")
    layer = Image.new("RGBA", image.size)
    for x in (44, 94, 144):
        ImageDraw.Draw(layer).rectangle((x, 60, x+34, 100), fill="black")
    texts = ["다나다", "상품", "4,000원"]
    placement = {"placed_xyxy": [44, 60, 179, 101], "source_crop_xyxy": [0, 0, 270, 82]}
    for glyph in ("라", "나"):
        ai = FakeAI({"lettering": ["다라다"]}, {"glyph": glyph})
        entry = {"placement_1to1": placement}
        out = poster_ad._verify_title_reading(ai, image, layer, texts, ["다라다", *texts[1:]],
                                              load_settings()["poster"], entry, lines=[texts[0]],
                                              shifts=[np.zeros(300)])
        assert bool(out) == (glyph == "나")
        assert entry["rereads"][-1]["isolated"]["glyph"] == glyph
        assert all(texts[0] not in prompt for prompt in ai.requests)


def test_preview_review_uses_only_small_image_without_answers():
    ai = FakeAI({**READY, "finding": "support", "fix": "enlarge both"}, {"finding": "ready"})
    final = Image.new("RGB", (1024, 1024))
    rule = load_settings()["poster"]
    assert poster_ad._review_phone(ai, final, rule)["finding"] == "support"
    assert len(ai.calls[0][1]) == 1 and ai.calls[0][1][0].shape[:2] == (360, 360)
    assert all(value not in ai.requests[0] for value in TEXTS)
    assert poster_ad._review_phone(ai, final, rule)["finding"] == "error"


def test_product_can_wrap_without_losing_copy_or_creating_duplicate_masks():
    plate = Image.new("RGB", (480, 480), "white")
    item = {"role": "product", "text": TEXTS[1], "box": [0.1, 0.2, 0.5, 0.7], "color": "#111111"}
    split = ["딸기 생크림", "케이크"]
    for lines in (split, ["딸기 생크림", "다른 상품"]):
        ai = FakeAI({"items": [dict(item, product_lines=lines)]})
        items = poster_ad.plan_guide_boxes(ai, plate, CONCEPT, TEXTS, load_settings()["poster"])
        name, = [b for b in items if b["role"] == "product"]
        assert name["text"] == TEXTS[1]
        assert ("product_lines" in name) == (lines == split)
        _, masks = poster_ad.render_guide_layer(plate, [name])
        assert len(masks) == 1
        rows = np.flatnonzero(masks[0].any(axis=1))
        assert bool(np.ptp(rows) > 40) == (lines == split)


@pytest.mark.parametrize("pick,reading,applied", [
    ("base", None, False), ("touch", ["커피", "곁의"], True), ("wrap", ["커피 결의"], False),
    ("unlisted", None, False), ("touch", None, False),
])
def test_cover_compares_real_contact_and_requires_unprompted_reading(tmp_path, pick, reading, applied):
    from models.generative_ai.ad_layers import poster_depth

    size = (256, 256)
    title = Image.new("RGBA", size)
    ImageDraw.Draw(title).rectangle((65, 20, 185, 39), fill="#AA0000")
    mask = np.zeros((256, 256), dtype=bool)
    mask[90:210, 95:161] = True
    plate = Image.new("RGB", size, "#FFEEDD")
    plate.paste("#334455", (95, 90, 161, 210))
    support = Image.new("RGBA", size)
    info = {"placed_xyxy": [60, 16, 190, 44], "depth_behind_applied": False}
    ai = FakeAI({"pick": pick, "reason": "끝 획과 상품 가장자리 비교"}, {"lettering": reading})
    result, placement, record = poster_depth.choose_cover(
        ai, plate, title, support, mask, info, "커피 곁의", load_settings()["poster"],
        tmp_path, 1, poster_ad.read_lettering, poster_ad.squeeze)
    assert record["files"].keys() == {"base", "touch", "wrap", "spread", "weave", "field"}
    assert all((tmp_path / name).is_file() for name in record["files"].values())
    assert ai.calls[0][0] == "poster_cover" and len(ai.calls[0][1]) == 2 * len(record["files"])
    # 원안도 같은 순서로 확대하므로 가까운 간격과 의도한 가림을 대조할 수 있습니다.
    original = Image.open(tmp_path / record["files"]["base"])
    detail = poster_depth._proof(original, info["placed_xyxy"], 28)
    assert np.array_equal(ai.calls[0][1][len(record["files"])], poster_ad.to_float(detail))
    assert all("커피" not in prompt for prompt in ai.requests)
    assert not record.get("unmasked_mismatch")
    assert placement["depth_behind_applied"] == applied
    if applied:
        assert placement["placed_xyxy"] != info["placed_xyxy"]
        assert result.getpixel((128, 88))[3] > 0 and result.getpixel((128, 92))[3] == 0
        assert title.getpixel((128, 30))[3] == 255
    else:
        assert result is title and record["pick"] == "base"


def test_cover_no_shared_silhouette_does_not_invent_depth():
    from models.generative_ai.ad_layers import poster_depth

    layer = Image.new("RGBA", (160, 256))
    ImageDraw.Draw(layer).rectangle((10, 20, 55, 50), fill="red")
    mask = np.zeros((256, 160), dtype=bool)
    mask[30:200, 90:150] = True
    assert not list(poster_depth.cover_options(layer, mask, {"placed_xyxy": [10, 20, 56, 51]}))


def test_colour_comparison_keeps_alpha_photo_and_original_product_pixels(tmp_path):
    from models.generative_ai.ad_layers import poster_tones

    plate = Image.new("RGB", (240, 240), "#646E74")
    mask = np.zeros((240, 240), dtype=bool)
    mask[20:200, 140:190] = True
    title = Image.new("RGBA", plate.size)
    ImageDraw.Draw(title).rectangle((20, 32, 130, 74), fill="#D39531")
    support = Image.new("RGBA", plate.size)
    palette = {"ink": "#271804", "paper": "#FFFBED", "accent": "#D39531"}
    choices = {k: (p, t) for k, p, t in poster_tones.tone_options(plate, title, mask, palette)}
    assert {"base", "pigment", "light"} == choices.keys()
    assert choices["base"] == (plate, title)
    assert choices["pigment"][1].getpixel((80, 50)) != title.getpixel((80, 50))
    for scene, text in choices.values():
        assert np.array_equal(np.array(scene)[mask], np.array(plate)[mask])
        assert np.array_equal(np.array(text)[:, :, 3], np.array(title)[:, :, 3])
    assert choices["light"][0].getpixel((40, 10)) != plate.getpixel((40, 10))
    assert choices["light"][0].getpixel((220, 220)) == plate.getpixel((220, 220))
    ai = FakeAI({"pick": "light", "reason": "첫 줄과 강조어가 함께 선명함"}, {"pick": "pigment"})
    scene, text, comparison = poster_tones.choose_tones(
        ai, plate, title, support, mask, palette, load_settings()["poster"], tmp_path, 0)
    assert scene.tobytes() == choices["light"][0].tobytes() and text is title
    assert comparison["pick"] == "light" and len(ai.calls[0][1]) == 6
    assert all((tmp_path / name).exists() for name in comparison["files"].values())
    assert all(np.array_equal(mono[:,:,0], mono[:,:,1]) for mono in ai.calls[0][1][3:])
    scene, text, comparison = poster_tones.choose_tones(
        ai, plate, title, support, mask, palette, load_settings()["poster"], tmp_path, 1)
    assert scene is plate and text is title and comparison["pick"] == "base"


@pytest.mark.parametrize("verdict,blocked", [
    ({"finding": "conflict", "evidence": "단일 묶음 개수 불일치", "action": "구성 확인"}, True),
    ({"finding": "conflict", "evidence": "충돌"}, False),
    ({"finding": "uncertain", "evidence": "일부만 보임", "action": "확인"}, False),
    ({"finding": "clarify", "evidence": "판매 수량과 다름", "action": "구성 확인",
      "observed_difference": True}, True),
    ({"finding": "clarify", "evidence": "실제 차이가 불명확함", "action": "구성 확인"}, False),
    ({}, False),
])
def test_source_conflict_requires_an_independent_check_and_binds_to_input(tmp_path, monkeypatch, verdict, blocked):
    photo = Image.new("RGB", (60, 42), "#E292BB")
    settings = load_settings()
    ai = FakeAI({"source_conflict": True, "concepts": [{"input_conflict": {"action": "가짜"}}]}, verdict)
    concept, = poster_ad.plan_concepts(ai, photo, FIELDS, BRIEF, settings["poster"])
    assert "가짜" not in ai.requests[-1] and ai.calls[-1][0] == "poster_source"
    assert ("input_conflict" in concept) == blocked
    if not blocked:
        return
    called = []
    monkeypatch.setattr(poster_ad, "_render_concept", lambda *a, **kw: called.append(a) or True)
    assert not poster_ad.make_poster(None, ai, photo, concept, TEXTS, photo.size, settings, tmp_path)
    meta = json.loads((tmp_path / "poster.json").read_text(encoding="utf8"))
    assert meta["status"] == "needs_input" and meta["texts"] == TEXTS and not called
    assert meta["input_conflict"]["action"] == verdict["action"]
    assert not poster_ad.is_poster_completed(tmp_path) and not (tmp_path / "ad.png").exists()
    assert poster_ad.make_poster(None, ai, photo, concept, [TEXTS[0], "새 이름", TEXTS[2]], photo.size,
                                 settings, tmp_path)
    assert poster_ad.make_poster(None, ai, Image.new("RGB", photo.size), concept, TEXTS, photo.size,
                                 settings, tmp_path)
    assert len(called) == 2


@pytest.mark.parametrize("choice", ["base", "lit", "product", "price", "support", "invalid"])
def test_sales_surface_keeps_subject_and_flags_persisting_interference(tmp_path, choice):
    from models.generative_ai.ad_layers import poster_tones

    plate = Image.new("RGB", (240, 240), "#9B7750")
    ImageDraw.Draw(plate).line((0, 190, 150, 230), fill="ivory", width=8)
    mask = np.zeros((240, 240), dtype=bool)
    mask[60:165, 48:190] = True
    title = Image.new("RGBA", plate.size)
    support = Image.new("RGBA", plate.size)
    ImageDraw.Draw(support).rectangle((20, 195, 130, 220), fill="#271804")
    masks = [np.asarray(support)[:, :, 3] > 0]
    palette = {"ink": "#271804", "paper": "#FFFBED"}
    boxes = [{"role": "product"}]
    ai = FakeAI({"pick": choice, "reason": "상품명 아래로 밝은 선이 겹친다."})
    scene, evidence = poster_tones.choose_sales_surface(
        ai, plate, title, support, masks, boxes, mask, palette, load_settings()["poster"], tmp_path, "v1")
    assert len(ai.calls[0][1]) == 5
    assert (scene is plate) == (choice != "lit")
    assert np.array_equal(np.asarray(scene)[mask], np.asarray(plate)[mask])
    assert scene.getpixel((40, 15)) == plate.getpixel((40, 15))
    assert evidence["pick"] == ("base" if choice == "invalid" else choice)
    assert (tmp_path / evidence["files"]["lit"]).is_file()
    boxes[0]["badge"] = "ribbon"
    assert poster_tones.sales_lighting(plate, support, masks, boxes, mask, palette) is plate


def test_all_visual_axes_can_be_chosen_independently_without_consuming_other_slots():
    requested = {"type_voice": "cut_paper_display", "color_strategy": "monochrome_restrained",
                 "support_treatment": "editorial_unboxed"}
    ai = FakeAI({"concepts": [
        {"style_slot": 1, "style": requested},
        {"style_slot": 2, "style": {**requested, "color_strategy": "tonal_ink",
                                    "support_treatment": "hairline_rule_accent"}},
        {"style_slot": 1, "style": {"type_voice": [], "color_strategy": "not-a-strategy"}},
    ]})
    concepts = poster_ad.plan_concepts(ai, Image.new("RGB", (8, 8)), FIELDS, BRIEF, load_settings()["poster"])
    axes = [concept["creative_axes"] for concept in concepts]
    assert all(axes[0][k] == v for k, v in requested.items())
    assert axes[1]["color_strategy"] == "tonal_ink" and axes[1]["support_treatment"] == "hairline_rule_accent"
    for axis, pool in poster_ad.STYLE_OPTIONS.items():
        selected = {item[axis] for item in axes}
        assert selected <= dict(pool).keys() and len(selected) == 3
        assert all(key in ai.requests[0] for key, _ in pool)
    assert "outlined_pop_contrast" not in ai.requests[0]


COPY_PICK = {"pick": 1, "reason": "제품의 통딸기를 강조한다."}
COPY_PROOF = {"finding": "ready", "message": "하얀 크림과 대비되는 통딸기", "evidence": "판매자가 밝힌 생딸기"}


def test_automatic_copy_never_uses_generated_staging_as_product_evidence():
    photo = Image.new("RGB", (8, 8))
    rule = load_settings()["poster"]
    fields = FIELDS | {"notes": "생딸기"}
    draft = {"headline": "케이크 위의 주인공", "message": "모델의 상상", "evidence": "모델의 추측"}
    ai = FakeAI(draft, draft, COPY_PICK, COPY_PROOF)
    brief = poster_ad.plan_poster_copy(ai, photo, fields, "층을 강조", rule)
    assert [stage for stage, _ in ai.calls] == [
        "poster_headline", "poster_copy_review", "poster_copy_choice", "poster_copy_proof"]
    assert all("생딸기" in q and "층을 강조" in q for q in ai.requests)
    assert draft["headline"] not in ai.requests[1]
    assert draft["evidence"] not in ai.requests[2] and draft["message"] not in ai.requests[2]
    assert "6,500원" in ai.requests[-1] and COPY_PICK["reason"] not in ai.requests[-1]
    assert brief["message"] == COPY_PROOF["message"] and brief["evidence"] == COPY_PROOF["evidence"]
    assert brief["headline"] == draft["headline"]
    assert brief["auto_copy"]["texts"] == poster_ad.poster_texts(fields, draft["headline"])
    with pytest.raises(ValueError, match="제목"):
        poster_ad.plan_poster_copy(FakeAI({"headline": "글" * 30}, {}), photo, fields, "", rule)
    with pytest.raises(ValueError, match="evidence"):
        poster_ad.plan_poster_copy(FakeAI(draft, draft, COPY_PICK, dict(COPY_PROOF, evidence="")), photo, fields, "", rule)


@pytest.mark.parametrize("pick", [1, 2, 3, 0, 4, False, "2", None])
def test_layout_compares_planned_and_repositioned_support_without_assuming_a_winner(tmp_path, pick):
    from models.generative_ai.ad_layers.poster_layout import choose_layout

    plate = Image.new("RGB", (320, 320), "#F5DED0")
    title = Image.new("RGBA", plate.size)
    ImageDraw.Draw(title).ellipse((50, 40, 150, 145), fill="#562001")
    original = [{"text": TEXTS[1], "role": "product", "box": [0.1, 0.5, 0.9, 0.6], "badge": "none"},
                {"text": TEXTS[2], "role": "price", "box": [0.6, 0.7, 0.92, 0.8], "badge": "pill"}]
    shifted = [original[0], {**original[1], "box": [0.5, 0.8, 0.82, 0.9]}]
    alternate = [original[0], {**original[1], "badge": "none", "box": [0.1, 0.7, 0.6, 0.8]}]

    def plan(ai, fixed, context, texts, rule, previous):
        assert fixed.getpixel((110, 110)) == (86, 32, 1)
        assert "price_style" not in context and texts == TEXTS
        assert "[0.1562, 0.125, 0.4719, 0.4562]" in context["type_layout"]
        return list(reversed(alternate))

    def draw(boxes):
        return (boxes, *poster_ad.render_guide_layer(plate, boxes))

    ai = FakeAI({"pick": pick, "reason": "상품명과 가격의 중심축을 비교했다.",
                 "finding": "price", "fix": "adjust spacing", "keep": "headline"})
    result, record = choose_layout(ai, plate, title, draw(shifted), original, CONCEPT, TEXTS,
                                   load_settings()["poster"], tmp_path, 1, plan=plan, draw=draw)
    assert set(record["order"]) == {"base", "planned", "alternative"}
    assert all((tmp_path / path).is_file() for path in record["files"].values())
    assert len(ai.calls) == 1 and len(ai.calls[0][1]) == 4
    from models.generative_ai.ad_layers.studio import phone_preview
    unlabelled = Image.alpha_composite(plate.convert("RGBA"), title).convert("RGB")
    assert np.array_equal(ai.calls[0][1][-1], poster_ad.to_float(phone_preview([unlabelled])))
    assert "last image is a reference" in ai.requests[0]
    if type(pick) is int and 1 <= pick <= 3:
        assert record["pick"] == record["order"][pick - 1] and record["issue"]["finding"] == "price"
    else:
        assert record["pick"] == "base" and "issue" not in record
    assert result[0] == record["boxes"][record["pick"]]
    assert [item["text"] for item in result[0]] == TEXTS[1:]


def test_layout_does_not_compare_or_replace_incomplete_composition(tmp_path):
    from models.generative_ai.ad_layers.poster_layout import choose_layout

    boxes = [{"role": "product", "box": [0.1, 0.5, 0.9, 0.6]},
             {"role": "price", "box": [0.4, 0.7, 0.9, 0.9]}]
    layer = Image.new("RGBA", (32, 32))
    initial = (boxes, layer, [])
    result, record = choose_layout(FakeAI(), layer.convert("RGB"), layer, initial, boxes, CONCEPT, TEXTS,
                                   load_settings()["poster"], tmp_path, 1,
                                   plan=lambda *args, **kw: [boxes[0], dict(boxes[1], fallback=True)], draw=None)
    assert result is initial and record["files"] == {}


def test_currency_unit_can_follow_digit_height_independent_of_shape():
    sizes = []
    for style in ("small", "aligned"):
        width, _, details = poster_ad._measure_styled_text("34,000원", "pretendard_bold", 60, "price", style)
        sizes.append((width, details["uh"]))
        if style == "aligned":
            _, top, _, bottom = details["main_font"].getbbox("34000")
            assert abs(details["uh"] - (bottom - top)) <= 2
            assert abs(details["unit_y"] + details["uh"] - (bottom - details["nt"])) <= 2
            _, _, plain = poster_ad._measure_styled_text("34000원", "pretendard_bold", 60, "price", style)
            assert details["unit_y"] == plain["unit_y"]
    assert sizes[0][0] < sizes[1][0] and sizes[0][1] < sizes[1][1]


def test_actionable_defect_without_keep_still_requests_repair(tmp_path):
    from models.generative_ai.ad_layers.poster_layout import choose_layout

    layer = Image.new("RGBA", (160, 160))
    boxes = [{"role": "price", "box": [0.25, 0.76, 0.8, 0.92], "text": TEXTS[2]}]
    plate = layer.convert("RGB")
    ai = FakeAI({"pick": 1, "reason": "가격 단위가 너무 작다.", "finding": "price", "fix": "Enlarge the unit."})
    _, report = choose_layout(
        ai, plate, layer, (boxes, layer, []), boxes, CONCEPT, TEXTS, load_settings()["poster"], tmp_path, 1,
        plan=lambda *a, **kw: boxes, draw=lambda items: (items, *poster_ad.render_guide_layer(plate, items)))
    assert report["issue"]["finding"] == "price" and report["issue"]["keep"]


@pytest.mark.parametrize("match,stroke_error", [(True, None), (True, "오자"), (False, None)])
def test_only_independently_confirmed_generated_line_survives(match, stroke_error):
    from models.generative_ai.ad_layers.poster_lettering import read_intact_line, replace_line

    spec = [{"text": "동그랗게", "color": "#000000"}, {"text": "만나요", "color": "#000000"}]
    size = (512, 512)
    fresh, _ = poster_ad.render_headline_blueprint(spec, size, False, blueprint_font="nanum_myeongjo")
    alpha, _ = poster_ad.extract_headline_bw(fresh, False)
    ai = FakeAI({"lettering": ["만나요" if match else "만나오"]})
    keep = read_intact_line(ai, alpha, ["동그랗게", "만나요"], ["동글랗게", "만나요"], load_settings()["poster"],
                            read=poster_ad._check_lettering, strokes=lambda *args: stroke_error,
                            normalize=poster_ad.squeeze)
    assert (keep is not None) == (match and not stroke_error)
    assert "만나요" not in ai.requests[0]
    if keep:
        typed, geo = poster_ad.render_headline_blueprint(spec, size, False, blueprint_font="black_han_sans")
        mixed = replace_line(typed, geo, *keep)
        assert mixed.tobytes() != typed.tobytes()
        assert keep[0] == 1
        assert np.array_equal(np.asarray(mixed)[:geo["line_bounds"][1][0]],
                              np.asarray(typed)[:geo["line_bounds"][1][0]])


def test_no_line_reuse_for_merged_strokes_or_unreliable_recognition():
    from models.generative_ai.ad_layers.poster_lettering import read_intact_line

    for seen in ([], ["다다"], ["가", "나"], ["다", "다"], ["가", "다"]):
        block = Image.new("RGBA", (32, 32), "black")
        assert read_intact_line(FakeAI(), block, ["가", "나"], seen, {},
                                read=None, strokes=None, normalize=poster_ad.squeeze) is None


@pytest.mark.parametrize("choice,expected", [("mixed", "mixed"), ("typeset", "typeset"), ("?", "typeset")])
def test_mixed_lettering_is_only_retained_after_visible_comparison(tmp_path, choice, expected):
    from models.generative_ai.ad_layers.poster_lettering import compare_lettering

    guide = Image.new("RGB", (320, 320), "white")
    typed = Image.new("RGB", (320, 320), "red")
    mixed = Image.new("RGB", (320, 320), "blue")
    ai = FakeAI({"pick": choice, "reason": "받침과 획의 끝을 비교했다."})
    result = compare_lettering(ai, guide, typed, mixed, lambda raw: raw, load_settings()["poster"],
                               tmp_path, 5, 1)
    assert result["verified_line"] == 2 and result["pick"] == expected
    assert len(ai.calls[0][1]) == 5
    assert all((tmp_path / name).exists() for name in result["files"].values())


@pytest.mark.parametrize("finding", ["ready", "ground", "composition", "headline", "copy", "support", "product", "price",
                                     "light_edge", "dark_edge", "hold", "other"])
def test_independent_art_review_sees_only_the_real_source_and_final_preview(finding):
    result = {"finding": finding, "observation": "기존 바닥의 일부가 새 바탕에 남는다."}
    if finding != "ready":
        result["fix"] = "Replace all fragments of the old setting."
    ai = FakeAI(result)
    original = Image.new("RGB", (600, 720), "red")
    final = Image.new("RGB", (800, 800), "blue")
    review = poster_ad._review_art(ai, original, final, load_settings()["poster"])
    assert review["finding"] == ("error" if finding == "other" else finding)
    step, (source, poster) = ai.calls[0]
    assert step == "poster_art" and poster.shape[:2] == (360, 360)
    assert source[:, :, 0].mean() > source[:, :, 2].mean()
    assert poster[:, :, 0].mean() < poster[:, :, 2].mean()
    assert all(part not in ai.requests[0] for part in TEXTS)
    if finding != "other":
        assert review["keep"]


@pytest.mark.parametrize("result", [{}, {"finding": "ready"}, {"finding": "price", "observation": "좁음"}])
def test_unconfirmed_art_direction_cannot_approve_a_poster(result):
    photo = Image.new("RGB", (50, 50))
    review = poster_ad._review_art(FakeAI(result), photo, photo, load_settings()["poster"])
    assert review["finding"] == "error"


def test_cover_tuck_finds_a_gap_before_covering_a_syllable():
    from models.generative_ai.ad_layers.poster_depth import cover_options

    frame = (240, 240)
    title = Image.new("RGBA", frame)
    drawing = ImageDraw.Draw(title)
    drawing.rectangle([50, 24, 102, 65], fill="navy")
    drawing.rectangle([125, 24, 176, 65], fill="navy")
    subject = np.zeros(frame, dtype=bool)
    subject[127:204, 70:165] = True
    subject[92:140, 91:101] = True
    opts = {key: (layer, rect, contact) for key, layer, rect, contact in
            cover_options(title, subject, {"placed_xyxy": [50, 24, 177, 66]})}
    assert {"touch", "wrap", "tuck"} <= opts.keys()
    layer, box, contact = opts["tuck"]
    assert box[3] > opts["touch"][1][3]
    assert box[0] + 52 < 91 and box[0] + 75 >= 101
    assert layer.getpixel((95, 112))[3] == 0
    assert contact[3] >= 127
    assert layer.getpixel((95, 137))[3] == 0


def test_cover_calligraphic_ink_is_reported_separately_from_covered_letters(tmp_path):
    from models.generative_ai.ad_layers.poster_depth import choose_cover

    size = (340, 340)
    title = Image.new("RGBA", size)
    for x in range(55, 280, 45):
        ImageDraw.Draw(title).line([(x, 32), (x + 10, 72), (x + 34, 32)], fill="#6B4403", width=8)
    mask = Image.new("1", size)
    ImageDraw.Draw(mask).ellipse((102, 90, 222, 242), fill=1)
    plate = Image.new("RGB", size, "white")
    plate.paste("#DFBD70", mask=mask)
    ai = FakeAI({"pick": "swash", "reason": "이어지는 획이 곡선을 살린다."},
                {"lettering": [TEXTS[0]]})
    selected, placement, record = choose_cover(
        ai, plate, title, Image.new("RGBA", size), np.asarray(mask), {"placed_xyxy": [50, 24, 280, 80]},
        TEXTS[0], load_settings()["poster"], tmp_path, 1, poster_ad.read_lettering, poster_ad.squeeze)
    assert record["mode"] == "flourish" and record["pick"] == "swash"
    assert not placement["depth_behind_applied"] and placement["graphic_behind_applied"]
    assert placement["placed_xyxy"] == [50, 24, 280, 80]
    original = np.asarray(title)
    unchanged = (original[:, :, 3] > 0) | (np.asarray(selected)[:, :, 3] == 0)
    assert np.array_equal(np.asarray(selected)[unchanged], original[unchanged])
    assert np.asarray(selected)[80:, :, 3].any()
    assert selected.getpixel((158, 103))[3] == 0


def test_accidental_lettering_changes_strategy_and_still_checks_original(tmp_path):
    original = Image.new("RGB", (40, 40), "white")
    outputs = [Image.new("RGB", (40, 40), shade) for shade in ("red", "green", "blue")]
    sources = []

    class RecordSource(FakeModel):
        def edit(self, image, *args, **kwargs):
            sources.append(image.getpixel((0, 0)))
            return super().edit(image, *args, **kwargs)

    model = RecordSource(outputs)
    settings = load_settings()
    ai = FakeAI({"lettering": ["ABCJUNK"]}, {"lettering": ["DDJUNK"]}, {"lettering": []}, READY)
    result, checks = poster_ad.make_plate(model, ai, original, {}, original.size, settings, TEXTS, folder=tmp_path)
    assert [e["repair"] for e in checks] == [None, "clean_surface", "replace_surface"]
    assert [e["source"] for e in checks] == ["original", "previous_plate", "original"]
    assert sources == [(255, 255, 255), (255, 0, 0), (255, 255, 255)]
    assert len(set(model.prompts)) == 3 and "JUNK" not in "".join(model.prompts)
    assert all((tmp_path / attempt["candidate_file"]).is_file() for attempt in checks[:-1])
    assert result.getpixel((0, 0)) == (0, 0, 255)
    assert ai.calls[-1][0] == "plate_review"
    assert np.array_equal(ai.calls[-1][1][0], poster_ad.to_float(original))
    assert np.array_equal(ai.calls[-1][1][1], poster_ad.to_float(result))


def test_malformed_plate_response_is_reread_without_editing_the_photo():
    image = Image.new("RGB", (12, 12))
    model = FakeModel([image])
    ai = FakeAI("broken", {"lettering": []}, READY)
    _, checks = poster_ad.make_plate(model, ai, image, {}, image.size, load_settings(), TEXTS)
    assert len(model.seeds) == 1 and checks[0]["reread"] and checks[0]["review"]["finding"] == "ready"
    _, checks = poster_ad.make_plate(FakeModel([image]), FakeAI("error", "error"), image, {},
                                     image.size, load_settings(), TEXTS)
    assert checks[0]["lettering"] is None and "review" not in checks[0]


def test_plate_rejection_during_replan_keeps_the_previous_draft_separate(tmp_path, monkeypatch):
    concept = {**CONCEPT, "creative_axes": {"macro_layout": "minimal_gallery_card"}}
    records = [
        {"product_verified": True, "attempts": [{"review": {"finding": "product", "fix": "clear the edge"}}]},
        {"product_verified": False, "ok": False, "failed_stage": "plate", "attempts": []},
    ]

    def render(model, ai, photo, planned, texts, size, settings, folder, **kwargs):
        (folder / "poster.json").write_text(json.dumps(records.pop(0)), encoding="utf-8")
        (folder / "failed_ad.png").write_bytes(b"previous" if records else b"plate")
        return False

    monkeypatch.setattr(poster_ad, "_render_concept", render)
    photo = Image.new("RGB", (40, 40))
    ai = FakeAI({"concepts": [CONCEPT]})
    assert not poster_ad.make_poster(None, ai, photo, concept, TEXTS, photo.size, load_settings(), tmp_path)
    record = json.loads((tmp_path / "poster.json").read_text(encoding="utf-8"))
    assert (tmp_path / record["failed_candidate_file"]).read_bytes() == b"previous"
    assert (tmp_path / "failed_ad.png").read_bytes() == b"plate"
    assert not (tmp_path / "ad.png").exists() and not record["ok"]


def _frame_inputs():
    plate = Image.new("RGB", (240, 180), "white")
    plate.paste("green", (45, 52, 205, 164))
    title = Image.new("RGBA", plate.size)
    title.paste("black", (20, 8, 180, 42))
    subject = np.zeros((180, 240), dtype=bool)
    subject[52:164, 45:205] = True
    placement = {"placed_xyxy": [20, 8, 180, 42], "scale": 1.0, "actual_placed_contrast_gap": 234.5}
    boxes = [{"role": "price"}, {"role": "product"}]
    masks = np.zeros((2, 180, 240), dtype=bool)
    masks[0, 156:174, 142:222] = True
    masks[1, 158:174, 16:126] = True
    return plate, title, subject, placement, boxes, masks


def test_reframe_only_proposes_space_on_the_crowded_side_preserving_proportions():
    from models.generative_ai.ad_layers.poster_reframe import reframe

    args = _frame_inputs()
    plate, title, subject, placement, *_ = args
    photo, text, mask, info, details = reframe(*args, ("product",))
    assert details["edge"] == "bottom" and info["scale"] == details["scale"] < 1
    x1, y1, x2, y2 = Image.fromarray(mask).getbbox()
    assert 180 - y2 == details["margin"] and x2 - x1 == pytest.approx(160 * info["scale"], abs=1)
    assert y2 - y1 == pytest.approx(112 * info["scale"], abs=1)
    assert list(text.getbbox()) == info["placed_xyxy"]
    assert photo.getpixel(((x1+x2)//2, (y1+y2)//2)) == plate.getpixel((100, 100))
    assert photo.getpixel((100, 177)) == (255, 255, 255)
    assert "actual_placed_contrast_gap" not in info and "actual_placed_contrast_gap" in placement
    assert json.loads(json.dumps(details))["previous_placement"] == placement
    assert title.getbbox() == (20, 8, 180, 42) and subject.sum() == 160 * 112


def test_reframe_measures_the_actual_edge_and_skips_already_open_or_cropped_frames():
    from models.generative_ai.ad_layers.poster_reframe import reframe

    args = _frame_inputs()
    plate, title, subject, placement, boxes, masks = args
    subject[100:] = False
    assert reframe(*args, ("price",)) is None
    subject[100:, 45:205] = True
    assert reframe(*args, ("price",)) is None
    subject[:] = False
    assert reframe(*args, ("price",)) is None
    subject[50:150, 12:200] = True
    masks[:] = False
    masks[1, 80:92, 4:41] = True
    assert reframe(*args, ("price",)) is None
    assert reframe(*args, ("product",))[-1]["edge"] == "left"


def test_new_frame_needs_both_labels_and_keeps_an_independent_copy_of_the_old_poster():
    from models.generative_ai.ad_layers.poster_reframe import propose_frame

    def run(items):
        def plan(ai, photo, context, texts, rule, *, previous):
            assert "bottom" in context["type_layout"] and "old" not in context
            assert previous is rejected and photo.tobytes() != previous.tobytes()
            assert texts == TEXTS
            return items

        return propose_frame(None, *args, ("product",), {"old": True}, TEXTS,
                             load_settings()["poster"], rejected, plan=plan)

    args = _frame_inputs()
    rejected = args[0]
    assert run([{"role": "price"}, {"role": "product", "fallback": True}]) is None
    assert run([{"role": "product"}]) is None
    chosen = run([{"role": "product"}, {"role": "price"}])
    assert [b["role"] for b in chosen[-1]] == ["price", "product"]


def _composition_vote(number, usable=True):
    return {"pick": number, "usable": usable, "relationship": "상품에서 제목까지 시선이 이어진다.",
            "concern": "가격이 강조된다.", "reason": "여백이 살아 있고 마지막 글자가 분명하다."}


@pytest.mark.parametrize("approval,route", [
    (True, "reframe"), (False, "reframe"), (True, "edge"), (True, "contour"), (False, "contour"), (True, "sales_first"),
    (True, "spacing"), (False, "spacing"), (True, "graphic"),
    (True, "source"), (False, "source"), (True, "art_edge"),
    (True, "arrangement"), (False, "arrangement"), (False, "unreadable"),
    (True, "retain"), (False, "retain"), (False, "incomplete"), (False, "primary"), (False, "copy"),
])
def test_recomposition_reenters_full_review_and_saves_layers(tmp_path, monkeypatch, approval, route):
    from models.generative_ai.ad_layers import poster_layout, poster_tones

    plate, _, subject, _, _, masks = _frame_inputs()
    boxes = [
        {"role": "headline", "text": TEXTS[0], "box": [0.1, 0.05, 0.9, 0.25], "color": "#111111"},
        {"role": "price", "text": TEXTS[2], "box": [0.6, 0.87, 0.92, 0.96]},
        {"role": "product", "text": TEXTS[1], "box": [0.1, 0.87, 0.52, 0.96]},
    ]
    styled = Image.new("RGB", plate.size, "white")
    ImageDraw.Draw(styled).rectangle((30, 30, 210, 80), fill="black")
    monkeypatch.setattr(poster_ad, "_compute_subject_mask", lambda *args: subject)
    monkeypatch.setattr(poster_ad, "_plan_ground", lambda ai, photo, concept, *a, **k: concept)
    monkeypatch.setattr(poster_ad, "render_headline_blueprint",
                        lambda *a, **k: (Image.new("RGB", plate.size, "white"), {}))
    monkeypatch.setattr(poster_ad, "_ensure_headline_presence", lambda a, b, m: (a, b))
    monkeypatch.setattr(poster_ad, "_check_strokes", lambda *a: None)
    monkeypatch.setattr(poster_ad, "_ink_support", lambda p, boxes, pal: boxes)
    monkeypatch.setattr(poster_ad, "_choose_price", lambda ai, p, boxes, pal, r: boxes)
    monkeypatch.setattr(poster_ad, "_avoid_subject_mask", lambda boxes, *a: (boxes, []))
    monkeypatch.setattr(poster_ad, "_revise_support", lambda ai, p, t, boxes, *a, **k: (boxes, ()))
    monkeypatch.setattr(poster_tones, "choose_tones", lambda ai, p, t, *a: (p, t, {"pick": "base"}))
    monkeypatch.setattr(poster_tones, "choose_sales_surface", lambda ai, p, *a: (p, None))
    monkeypatch.setattr(poster_layout, "choose_layout",
                        lambda ai, p, t, initial, *a, **k: (initial, {"pick": "base"}))

    def render(im, items):
        layer = Image.new("RGBA", im.size)
        layer.paste("black", (0, 0, *im.size), Image.fromarray(masks.any(axis=0)))
        return layer, masks

    monkeypatch.setattr(poster_ad, "render_guide_layer", render)
    issue = {**READY, "finding": "price", "fix": "clear the edge"}
    final = READY if approval else {**READY, "finding": "ground", "fix": "correct the shadow"}
    responses = [issue, {"items": boxes}]
    concept = dict(CONCEPT, big_idea="Lift the layers") if route in ("graphic", "copy") else CONCEPT
    if route == "source":
        from models.generative_ai.ad_layers import poster_depth

        settings = load_settings()
        settings["poster"]["tries"] = 1
        typo = "문맥으로 가려진 오타"
        conflict = {"pick": "base", "unmasked_mismatch": True, "lettering": [typo]}
        monkeypatch.setattr(poster_depth, "choose_cover", lambda ai, p, t, s, m, info, *a, **k: (t, info, conflict))
        ai = FakeAI({"lettering": []}, READY, {"items": boxes}, {"lettering": TEXTS[:1]},
                    {"lettering": TEXTS[:1] if approval else [typo]})
        if approval:
            ai.answers.extend([{"lettering": TEXTS}, READY, READY, READY])
        assert poster_ad._render_concept(FakeModel([plate, styled]), ai, plate, concept, TEXTS, plate.size,
                                         settings, tmp_path, mask_model=object()) == approval
        attempt = json.loads((tmp_path / "poster.json").read_text(encoding="utf-8"))["attempts"][0]
        assert not ai.answers and typo not in ai.requests[4] and TEXTS[0] not in ai.requests[4]
        assert attempt["raw_ocr_ok"] == approval and attempt["ocr_checked"] == approval
        assert bool(attempt.get("lettering_mismatch")) != approval
        assert attempt["rereads"][0]["stage"] == "source"
        return
    if route == "graphic":
        from models.generative_ai.ad_layers import poster_depth

        selected_offer = None

        def select_offer(ai, image, headline, initial, *a, **k):
            nonlocal selected_offer
            selected_offer = initial[1].copy()
            return (initial[0], selected_offer, initial[2]), {
                "pick": "alternative", "issue": {**issue, "finding": "headline"}}

        def place_title(ai, image, headline, support, subject, placement, *a, **k):
            assert selected_offer is not None and support is selected_offer
            enlarged = Image.new("RGBA", headline.size)
            enlarged.alpha_composite(headline.crop(headline.getbbox()).resize((194, 36)), (12, 18))
            return enlarged, dict(placement, placed_xyxy=list(enlarged.getbbox())), {"pick": "spread"}

        monkeypatch.setattr(poster_layout, "choose_layout", select_offer)
        monkeypatch.setattr(poster_depth, "choose_cover", place_title)
        responses = [READY, READY, READY, {"observation": "현재 여백이 충분하다.", "layers": []}]
    elif route == "sales_first":
        responses.insert(0, dict(issue, finding="composition", fix="Bring the title and offer together."))
        route = "reframe"
    elif route == "spacing":
        from models.generative_ai.ad_layers import poster_reframe

        monkeypatch.setattr(poster_reframe, "propose_frame", lambda *a, **kw: None)
        monkeypatch.setattr(poster_layout.random.Random, "shuffle", lambda self, order: None)
        responses = [issue, {"pick": 2, "reason": "판매 문구의 간격이 좋다.", "finding": "ready",
                             "product_reading": TEXTS[1], "price_reading": TEXTS[2]}]
    elif route != "reframe":
        from models.generative_ai.ad_layers import poster_contour

        monkeypatch.setattr(poster_contour, "_comparison_order", list)
        subject[:125] = False
        issue.update(finding="light_edge" if route == "edge" else "composition", fix="Follow the silhouette")
        if route == "art_edge":
            issue.update(finding="dark_edge", fix="Move the last character off the shadow.")
            responses[:0] = [READY, READY]
            route = "contour"
        elif route == "edge":
            route = "contour"
        elif route in ("contour", "primary", "arrangement", "unreadable"):
            responses.insert(1, READY)
        if route == "contour":
            responses.extend([_composition_vote(2), {"lettering": TEXTS[:1]}])
        elif route in ("arrangement", "unreadable"):
            frame = {"observation": "그릇의 일부를 글줄과 정렬한다.", "item": [225, 500, 540],
                     "title": [85, 100, 680], "sales": "Follow the tray.", "behind": False}
            responses.extend([_composition_vote(1, False), frame, {"items": boxes},
                              {"lettering": TEXTS[:1] if route == "arrangement" else ["오탈자"]}])
        elif route == "primary":
            responses.extend([_composition_vote(1), {"item": []}])
        elif route == "copy":
            responses = [issue, dict(issue, finding="copy", fix="Put the cake first.")]
        else:
            vote = _composition_vote(1, approval)
            if route == "incomplete":
                vote = {"pick": 1, "usable": True, "reason": "원안"}
            responses = [READY, READY, *responses, vote]
            if route == "retain" and not approval:
                responses.append({"behind": "true"})
    if route in ("reframe", "contour", "spacing", "arrangement"):
        responses.extend([{"lettering": TEXTS}, READY, READY, final])
    cover_vote = [] if route == "graphic" else [{"pick": "base", "reason": "현재 글자 크기 유지"}]
    ai = FakeAI({"lettering": []}, READY, {"items": boxes}, {"lettering": TEXTS[:1]},
                *cover_vote, {"lettering": TEXTS}, *responses)
    ok = poster_ad._render_concept(FakeModel([plate, styled]), ai, plate, concept, TEXTS, plate.size,
                                   load_settings(), tmp_path, mask_model=object())
    assert ok == approval and (tmp_path / "ad.png").exists() == approval
    assert not ai.answers
    data = json.loads((tmp_path / "poster.json").read_text(encoding="utf-8"))
    last = data["attempts"][-1]
    if route == "graphic":
        assert [name for name, _ in ai.calls[-2:]] == ["poster_art", "poster_graphic"]
        assert concept["big_idea"] in ai.requests[-1] and last["graphic"]["pick"] == "base"
        assert last["placement_1to1"]["placed_xyxy"] == [12, 18, 206, 54]
        assert last["layout_comparison"]["issue"]["finding"] == "headline"
        assert last["review"]["finding"] == "ready"
        assert Image.open(tmp_path / "ad.png").tobytes() == Image.open(tmp_path / last["candidate_file"]).tobytes()
        return
    if route == "copy":
        assert last["review"]["finding"] == "copy" and ai.calls[-1][0] == "poster_art"
        assert "contour" not in last
        return
    if route == "unreadable":
        assert last["arrangement"]["discarded"] and "before_arrangement" not in last
        assert ai.calls[-1][0] == "poster_lettering"
        assert last["candidate_file"] == "candidate_s0.png"
        return
    if route in ("retain", "incomplete", "primary"):
        assert ai.calls[-1][0] == ("poster_contour" if approval or route == "incomplete" else "poster_arrange")
        assert last["candidate_file"] == "candidate_s0.png"
        assert last.get("retained_by_comparison", False) == approval
        assert last["review"]["finding"] == ("ready" if approval else "composition")
        if approval:
            assert last["art_reviews"][-1]["finding"] == "composition"
            assert last["contour"]["preferred"] == "base"
            assert Image.open(tmp_path / "ad.png").tobytes() == Image.open(tmp_path / "candidate_s0.png").tobytes()
        return
    assert [call[0] for call in ai.calls[-4:]] == [
        "poster_lettering", "poster_review", "poster_phone", "poster_art"]
    assert last[f"before_{route}"]["candidate_file"] == "candidate_s0.png"
    assert last["review"]["finding"] == final["finding"]
    if route == "arrangement":
        assert '"scope": "arrangement"' in ai.requests[-3]
        assert last["arrangement"]["lettering"] == TEXTS[:1]
        assert last["arrangement"]["parts"] == 1
        assert Image.open(tmp_path / "subject_mask.png").getbbox() == tuple(last["arrangement"]["new_bounds"])
    elif route == "spacing":
        assert '"scope": "spacing"' in ai.requests[-3]
        assert last["spacing"]["verified_reading"]
        assert last["spacing"]["pick"] == "balanced"
    elif route == "reframe":
        assert '"scope": "reframe"' in ai.requests[-3]
        assert last["reframe"]["edge"] == "bottom"
        assert Image.open(tmp_path / "subject_mask.png").getbbox() == tuple(last["reframe"]["new_bounds"])
    else:
        assert f'"finding": "{issue["finding"]}"' in ai.requests[-3]
        assert last["contour"]["pick"] == "follow" and "before_edge" not in last
    assert last["placement_1to1"] == data["placement_1to1"]
    candidate = Image.open(tmp_path / last["candidate_file"])
    background = Image.open(tmp_path / "plate.png").convert("RGBA")
    recovered = Image.alpha_composite(background, Image.open(tmp_path / "text_layer.png")).convert("RGB")
    assert recovered.tobytes() == candidate.tobytes()


def test_copy_choice_is_blind_to_source_and_rechecks_a_new_correction():
    first = {"headline": "크림 속의 딸기", "reason": "작성자의 사견"}
    second = {"headline": "한 층씩, 빨갛게",
              "alternatives": ["  한 층씩, 빨갛게 ", "글" * 25, FIELDS["product_name"], None, ""]}
    decision = dict(COPY_PICK, pick=2, corrected="고친  문장")
    args = (Image.new("RGB", (20, 20)), FIELDS, "", load_settings()["poster"])
    ai = FakeAI(first, second, decision, COPY_PROOF)
    result = poster_ad.plan_poster_copy(ai, *args)
    assert [len(images) for _, images in ai.calls] == [0, 1, 0, 1]
    assert all(word not in ai.requests[2] for word in ("poster_headline", "poster_copy_review", first["reason"]))
    options = result["copy_choice"]["options"]
    assert len(options) == 2 and set(options) == {first["headline"], second["headline"]}
    assert result["headline"] == options[1]
    assert result["copy_choice"]["source"] == ("poster_headline" if options[1] == first["headline"] else "poster_copy_review")
    for invalid in (True, 3, "1", None):
        with pytest.raises(ValueError, match="후보 번호"):
            poster_ad.plan_poster_copy(FakeAI(first, second, dict(decision, pick=invalid)), *args)

    rewrite = dict(decision, pick=0)
    ai = FakeAI(first, second, rewrite, COPY_PROOF)
    revised = poster_ad.plan_poster_copy(ai, *args)
    assert revised["headline"] == "고친 문장" and revised["copy_choice"]["source"] == "poster_copy_choice"
    assert "고친 문장" in ai.requests[-1] and first["headline"] not in ai.requests[-1]
    with pytest.raises(ValueError, match="고르지 못했습니다"):
        poster_ad.plan_poster_copy(FakeAI(first, second, rewrite, rewrite), *args)


@pytest.mark.parametrize("flattened", [True, False])
def test_a_disputed_syllable_excludes_its_whole_line_even_when_context_ocr_guessed_it(flattened):
    from models.generative_ai.ad_layers.poster_lettering import read_intact_line

    lines = ["자연의", "빛으로"]
    boxes = [{"text": text, "color": "#000000"} for text in lines]
    fresh, _ = poster_ad.render_headline_blueprint(boxes, (512, 512), False, blueprint_font="nanum_myeongjo")
    alpha, _ = poster_ad.extract_headline_bw(fresh, False)
    seen = [" ".join(lines)] if flattened else lines
    ai = FakeAI({"lettering": ["자연의"]})
    chosen = read_intact_line(ai, alpha, lines, seen, load_settings()["poster"],
                              read=poster_ad._check_lettering, strokes=lambda *args: None,
                              normalize=poster_ad.squeeze, disputed={"빛"})
    assert chosen and chosen[0] == 0
    assert not ai.answers and "자연의" not in ai.requests[0]
    assert read_intact_line(FakeAI(), alpha, lines, seen, {}, read=None, strokes=None,
                            normalize=poster_ad.squeeze, disputed={"자", "빛"}) is None
    assert read_intact_line(FakeAI(), alpha, lines, seen, {}, read=None, strokes=None,
                            normalize=poster_ad.squeeze, disputed={"외"}) is None


def test_stroke_dispute_uses_actual_isolated_answer_and_never_relies_on_a_failed_read(monkeypatch):
    image = Image.new("RGB", (352, 176))
    monkeypatch.setattr(poster_ad, "_isolated_letters", lambda *a: (image, "물결"))
    disputed = set()
    rule = load_settings()["poster"]
    ai = FakeAI({"lettering": ["물견"]}, {"glyph": "겸"})
    assert poster_ad._check_strokes(ai, image, ["물결"], rule, disputed) == "음절 대조: 결 → 겸"
    assert disputed == {"결"}
    for answer in ("malformed", {}, {"glyph": ""}):
        ai = FakeAI({"lettering": ["물견"]}, answer)
        disputed = set()
        assert poster_ad._check_strokes(ai, image, ["물결"], rule, disputed) == "(판독 응답 오류)"
        assert not disputed


def _contour_inputs():
    plate = Image.new("RGB", (360, 360), "#392b24")
    title = Image.new("RGBA", plate.size)
    for i in range(6):
        x = 90 + i * 30
        ImageDraw.Draw(title).rectangle((x, 30, x+22, 76), fill="#f8d9c3")
        ImageDraw.Draw(title).rectangle((x+6, 42, x+15, 64), fill=(0, 0, 0, 0))
    subject = Image.new("L", plate.size)
    ImageDraw.Draw(subject).ellipse((58, 134, 295, 282), fill=255)
    plate.paste("#dc9944", (0, 0, *plate.size), subject)
    return plate, title, np.asarray(subject) > 0, {"placed_xyxy": list(title.getbbox()), "scale": 1.0}


def test_a_contour_is_measured_from_each_silhouette_and_never_changes_the_merchandise():
    from models.generative_ai.ad_layers.poster_contour import contour_options

    plate, title, subject, placement = _contour_inputs()
    palette = poster_ad._product_palette(plate, subject)
    choices = {name: (p, layer, info) for name, p, layer, info in
               contour_options(plate, title, subject, placement, palette)}
    assert {"follow", "cross", "sweep"} <= choices.keys()
    for name, (photo, lettering, info) in choices.items():
        assert np.array_equal(np.asarray(photo)[subject], np.asarray(plate)[subject])
        assert info["depth_behind_applied"] == bool(info["contact_xyxy"]) == (name == "cross")
        assert info["placed_xyxy"] == list(lettering.getbbox())
        assert not ((np.asarray(lettering.getchannel("A")) > 127) & subject).any()
    assert choices["sweep"][0].tobytes() != plate.tobytes()
    assert choices["follow"][0] is plate
    assert not list(contour_options(plate, title, None, placement, palette))
    assert not list(contour_options(plate, title, np.zeros_like(subject), placement, palette))
    assert not list(contour_options(plate, title, subject[::-1], {"placed_xyxy": [10, 340, 40, 354]}, palette))


@pytest.mark.parametrize("selection,reading,used", [
    ("base", None, False), ("?", None, False), ("follow", TEXTS[:1], True),
    ("cross", ["잘못 읽음"], False), ("sweep", TEXTS[:1], True),
])
def test_contour_requires_a_visual_win_and_a_fresh_reading(tmp_path, selection, reading, used):
    from models.generative_ai.ad_layers.poster_contour import choose_contour

    plate, title, subject, placement = _contour_inputs()
    concept = {"product_palette": poster_ad._product_palette(plate, subject)}
    previous = Image.alpha_composite(plate.convert("RGBA"), title).convert("RGB")
    calls = []
    def read(ai, crop, rule):
        calls.append(crop)
        return reading

    def plan(ai, fixed, context, texts, rule, **kwargs):
        assert kwargs["previous"] is previous and texts == TEXTS
        assert fixed.tobytes() != previous.tobytes()
        assert "Follow the lower rim." in context["type_layout"]
        assert "fixed title" in context["type_layout"]
        return [{"role": "product"}, {"role": "price"}]

    from models.generative_ai.ad_layers.poster_contour import _comparison_order
    from models.generative_ai.ad_layers.studio import phone_preview

    order = _comparison_order(dict.fromkeys(["base", "follow", "sweep", "cross"], phone_preview([previous])))
    ai = FakeAI(_composition_vote(order.index(selection) + 1 if selection in order else True))
    result, record = choose_contour(
        ai, plate, title, subject, placement, concept, TEXTS, load_settings()["poster"],
        previous, dict(READY, fix="Follow the lower rim."), tmp_path, 0,
        plan=plan, draw=lambda b: (b, Image.new("RGBA", plate.size), []),
        read=read, normalize=poster_ad.squeeze)
    assert (result is not None) == used
    assert (record["pick"] != "base") == used
    assert bool(calls) == bool(reading)
    assert all((tmp_path / name).exists() for name in record["files"].values())
    assert ai.calls[0][0] == "poster_contour" and len(ai.calls[0][1]) == 4
    assert ai.requests[0] == load_settings()["poster"]["contour_compare_prompt"]
    assert record["order"] == order
    assert record.get("preferred") == (selection if selection in order else None)
    if used:
        assert result[2]["scale"] == result[2]["contour_scale"]
        assert record["previous_placement"] == placement
    assert "depth_behind_applied" not in placement


def test_reframe_calls_real_label_planner_with_inks_and_no_stale_open_field():
    from models.generative_ai.ad_layers.poster_reframe import propose_frame

    args = _frame_inputs()
    proposed = [{"role": "price", "text": TEXTS[2], "box": [0.55, 0.77, 0.9, 0.91]},
                {"role": "product", "text": TEXTS[1], "box": [0.1, 0.77, 0.49, 0.91]}]
    ai = FakeAI({"items": proposed})
    concept = {"product_palette": {"accent": "#989067"}, "planned_inks": ["#48321E"],
               "open_field": "an obsolete top margin"}
    result = propose_frame(ai, *args, ("product",), concept, TEXTS, load_settings()["poster"],
                           args[0], plan=poster_ad.plan_guide_boxes)
    assert [row["text"] for row in result[-1]] == [TEXTS[2], TEXTS[1]]
    assert "an obsolete top margin" not in ai.requests[0]
    assert "#48321E" in ai.requests[0] and "bottom" in ai.requests[0] and len(ai.calls[0][1]) == 2

def test_ambiguous_baseline_follows_the_end_of_the_silhouette_nearest_the_title():
    subject = np.zeros((50, 80), dtype=bool)
    x = np.arange(50)
    subject[:, 15:65] = np.arange(50)[:, None] >= abs(x - 24)
    left = [{"box": [0, 0, 0.3, 0.1]}]
    right = [{"box": [0.6, 0, 1, 0.1]}]
    assert poster_ad._baseline("rise or fall", subject, left) == "rise"
    assert poster_ad._baseline("rise or fall", subject, right) == "fall"
    assert poster_ad._baseline("arch", subject, left) == "arch"
    assert poster_ad._baseline("  Straight ", subject, left) == "straight"
    assert poster_ad._baseline("bowl to follow the rim", subject, right) == "bowl"
    assert poster_ad._baseline("unsure", None, left) == "straight"
    assert poster_ad._baseline(None, subject, right) == "straight"


def _offset_ad(above=True, left=True):
    size = (300, 240)
    title = Image.new("RGBA", size)
    draw = ImageDraw.Draw(title)
    for x in [15, 39, 63, 87]:
        draw.rectangle((x, 73, x+16, 94), fill="#552233")
        draw.rectangle((x+4, 77, x+12, 90), fill=(0, 0, 0, 0))
    mask = Image.new("1", size)
    ImageDraw.Draw(mask).ellipse((124, 86, 280, 230), fill=1)
    for flip in ([Image.Transpose.FLIP_LEFT_RIGHT] if not left else []) + (
            [] if above else [Image.Transpose.FLIP_TOP_BOTTOM]):
        mask, title = mask.transpose(flip), title.transpose(flip)
    plate = Image.new("RGB", size, "#F5ECE7")
    plate.paste("#3D1B18", mask=mask)
    return plate, title, np.asarray(mask), {"placed_xyxy": list(title.getbbox()), "scale": 0.5}


@pytest.mark.parametrize("above,left", [(True, True), (True, False), (False, True), (False, False)])
def test_rescale_into_a_free_corner_keeps_sales_clear_and_the_actual_strokes_intact(above, left):
    from models.generative_ai.ad_layers.poster_depth import spread_options

    plate, title, mask, info = _offset_ad(above, left)
    support = Image.new("RGBA", plate.size)
    results = list(spread_options(title, support, mask, info))
    assert {option[0] for option in results} == {"spread", "weave"}
    for name, layer, box, contact in results:
        assert bool(contact) == (name == "weave")
        assert not (mask & (np.asarray(layer.getchannel("A")) > 127)).any()
        assert (box[0] < title.width - box[2]) == left or box[0] == title.width - box[2]
        assert (box[1] < title.height - box[3]) == above
        assert box[2] - box[0] > info["placed_xyxy"][2] - info["placed_xyxy"][0]
    support.paste("black", (0, 0, *plate.size))
    assert not list(spread_options(title, support, mask, info))
    assert not list(spread_options(title, support, None, info))


@pytest.mark.parametrize("pick,seen,applied", [
    ("base", None, False), ("spread", ["가장자리"], True), ("weave", ["가장자리"], True),
    ("field", ["가장자리"], True),
    ("weave", ["가정자리"], False), ("spread", None, False), ("unknown", None, False),
])
def test_compare_open_and_layered_type_against_the_original(tmp_path, pick, seen, applied):
    from models.generative_ai.ad_layers.poster_depth import choose_cover

    plate, title, mask, info = _offset_ad()
    ai = FakeAI({"pick": pick, "reason": "도입부와 판매 정보가 명확히 구분된다."}, {"lettering": seen})
    result, new, trace = choose_cover(
        ai, plate, title, Image.new("RGBA", plate.size), mask, info, "가장자리", load_settings()["poster"],
        tmp_path, 0, poster_ad.read_lettering, poster_ad.squeeze, layered=False)
    assert {"base", "spread", "weave"} <= trace["files"].keys()
    assert all("가장자리" not in request for request in ai.requests)
    if applied:
        assert new["before_cover_xyxy"] == info["placed_xyxy"] and new["scale"] > info["scale"]
        assert new["depth_behind_applied"] == bool(new["contact_xyxy"]) == (pick == "weave")
        assert not new["graphic_behind_applied"] and trace["pick"] == pick
    else:
        assert result is title and new is info and trace["pick"] == "base"

def test_open_field_uses_the_visible_backdrop_even_when_the_product_mask_omits_its_support():
    from models.generative_ai.ad_layers.poster_depth import spread_options

    plate, title, mask, info = _offset_ad()
    # 판매 상품만 분리되어 그 아래의 검은 받침이 마스크에는 없는 장면입니다.
    plate.paste("#0A0B0C", (150, 0, *plate.size))
    before = plate.tobytes()
    options = {label: (form, rect, contact) for label, form, rect, contact in
               spread_options(title, Image.new("RGBA", plate.size), mask, info, plate)}
    form, rect, contact = options["field"]
    assert contact is None and plate.tobytes() == before
    assert info["placed_xyxy"][2] < rect[2] < 150
    assert not np.asarray(form.getchannel("A"))[:, 150:].any()
    assert options["spread"][1][2] > 150

def test_photo_repair_preserves_art_intent_and_stores_rejected_photography(tmp_path):
    original = Image.new("RGB", (80, 60), "#6554A1")
    wrong = Image.new("RGB", (70, 70), "#BE5062")
    repaired = Image.new("RGB", wrong.size, "#9E6621")
    issue = {**READY, "finding": "photo", "fix": "Remove the extra product"}
    concept = {"art_direction": "Faceted light echoes the box", "big_idea": "Facets and reflections",
               "scene_layout": "Crop the box at the edge", "open_field": "Open triangle on the left"}
    ai = FakeAI({"lettering": []}, issue, {"lettering": []}, READY)
    model = FakeModel([wrong, repaired])
    settings = load_settings()
    plate, attempts = poster_ad.make_plate(model, ai, original, concept, wrong.size, settings, TEXTS,
                                            folder=tmp_path)
    assert concept["art_direction"] in model.prompts[0]
    assert concept["art_direction"] not in model.prompts[1]
    assert settings["poster"]["restore_subject_prompt"] in model.prompts[1]
    assert concept["scene_layout"] not in model.prompts[1]
    assert concept["open_field"] in model.prompts[1] and issue["fix"] in model.prompts[1]
    assert attempts[1]["source"] == "original" and "previous result" not in model.prompts[1]
    assert concept["big_idea"] == "Facets and reflections"
    assert attempts[1]["repair"] == "photo" and plate.tobytes() == repaired.tobytes()
    assert Image.open(tmp_path / attempts[0]["candidate_file"]).tobytes() == wrong.tobytes()


@pytest.mark.parametrize("choice,risk,expected", [
    ("first", "", "generated"), ("tie", "", "generated"), ("second", "", "typeset"),
    ("second", "받침이 잘 안 보인다", "generated"), ("second", None, "generated"), ([], "", "generated"),
])
def test_compare_original_and_emphasized_title_keeps_artwork_if_uncertain(tmp_path, choice, risk, expected):
    from models.generative_ai.ad_layers.poster_lettering import compare_lettering

    guide, first, second = [Image.new("RGB", (128, 128), c) for c in ("white", "red", "blue")]
    ai = FakeAI({"pick": choice, "reason": "강조한 말과 행간을 대조했다.", "risk": risk})
    result = compare_lettering(ai, guide, first, second, lambda raw: raw,
                               load_settings()["poster"], tmp_path, 1)
    assert result["pick"] == expected and "verified_line" not in result
    assert len(ai.calls[0][1]) == 5 and TEXTS[0] not in ai.requests[0]
    assert Image.open(tmp_path / result["files"]["generated"]).tobytes() == first.tobytes()
    assert Image.open(tmp_path / result["files"]["typeset"]).tobytes() == second.tobytes()


@pytest.mark.parametrize("lines,phrase,emphasis", [
    (CONCEPT["headline_lines"], None, 2),
    (CONCEPT["headline_lines"], "커피", 1),
    (CONCEPT["headline_lines"], "원고에 없는 말", 2),
    (TEXTS[:1], "딸기", None),
])
def test_first_design_compares_both_titles_and_rechecks_the_selected_pixels(
        tmp_path, monkeypatch, lines, phrase, emphasis):
    photo = Image.new("RGB", (384, 384), "#552132")
    masks = iter([np.ones((384, 384), dtype=bool), None])
    monkeypatch.setattr(poster_ad, "_compute_subject_mask", lambda *args: next(masks))
    concept = dict(CONCEPT, headline_lines=lines, emphasis_line=2, focal_phrase=phrase, baseline="arch",
                   creative_axes={"type_voice": "plump_rounded_pop"})
    original = Image.new("RGB", photo.size, "white")
    ImageDraw.Draw(original).rectangle((44, 111, 340, 244), fill="black")
    model = FakeModel([photo, original])
    ai = FakeAI({}, {"lettering": []}, READY, {},
                {"pick": "second", "risk": "", "reason": "둘째 줄에서 곡선을 따라 딸기가 강조된다."},
                {"lettering": TEXTS[:1]}, {"lettering": TEXTS}, READY, READY, READY)
    assert poster_ad.make_poster(model, ai, photo, concept, TEXTS, photo.size, load_settings(), tmp_path,
                                 mask_model=object())
    meta = json.loads((tmp_path / "poster.json").read_text(encoding="utf8"))
    chosen = meta["attempts"][0]
    assert len(model.seeds) == 2 and meta["headline_render_mode"] == "typeset_design"
    assert meta["headline_input"] == "blank" and model.images[1].getextrema() == ((255, 255),) * 3
    assert "\n".join(f'"{line}"' for line in lines) in model.prompts[1]
    assert json.dumps(lines, ensure_ascii=False) in ai.requests[3]
    for index in (1, 2):
        assert (f"Make line {index}" in model.prompts[1]) == (emphasis == index)
    assert "supplied image" not in model.prompts[1] and "champagne" not in model.prompts[1]
    assert Image.open(tmp_path / "guide.png").getextrema()[0][0] == 0
    saved = chosen["lettering_options"]["files"]
    assert Image.open(tmp_path / saved["generated"]).tobytes() == original.tobytes()
    assert (tmp_path / chosen["raw_file"]).read_bytes() == (tmp_path / saved["typeset"]).read_bytes()
    assert [step for step, _ in ai.calls[-6:]] == [
        "poster_lettering_options", "poster_lettering", "poster_lettering", "poster_review", "poster_phone", "poster_art"]
    assert np.array_equal(ai.calls[-5][1][0], poster_ad.to_float(Image.open(tmp_path / saved["typeset"])))


@pytest.mark.parametrize("mode", ["automatic", "owner", "other_photo", "edited", "unchanged"])
def test_only_the_original_automatic_headline_can_change_after_visual_review(tmp_path, monkeypatch, mode):
    from models.generative_ai.ad_layers import creative_brief

    photo = Image.new("RGB", (24, 24))
    settings = load_settings()
    fields = FIELDS | ({"headline": TEXTS[0]} if mode == "owner" else {})
    monkeypatch.setattr(creative_brief, "plan_copy", lambda *args: dict(BRIEF))
    brief = poster_ad.plan_poster_copy(FakeAI(BRIEF, BRIEF, COPY_PICK, COPY_PROOF), photo, fields, "층을 강조", settings["poster"])
    injected = {**CONCEPT, "auto_copy": {"inputs": {}, "texts": TEXTS, "photo": poster_ad._photo_digest(photo)}}
    concept = poster_ad.plan_concepts(FakeAI({"concepts": [injected]}), photo, fields, brief, settings["poster"])[0]
    if mode == "owner":
        assert "auto_copy" not in concept
    if mode == "other_photo":
        photo.putpixel((0, 0), (20, 20, 20))
    submitted = ["따로 정한 제목", *TEXTS[1:]] if mode == "edited" else TEXTS.copy()
    calls = []

    def render(model, ai, photo, direction, texts, size, settings, folder, **kwargs):
        calls.append((direction, texts))
        failed = {"product_verified": True, "attempts": [{"review": {"finding": "copy", "fix": "Lead with cake."}}]}
        (folder / "poster.json").write_text(json.dumps(failed), encoding="utf8")
        return len(calls) == 2

    monkeypatch.setattr(poster_ad, "_render_concept", render)
    answer = dict(headline=TEXTS[0] if mode == "unchanged" else "한 층 더 달콤하게",
                  reason="케이크 단면이 보인다", message="딸기와 크림 층")
    ai = FakeAI(answer, answer, COPY_PICK, COPY_PROOF, {"concepts": [CONCEPT]})
    ok = poster_ad.make_poster(None, ai, photo, concept, submitted, photo.size, settings, tmp_path)
    assert calls[0][1] == submitted and ok == (mode == "automatic")
    if ok:
        assert calls[1][1] == [answer["headline"], *TEXTS[1:]]
        assert "층을 강조" in ai.requests[0] and "Lead with cake." in ai.requests[0]
        revision = calls[1][0]["copy_revision"]
        assert revision["original"] == submitted[0]
        assert revision["choice"]["options"] == [answer["headline"]]
        assert revision["evidence"] == COPY_PROOF["evidence"]
        assert (tmp_path / "rejected" / "poster.json").exists()
    else:
        assert len(calls) == 1 and len(ai.calls) == (2 if mode == "unchanged" else 0)


def test_photo_planner_selects_layout_and_set_independently_and_ground_keeps_placement():
    rule = {**load_settings()["poster"], "concepts": 1}
    photo = Image.new("RGB", (8, 8))
    plan = {"layout_slot": 3, "set_slot": 2, "style_slot": 1, "scene_layout": "Full item high left.",
            "open_field": "Red foreground below the item for the headline.", "type_layout": "Lock up under the base."}
    light = {"inks": ["ink"], "backdrop": "Slate.", "scene_layout": "Item at bottom.",
             "open_field": "Cool pale blue below the item.", "art_direction": "One light shaft.", "accents": "Daylight."}
    ai = FakeAI({"concepts": [plan]}, light)
    concept, = poster_ad.plan_concepts(ai, photo, FIELDS, BRIEF, rule)
    options = poster_ad.sample_creative_directions(3, f"{FIELDS['product_name']}|{BRIEF['message']}|{BRIEF['headline']}|0")
    axes = concept["creative_axes"]
    assert axes["backdrop_world"] == options[1]["backdrop_world"]
    assert axes["macro_layout"] == options[2]["macro_layout"]
    assert axes["depth_behind_subject"] == options[2]["depth_behind_subject"]
    assert axes["type_voice"] == options[0]["type_voice"]
    revised = poster_ad._plan_ground(ai, photo, concept, {"ink": "#123456"}, rule)
    assert plan["type_layout"] in ai.requests[1] and plan["open_field"] in ai.requests[1]
    prompt = poster_ad.plate_request(revised, rule)
    assert plan["scene_layout"] in prompt and light["scene_layout"] not in prompt
    assert light["open_field"] in prompt and "Red foreground" not in prompt and "headline" not in prompt
    assert all(s not in prompt for s in (*TEXTS, plan["type_layout"], "#123456"))
    assert "50/50" not in prompt and "70–92%" not in ai.requests[0]


def test_layout_slot_is_distinct_and_skips_an_unworkable_direction():
    photo = Image.new("RGB", (8, 8))
    rule = load_settings()["poster"]
    ai = FakeAI({"concepts": [{"layout_slot": 3, "set_slot": 2}, {"layout_slot": 3, "set_slot": []},
                              {"layout_slot": False, "set_slot": 2}]})
    plans = poster_ad.plan_concepts(ai, photo, FIELDS, BRIEF, rule)
    for key in ("layout_slot", "set_slot"):
        assert sorted(c[key] for c in plans) == [1, 2, 3]
    old = plans[0]["creative_axes"]["macro_layout"]
    ai = FakeAI({"concepts": [{"layout_slot": 3}]})
    retry, = poster_ad.plan_concepts(ai, photo, FIELDS, BRIEF, {**rule, "concepts": 1}, avoid_layout=old)
    assert old not in ai.requests[0]
    assert retry["creative_axes"]["macro_layout"] != old


def test_copy_proof_rechecks_the_actual_correction_without_the_old_verdict():
    draft = {"headline": "한 상자 가득"}
    issue = {"finding": "rewrite", "reason": "상자 판매로 오인", "corrected": "크림 사이로 딸기가 쏙"}
    args = (Image.new("RGB", (20, 20)), FIELDS, "", load_settings()["poster"])
    ai = FakeAI(draft, draft, COPY_PICK, issue, COPY_PROOF)
    result = poster_ad.plan_poster_copy(ai, *args)
    assert result["headline"] == issue["corrected"]
    assert result["copy_choice"]["rejected"] == draft["headline"]
    assert [step for step, _ in ai.calls[-2:]] == ["poster_copy_proof"] * 2
    assert draft["headline"] in ai.requests[-2] and issue["corrected"] in ai.requests[-1]
    assert draft["headline"] not in ai.requests[-1] and issue["reason"] not in ai.requests[-1]
    for invalid in (issue, {}, {"finding": "maybe"}):
        with pytest.raises(ValueError):
            poster_ad.plan_poster_copy(FakeAI(draft, draft, COPY_PICK, issue, invalid), *args)
    for invalid in (FIELDS["product_name"], draft["headline"], "글" * 25):
        with pytest.raises(ValueError):
            poster_ad.plan_poster_copy(FakeAI(draft, draft, COPY_PICK, dict(issue, corrected=invalid)), *args)


@pytest.mark.parametrize("bottom", [False, True])
def test_spread_compares_a_centered_title_with_the_actual_free_space(bottom):
    from models.generative_ai.ad_layers.poster_depth import spread_options

    size = (300, 300)
    layer = Image.new("RGBA", size)
    y = 247 if bottom else 25
    ink = ImageDraw.Draw(layer)
    for x in (85, 130, 175):
        ink.rectangle((x, y, x + 32, y + 6), fill="black")
        ink.rectangle((x, y + 12, x + 32, y + 18), fill="black")
    surface = np.zeros(size, dtype=bool)
    surface[110:190, 50:250] = True
    info = {"placed_xyxy": list(layer.getbbox())}
    blank = Image.new("RGBA", size)
    choices = {name: (slot, contact) for name, _, slot, contact in spread_options(layer, blank, surface, info)}
    assert choices["spread"][1] is None and choices["weave"][1]
    for (x1, y1, x2, y2), _ in choices.values():
        assert x2 - x1 > layer.getbbox()[2] - layer.getbbox()[0]
        assert x1 < 150 < x2 and (y1 + y2 > 300) == bottom
    (name, moved, bounds, point), = spread_options(layer, blank, surface, info, opposite=True)
    assert name == "across" and point is None and (bounds[1] + bounds[3] > 300) != bottom
    assert not (surface & (np.asarray(moved.getchannel("A")) > 127)).any()
    covered = Image.new("RGBA", size, "red")
    assert not list(spread_options(layer, covered, surface, info))
    assert not list(spread_options(layer, covered, surface, info, opposite=True))


@pytest.mark.parametrize("align", ["left", "center", "right"])
@pytest.mark.parametrize("bottom", [False, True])
def test_open_field_can_ease_a_tangent_without_changing_alignment_or_an_intended_overlap(align, bottom):
    from models.generative_ai.ad_layers.poster_depth import spread_options

    size = (300, 240)
    plate = Image.new("RGB", size, "white")
    plate.paste("#313438", (0, 60, 300, 180))
    mask = np.zeros((240, 300), dtype=bool)
    mask[90:150, 75:225] = True
    title, support = Image.new("RGBA", size), Image.new("RGBA", size)
    y = 182 if bottom else 20
    for dy in (0, 16, 32):
        title.paste("black", (50, y+dy, 250, y+dy+6))
    info = {"placed_xyxy": list(title.getbbox()), "align": align}

    def fields(placement):
        return [box for label, _, box, _ in spread_options(title, support, mask, placement, plate)
                if label == "field"]

    (x1, y1, x2, y2), = fields(info)
    assert x2 - x1 < 200
    assert {"left": x1 == 50, "right": x2 == 250, "center": abs(x1+x2-300) <= 1}[align]
    assert (y2 == y+38 and y1 > y) if bottom else (y1 == y and y2 < y+38)
    assert not fields(dict(info, contact_xyxy=[50, y, 70, y+4]))
    support.paste("black", (0, 0, *size))
    assert not fields(info)


def test_across_uses_full_size_glyphs_and_rereads_before_changing_sides(tmp_path):
    from models.generative_ai.ad_layers.poster_depth import choose_cover

    plate = Image.new("RGB", (320, 320), "white")
    mask = np.zeros((320, 320), dtype=bool)
    mask[150:235, 75:287] = True
    raw = Image.new("RGBA", (270, 45))
    for x in range(0, 270, 45):
        raw.paste("black", (x, 0, x+32, 45))
        raw.paste((0, 0, 0, 0), (x + 9, 8, x + 13, 38))
    title = Image.new("RGBA", plate.size)
    title.alpha_composite(raw.resize((90, 15)), (28, 247))
    placement = {"placed_xyxy": [28, 247, 118, 262], "inks": ["#552233"],
                 "source_crop_xyxy": [0, 0, *raw.size]}
    for reading, retry in (("가나다", None), ("가다라", None), ("가다라", "가다라"), ("가다라", "가나다")):
        ai = FakeAI({"pick": "across", "reason": "아래에서 밀리던 제목을 큰 여백에 배치했다."},
                    {"lettering": [reading]})
        if retry:
            ai.answers.append({"lettering": [retry]})
        result, info, record = choose_cover(
            ai, plate, title, Image.new("RGBA", plate.size), mask, placement, "가나다", load_settings()["poster"],
            tmp_path, 0, poster_ad.read_lettering, poster_ad.squeeze, layered=False, raw_alpha=raw,
            reread=poster_ad._reread_typeset if retry else None)
        assert not ai.answers
        if retry:
            assert record["rereads"] == [{"stage": "cover", "first": [reading], "detail": [retry]}]
        assert bool(record.get("unmasked_mismatch")) == (reading != "가나다" and not retry)
        if (retry or reading) != "가나다":
            assert result is title and record["pick"] == "base"
            continue
        assert record["pick"] == "across" and record["mode"] == "open"
        x, y, right, bottom = info["placed_xyxy"]
        assert bottom < 150 and not info["depth_behind_applied"]
        assert ai.calls[-1][1][0].shape[0] > bottom - y
        expected = raw.resize((right-x, bottom-y), Image.Resampling.LANCZOS).getchannel("A")
        assert result.crop((x, y, right, bottom)).getchannel("A").tobytes() == expected.tobytes()
        assert result.getpixel((x+3, y+6))[:3] == (85, 34, 51)

    support = Image.new("RGBA", plate.size)
    support.paste("black", (right - 2, y - 8, right + 4, y - 2))
    ai = FakeAI({"pick": "across", "reason": "제목과 별개인 상품명"}, {"lettering": ["가나다"]})
    _, info, _ = choose_cover(ai, plate, title, support, mask, placement, "가나다", load_settings()["poster"],
                              tmp_path, 1, poster_ad.read_lettering, poster_ad.squeeze, layered=False, raw_alpha=raw)
    left, top, right, bottom = info["placed_xyxy"]
    crop_h, crop_w = ai.calls[-1][1][0].shape[:2]
    # 두 화소 너머의 다른 문구를 가져오지 않으면서 첫 획과 끝 획 밖의 여백을 남깁니다.
    assert bottom - top < crop_h <= bottom - top + 4
    assert right - left < crop_w <= right - left + 4


def test_ground_uses_the_physical_rewrite_only_for_a_quoted_layout_note():
    photo = Image.new("RGB", (24, 24))
    rule = load_settings()["poster"]
    concept = {"scene_layout": "Cup high on the right beneath the headline.", "open_field": "Lower left."}
    light = {"inks": ["ink"], "backdrop": "Slate.", "scene_layout": "Cup high on the right.",
             "open_field": "Pale stone below.", "art_direction": "Reflected light.", "accents": "Daylight."}
    for note in ("beneath the headline", "a missing phrase", 42, ""):
        ai = FakeAI(dict(light, type_reference=note))
        plan = poster_ad._plan_ground(ai, photo, concept, {"ink": "#123456"}, rule)
        assert plan["scene_layout"] == (light if note == "beneath the headline" else concept)["scene_layout"]
        assert "type_reference" not in plan
    assert "headline" in concept["scene_layout"]


def test_last_photo_repair_drops_the_failed_surface_from_camera_and_layout():
    photo = Image.new("RGB", (80, 60), "white")
    issue = {**READY, "finding": "photo", "fix": "Reveal the whole object."}
    concept = {"open_field": "Folded translucent sheet", "backdrop": "Folded sheet", "big_idea": "Light through glass"}
    ai = FakeAI({"lettering": []}, issue, {"lettering": []}, issue, {"lettering": []}, READY)
    model = FakeModel([photo, photo, photo])
    _, history = poster_ad.make_plate(model, ai, photo, concept, photo.size, load_settings(), TEXTS)
    assert [step["source"] for step in history] == ["original"] * 3
    assert all("Folded" in prompt for prompt in model.prompts[:2])
    assert "Folded" not in model.prompts[2] and issue["fix"] in model.prompts[2]
    assert "Folded" not in poster_ad._typography_summary(concept)
    assert concept["open_field"] in model.prompts[2] and concept["big_idea"] == "Light through glass"


@pytest.mark.parametrize("fallback", [False, True])
def test_sales_plan_does_not_move_or_request_the_printed_title(fallback):
    from models.generative_ai.ad_layers.poster_layout import sales_context

    rule = load_settings()["poster"]
    image = Image.new("RGB", (320, 200), "white")
    title = Image.new("RGBA", image.size)
    title.paste("black", (40, 50, 240, 100))
    context = sales_context({**CONCEPT, "open_field": "Old direction"}, title, "Repair both sales items.")
    items = [{"role": r, "text": t, "box": [0, 0, 1, 1]} for r, t in zip(("headline", "product", "price"), TEXTS)]
    ai = FakeAI({"items": items[:1] if fallback else items})
    result = poster_ad.plan_guide_boxes(ai, image, context, TEXTS, rule, previous=image)
    assert {b["role"] for b in result} == {"product", "price"}
    assert all(bool(b.get("fallback")) == fallback for b in result)
    request = ai.requests[0]
    assert "[0.125, 0.25, 0.75, 0.5]" in request
    assert "Old direction" not in request and TEXTS[0] not in request
    assert 'role: "product" | "price"' in request and all(x in request for x in TEXTS[1:])


def test_lower_title_follows_the_underside_without_flipping_letters_or_the_scene():
    from models.generative_ai.ad_layers.poster_contour import contour_options

    plate, title, mask, info = _contour_inputs()
    palette = poster_ad._product_palette(plate, mask)
    title.paste("blue", (90, 30, 104, 35))
    flip = Image.Transpose.FLIP_TOP_BOTTOM
    reflected = title.transpose(flip)
    below = {**info, "placed_xyxy": list(reflected.getbbox())}
    choices = list(contour_options(plate, title, mask, info, palette))
    mirrored = list(contour_options(plate.transpose(flip), reflected, mask[::-1], below, palette))
    assert len(choices) == len(mirrored) == 3
    for (key, scene, ink, upper), (name, turned, layer, lower) in zip(choices, mirrored):
        assert key == name and scene.tobytes() == turned.transpose(flip).tobytes()
        assert ink.tobytes() == layer.transpose(flip).tobytes()
        assert lower["placed_xyxy"] == list(layer.getbbox())
        if upper["contact_xyxy"]:
            x, y, r, b = upper["contact_xyxy"]
            assert lower["contact_xyxy"] == [x, plate.height - b, r, plate.height - y]

    source = title.crop(info["placed_xyxy"])
    source = source.resize((source.width * 3, source.height * 3))
    enlarged = list(contour_options(plate, title, mask, info, palette, source=source))
    assert enlarged[0][3]["contour_scale"] > 1
    assert enlarged[0][2].tobytes() != choices[0][2].tobytes()


@pytest.mark.parametrize("badge,alternate,pick", [
    ("none", "pretendard_bold", "figures"), ("ribbon", "noto_serif_kr", "figures"),
    ("none", "do_hyeon", "figures"), ("none", "not_available", "figures"), ("none", [], "figures"),
    ("ribbon", "pretendard_bold", "paper"), ("none", "pretendard_bold", "original"),
])
def test_price_glyph_options_use_only_real_fonts_and_keep_the_offer(badge, alternate, pick):
    plate = Image.new("RGB", (320, 320), "#f6eee7")
    price = {"role": "price", "box": [0.1, 0.1, 0.9, 0.5], "font": "do_hyeon",
             "color": "#451A10", "text": "25,900원", "badge": badge, "alternate_font": alternate}
    palette = {"ink": "#512714", "paper": "#F5EADD"}
    ai = FakeAI({"pick": pick, "reason": "쉼표와 숫자 모양 비교"})
    out, = poster_ad._choose_price(ai, plate, [price], palette, load_settings()["poster"])
    valid = alternate in ("pretendard_bold", "noto_serif_kr")
    assert len(ai.calls[0][1]) == 1 + (badge == "none") + valid
    if valid:
        assert not np.array_equal(ai.calls[0][1][0], ai.calls[0][1][-1])
    if valid and pick == "figures":
        assert out["font"] == alternate and out["text"] == price["text"]
        assert out["box"] == price["box"] and out["badge"] == badge and price["font"] == "do_hyeon"
    else:
        assert out is price


def test_contour_title_sample_preserves_contacts_and_stops_at_neighbouring_letters():
    from models.generative_ai.ad_layers.poster_depth import title_sample

    poster = Image.new("RGB", (160, 100), "white")
    poster.paste("black", (40, 20, 120, 80))
    support = Image.new("RGBA", poster.size)
    support.paste("red", (30, 30, 36, 52))
    poster.paste(support, mask=support)
    rect = (40, 20, 120, 80)
    cropped = title_sample(poster, support, rect, None)
    assert cropped.width > 80 and cropped.height > 60
    assert set(c for _, c in cropped.getcolors()) == {(0, 0, 0), (255, 255, 255)}
    touched = title_sample(poster, support, rect, (95, 74, 104, 80))
    assert touched.tobytes() == poster.crop(rect).tobytes()


@pytest.mark.parametrize("bottom", [True, False])
def test_opposite_margin_compares_unmasked_prop_without_losing_the_open_title(bottom):
    from models.generative_ai.ad_layers.poster_depth import spread_options

    plate = Image.new("RGB", (300, 300), "white")
    subject = np.zeros((300, 300), dtype=bool)
    subject[110:190, 50:250] = True
    title = Image.new("RGBA", plate.size)
    y = 253 if bottom else 25
    for x in (65, 96, 127, 158):
        for dy in (0, 7, 14):
            title.paste("black", (x, y+dy, x+24, y+dy+3))
    support = Image.new("RGBA", plate.size)
    info = {"placed_xyxy": title.getbbox()}

    def options():
        return {name: np.asarray(layer.getchannel("A")) > 127 for name, layer, _, _ in
                spread_options(title, support, subject, info, plate, opposite=True)}

    plain = options()
    assert set(plain) == {"across"}
    plate.paste("#241B10", (90, 70, 210, 230))
    on_board = np.asarray(plate.convert("L")) < 128
    actual = options()
    assert np.array_equal(actual["across"], plain["across"]) and (actual["across"] & on_board).any()
    assert actual["outer"].any() and not (actual["outer"] & on_board).any()
    support.paste("black", (0, 0, *support.size))
    assert not options()


@pytest.mark.parametrize("right", [False, True])
def test_side_title_preserves_size_and_gets_its_own_offer_and_reading(tmp_path, right):
    from models.generative_ai.ad_layers.poster_contour import choose_contour, contour_options, _comparison_order
    from models.generative_ai.ad_layers.studio import phone_preview

    plate = Image.new("RGB", (360, 360), "white")
    mask = np.zeros((360, 360), dtype=bool)
    mask[55:331, 205:326] = True
    mask[74:112, 159:218] = True
    if right:
        mask = mask[:, ::-1]
    plate.paste("#CD4933", mask=Image.fromarray(mask))
    title = Image.new("RGBA", plate.size)
    for y in (14, 31):
        for x in (30, 60, 90):
            title.paste("#552010", (x, y, x + 22, y + 8))
    info = {"placed_xyxy": list(title.getbbox())}
    palette = poster_ad._product_palette(plate, mask)
    options = {name: layer for name, _, layer, _ in contour_options(plate, title, mask, info, palette)}
    side = options["side"]
    x1, y1, x2, y2 = side.getbbox()
    assert x2 - x1 >= 82 and y1 <= np.nonzero(mask)[0].mean() <= y2
    subject_x = np.nonzero(mask[int(np.nonzero(mask)[0].mean())])[0]
    assert x1 > subject_x.max() if right else x2 < subject_x.min()
    assert not (mask & (np.asarray(side.getchannel("A")) > 127)).any()
    clipped = dict(info, depth_behind_applied=True)
    assert "side" not in {v[0] for v in contour_options(plate, title, mask, clipped, palette)}
    previous = Image.alpha_composite(plate.convert("RGBA"), title).convert("RGB")
    order = _comparison_order(dict.fromkeys(["base", *options], phone_preview([previous])))
    fixed_side = Image.alpha_composite(plate.convert("RGBA"), side).convert("RGB")
    plans = []

    def arrange(ai, fixed, context, *args, **kwargs):
        here = fixed.tobytes() == fixed_side.tobytes()
        assert ("Follow the lower rim." in context["type_layout"]) == (not here)
        plans.append(here)
        return [{"role": role, "side": here} for role in ("product", "price")]

    ai = FakeAI(_composition_vote(order.index("side") + 1), {"lettering": TEXTS[:1]})
    result, record = choose_contour(
        ai, plate, title, mask, info, {"product_palette": palette}, TEXTS, load_settings()["poster"],
        previous, dict(READY, fix="Follow the lower rim."), tmp_path, 0, plan=arrange,
        draw=lambda b: (b, Image.new("RGBA", plate.size), []),
        read=poster_ad.read_lettering, normalize=poster_ad.squeeze)
    assert plans == [False, True] and not ai.answers
    assert record["pick"] == "side" and result[0] is plate and result[1].tobytes() == side.tobytes()
    assert all(box["side"] for box in result[3]) and result[3] == record["side_boxes"]


def test_reshooting_from_original_keeps_previous_surface_cleanup():
    photo = Image.new("RGB", (40, 40), "white")
    issue = {**READY, "finding": "photo", "fix": "Restore the outer edge."}
    ai = FakeAI({"lettering": ["SOMETHING"]}, {"lettering": []}, issue, {"lettering": []}, READY)
    model = FakeModel()
    settings = load_settings()
    _, history = poster_ad.make_plate(model, ai, photo, {}, photo.size, settings, TEXTS)
    assert [step["repair"] for step in history] == [None, "clean_surface", "photo"]
    assert model.images[-1] is photo
    last = history[-1]["prompt"]
    assert issue["fix"] in last and last.endswith(settings["poster"]["replace_surface_prompt"])
    assert "SOMETHING" not in last and last == model.prompts[-1]
    assert history[-1]["review"]["finding"] == "ready" and not ai.answers


def test_moved_ink_reads_the_new_ground_for_each_line_without_repainting_the_glyphs():
    palette = {"ink": "#300F11", "paper": "#FFF0E8", "accent": "#8B1D2B"}
    plate = Image.new("RGB", (110, 92), "#4F211E")
    plate.paste("#FFE9DF", (0, 46, 110, 92))
    layer = Image.new("RGBA", plate.size)
    layer.paste(palette["paper"], (8, 10, 100, 29))
    layer.paste(palette["paper"], (10, 62, 92, 81))
    before = layer.tobytes()
    moved, inks = poster_ad._moved_ink(layer, plate, [palette["paper"]], palette, [{}, {}], None)
    assert inks == [palette["paper"], palette["ink"]]
    assert layer.tobytes() == before and moved.getchannel("A").tobytes() == layer.getchannel("A").tobytes()
    assert moved.getpixel((35, 72))[:3] == (48, 15, 17)
    # 곡선 조판 뒤 두 색의 획이 같은 높이에도 나타납니다.
    swatches = [palette["accent"], palette["paper"]]
    two = Image.new("RGBA", layer.size)
    two.paste(swatches[0], (0, 0, 25, 40))
    two.paste(swatches[1], (70, 0, 101, 40))
    two.putpixel((102, 25), (255, 239, 230, 58))
    plate.paste("white", (0, 0, 48, 92))
    fixed, inks = poster_ad._moved_ink(two, plate, swatches, palette, [{}, {}], "arch")
    assert fixed.tobytes() == two.tobytes() and inks == swatches
    plate.paste("white", (48, 0, 110, 92))
    updated, inks = poster_ad._moved_ink(two, plate, swatches, palette, [{}, {}], "arch")
    assert inks == [palette["accent"], palette["ink"]]
    assert updated.getpixel((102, 25)) == (48, 15, 17, 58)


def test_pigment_cannot_blend_through_the_background_when_switching_from_light_to_dark():
    from models.generative_ai.ad_layers.poster_tones import tone_options

    surface = Image.new("RGB", (100, 100), "#AAAAAA")
    title = Image.new("RGBA", surface.size)
    title.paste("#FFFFFF", (10, 10, 40, 50))
    subject = np.zeros((100, 100), bool)
    subject[60:85, 60:85] = True
    options = {key: ink for key, _, ink in tone_options(
        surface, title, subject, {"ink": "#000000", "paper": "#FFFFFF"})}
    assert options["base"] is title
    assert options["pigment"].getpixel((25, 30)) == (0, 0, 0, 255)


@pytest.mark.parametrize("below", [False, True])
def test_open_title_spares_the_steep_side_of_the_product_and_rereads_the_new_ink(tmp_path, below):
    from scipy.ndimage import distance_transform_edt
    from models.generative_ai.ad_layers.poster_depth import choose_cover, spread_options, _stroke_radius

    plate = Image.new("RGB", (320, 320), "#FFF3EE")
    plate.paste("#3C1421", (0, 160, 320, 320) if below else (0, 0, 320, 160))
    subject = np.zeros((320, 320), dtype=bool)
    subject[32:275, 149:180] = True
    subject[88:275, 139:191] = True
    if below:
        subject = subject[::-1]
    title = Image.new("RGBA", plate.size)
    y = 38 if below else 260
    for x in (12, 37, 62, 87):
        for row in (y, y+15):
            title.paste("#301010", (x, row, x+17, row+6))
    rect = title.getbbox()
    placement = {"placed_xyxy": list(rect), "inks": ["#301010"]}
    bare = Image.new("RGBA", plate.size)
    [(name, proposal, box, contact)] = spread_options(title, bare, subject, placement, opposite=True)
    radius = _stroke_radius(np.asarray(title.crop(rect).getchannel("A")) > 127)
    stroke = np.asarray(proposal.getchannel("A")) > 127
    assert name == "across" and not contact
    assert distance_transform_edt(~subject)[stroke].min() >= round(np.sqrt(radius * (rect[3] - rect[1])) * (box[2] - box[0]) / (rect[2] - rect[0]))
    palette = {"ink": "#301010", "paper": "#FFF3EE"}
    ai = FakeAI({"pick": name, "reason": "옆면과 획 사이에 여백이 있다."}, {"lettering": ["봄"]})
    result, info, record = choose_cover(
        ai, plate, title, bare, subject, placement, "봄", load_settings()["poster"], tmp_path,
        0, poster_ad.read_lettering, poster_ad.squeeze, layered=False,
        reink=lambda scene, layer, inks: poster_ad._moved_ink(layer, scene, inks, palette, [{}], None))
    assert info["inks"] == [palette["paper"]] and placement["inks"] == [palette["ink"]]
    assert record["pick"] == name and np.all(np.asarray(result)[stroke, :3] == (255, 243, 238))
    preview = Image.open(tmp_path / record["files"][name])
    assert preview.tobytes() == Image.alpha_composite(plate.convert("RGBA"), result).convert("RGB").tobytes()


def test_price_proof_retains_the_fixed_title_and_checks_name_and_amount_together():
    fixed = Image.new("RGB", (360, 360), "#551A20")
    fixed.paste("#FED231", (135, 47, 190, 83))
    name = {"role": "product", "text": "매트 루즈", "product_lines": ["매트", "루즈"],
            "color": "#FCF1EF", "box": [0.45, 0.55, 0.95, 0.7], "font": "pretendard_bold"}
    price = {"role": "price", "text": "32,000원", "box": [0.45, 0.7, 0.95, 0.81],
             "color": "#FCF1EF", "font": "black_han_sans", "badge": "none"}
    ai = FakeAI({"pick": "paired", "reason": "제목에 맞춘 숫자 무게"})
    palette = {"ink": "#551A20", "paper": "#FCF1EF"}
    original, chosen = poster_ad._choose_price(ai, fixed, [name, price], palette, load_settings()["poster"])
    assert original is name and chosen["text"] == price["text"]
    assert chosen["font"] == name["font"] and price["font"] == "black_han_sans"
    assert chosen["box"] == pytest.approx([0.45, 0.7, 0.95, 0.775])
    assert len(ai.calls[0][1]) == 3
    for proof in ai.calls[0][1]:
        assert proof.shape[0] > proof.shape[1]
        assert np.allclose(proof[60, 150], poster_ad.to_float(fixed)[60, 150])


def test_second_copy_edit_is_proved_blind_and_cannot_cycle():
    photo = Image.new("RGB", (20, 20))
    draft = {"headline": "달콤한 딸기 케이크"}
    first = {"finding": "rewrite", "reason": "상품명 반복", "corrected": "딸기와 생크림의 달콤함"}
    second = {"finding": "rewrite", "reason": "같은 뜻만 반복", "corrected": "한 층씩 떠먹는 재미"}
    rule = load_settings()["poster"]

    def plan(*proofs):
        ai = FakeAI(draft, draft, COPY_PICK, first, *proofs)
        brief = poster_ad.plan_poster_copy(ai, photo, FIELDS, "", rule)
        return ai, brief

    ai, brief = plan(second, COPY_PROOF)
    assert brief["headline"] == second["corrected"]
    assert [r["headline"] for r in brief["copy_choice"]["revisions"]] == [draft["headline"], first["corrected"]]
    assert second["corrected"] in ai.requests[-1] and first["corrected"] not in ai.requests[-1]
    with pytest.raises(ValueError):
        plan(dict(second, corrected=draft["headline"]))
    third = {"finding": "rewrite", "reason": "호응 보완", "corrected": "딸기 층마다 생크림"}
    _, brief3 = plan(second, third, COPY_PROOF)
    assert brief3["headline"] == third["corrected"]
    with pytest.raises(ValueError):
        plan(second, third, dict(third, corrected="또 다른 문구"))


def test_review_detail_shows_both_ends_and_neighbour_even_when_all_ink_is_dark():
    plate = Image.new("RGB", (300, 240), "white")
    plate.paste("green", (174, 129, 181, 147))
    layer = Image.new("RGBA", plate.size)
    layer.paste("black", (113, 89, 135, 129))
    layer.paste("black", (225, 89, 239, 129))
    final = Image.alpha_composite(plate.convert("RGBA"), layer).convert("RGB")
    mask = np.zeros((240, 300), bool)
    mask[184:202, 35:52] = True
    final.paste("red", (35, 184, 52, 202))
    detail = poster_ad._reading_detail(plate, final, layer, [mask])
    assert detail.getpixel((40, 40)) == detail.getpixel((258, 40)) == (0, 0, 0)
    assert detail.getpixel((149, 109)) == (0, 128, 0)
    assert detail.getpixel((37, 175)) == (255, 0, 0)
    assert poster_ad._reading_detail(plate, final, Image.new("RGBA", plate.size)) is final


@pytest.mark.parametrize("pick, usable, chosen", [(2, True, "follow"), (2, False, "cross"),
                                                    (0, True, "cross"), (True, True, "cross")])
def test_contact_recheck_compares_only_matching_labels_and_retains_ties(tmp_path, monkeypatch, pick, usable, chosen):
    from models.generative_ai.ad_layers import poster_contour

    plate, title, subject, placement = _contour_inputs()
    concept = {"product_palette": poster_ad._product_palette(plate, subject)}
    previous = Image.alpha_composite(plate.convert("RGBA"), title).convert("RGB")
    monkeypatch.setattr(poster_contour, "_comparison_order", lambda _: ["sweep", "cross", "base", "follow"])
    votes = [dict(_composition_vote(2, False), concern="받침이 가깝다."), _composition_vote(pick, usable)]
    ai = FakeAI(*votes, {"lettering": TEXTS[:1]})
    result, record = poster_contour.choose_contour(
        ai, plate, title, subject, placement, concept, TEXTS, load_settings()["poster"], previous,
        READY, tmp_path, 7, plan=lambda *a, **k: [{"role": "product"}, {"role": "price"}],
        draw=lambda b: (b, Image.new("RGBA", plate.size), []), read=poster_ad.read_lettering,
        normalize=poster_ad.squeeze)
    assert result and record["pick"] == chosen
    assert record["contact_check"]["order"] == ["cross", "follow"]
    assert record["contact_check"]["first"] == votes[0]
    assert ai.calls[1][0] == "poster_contact" and len(ai.calls[1][1]) == 2
    assert "받침이 가깝다." in ai.requests[1]
    assert record["usable"] == (chosen == "follow") and not ai.answers


def test_unmanaged_offer_keeps_solid_ink_on_a_mixed_background():
    plate = Image.new("RGB", (500, 300), "#212121")
    plate.paste("#FAFAFA", (240, 0, 500, 300))
    item = {"role": "product", "text": TEXTS[1], "box": [0.1, 0.2, 0.9, 0.6], "color": "#212121"}
    layer, _ = poster_ad.render_guide_layer(plate, [item])
    pixels = np.asarray(layer)
    left, right = pixels[:, :240], pixels[:, 240:]
    assert left[left[:, :, 3] == 255, :3].min() > 210
    assert right[right[:, :, 3] == 255, :3].max() < 60
    control, _ = poster_ad.render_guide_layer(Image.new("RGB", plate.size, "white"), [item])
    assert layer.getchannel("A").tobytes() == control.getchannel("A").tobytes()


def test_reflow_cuts_through_clear_space_and_will_not_clip_blocks():
    from models.generative_ai.ad_layers.poster_reframe import _title_parts, _fit_block

    ink = Image.new("RGBA", (130, 36))
    for x in (1, 28, 70, 96):
        ink.paste("black", (x, 1, x+24, 35))
    pieces = _title_parts(ink, ["딸기 크림"])
    assert [p.width for p in pieces] == [51, 50]
    assert sum(np.asarray(p.getchannel("A")).sum() for p in pieces) == np.asarray(ink.getchannel("A")).sum()
    assert _title_parts(ink, ["딸기크림"]) == [ink]
    assert _title_parts(ink, ["딸기", "크림"]) == [ink]
    for invalid in ([0, False, 25], [0, 0, 0], [0, float("nan"), 4], [1002, 4, 5], {}, None, "bad"):
        assert _fit_block(invalid, (60, 80), ink.size) is None
    assert _fit_block([900, 900, 700], (60, 80), ink.size) == (103, 0, 27, 36)


def test_arranged_title_must_read_in_order_and_break_between_words():
    original = "커피 곁의 딸기"
    assert poster_ad._intact_arrangement(["커피 곁의", "딸기"], original, 2)
    assert poster_ad._intact_arrangement([original], original, 1)
    assert not poster_ad._intact_arrangement(["커", "피 곁의 딸기"], original, 2)
    assert not poster_ad._intact_arrangement(["커피 곁의", "딸키"], original, 2)
    assert not poster_ad._intact_arrangement([original], original, 2)


def test_reflow_follows_the_tilted_space_between_two_printed_lines():
    from models.generative_ai.ad_layers.poster_reframe import _title_parts

    ink = Image.new("RGBA", (200, 110))
    for x in range(200):
        y = x // 10
        ink.paste("#6A1719", (x, y, x+1, y+40))
        ink.paste("#126950", (x, y+50, x+1, y+90))
    # 두 행이 같은 높이에 걸치므로 가로로 자를 수 없습니다.
    assert _title_parts(ink, ["고운", "결"]) == [ink]
    parts = _title_parts(ink, ["고운", "결"], "fall")
    assert len(parts) == 2
    for part, colour in zip(parts, [(106, 23, 25), (18, 105, 80)]):
        pixels = np.asarray(part)
        solid = pixels[pixels[:, :, 3] > 0]
        assert len(solid) == 200 * 40
        assert (solid[:, :3] == colour).all()
    ink.paste("#126950", (90, 0, 100, 110))
    assert _title_parts(ink, ["고운", "결"], "fall") == [ink]


def test_failed_preview_only_reuses_verified_draft_for_the_same_photo_and_copy(tmp_path):
    last = tmp_path / "failed_ad.png"
    last.write_bytes(b"new plate")
    earlier = tmp_path / "rejected-2" / "failed_ad.png"
    earlier.parent.mkdir()
    earlier.write_bytes(b"draft")
    record = {"failed_stage": "plate", "failed_candidate_file": "rejected-2/failed_ad.png",
              "texts": TEXTS, "input_photo_rgb_sha256": "same"}
    previous = {"ok": False, "texts": TEXTS, "input_photo_rgb_sha256": "same",
                "product_verified": True, "text_ok": True}
    meta = earlier.parent / "poster.json"
    for override in ({"texts": ["전 제목", *TEXTS[1:]]}, {"input_photo_rgb_sha256": "other"},
                     {"text_ok": False}, {"product_verified": False}):
        meta.write_text(json.dumps({**previous, **override}), encoding="utf-8")
        assert poster_ad.failed_preview(tmp_path, record) == last
    meta.write_text(json.dumps(previous), encoding="utf-8")
    assert poster_ad.failed_preview(tmp_path, record) == earlier
    assert poster_ad.failed_preview(tmp_path, {**record, "failed_stage": "source"}) == last
    assert poster_ad.failed_preview(tmp_path, {**record, "failed_candidate_file": str(earlier)}) == last
    meta.write_text("{", encoding="utf-8")
    assert poster_ad.failed_preview(tmp_path, record) == last
    assert last.read_bytes() == b"new plate" and not (tmp_path / "ad.png").exists()


@pytest.mark.parametrize("edge", ["top", "bottom", "left", "right"])
def test_original_print_fades_into_one_edge_without_drawing_product_pixels(edge):
    from models.generative_ai.ad_layers.poster_graphic import _print_field

    source = Image.new("RGB", (80, 60), "#CC5522")
    choice = {"edge": edge, "paper": "base", "center": [0.5, 0.5],
              "clean": 0.2, "span": 0.3, "curve": 0.02, "slant": -0.04}
    image = _print_field(source, (52, 37), {"base": "#221911"}, choice)
    assert image.size == (52, 37)
    pixels = np.asarray(image)
    values = pixels[:, 24] if edge in ("top", "bottom") else pixels[12]
    if edge in ("right", "bottom"):
        values = values[::-1]
    assert tuple(values[0]) == (34, 25, 17)
    assert tuple(values[-1]) == source.getpixel((0, 0))
    assert len(np.unique(values[:, 0])) > 2
    assert (np.diff(values[:, 0].astype(int)) >= 0).all()


@pytest.mark.parametrize("failure", [None, "no_design", "invalid", "lettering", "photo", "first_pass"])
def test_original_print_is_only_a_replanned_photo_candidate(tmp_path, failure):
    source = Image.new("RGB", (80, 60), "#CC5522")
    wrong = Image.new("RGB", (60, 60), "#256659")
    issue = {**READY, "finding": "photo", "fix": "Do not show a new item."}
    concept = {"product_palette": {"base": "#221911"}, "planned_inks": ["#854236"],
               "open_field": "old paper", "type_layout": "old caption"}
    if failure != "first_pass":
        concept["previous_layout"] = "prior plan"
    plan = {"edge": "left", "paper": "base", "center": [0.5, 0.5],
            "clean": 0.2, "span": 0.3, "curve": 0.02, "slant": -0.04,
            "type_layout": "Fit the slope", "idea": "실제 사진 결을 따라 흐르는 글줄"}
    if failure == "no_design":
        plan = {}
    if failure == "invalid":
        plan["span"] = float("nan")
    settings = load_settings()
    model = FakeModel([wrong] * 3)
    ai = FakeAI(*([{"lettering": []}, issue] * 3), plan,
                {"lettering": ["extra"] if failure == "lettering" else []},
                issue if failure == "photo" else READY)
    photo, history = poster_ad.make_plate(model, ai, source, concept, wrong.size, settings, TEXTS,
                                          folder=tmp_path)
    assert len(model.seeds) == 3
    if failure in ("invalid", "no_design", "first_pass"):
        assert len(history) == 3 and history[-1]["review"] == issue
        assert photo.tobytes() == wrong.tobytes()
        assert ai.calls[-1][0] == ("plate_review" if failure == "first_pass" else "poster_detail_print")
        return
    assert history[-1]["repair"] == "print_original"
    assert history[-1]["source"] == "original"
    assert Image.open(tmp_path / history[-2]["candidate_file"]).tobytes() == wrong.tobytes()
    assert photo.getpixel((59, 34)) == source.getpixel((0, 0))
    assert concept["type_layout"] == plan["type_layout"] and "planned_inks" not in concept
    if failure == "lettering":
        assert "review" not in history[-1] and history[-1]["lettering"] == ["extra"]
        return
    assert ai.calls[-1][0] == "plate_review"
    assert settings["poster"]["print_review"] in ai.requests[-1]
    assert np.array_equal(ai.calls[-1][1][0], poster_ad.to_float(source))
    assert history[-1]["review"]["finding"] == ("photo" if failure else "ready")


def test_ink_proof_follows_the_printed_slope_when_lines_have_no_blank_row():
    from models.generative_ai.ad_layers.poster_lettering import proof_lines, read_intact_line

    y, x = np.indices((124, 180))
    band = (x > 8) & (x < 172) & (abs(x - 90) > 12)
    level = y - np.rint((x - 90) * 0.12)
    upper = band & (level >= 14) & (level < 55)
    lower = band & (level >= 65) & (level < 106)
    alpha = Image.new("RGBA", (180, 124))
    alpha.putalpha(Image.fromarray((upper | lower).astype("uint8") * 255))
    assert np.all((upper | lower).any(axis=1)[14:106])
    first, second = proof_lines(alpha)
    assert np.array_equal(np.asarray(first.getchannel("A")) > 0, upper)
    assert np.array_equal(np.asarray(second.getchannel("A")) > 0, lower)
    lines = ["가나", "다라"]
    assert poster_ad._isolated_letters(alpha, lines)[1] == "라나가다"
    keep = read_intact_line(FakeAI({"lettering": ["가나"]}), alpha, lines, lines, load_settings()["poster"],
                            read=poster_ad._check_lettering, strokes=lambda *a: None,
                            normalize=poster_ad.squeeze, disputed={"다"})
    assert keep and keep[0] == 0 and np.count_nonzero(keep[1]) == upper.sum()

    alpha.paste((0, 0, 0, 255), (30, 15, 35, 105))
    assert not proof_lines(alpha)
    assert poster_ad._isolated_letters(alpha, lines) is None


@pytest.mark.parametrize("pick", [1, 2, 3, None])
def test_recompare_offer_after_title_move_restores_matching_shapes_and_masks(tmp_path, pick):
    from models.generative_ai.ad_layers.poster_layout import compare_title_move
    from models.generative_ai.ad_layers.studio import phone_preview

    plate = Image.new("RGB", (280, 280), "white")
    shapes = []
    for top in (20, 190):
        layer = Image.new("RGBA", plate.size)
        layer.paste("#335577", (20, top, 190, top + 48))
        shapes.append((layer, {"placed_xyxy": list(layer.getbbox())}))
    left = [{"role": "price", "text": TEXTS[2], "box": [0.1, 0.4, 0.5, 0.5]}]
    right = [{**left[0], "box": [0.55, 0.4, 0.95, 0.5]}]
    selected = (left, *poster_ad.render_guide_layer(plate, left))
    layout = {"pick": "alternative", "boxes": {"base": right, "alternative": left}}
    ai = FakeAI({"pick": pick, "reason": "옮긴 가격과 제목의 간격을 비교했다."})
    (title, offer), vote = compare_title_move(ai, plate, *shapes, selected, layout, load_settings()["poster"],
                                              tmp_path, 6, render=poster_ad.render_guide_layer)
    assert set(vote["order"]) == {"base", "moved", "moved_base"}
    assert vote["pick"] == (vote["order"][pick - 1] if pick else "base")
    assert title is shapes[int(vote["pick"] != "base")]
    assert offer[0] is (right if vote["pick"] == "moved_base" else left)
    drawn, masks = poster_ad.render_guide_layer(plate, offer[0])
    assert np.array_equal(offer[2], masks)
    result = Image.alpha_composite(plate.convert("RGBA"), Image.alpha_composite(title[0], drawn)).convert("RGB")
    assert np.array_equal(Image.open(tmp_path / vote["files"][vote["pick"]]), phone_preview([result]))


@pytest.mark.parametrize("stage, direction", [("poster", "fall"), ("art", "rise")])
def test_type_repair_keeps_the_face_for_a_new_baseline_and_checks_the_actual_ink(
        tmp_path, monkeypatch, stage, direction):
    photo = Image.new("RGB", (384, 384), "#552132")
    masks = iter([np.ones((384, 384), dtype=bool), None])
    monkeypatch.setattr(poster_ad, "_compute_subject_mask", lambda *args: next(masks))
    concept = dict(CONCEPT, baseline="straight", creative_axes={"type_voice": "plump_rounded_pop"})
    feedback = dict(READY, finding="headline", typeface="do_hyeon", baseline=direction, fix="Follow the slope.")
    verdicts = [feedback, READY] if stage == "poster" else [READY, READY, feedback]
    reads = [{"lettering": TEXTS[:1]}, {"lettering": TEXTS}]
    ai = FakeAI({}, {"lettering": []}, READY, {}, {"pick": "second", "risk": "", "reason": "글자가 선명하다."},
                *reads, *verdicts, *reads, READY, READY, READY)
    settings = load_settings()
    settings["poster"]["tries"] = 1
    model = FakeModel([photo, Image.new("RGB", photo.size, "white")])
    assert poster_ad.make_poster(model, ai, photo, concept, TEXTS, photo.size, settings, tmp_path, mask_model=object())
    first, last = json.loads((tmp_path / "poster.json").read_text(encoding="utf8"))["attempts"]
    assert first["repair_font"] == last["repair_font"] == "do_hyeon"
    assert first["baseline"] == "straight" and last["baseline"] == direction
    original = Image.open(tmp_path / first["raw_file"])
    changed = Image.open(tmp_path / last["raw_file"])
    assert original.tobytes() != changed.tobytes() == poster_ad._shape_wordmark(original, direction).tobytes()
    assert np.array_equal(ai.calls[-5][1][0], poster_ad.to_float(changed))
    assert not ai.answers and len(model.seeds) == 2
    assert not poster_ad._pending_title_repair([dict(last, review=feedback)])
    assert not poster_ad._title_settings(dict(feedback, typeface="unknown", baseline=["bad"]))
    assert not poster_ad._title_settings(dict(feedback, finding="ground"))


def test_edge_finding_falls_back_to_ink_recolor_when_contour_does_not_move(tmp_path, monkeypatch):
    from models.generative_ai.ad_layers import poster_contour, poster_depth, poster_layout, poster_reframe, poster_tones

    plate = Image.new("RGB", (384, 384), "#2b2b2b")
    subject = np.zeros((384, 384), dtype=bool)
    subject[170:320, 120:260] = True
    monkeypatch.setattr(poster_ad, "_compute_subject_mask", lambda *args: subject)
    monkeypatch.setattr(poster_ad, "_plan_ground", lambda ai, photo, concept, *a, **k: concept)
    monkeypatch.setattr(poster_ad, "_check_strokes", lambda *a: None)
    monkeypatch.setattr(poster_ad, "_ink_support", lambda p, boxes, pal: boxes)
    monkeypatch.setattr(poster_ad, "_choose_price", lambda ai, p, boxes, pal, r: boxes)
    monkeypatch.setattr(poster_tones, "choose_tones", lambda ai, p, t, *a: (p, t, {"pick": "base"}))
    monkeypatch.setattr(poster_tones, "choose_sales_surface", lambda ai, p, *a: (p, None))
    monkeypatch.setattr(poster_layout, "choose_layout", lambda ai, p, t, initial, *a, **k: (initial, {"pick": "base"}))
    monkeypatch.setattr(poster_depth, "choose_cover", lambda ai, p, t, s, m, info, *a, **k: (t, info, {"pick": "base"}))
    monkeypatch.setattr(poster_contour, "choose_contour", lambda *a, **k: (
        None, {"pick": "base", "preferred": "base", "usable": False, "reason": "이동 불필요"}))
    monkeypatch.setattr(poster_reframe, "propose_arrangement", lambda *a, **k: None)
    concept = {
        **CONCEPT,
        "product_palette": {"ink": "#181818", "paper": "#f2f2f2", "accent": "#8c8c8c", "muted": "#707070"},
        "headline_inks": ["#8c8c8c"],
    }
    boxes = [
        {"role": "headline", "text": TEXTS[0], "box": [0.10, 0.08, 0.88, 0.28], "color": "#8c8c8c"},
        {"role": "product", "text": TEXTS[1], "box": [0.08, 0.80, 0.48, 0.88], "color": "#f2f2f2"},
        {"role": "price", "text": TEXTS[2], "box": [0.60, 0.80, 0.92, 0.88], "color": "#f2f2f2"},
    ]
    dim_review = dict(READY, finding="light_edge", fix="Brighten the grey headline against the dark backdrop.")
    ai = FakeAI(
        {"lettering": []}, READY, {"items": boxes},
        {"lettering": TEXTS[:1]},
        {"lettering": TEXTS}, dim_review,
        {"lettering": TEXTS}, READY, READY, READY,
    )
    settings = load_settings()
    settings["poster"]["tries"] = 1
    styled = Image.new("RGB", plate.size, "white")
    styled.paste("black", (60, 40, 320, 100))
    ok = poster_ad._render_concept(FakeModel([plate, styled]), ai, plate, concept, TEXTS, plate.size,
                                   settings, tmp_path, mask_model=object())
    assert ok and not ai.answers
    last = json.loads((tmp_path / "poster.json").read_text(encoding="utf-8"))["attempts"][-1]
    assert last["before_edge"]["review"]["finding"] == "light_edge"
    assert last["candidate_file"].endswith("_edge.png")
    assert last["placement_1to1"]["inks"] == [poster_ad._product_palette(plate, subject)["paper"]]


def test_plate_review_checks_owner_framing():
    photo = Image.new("RGB", (64, 64))
    rule = load_settings()["poster"] | {"owner_direction": "팬 양쪽 손잡이를 모두 보여 주세요"}
    ai = FakeAI(READY)
    poster_ad.review_visual(ai, photo, photo, CONCEPT, TEXTS, rule, stage="plate")
    assert rule["owner_direction"] in ai.requests[0]
    assert "Choose photo for any such crop" in ai.requests[0]


def test_review_visual_passes_owner_brief_to_poster_review():
    photo = Image.new("RGB", (64, 64), "#ffffff")
    concept = {
        **CONCEPT,
        "auto_copy": {"inputs": {"owner_idea": "한 번의 터치로 선명하게 밀착되는 립스틱"}},
    }
    ai = FakeAI(READY)
    result = poster_ad.review_visual(ai, photo, photo, concept, TEXTS, load_settings()["poster"], stage="poster")
    assert result["finding"] == "ready"
    assert '"owner_brief": "한 번의 터치로 선명하게 밀착되는 립스틱"' in ai.requests[0]
    ai_plain = FakeAI(READY)
    poster_ad.review_visual(ai_plain, photo, photo, CONCEPT, TEXTS, load_settings()["poster"], stage="poster")
    assert '"owner_brief":' not in ai_plain.requests[0]


def test_contour_fit_keeps_outer_side_margin_for_offcenter_subject():
    from models.generative_ai.ad_layers import poster_contour

    surface = np.zeros((512, 512), dtype=bool)
    surface[220:500, 220:512] = True  # 오른쪽으로 치우친 피사체
    crop = Image.new("RGBA", (360, 80), (0, 0, 0, 0))
    ImageDraw.Draw(crop).rectangle((0, 10, 359, 70), fill=(20, 20, 20, 255))
    ink = np.asarray(crop.getchannel("A")) > 127
    fit = poster_contour._fit(crop, ink, surface, radius=6, cross=False)
    assert fit is not None
    left, top, width, height, *_ = fit
    assert left >= 12
    assert left + width <= 512 - 12
