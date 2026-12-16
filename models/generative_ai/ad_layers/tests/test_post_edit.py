from functools import cache
import json

import numpy as np
import pytest
from PIL import Image

from models.generative_ai.ad_layers.post_edit import router


@cache
def vocab():
    words = sorted({token for _, text in router.documents() for token in router.tokens(text)})
    return {word: i for i, word in enumerate(words)}


def token_embed(texts):
    """문서 형태소 사전으로 만든 가짜 임베딩. 같은 낱말이 겹치는 글이 가깝고 해시 충돌이 없습니다."""
    index = vocab()
    vectors = np.zeros((len(texts), len(index) + 1), np.float32)
    for row, text in enumerate(texts):
        matched = [index[token] for token in router.tokens(text) if token in index]
        for col in matched:
            vectors[row, col] += 1
        if not matched:
            vectors[row, -1] = 1
    return vectors


class FakeAI:
    def __init__(self, answers):
        self.answers, self.calls = answers, []

    def ask(self, step, images, text, *, model=None):
        self.calls.append((step, json.loads(text.split("Input JSON follows:\n", 1)[1])))
        return json.dumps(self.answers[step], ensure_ascii=False)


@pytest.fixture
def poster(tmp_path):
    texts = [{"role": "headline", "text": "포근한 겨울 저녁"}, {"role": "product_name", "text": "세라믹 향초"},
             {"role": "price", "text": "18,000원"}]
    (tmp_path / "layout.json").write_text(json.dumps({"size": [64, 64], "texts": texts}, ensure_ascii=False),
                                          encoding="utf-8")
    Image.new("RGB", (64, 64), "white").save(tmp_path / "ad.png")
    return tmp_path


def test_tokens_drop_particles_and_endings():
    assert {"글씨", "키우"} <= set(router.tokens("글씨를 좀 키워줘"))


def test_search_finds_branch_by_shared_words():
    retriever = router.Retriever(token_embed)
    assert retriever.search("배경을 바다로 바꿔줘")[0] == "image_background"
    assert "text_size" in retriever.search("제목 글씨 더 크게 해줘")
    assert len(retriever.search("바삭하게")) == router.TOP_K
    assert retriever.search("측면 샷으로", "촬영 각도를 옆으로 바꾼다")[0] == "image_angle"  # 다시 쓴 문장이 낱말을 채웁니다
    assert retriever.search("사이즈 업", "글자 크기를 크게 바꾼다")[0] == "text_size"


def test_document_vectors_are_cached(tmp_path):
    calls = []

    def counted(texts):
        calls.append(len(texts))
        return token_embed(texts)

    router.Retriever(counted, tmp_path)
    router.Retriever(counted, tmp_path).search("그림자 진하게")
    assert calls == [len(router.documents()), 1]  # 두 번째는 문서 대신 요청 한 줄만 임베딩


def test_plan_orders_photo_before_text_and_asks_back_on_broken_answer(poster):
    ai = FakeAI({
        "post_edit_split": {"parts": [{"text": "제목 크게", "query": "글자 크기를 키운다"},
                                      {"text": "배경 바다로", "query": "사진 배경을 바다로 바꾼다"},
                                      {"text": "더 예쁘게"}, "깨진 조각"]},
        "post_edit_select": {
            "steps": [{"part": 0, "branch": "text_size", "arguments": {"role": "headline", "scale": 1.2},
                       "summary": "제목을 조금 키웁니다"},
                      {"part": 1, "branch": "image_background", "arguments": {"scene": "a sunny beach"},
                       "summary": "배경을 바다로 바꿉니다"},
                      {"part": 2, "branch": "text_size", "arguments": {"role": "subtitle", "scale": 1.1}}],
            "clarify": []}})
    result = router.plan(ai, router.Retriever(token_embed), poster, "제목 크게, 배경 바다로, 더 예쁘게")

    assert [step["branch"] for step in result["steps"]] == ["image_background", "text_size"]
    asked = result["clarify"][0]
    assert asked["part"] == "더 예쁘게" and asked["question"]
    assert len(asked["choices"]) == router.TOP_K  # 없는 글자 역할을 고른 답은 실행하지 않고 후보를 되묻습니다
    sent = ai.calls[1][1]
    assert sent["texts"]["price"] == "18,000원"
    size_card = next(card for part in sent["parts"] for card in part["candidates"] if card["key"] == "text_size")
    assert size_card["choices"]["role"] == ["headline", "product_name", "price", "all"]


def test_plan_turns_number_text_into_numbers(poster):
    ai = FakeAI({"post_edit_select": {
        "steps": [{"part": 0, "branch": "text_size", "arguments": {"role": "price", "scale": "1.2"}, "summary": "키움"}]}})
    result = router.plan_parts(ai, router.Retriever(token_embed), poster, [{"text": "가격 크게", "branches": ["text_size"]}])

    assert result["steps"][0]["arguments"] == {"role": "price", "scale": 1.2}
    assert router.numbers({"text": "2024", "warmth": "2"}) == {"text": "2024", "warmth": 2}


def test_answered_question_uses_only_the_chosen_branch(poster):
    ai = FakeAI({"post_edit_select": {
        "steps": [{"part": 0, "branch": "text_font", "arguments": {"tone": "elegant"}, "summary": "명조체로 바꿉니다"}]}})
    result = router.plan_parts(ai, router.Retriever(token_embed), poster, [{"text": "더 예쁘게", "branches": ["text_font"]}])

    assert result == {"steps": [{"part": "더 예쁘게", "branch": "text_font", "label": "폰트", "layer": "text",
                                 "arguments": {"tone": "elegant"}, "summary": "명조체로 바꿉니다"}], "clarify": []}
    assert [card["key"] for card in ai.calls[0][1]["parts"][0]["candidates"]] == ["text_font"]


# ── 글자 분기와 버전 ─────────────────────────────────────────

from models.generative_ai.ad_layers import typeset  # noqa: E402
from models.generative_ai.ad_layers.layers import load_layout, save_layout  # noqa: E402
from models.generative_ai.ad_layers.post_edit import run, text_edits  # noqa: E402


def fake_render(texts, size, folder):
    for text in texts:
        for line in text.get("lines", (text,)):
            layer = Image.new("RGBA", (line["w"], line["h"]))
            pad = line.get("pad", 0)
            layer.paste((255, 255, 255, 255), (pad, pad, line["w"] - pad, line["h"] - pad))
            layer.save(folder / line["file"])


@pytest.fixture
def ad(tmp_path, monkeypatch):
    """가운데 아래에 빨간 상품이 있는 어두운 사진 위에 서체 체계로 글자를 앉힌 광고. 상품 양옆이 비어 있습니다."""
    monkeypatch.setattr(text_edits, "render_texts", fake_render)
    monkeypatch.setattr(typeset, "render_texts", fake_render)
    folder = tmp_path / "ad"
    folder.mkdir()
    size = (800, 1000)
    Image.new("RGB", size, (40, 30, 25)).save(folder / "background.png")
    scene = Image.new("RGB", size, (40, 30, 25))
    scene.paste((200, 40, 50), (250, 450, 550, 800))  # 빨간 상품
    scene.save(folder / "scene.png")
    mask = Image.new("L", size)
    mask.paste(255, (250, 450, 550, 800))
    mask.save(folder / "foreground.png")
    layout = {"size": list(size), "background": {"file": "background.png"},
              "artwork": {"file": "scene.png", "x": 0, "y": 0, "w": size[0], "h": size[1]}, "texts": [],
              "fields": {"product_name": "딸기 케이크", "price_krw": 6500, "headline": "오후 커피와 딸기 한 조각"},
              "typeset": {"tone": "bold"}}
    typeset.apply_typeset(layout, folder)
    save_layout(layout, folder)
    run.compose(layout, folder).save(folder / "ad.png")
    return folder


def edit(folder, branch, **arguments):
    label = router.load_branches()[branch]["label"]
    return run.apply_plan(folder, [{"branch": branch, "label": label, "arguments": arguments}], request=branch)


def current(folder):
    return load_layout(run.version_folder(folder, run.load_history(folder)["current"]))


def headline_lines(layout):
    return text_edits.lines_of(layout["texts"], "headline")


def test_text_edit_keeps_photo_and_earlier_text_edits(ad):
    scene = (ad / "scene.png").read_bytes()
    edit(ad, "text_color", role="headline", color="#FFD700")
    edit(ad, "text_font", tone="elegant")
    layout = current(ad)

    assert (run.version_folder(ad, "v2") / "scene.png").read_bytes() == scene  # 사진 레이어는 그대로
    assert layout["typeset"]["tone"] == "elegant"
    assert all(line["font"] == "noto_serif_kr" for line in headline_lines(layout) if line["role"] != "lead")
    assert all(line["color"] != headline_lines(load_layout(ad))[0]["color"] for line in headline_lines(layout))


def test_size_grows_without_covering_the_product(ad):
    before = max(line["max_font_size"] for line in headline_lines(load_layout(ad)))
    result = edit(ad, "text_size", role="headline", scale=1.2)
    layout = current(ad)
    subject = np.asarray(Image.open(ad / "foreground.png")) > 128

    assert max(line["max_font_size"] for line in headline_lines(layout)) > before
    assert not text_edits.collides(text_edits.lines_of(layout["texts"], "all"), subject, [])
    result = edit(ad, "text_size", role="all", scale=3.0)
    assert result["notes"]  # 너무 크게 키우면 가리지 않는 만큼만 키우고 알려 줍니다


def test_add_and_remove_text_lines(ad):
    edit(ad, "text_add_remove", action="add", role="", text="오늘만 할인", position="top")
    edit(ad, "text_add_remove", action="remove", role="price", text="", position="")
    roles = router.text_roles(current(ad))
    subject = np.asarray(Image.open(ad / "foreground.png")) > 128

    assert roles["extra_1"] == "오늘만 할인" and "price" not in roles
    assert not text_edits.collides(text_edits.lines_of(current(ad)["texts"], "all"), subject, [])
    with pytest.raises(ValueError):
        edit(ad, "text_add_remove", action="remove", role="headline", text="", position="")


def test_added_text_sits_beside_the_price(ad):
    edit(ad, "text_add_remove", action="add", role="", text="무료배송", position="next_to_price")
    texts = current(ad)["texts"]
    x0, y0, x1, y1 = text_edits.bounds(text_edits.lines_of(texts, "extra_1"))
    px0, py0, px1, py1 = text_edits.bounds(text_edits.lines_of(texts, "price"))
    gap = np.hypot(max(px0 - x1, 0, x0 - px1), max(py0 - y1, 0, y0 - py1))
    assert gap <= y1 - y0  # 가격 상자에 붙어 있음(오른쪽에 자리가 없으면 바로 위·아래)
    ink = text_edits.ink_bounds(text_edits.lines_of(texts, "extra_1"))
    price_ink = text_edits.ink_bounds(text_edits.lines_of(texts, "price"))
    if ink[0] >= price_ink[2]:  # 같은 줄이면 높이 가운데가 맞음
        assert abs((ink[1] + ink[3]) - (price_ink[1] + price_ink[3])) <= 4


def test_moving_title_says_when_it_had_to_shrink(ad):
    before = max(line["max_font_size"] for line in headline_lines(load_layout(ad)))
    result = edit(ad, "text_layout", role="headline", position="left")
    after = max(line["max_font_size"] for line in headline_lines(current(ad)))
    assert (after < 0.9 * before) == any("줄였어요" in note for note in result["notes"])


def test_align_lines_up_ink_when_pads_differ():
    lead = {"role": "lead", "text": "소금구이로", "x": 31, "y": 600, "w": 493, "h": 80, "pad": 15}
    title = {"role": "headline_1", "text": "저녁", "x": 80, "y": 700, "w": 382, "h": 200, "pad": 41}
    layout = {"texts": [{"role": "headline", "lines": [lead, title]}]}
    text_edits.overrides(layout)["align"] = "left"
    text_edits.apply_overrides(layout, None, Image.new("RGB", (1024, 1024)), np.zeros((1024, 1024), bool))
    assert text_edits.ink_box(lead)[0] == text_edits.ink_box(title)[0] == 46  # 둘 중 더 왼쪽 잉크에 맞춤


def test_row_is_recentered_after_adding_beside_price():
    name = {"role": "product_name", "x": 300, "y": 330, "w": 260, "h": 60, "pad": 10}
    price = {"role": "price", "x": 560, "y": 330, "w": 164, "h": 60, "pad": 10}  # 줄 잉크 310~714, 가운데 512
    extra = {"role": "extra_1", "x": 740, "y": 330, "w": 150, "h": 60, "pad": 10}
    texts = [name, price, extra]
    text_edits.recenter_row(texts, extra, 330, 390, Image.new("RGB", (1024, 1024)), np.zeros((1024, 1024), bool))
    x0, _, x1, _ = text_edits.ink_bounds(texts)
    assert abs((x0 + x1) / 2 - 512) <= 1 and extra["x"] - price["x"] == 180  # 줄 전체가 같이 움직임


def test_beside_puts_text_on_the_price_row_or_gives_up():
    subject = np.zeros((1000, 1000), bool)
    price = {"x": 100, "y": 850, "w": 200, "h": 70, "pad": 10}
    extra = {"x": 0, "y": 0, "w": 150, "h": 60, "pad": 10}
    left, top = text_edits.beside([extra], [price], subject, [price], 1000)
    assert left > 300 and top + 30 == 850 + 35  # 가격 오른쪽, 높이 가운데가 같음
    subject[800:1000, 330:600] = True  # 가격 오른쪽에 제품
    assert text_edits.beside([extra], [price], subject, [price], 1000) is None


def test_line_break_follows_owner_and_bad_requests_make_no_version(ad):
    edit(ad, "text_break_align", role="headline", first_line="오후 커피와", align="left")
    lines = [line for line in headline_lines(current(ad)) if line["role"] != "lead"]
    assert [line["text"] for line in lines] == ["오후 커피와", "딸기 한 조각"]
    assert len({text_edits.ink_box(line)[0] for line in headline_lines(current(ad))}) == 1  # 도입 문구까지 잉크 왼쪽 끝이 같음

    with pytest.raises(ValueError):
        edit(ad, "text_emphasis", phrase="초코", color="#FF0000")
    assert run.load_history(ad)["current"] == "v1" and not (ad / "edits" / "v2").exists()


def test_line_break_keeps_small_lead_line(ad):
    layout = load_layout(ad)
    layout["typeset"] |= {"lead": "오후 커피와", "punch": "딸기 한 조각"}
    save_layout(layout, ad)
    edit(ad, "text_break_align", role="headline", first_line="딸기 한 조각", align="")
    typeset_state = current(ad)["typeset"]
    assert (typeset_state["lead"], typeset_state["punch"], typeset_state["lines"]) == ("오후 커피와", "딸기 한 조각", ["딸기 한 조각"])


def test_dark_ground_lightens_dark_color_and_says_so(ad):
    result = edit(ad, "text_color", role="headline", color="#2A1A10")  # 어두운 바탕에 어두운 갈색
    assert any("더 밝게" in note for note in result["notes"])


def test_unknown_choice_is_refused_before_any_version(ad):
    with pytest.raises(ValueError, match="고를 수 없는"):
        edit(ad, "text_font", tone="playful")
    assert run.load_history(ad)["current"] == "original"


def test_revert_moves_back_without_deleting(ad):
    edit(ad, "text_rewrite", role="price", text="5,900원", instruction="")
    assert router.text_roles(current(ad))["price"] == "5,900원"
    run.revert(ad, "original")
    assert router.text_roles(current(ad))["price"] == "6,500원" and (ad / "edits" / "v1").is_dir()


# ── 사진 분기 (생성 모델은 가짜) ─────────────────────────────

from models.generative_ai.ad_layers.post_edit import image_edits  # noqa: E402
from models.generative_ai.photo_retouch import product_mask as mask_module, studio_light  # noqa: E402


class FakeQwen:
    """사진 전체를 파랗게 칠하고, product_box가 있으면 그 자리에 빨간 상품을 그립니다."""

    def __init__(self, product_box=None):
        self.product_box, self.prompts = product_box, []

    def use_lora(self, *args):
        pass

    def edit(self, image, prompt, seed, steps, size=None):
        self.prompts.append(prompt)
        out = Image.new("RGB", size or image.size, (20, 60, 200))
        if self.product_box:
            out.paste((200, 40, 50), self.product_box)
        return out


def red_mask(model, image):
    return ((image[..., 0] > 0.6) & (image[..., 2] < 0.4)).astype(np.float32)


def photo_edit(folder, branch, tools, **arguments):
    label = router.load_branches()[branch]["label"]
    return run.apply_plan(folder, [{"branch": branch, "label": label, "arguments": arguments}], tools, branch)


def fake_tools(**models):
    tools = image_edits.Tools()
    tools.loaded.update(models)
    return tools


def pixels(folder, name="scene.png"):
    return np.asarray(Image.open(run.version_folder(folder, run.load_history(folder)["current"]) / name), np.float32)


def test_background_keeps_product_and_leaves_text_layers_alone(ad, monkeypatch):
    texts = {path.name: path.read_bytes() for path in ad.glob("text_*.png")}
    class Bright(FakeQwen):  # 새 배경에 맞춰 상품을 조금 밝게 다시 그림
        def edit(self, image, prompt, seed, steps, size=None):
            out = super().edit(image, prompt, seed, steps, size)
            k = out.width / 800
            out.paste((230, 46, 58), tuple(round(v * k) for v in (250, 450, 550, 800)))
            return out

    monkeypatch.setattr(mask_module, "product_mask", lambda model, image: np.zeros(image.shape[:2], np.float32))
    photo_edit(ad, "image_background", fake_tools(qwen=Bright(), mask=object()), scene="a sunny beach")
    scene, after = pixels(ad), run.version_folder(ad, "v1")

    middle = scene[560:720, 330:470].reshape(-1, 3)
    assert middle.std(axis=0).max() < 1.5 and 205 < middle[:, 0].mean() < 235  # 상품은 원본 화소를 밝기만 맞춰 씀
    assert abs(middle[:, 1].mean() / middle[:, 0].mean() - 40 / 200) < 0.02  # 색 비율은 그대로
    assert np.allclose(scene[50, 50], [20, 60, 200], atol=2)  # 배경만 새로
    assert {path.name: path.read_bytes() for path in after.glob("text_*.png")} == texts  # 글자는 그대로


def test_tone_needs_no_gpu(ad):
    before = pixels(ad).mean()
    photo_edit(ad, "image_tone", fake_tools(), brightness=2, warmth=0, saturation=0, contrast=0)
    assert pixels(ad).mean() > before


def fake_inpaint(model, image, hole, long_side):
    model.append(hole.copy())
    out = image.copy()
    out[hole] = [20 / 255, 60 / 255, 200 / 255]
    return out


def test_composition_zoom_out_fills_border_and_moves_mask(ad, monkeypatch):
    from models.generative_ai.photo_retouch import cleanup

    def surface_inpaint(model, image, hole, long_side):  # LaMa는 둘레 바닥을 이어 채움
        model.append(hole.copy())
        out = image.copy()
        out[hole] = [40 / 255, 30 / 255, 25 / 255]
        return out

    monkeypatch.setattr(cleanup, "inpaint", surface_inpaint)
    fake = []
    photo_edit(ad, "image_composition", fake_tools(lama=fake, qwen=FakeQwen()), zoom=0.8, position="center")
    mask = pixels(ad, "foreground.png") > 128
    x0, y0, x1, y1 = image_edits.bbox(mask)

    assert (x1 - x0) == pytest.approx(300 * 0.8, abs=3)  # 제품이 작아지고
    assert abs((x0 + x1) / 2 - 400) < 3 and abs((y0 + y1) / 2 - 500) < 3  # 가운데로
    border, middle = pixels(ad)[5, 5], pixels(ad)[500, 150]
    assert np.allclose(border, middle, atol=3) and len(fake) == 1  # 다시 그린 테두리를 원본 바닥 밝기에 맞춤
    assert not fake[0][500, 400]  # 사진 가운데는 다시 그리지 않음
    photo_edit(ad, "image_composition", fake_tools(lama=fake, qwen=FakeQwen()), zoom=1.6, position="keep")
    photo_edit(ad, "image_composition", fake_tools(lama=fake, qwen=FakeQwen()), zoom=1.6, position="top")
    x0, y0, x1, y1 = image_edits.bbox(pixels(ad, "foreground.png") > 128)
    assert y0 >= 0 and y1 <= 1000 and (y1 - y0) == pytest.approx(350 * 0.8 * 1.6 * 1.6, abs=4)  # 잘리지 않을 만큼만 위로
    with pytest.raises(ValueError, match="잘려요.*배까지"):  # 화면보다 커지면 하지 않고 얼마까지 되는지 알립니다
        photo_edit(ad, "image_composition", fake_tools(lama=fake, qwen=FakeQwen()), zoom=1.6, position="top")


def test_props_keeps_only_the_new_object(ad):
    class Shifted(FakeQwen):  # 새 소품을 넣으면서 그릇(제품 둘레)도 조금 키우는 편집
        def edit(self, image, prompt, seed, steps, size=None):
            out, k = image.copy(), image.width / 800  # 실행기는 줄인 작업 사진을 넘깁니다
            out.paste((90, 80, 70), tuple(round(v * k) for v in (230, 430, 570, 820)))  # 제품 둘레가 번짐
            out.paste((200, 40, 50), tuple(round(v * k) for v in (250, 450, 550, 800)))  # 제품은 그대로
            out.paste((240, 200, 60), tuple(round(v * k) for v in (620, 100, 760, 300)))  # 맥주잔
            out.paste((200, 200, 200), tuple(round(v * k) for v in (585, 300, 615, 900)))  # 제품 곁으로 옮긴 젓가락
            return out

    before = pixels(ad)
    photo_edit(ad, "image_props", fake_tools(qwen=Shifted()), action="add", object="a beer", position="")
    after = pixels(ad)
    assert np.allclose(after[200, 690], [240, 200, 60], atol=3)  # 새 소품은 들어오고
    assert np.allclose(after[440, 240], before[440, 240], atol=3)  # 제품 둘레 번짐은 버림
    assert np.allclose(after[[400, 700, 880], 600], [200, 200, 200], atol=3)  # 제품 곁 물건은 끊기지 않고 통째로


def test_props_removal_drops_a_side_piece_of_the_product_mask(ad):
    scene, mask = Image.open(ad / "scene.png").convert("RGB"), Image.open(ad / "foreground.png").convert("L")
    scene.paste((180, 140, 90), (620, 820, 720, 920))  # 케이크 옆 커피잔이 제품 마스크에 함께 잡힘
    mask.paste(255, (620, 820, 720, 920))
    scene.save(ad / "scene.png")
    mask.save(ad / "foreground.png")

    class Erase(FakeQwen):  # 잔을 지우고 나머지는 그대로
        def edit(self, image, prompt, seed, steps, size=None):
            out, k = image.copy(), image.width / 800
            out.paste((40, 30, 25), tuple(round(v * k) for v in (610, 810, 730, 930)))
            return out

    result = photo_edit(ad, "image_props", fake_tools(qwen=Erase()), action="remove", object="the cup", position="")
    assert np.allclose(pixels(ad)[870, 670], [40, 30, 25], atol=3)  # 잔이 되살아나지 않음
    assert pixels(ad, "foreground.png")[870, 670] < 128 and pixels(ad, "foreground.png")[600, 400] > 128
    assert np.allclose(pixels(ad)[600, 400], [200, 40, 50], atol=3)  # 상품은 그대로
    assert any("제품 표시에서도" in note for note in result["notes"])


def test_props_removal_inside_the_product_says_why(ad):
    class EraseInside(FakeQwen):  # 상품 마스크 안쪽 한 부분만 지움
        def edit(self, image, prompt, seed, steps, size=None):
            out, k = image.copy(), image.width / 800
            out.paste((40, 30, 25), tuple(round(v * k) for v in (400, 650, 550, 800)))
            return out

    with pytest.raises(ValueError, match="제품과 한 덩어리"):
        photo_edit(ad, "image_props", fake_tools(qwen=EraseInside()), action="remove", object="the front berries",
                   position="")


def test_props_removal_takes_the_faint_rim_too():
    old = Image.new("RGB", (800, 1000), (90, 90, 90))
    old.paste((110, 110, 110), (20, 380, 260, 600))  # 탁자보다 조금 밝은 접시 테두리
    old.paste((40, 120, 40), (60, 420, 220, 560))  # 접시 위 나물
    old.paste((200, 40, 50), (250, 450, 550, 800))  # 상품
    new = Image.new("RGB", (800, 1000), (90, 90, 90))  # 접시를 통째로 지운 결과
    new.paste((200, 40, 50), (250, 450, 550, 800))
    subject = np.zeros((1000, 800), np.float32)
    subject[450:800, 250:550] = 1
    kept = np.asarray(image_edits.changed_only(new, old, subject), np.float32)
    assert np.allclose(kept[395, 140], [90, 90, 90], atol=3)  # 테두리도 지워짐
    assert np.allclose(kept[200, 600], [90, 90, 90], atol=3)


def test_product_change_warns_but_keeps_background(ad, monkeypatch):
    monkeypatch.setattr(mask_module, "product_mask", red_mask)
    result = photo_edit(ad, "image_product", fake_tools(qwen=FakeQwen((180, 300, 620, 800)), mask=object()),
                        instruction="make it much bigger")
    scene = pixels(ad)

    assert result["notes"] and "실물과 달라" in result["notes"][0]
    assert np.allclose(scene[30, 30], [40, 30, 25], atol=2)  # 제품 둘레 밖 배경은 원본
    assert (pixels(ad, "foreground.png") > 128).sum() > 300 * 350  # 마스크도 새 모양으로
    assert scene[500, 700, 0] > 150  # 원래 둘레(가로 610까지)를 넘어 커진 가장자리도 잘리지 않음


def test_lighting_moves_light_without_redrawing_background(ad, monkeypatch):
    def fake_relight(relighter, image, subject, prompt, rule):
        assert rule["light_direction"] == "left"
        ramp = np.linspace(1.6, 0.6, image.shape[1], dtype=np.float32)[None, :, None]
        return np.clip(image * ramp, 0, 1)

    monkeypatch.setattr(studio_light, "relight", fake_relight)
    before = pixels(ad)
    photo_edit(ad, "image_lighting", fake_tools(relighter=object()), direction="left", prompt="warm window light")
    after = pixels(ad)

    assert after[50, 60].mean() > before[50, 60].mean() > after[50, 740].mean()  # 왼쪽이 밝아짐
    assert np.corrcoef(after[:300].mean(axis=2).ravel() + 1e-3 * np.arange(300 * 800),
                       before[:300].mean(axis=2).ravel() + 1e-3 * np.arange(300 * 800))[0, 1] > 0.5


def test_angle_redraws_photo_and_retexts(ad, monkeypatch):
    from models.generative_ai.photo_retouch import product_mask

    with pytest.raises(ValueError, match="고를 수 없는"):
        photo_edit(ad, "image_angle", fake_tools(), viewpoint="orbit_left")
    found = np.zeros((1000, 800), np.float32)
    found[300:700, 100:500] = 1  # 새 시점에서 제품이 왼쪽 위로 옮겨 감
    monkeypatch.setattr(product_mask, "product_mask", lambda model, image: found)
    qwen = FakeQwen()
    photo_edit(ad, "image_angle", fake_tools(qwen=qwen, mask=object()), viewpoint="high_angle")
    assert "45-degree" in qwen.prompts[0]
    assert np.allclose(pixels(ad)[10, 10], [20, 60, 200], atol=2)  # 사진 전체를 새로 찍음
    assert (pixels(ad, "foreground.png")[500, 300] > 128) and (pixels(ad, "foreground.png")[750, 400] < 128)


def test_angle_without_title_room_zooms_out_once(ad, monkeypatch):
    from models.generative_ai.photo_retouch import cleanup, product_mask

    monkeypatch.setattr(cleanup, "inpaint", fake_inpaint)
    found = np.zeros((1000, 800), np.float32)
    found[30:990, 30:770] = 1  # 새 시점에서 제품이 화면을 거의 다 채움
    monkeypatch.setattr(product_mask, "product_mask", lambda model, image: found)
    result = photo_edit(ad, "image_angle", fake_tools(qwen=FakeQwen(), mask=object(), lama=[]), viewpoint="top_down")
    assert any("조금 줄였어요" in note for note in result["notes"])
    assert pixels(ad, "foreground.png")[15, 400] < 128  # 줄인 뒤 위쪽에 빈 자리


def test_revert_to_original_before_any_edit(ad):
    assert run.revert(ad, run.ORIGINAL)["current"] == run.ORIGINAL


def test_two_line_headline_gets_one_color():
    from models.generative_ai.ad_layers.post_edit.text_edits import recolor_lines

    pixels = np.full((400, 400, 3), 235, np.uint8)  # 밝은 벽
    pixels[200:] = 150  # 아랫줄 밑은 조금 어두운 소파
    lines = [{"x": 20, "y": 40, "w": 360, "h": 100}, {"x": 20, "y": 240, "w": 360, "h": 100}]
    used = recolor_lines(lines, "#FFFFFF", pixels)
    assert lines[0]["color"] == lines[1]["color"] == used != "#FFFFFF"


def test_legible_color_keeps_red_saturated():
    import colorsys

    from models.generative_ai.ad_layers.post_edit.text_edits import contrast_of, keep_hue_legible, rgb_of

    tan = np.full(100, 0.25 + 0.05)  # 황갈색 바탕의 상대 밝기(+0.05)
    shade = keep_hue_legible("#C0392B", tan, 3.0)
    _, _, saturation = colorsys.rgb_to_hls(*(rgb_of(shade) / 255))
    assert contrast_of(shade, tan) >= 3.0 and saturation > 0.5  # 대비는 맞추되 갈색(낮은 채도)이 되지 않음
    assert (rgb_of("rgba(14,12,9,0.92)") == [14, 12, 9]).all()


def test_new_object_under_text_moves_text(ad):
    layout = run.load_layout(ad)
    before = np.asarray(run.compose(layout | {"texts": []}, ad).convert("RGB"))
    head = text_edits.lines_of(layout["texts"], "headline")[0]
    scene = Image.open(ad / "scene.png")
    for x in range(head["x"], head["x"] + head["w"], 12):  # 줄무늬 물건이 제목 밑으로 들어옴
        scene.paste((75, 60, 50), (x, head["y"], x + 5, head["y"] + head["h"]))
    scene.save(ad / "scene.png")
    assert "복잡해져" in run.needs_retext(ad, layout, ["image_props"], before)
    assert run.needs_retext(ad, layout, ["image_props"], np.asarray(run.compose(layout | {"texts": []}, ad)
                                                                     .convert("RGB"))) is None


def test_small_object_under_one_letter_moves_text(ad):
    layout = run.load_layout(ad)
    before = np.asarray(run.compose(layout | {"texts": []}, ad).convert("RGB"))
    x0, y0, x1, y1 = text_edits.ink_box(text_edits.lines_of(layout["texts"], "headline")[0])
    scene = Image.open(ad / "scene.png")
    for x in range(x0, x0 + (y1 - y0), 12):  # 글자 한 자 폭에만 들어온 줄무늬 소품(펄)
        scene.paste((75, 60, 50), (x, y0, x + 5, y1))
    scene.save(ad / "scene.png")
    assert "복잡해져" in run.needs_retext(ad, layout, ["image_props"], before)


def test_weak_texture_is_retried_stronger(ad, monkeypatch):
    import sys
    from types import SimpleNamespace

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(load=lambda path: path,
                                                              cuda=SimpleNamespace(empty_cache=lambda: None)))
    monkeypatch.setitem(sys.modules, "models.generative_ai.fast_image_generation.moss_image_model",
                        SimpleNamespace(encode_prompts=lambda prompts, folder: {p: p for p in prompts}))

    class Moss:  # 처음에는 그대로 돌려주고, 더 세게 하면 제품을 하얗게 다시 그림
        denoises = []

        def repaint(self, image, mask, positive, negative, seed, steps, cfg, denoise):
            self.denoises.append(denoise)
            return image if len(self.denoises) == 1 else Image.new("RGB", image.size, (250, 250, 250))

    moss = Moss()
    monkeypatch.setitem(image_edits.LOADERS, "moss", lambda tools: moss)
    tools = fake_tools()
    tools.ai = FakeAI({"post_edit_texture": {"caption": "a red box with water droplets"}})
    result = photo_edit(ad, "image_texture", tools, trait="water droplets", strength=0.6)
    assert len(moss.denoises) == 2 and moss.denoises[1] > moss.denoises[0]
    assert pixels(ad)[600, 400].mean() > 240  # 더 센 쪽을 씀
    assert not any("질감이 거의" in note for note in result["notes"])


def test_new_writing_is_erased_outside_the_product(ad, monkeypatch):
    from models.generative_ai.photo_retouch import cleanup

    holes = []

    def gray_fill(model, image, hole, size):
        holes.append(hole)
        out = image.copy()
        out[hole] = 0.5
        return out

    monkeypatch.setattr(cleanup, "inpaint", gray_fill)
    before = Image.new("RGB", (800, 1000), (40, 30, 25))
    after = before.copy()
    after.paste((255, 255, 255), (80, 80, 300, 160))  # 간판 글자
    subject = np.zeros((1000, 800), np.float32)
    subject[450:800, 250:550] = 1
    tools = fake_tools(lama=object())
    tools.ai = FakeAI({"post_edit_stray_writing": {"marks": [[10, 8, 28, 8], [30, 44, 40, 40]]}})
    cleaned, notes = image_edits.erase_new_writing(tools, before, after, subject)
    assert notes and np.asarray(cleaned)[120, 200].tolist() == [128, 128, 128]  # 글자 자리는 다시 채움
    assert not holes[0][600, 400]  # 두 번째 상자가 제품을 덮어도 제품은 건드리지 않음
    tools.ai = FakeAI({"post_edit_stray_writing": {"marks": []}})
    assert image_edits.erase_new_writing(tools, before, after, subject) == (after, [])


def test_align_undoes_qwen_reframing(monkeypatch):
    from models.generative_ai.photo_retouch import cleanup

    monkeypatch.setattr(cleanup, "inpaint", fake_inpaint)
    holes = []
    tools = fake_tools(lama=holes)
    old = Image.new("RGB", (800, 1000), (40, 30, 25))
    old.paste((200, 40, 50), (250, 450, 550, 800))
    old.paste((230, 230, 230), (600, 300, 620, 900))  # 젓가락
    # Qwen이 장면을 0.95배로 줄이고 왼쪽으로 30화소 옮긴 결과
    shrunk = old.resize((760, 950), Image.Resampling.BICUBIC)
    new = Image.new("RGB", (800, 1000), (40, 30, 25))
    new.paste(shrunk, (-10, 25))
    fixed = np.asarray(image_edits.align(new, old, tools), np.float32)
    assert np.abs(fixed[440:810, 240:630] - np.asarray(old, np.float32)[440:810, 240:630]).mean() < 6
    assert fixed.shape == (1000, 800, 3)
    assert np.all(fixed[:, 0] == [20, 60, 200])  # 왼쪽 빈 띠는 정렬 전 사진 대신 새로 채움
    assert np.all(fixed[:, 50] == [40, 30, 25])  # 이어지는 배경은 그대로
    assert image_edits.align(old, old, tools) is old  # 이미 맞으면 그대로
    assert len(holes) == 1


def test_weak_shadow_is_retried_stronger(ad):
    class Timid(FakeQwen):  # 처음에는 거의 안 바꾸고, 다시 하면 그림자를 그림
        def edit(self, image, prompt, seed, steps, size=None):
            self.prompts.append(prompt)
            out = image.copy()
            if len(self.prompts) > 1:
                k = image.width / 800
                out.paste((15, 10, 8), tuple(round(v * k) for v in (150, 780, 650, 900)))
            return out

    qwen = Timid()
    photo_edit(ad, "image_shadow", fake_tools(qwen=qwen), instruction="make the shadow longer")
    assert len(qwen.prompts) == 2 and "much stronger" in qwen.prompts[1] and "darker" not in qwen.prompts[1]
    assert "in the center" in qwen.prompts[0]  # 제품이 어느 쪽인지 알려 줌
    assert pixels(ad)[850, 300].mean() < 20  # 더 센 결과를 씀
    assert pixels(ad)[50, 50].mean() > 30  # 제품 둘레 밖은 원본


def test_shadow_change_far_from_product_is_ignored(ad):
    class Elsewhere(FakeQwen):  # 제품과 먼 오른쪽 위 구석만 바꿈
        def edit(self, image, prompt, seed, steps, size=None):
            self.prompts.append(prompt)
            out = image.copy()
            k = image.width / 800
            out.paste((230, 230, 230), tuple(round(v * k) for v in (650, 20, 790, 120)))
            return out

    before = pixels(ad)
    photo_edit(ad, "image_shadow", fake_tools(qwen=Elsewhere()), instruction="soften the shadow")
    assert np.abs(pixels(ad)[30:110, 660:780] - before[30:110, 660:780]).mean() < 3


def test_pin_place_keeps_headline_corner():
    from models.generative_ai.ad_layers.post_edit.text_edits import pin_place
    layout = {"size": [1024, 1024], "texts": [{"role": "headline", "x": 70, "y": 80, "w": 650, "h": 90}]}
    pin_place(layout)
    assert layout["post_edit_text"]["position"] == "top_left"
    layout["post_edit_text"]["position"] = "bottom"
    pin_place(layout)  # 사장님이 고른 자리는 그대로
    assert layout["post_edit_text"]["position"] == "bottom"


def test_background_erases_qwen_ghost_product(ad, monkeypatch):
    class Ghost(FakeQwen):  # 장면을 다시 짜 상품을 작게, 위쪽에 새로 그림
        def edit(self, image, prompt, seed, steps, size=None):
            out = super().edit(image, prompt, seed, steps, size)
            k = out.width / 800
            out.paste((200, 40, 50), tuple(round(v * k) for v in (320, 300, 520, 530)))
            return out

    def red_mask(model, image):
        return ((image[..., 0] > 0.6) & (image[..., 2] < 0.4)).astype(np.float32)

    from models.generative_ai.photo_retouch import cleanup

    holes = []
    monkeypatch.setattr(mask_module, "product_mask", red_mask)
    monkeypatch.setattr(cleanup, "inpaint", fake_inpaint)
    photo_edit(ad, "image_background", fake_tools(qwen=Ghost(), mask=object(), lama=holes), scene="a sunny beach")
    scene = pixels(ad)
    assert holes and np.allclose(scene[350, 420], [20, 60, 200], atol=3)  # 유령 상품 자리는 배경으로 채움
    assert np.allclose(scene[600, 400], [200, 40, 50], atol=3)  # 원래 상품은 그대로


def test_inpainted_hole_takes_the_color_of_its_surroundings():
    rng = np.random.default_rng(0)
    hole = np.zeros((200, 200), bool)
    hole[40:160, 70:130] = True
    plain = np.zeros((200, 200, 3), np.float32)
    plain[:] = [0.95, 0.75, 0.78]  # 매끈한 분홍 배경
    filled = plain.copy()
    filled[hole] = [0.6, 0.65, 0.55]  # LaMa가 회녹색 기둥으로 채움
    filled[90:100, 95:105] = 1.0  # 흰 번짐
    fixed = image_edits.match_surroundings(filled, plain, hole)
    assert np.abs(fixed[hole] - [0.95, 0.75, 0.78]).max() < 0.02  # 번짐까지 둘레 색으로
    assert np.array_equal(fixed[~hole], filled[~hole])

    marble = np.clip(plain + rng.normal(0, 0.05, plain.shape), 0, 1).astype(np.float32)  # 무늬 있는 배경
    filled = marble.copy()
    filled[hole] = [0.6, 0.65, 0.55]
    filled[hole] += rng.normal(0, 0.05, (hole.sum(), 3))  # 채운 무늬
    fixed = image_edits.match_surroundings(filled, marble, hole)
    assert np.abs(fixed[hole].mean(axis=0) - marble[~hole].mean(axis=0)).max() < 0.03  # 큰 색은 둘레를 따라감
    assert fixed[hole].std(axis=0).mean() > 0.03  # 무늬는 남음


def test_composition_keeps_edge_cut_product_on_the_edge(ad, monkeypatch):
    from models.generative_ai.photo_retouch import cleanup

    monkeypatch.setattr(cleanup, "inpaint", fake_inpaint)
    stage = ad  # 첫 수정 전이라 광고 폴더가 원본
    for name, fill in (("scene.png", (200, 40, 50)), ("foreground.png", 255)):  # 상품을 사진 아래 끝까지 늘림
        with Image.open(stage / name) as image:
            image = image.copy()
        image.paste(fill, (250, 450, 550, 1000))
        image.save(stage / name)
    result = photo_edit(ad, "image_composition", fake_tools(lama=[], qwen=FakeQwen()), zoom=0.8, position="center")
    x0, y0, x1, y1 = image_edits.bbox(pixels(ad, "foreground.png") > 128)
    assert y1 >= 998 and (x1 - x0) == pytest.approx(240, abs=3)  # 잘린 끝은 화면 아래 끝에 그대로
    assert any("아래 끝" in note for note in result["notes"])
    assert np.allclose(pixels(ad)[998, 400], [200, 40, 50], atol=3)  # 화면 끝 상품 줄은 다시 그리지 않음


def test_calm_streaks_drops_stripes_only_on_smooth_ground():
    covered = np.zeros((200, 200), bool)
    covered[:, 40:160] = True
    hole, inside = ~covered, covered.copy()
    stripes = np.zeros((200, 200, 3), np.float32)
    stripes[:, ::8] = 0.05  # 띠를 따라 길게 이어진 세로 줄
    smooth = np.zeros_like(stripes)
    calmed = image_edits.calm_streaks(stripes, smooth, hole, inside, 200)
    assert np.abs(calmed[:, :40].mean(0)).max() < 0.2 * np.abs(stripes[:, :40].mean(0)).max()
    planks = image_edits.calm_streaks(stripes, stripes, hole, inside, 200)  # 원본도 세로 결(나무판)
    assert np.allclose(planks, stripes, atol=1e-3)


def test_background_keeps_redrawn_rim_when_product_matches(ad, monkeypatch):
    class Rim(FakeQwen):  # 상품을 제자리에 그리되 마스크보다 조금 넓게(그릇 테두리)
        def edit(self, image, prompt, seed, steps, size=None):
            out = super().edit(image, prompt, seed, steps, size)
            k = out.width / 800
            out.paste((200, 40, 50), tuple(round(v * k) for v in (250, 450, 600, 800)))
            return out

    def red_mask(model, image):
        return ((image[..., 0] > 0.6) & (image[..., 2] < 0.4)).astype(np.float32)

    holes = []
    monkeypatch.setattr(mask_module, "product_mask", red_mask)
    photo_edit(ad, "image_background", fake_tools(qwen=Rim(), mask=object(), lama=holes), scene="a sunny beach")
    assert not holes and np.allclose(pixels(ad)[600, 580], [200, 40, 50], atol=3)  # 테두리는 지우지 않음


class ReviewAI:
    def __init__(self, *verdicts):
        self.calls = []
        self.verdicts = list(verdicts)

    def ask(self, name, images, prompt, *, model=None):
        self.calls.append((name, images, prompt))
        result = self.verdicts.pop(0)
        if not isinstance(result, str):
            return json.dumps(result, ensure_ascii=False)
        return json.dumps({"finding": result, "observation": "상품명과 가격을 확인했습니다.",
                           "keep": "사진과 제목", "fix": "판매 정보의 바탕을 조정하세요."}, ensure_ascii=False)


def test_service_preserves_readable_overlap_and_reviews_render_instead_of_threshold(ad, monkeypatch):
    ai = ReviewAI("ready", "ready")
    loads = image_edits.Tools(ai, review=True)
    monkeypatch.setattr(run, "needs_retext", lambda *a: pytest.fail("수치로 서비스의 조판을 바꾸면 안 됩니다."))
    before = load_layout(ad)["texts"]
    result = photo_edit(ad, "image_tone", loads, brightness=1, warmth=0, saturation=0, contrast=0)
    assert current(ad)["texts"] == before and result["version"] == "v1"
    assert [name for name, _, _ in ai.calls] == ["poster_review", "poster_phone"]
    assert len(ai.calls[0][1]) == 3 and not np.array_equal(*ai.calls[0][1][:2])
    assert len(ai.calls[1][1]) == 1 and "6,500" not in ai.calls[1][2]
    assert (ad / "edits" / "v1" / "review.json").is_file()


@pytest.mark.parametrize("verdict", ["hold", {"finding": "ready"}, {"unknown": "ready"}])
def test_service_rejects_bad_or_unverified_edit_before_publish(ad, verdict):
    before = (ad / "ad.png").read_bytes()
    ai = ReviewAI(verdict)
    with pytest.raises(ValueError, match="이전 광고"):
        photo_edit(ad, "text_font", image_edits.Tools(ai, review=True), tone="elegant")
    assert run.load_history(ad) == {"current": run.ORIGINAL, "versions": []}
    assert not (ad / "edits" / "v1").exists()
    assert (ad / "ad.png").read_bytes() == before


def test_service_honours_explicit_price_removal_in_visual_review(ad):
    ai = ReviewAI("ready")
    photo_edit(ad, "text_add_remove", image_edits.Tools(ai, review=True), action="remove",
               role="price", text="", position="")
    assert len(ai.calls) == 1 and "6,500원" not in ai.calls[0][2]
    assert "price" not in router.text_roles(current(ad))


@pytest.mark.parametrize("final", ["ready", "hold"])
def test_service_rechecks_local_repair_against_failed_image_and_keeps_previous_on_regression(ad, monkeypatch, final):
    from models.generative_ai.ad_layers.post_edit import visual_review

    ai = ReviewAI("ready", "price", final, "ready")
    original = current(ad)

    def move(stage, layout, roles):
        assert roles == {"price"}
        line, = text_edits.lines_of(layout["texts"], "price")
        line["y"] -= 12
        return True

    monkeypatch.setattr(visual_review, "_change_ink", lambda *args: False)
    monkeypatch.setattr(visual_review, "_reflow", move)

    def run_edit():
        return photo_edit(ad, "image_tone", image_edits.Tools(ai, review=True),
                          brightness=1, warmth=0, saturation=0, contrast=0)

    if final == "ready":
        response = run_edit()
        assert "글자 배치" in response["notes"][-1]
        assert headline_lines(current(ad)) == headline_lines(original)
        assert len(ai.calls) == 4
    else:
        with pytest.raises(ValueError, match="이전 광고"):
            run_edit()
        assert not (ad / "edits" / "v1").exists() and current(ad) == original
    assert len(ai.calls[2][1]) == 4 and "previous_issue" in ai.calls[2][2]
    assert np.array_equal(ai.calls[2][1][3], ai.calls[0][1][1])
    assert not np.array_equal(ai.calls[2][1][1], ai.calls[0][1][1])


def test_ink_candidate_uses_subject_palette_and_respects_explicit_owner_colour(ad, monkeypatch):
    from models.generative_ai.ad_layers.post_edit import visual_review
    from models.generative_ai.ad_layers import poster_ad

    layout = current(ad)
    price, = text_edits.lines_of(layout["texts"], "price")
    price["color"] = "#121212"
    prior = headline_lines(layout)
    rendered = []
    monkeypatch.setattr(text_edits, "render_texts", lambda changed, size, folder: rendered.extend(changed))
    text_edits.overrides(layout)["color"]["price"] = "#121212"
    assert not visual_review._change_ink(ad, layout, {"price"})
    text_edits.overrides(layout)["color"].clear()
    assert visual_review._change_ink(ad, layout, {"price"})
    palette = poster_ad._product_palette(run.compose(layout | {"texts": []}, ad), typeset.subject_mask(ad, layout))
    assert rendered == [price] and price["color"] in palette.values()
    assert headline_lines(layout) == prior


def test_die_with_parent_sets_pdeathsig_on_linux(monkeypatch):
    import ctypes
    import os
    import signal

    calls = []

    class FakeLib:
        def prctl(self, option, arg):
            calls.append((option, arg))

    monkeypatch.setattr(run.sys, "platform", "linux")
    monkeypatch.setattr(signal, "SIGKILL", 9, raising=False)
    monkeypatch.setattr(ctypes, "CDLL", lambda name: FakeLib())
    monkeypatch.setattr(os, "getppid", lambda: 1234)
    run.die_with_parent()
    assert calls == [(1, 9)]

    monkeypatch.setattr(os, "getppid", lambda: 1)
    with pytest.raises(SystemExit) as exited:
        run.die_with_parent()
    assert exited.value.code == 1


def test_commercial_request_cannot_silently_become_font_swap(poster):
    ai = FakeAI({"post_edit_select": {"steps": [
        {"part": 0, "branch": "text_font", "arguments": {"tone": "handwritten"}}]}})
    plan = router.plan_parts(ai, router.Retriever(token_embed), poster, [{"text": "텍스트를 실제 광고 포스터처럼 바꿔줘."}])
    assert not plan["steps"]
    assert [c["branch"] for c in plan["clarify"][0]["choices"]] == ["text_lettering"]
