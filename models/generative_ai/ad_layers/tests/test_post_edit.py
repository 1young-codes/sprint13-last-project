import json
import zlib

import numpy as np
import pytest
from PIL import Image

from models.generative_ai.ad_layers.post_edit import router


def token_embed(texts):
    """형태소 해시로 만든 가짜 임베딩. 같은 낱말을 쓰는 글이 가깝습니다."""
    vectors = np.zeros((len(texts), 256), np.float32)
    for row, text in enumerate(texts):
        for token in router.tokens(text) or ["_"]:
            vectors[row, zlib.crc32(token.encode()) % 256] += 1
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


def test_line_break_follows_owner_and_bad_requests_make_no_version(ad):
    edit(ad, "text_break_align", role="headline", first_line="오후 커피와", align="left")
    lines = [line for line in headline_lines(current(ad)) if line["role"] != "lead"]
    assert [line["text"] for line in lines] == ["오후 커피와", "딸기 한 조각"]
    assert len({line["x"] for line in lines}) == 1  # 왼쪽 정렬

    with pytest.raises(ValueError):
        edit(ad, "text_emphasis", phrase="초코", color="#FF0000")
    assert run.load_history(ad)["current"] == "v1" and not (ad / "edits" / "v2").exists()


def test_revert_moves_back_without_deleting(ad):
    edit(ad, "text_rewrite", role="price", text="5,900원", instruction="")
    assert router.text_roles(current(ad))["price"] == "5,900원"
    run.revert(ad, "original")
    assert router.text_roles(current(ad))["price"] == "6,500원" and (ad / "edits" / "v1").is_dir()
