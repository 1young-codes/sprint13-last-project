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
