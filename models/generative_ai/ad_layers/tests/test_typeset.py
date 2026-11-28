"""서체 체계 확인 (브라우저 없이): 빈 자리에 큰 제목, 상품을 가리지 않는 판매 정보, 고정 비율."""

import numpy as np
from PIL import Image

from models.generative_ai.ad_layers import typeset
from models.generative_ai.ad_layers.layers import load_settings


def fake_measure(texts):
    return [0.95 * len(text.replace(" ", "")) + 0.3 * text.count(" ") for text, *_ in texts]


def test_headline_fills_free_band_and_info_never_covers_product(monkeypatch):
    monkeypatch.setattr(typeset, "measure", fake_measure)
    base = Image.new("RGB", (800, 1000), (40, 30, 25))
    subject = np.zeros((1000, 800), bool)
    subject[420:900, 150:650] = True  # 아래쪽 가운데 상품
    copy = {"lead": "오후 커피와", "punch": "한 조각", "product_name": "딸기 케이크", "price": "6,500원"}
    texts, chosen = typeset.typeset(base, subject, copy, "elegant")
    roles = {t["role"]: t for t in texts}
    rule = load_settings()["type"]

    assert chosen["anchor"] == "top" and chosen["headline_px"] >= rule["headline_min"] * 800
    assert roles["lead"]["max_font_size"] < roles["headline_1"]["max_font_size"] * 0.5
    for t in texts:  # 어떤 글자도 상품 영역과 겹치지 않음
        pad = t["pad"]
        box = subject[t["y"] + pad:t["y"] + t["h"] - pad, t["x"] + pad:t["x"] + t["w"] - pad]
        assert not box.any(), t["role"]
    # 어두운 사진에는 밝은 글자
    assert all(int(t["color"][5:8]) > 200 for t in texts if t["role"].startswith("headline"))


def test_headline_options_never_leave_a_single_syllable_line():
    assert typeset.headline_options("한 조각") == [["한 조각"]]
    assert ["차분한", "루틴"] in typeset.headline_options("차분한 루틴")
