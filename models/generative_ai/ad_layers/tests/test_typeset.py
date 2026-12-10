import pytest
import json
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


def test_every_line_stays_readable_in_one_ink_over_a_dark_to_light_column():
    # 오른쪽 빈 기둥이 위는 어둡고 아래는 밝습니다(버블티 사진처럼). 어떤 줄도 묶음 색과 대비가 낮으면 안 됩니다.
    height, width = 1000, 800
    ramp = np.interp(np.arange(height), [0, 150, 330, height], [30, 30, 225, 225])
    base = Image.fromarray(np.repeat(ramp[:, None, None], width, 1).repeat(3, 2).astype(np.uint8))
    subject = np.zeros((height, width), bool)
    subject[60:960, 40:380] = True
    copy = {"lead": "쫀득한 펄과", "punch": "밀크티 한 잔", "product_name": "타피오카 밀크티", "price": "5,500원"}
    texts, _ = typeset.typeset(base, subject, copy, "elegant")
    pixels = np.asarray(base)
    for t in texts:
        if t["role"] == "price":
            continue  # 가격은 상품 색에서 따로 고른 강조색
        rgb = np.array([int(v) for v in t["color"][5:-1].split(",")[:3]], np.float32)
        pad = t["pad"]
        under = typeset.relative_luminance(
            pixels[t["y"] + pad:t["y"] + t["h"] - pad, t["x"] + pad:t["x"] + t["w"] - pad].reshape(-1, 3).astype(np.float32))
        assert np.median(typeset.contrast(typeset.relative_luminance(rgb), under)) >= 3, t["role"]


def test_low_top_band_puts_the_offer_beside_the_headline():
    # 상품이 화면 대부분을 채우고 위쪽에 낮은 띠만 비어 있으면(버거 사진처럼), 판매 정보는 같은 띠의 반대쪽 끝에 놓습니다.
    base = Image.new("RGB", (1000, 1000), (235, 232, 228))
    subject = np.zeros((1000, 1000), bool)
    subject[210:1000, 90:910] = True
    copy = {"lead": "", "punch": "두툼한 한입", "product_name": "더블 치즈버거", "price": "9,800원"}
    texts, chosen = typeset.typeset(base, subject, copy, "bold")
    roles = {t["role"]: t for t in texts}
    assert chosen["anchor"] == "top" and chosen["info"] == "edge"
    head, name = roles["headline_1"], roles["product_name"]
    assert name["x"] > head["x"] + head["w"] - head["pad"]  # 제목 오른쪽
    assert name["y"] + name["h"] <= 210 and abs((name["y"] + name["h"]) - (head["y"] + head["h"])) < head["h"]


def test_type_space_plans_a_reference_sized_headline_within_a_band_limit():
    # 목표 광고처럼 제목 한 줄이 폭의 약 70%를 채우게 계획하되, 위·아래 글자 띠는 화면 높이의 35%를 넘지 않습니다.
    # 긴 제목도 앞 단어를 작은 도입 문구로 떼면 나머지를 크게 놓을 수 있으므로 그만큼 띠를 잡습니다.
    short = typeset.type_space("든든하게", "더블 치즈버거", "9,800원", (1024, 1024))
    long = typeset.type_space("반찬 곁들인 한식 한 끼", "돌솥비빔밥", "11,000원", (1024, 1024))
    assert short["headline_size"] >= 12 and long["headline_size"] >= 12
    assert long["band"]["lines"] == ["한식 한 끼"]
    assert short["band"]["height"] <= 36 and long["band"]["height"] <= 36


def test_small_info_type_leaves_the_headline_ink_when_it_reads_below_small_text_contrast():
    # 중간 밝기 나무 위: 어두운 제목 색은 대비 3~4.5라 작은 글자에는 모자라므로 더 잘 읽히는 흰색을 고릅니다.
    import numpy as np
    base = np.full((40, 40, 3), (140, 105, 70), np.uint8)  # 흰색 4.6, 어두운 색 3.6
    inks = {"light": (250, 246, 240), "dark": (32, 20, 12)}
    assert typeset.ink(base, (0, 0, 40, 40), inks)[0] == "light"
    assert typeset.ink(base, (0, 0, 40, 40), inks, prefer="dark")[0] == "light"



def test_headline_breaks_only_where_the_art_director_chose(monkeypatch):
    # "은은한 우디 / 향의 저녁"처럼 꾸밈말을 가르지 않도록, 고른 줄바꿈(또는 한 줄)만 씁니다.
    monkeypatch.setattr(typeset, "measure", fake_measure)
    base = Image.new("RGB", (1000, 1000), (40, 30, 25))
    subject = np.zeros((1000, 1000), bool)
    subject[600:1000, 100:900] = True
    copy = {"lead": "", "punch": "은은한 우디 향의 저녁", "product_name": "향초", "price": "18,000원"}
    _, free = typeset.typeset(base, subject, copy, "elegant")
    _, chosen = typeset.typeset(base, subject, copy | {"break_after": 3}, "elegant")
    assert free["lines"] == ["은은한 우디", "향의 저녁"]
    assert chosen["lines"] in (["은은한 우디 향의", "저녁"], ["은은한 우디 향의 저녁"])


class ToneAI:
    def __init__(self, answer):
        self.answer = answer

    def ask(self, step, images, request, *, model):
        return json.dumps(self.answer, ensure_ascii=False)


def test_tone_choice_keeps_only_a_valid_break():
    base = Image.new("RGB", (40, 40))
    answer = {"tone": "elegant", "lead": "", "punch": "은은한 우디 향의 저녁", "reason": "."}
    assert typeset.choose_tone(ToneAI(answer | {"break_after": 1}), base, "은은한 우디 향의 저녁", "향초")["break_after"] == 1
    assert typeset.choose_tone(ToneAI(answer | {"break_after": 4}), base, "은은한 우디 향의 저녁", "향초")["break_after"] is None


def test_headline_room_shrinks_when_the_product_fills_the_frame(monkeypatch):
    # 치킨 13차처럼 상품이 위 25%까지 올라오면 제목이 작아집니다. 사진 단계는 이 값으로 다시 찍을지 정합니다.
    monkeypatch.setattr(typeset, "measure", fake_measure)
    base = Image.new("RGB", (1000, 1000), (40, 30, 25))
    planned, grown = np.zeros((1000, 1000), bool), np.zeros((1000, 1000), bool)
    planned[370:850, 170:830] = True
    grown[250:850, 210:800] = True
    roomy = typeset.headline_room(base, planned, "양념 듬뿍 치킨", "양념치킨", "21,000원")
    tight = typeset.headline_room(base, grown, "양념 듬뿍 치킨", "양념치킨", "21,000원")
    assert tight[1] < roomy[1]


def test_a_lead_that_shrinks_the_headline_below_the_bar_joins_the_headline(tmp_path, monkeypatch):
    # 치킨 13차: "달콤매콤"을 작은 도입 문구로 떼자 제목이 8.1%였고, 한 제목으로 올리면 기준을 넘습니다.
    monkeypatch.setattr(typeset, "measure", fake_measure)
    monkeypatch.setattr(typeset, "render_texts", lambda texts, size, folder: None)
    Image.new("RGB", (1000, 1000), (40, 30, 25)).save(tmp_path / "scene.png")
    mask = np.zeros((1000, 1000), np.uint8)
    mask[250:850, 210:800] = 255
    Image.fromarray(mask).save(tmp_path / "foreground.png")
    layout = {"size": [1000, 1000], "background": {"file": "scene.png"}, "texts": [],
              "artwork": {"file": "scene.png", "x": 0, "y": 0, "w": 1000, "h": 1000},
              "fields": {"headline": "달콤매콤 양념 듬뿍", "product_name": "양념치킨", "price_krw": 21000}}
    choice = {"tone": "bold", "lead": "달콤매콤", "punch": "양념 듬뿍"}
    copy = {"lead": "달콤매콤", "punch": "양념 듬뿍", "product_name": "양념치킨", "price": "21,000원"}
    _, with_lead = typeset.typeset(Image.new("RGB", (1000, 1000), (40, 30, 25)), mask > 0, copy, "bold")
    assert with_lead["headline_px"] < 110  # 도입 문구를 떼면 기준(11%)보다 작습니다
    result = typeset.apply_typeset(layout, tmp_path, choice=choice)["typeset"]
    assert result["lead"] == "" and result["lines"] in (["달콤매콤", "양념 듬뿍"], ["달콤매콤 양념 듬뿍"])
    assert result["headline_px"] > with_lead["headline_px"]
    kept = typeset.apply_typeset(layout, tmp_path, choice=choice, keep_lead=True)["typeset"]
    assert kept["lead"] == "달콤매콤" and kept["headline_px"] == with_lead["headline_px"]  # 후수정은 구성을 지킵니다


def test_a_lead_with_no_room_to_stack_joins_the_headline(tmp_path, monkeypatch):
    # 치킨 16차: 그릇 위 빈 띠가 낮아 도입 문구와 제목을 두 단으로 쌓을 수 없었고 광고 전체가 실패했습니다.
    monkeypatch.setattr(typeset, "measure", fake_measure)
    monkeypatch.setattr(typeset, "render_texts", lambda texts, size, folder: None)
    Image.new("RGB", (1000, 1000), (40, 30, 25)).save(tmp_path / "scene.png")
    mask = np.zeros((1000, 1000), np.uint8)
    mask[200:820, 60:940] = 255  # 위쪽 빈 띠가 낮아 두 단으로는 못 쌓습니다
    Image.fromarray(mask).save(tmp_path / "foreground.png")
    layout = {"size": [1000, 1000], "background": {"file": "scene.png"}, "texts": [],
              "artwork": {"file": "scene.png", "x": 0, "y": 0, "w": 1000, "h": 1000},
              "fields": {"headline": "주말 저녁, 달콤매콤하게", "product_name": "양념치킨", "price_krw": 21000}}
    choice = {"tone": "bold", "lead": "주말 저녁,", "punch": "달콤매콤하게"}
    copy = {"lead": "주말 저녁,", "punch": "달콤매콤하게", "product_name": "양념치킨", "price": "21,000원"}
    with pytest.raises(ValueError):
        typeset.typeset(Image.new("RGB", (1000, 1000), (40, 30, 25)), mask > 0, copy, "bold")
    result = typeset.apply_typeset(layout, tmp_path, choice=choice)["typeset"]
    assert result["lead"] == "" and result["punch"] == "주말 저녁, 달콤매콤하게"


def test_a_small_edge_speck_does_not_block_but_a_long_boundary_does():
    # 향초 16차: 소파 쿠션 윤곽 한 점이 오른쪽 위 빈 자리를 통째로 막았습니다. 색면 경계 같은 긴 선은 계속 막습니다.
    pixels = np.full((1000, 1000, 3), 60, np.uint8)
    pixels[90:100, 700:710] = 140  # 결은 약하지만 밝기가 확 바뀌는 작은 점
    pixels[600:, :] = 200  # 사진과 색면의 긴 경계
    rule = typeset.load_settings()["type"]
    blocked, _, cell = typeset.free_grid(Image.fromarray(pixels), np.zeros((1000, 1000), bool), rule)
    assert not blocked[round(95 / cell), round(705 / cell)]
    assert blocked[round(600 / cell), round(500 / cell)]


def test_a_joined_headline_that_fits_nowhere_keeps_the_lead_layout(tmp_path, monkeypatch):
    # 세럼 20차: 도입 문구를 뗀 두 줄 제목은 좁은 기둥에 들어갔지만, 기준에 못 미쳐 합쳐 본 긴 제목이 들어가지 않아
    # 광고 전체가 실패했습니다.
    monkeypatch.setattr(typeset, "measure", fake_measure)
    monkeypatch.setattr(typeset, "render_texts", lambda texts, size, folder: None)
    Image.new("RGB", (1000, 1000), (40, 30, 25)).save(tmp_path / "scene.png")
    mask = np.zeros((1000, 1000), np.uint8)
    mask[:, 0:600] = 255  # 오른쪽에 좁은 기둥만 남습니다
    Image.fromarray(mask).save(tmp_path / "foreground.png")
    layout = {"size": [1000, 1000], "background": {"file": "scene.png"}, "texts": [],
              "artwork": {"file": "scene.png", "x": 0, "y": 0, "w": 1000, "h": 1000},
              "fields": {"headline": "세안 후 가볍게 스며들다", "product_name": "수분 세럼", "price_krw": 32000}}
    choice = {"tone": "bold", "lead": "세안 후", "punch": "가볍게 스며들다"}
    result = typeset.apply_typeset(layout, tmp_path, choice=choice)["typeset"]
    assert result["lead"] == "세안 후" and result["lines"] == ["가볍게", "스며들다"]


def test_a_designed_spot_below_the_target_gives_way_to_a_free_placement(tmp_path, monkeypatch):
    # 치킨 23차: 디자인이 고른 젓가락 왼쪽 자리에서는 제목 폭이 45%에 못 미쳤지만, 접시 위 넓은 띠가 비어 있었습니다.
    monkeypatch.setattr(typeset, "measure", fake_measure)
    monkeypatch.setattr(typeset, "render_texts", lambda texts, size, folder: None)
    Image.new("RGB", (1000, 1000), (40, 30, 25)).save(tmp_path / "scene.png")
    mask = np.full((1000, 1000), 255, np.uint8)
    mask[:300, :] = 0       # 위쪽 넓은 띠
    mask[560:, :500] = 0    # 왼쪽 아래 좁은 자리: 여기서는 제목 폭이 45%에 못 미칩니다
    Image.fromarray(mask).save(tmp_path / "foreground.png")
    layout = {"size": [1000, 1000], "background": {"file": "scene.png"}, "texts": [],
              "artwork": {"file": "scene.png", "x": 0, "y": 0, "w": 1000, "h": 1000},
              "fields": {"headline": "주말 저녁엔 달콤매콤하게", "product_name": "양념치킨", "price_krw": 21000},
              "design": {"boxes": {"headline": [5, 72, 30, 20]}, "styles": {"headline": {"align": "left"}}}}
    choice = {"tone": "bold", "lead": "주말 저녁엔", "punch": "달콤매콤하게"}
    result = typeset.apply_typeset(layout, tmp_path, choice=choice)["typeset"]
    assert result["zone"][1] < 300


def test_a_traced_container_counts_only_where_the_photo_shows_it():
    import numpy as np

    from models.generative_ai.ad_layers.typeset import confirmed_outline

    photo = np.full((200, 200, 3), 20.0)
    photo[40:120, 40:160] = 60.0  # 배경과 다른 어두운 그릇 (60행~)
    found = np.zeros((200, 200), bool)
    found[40:60, 60:140] = True  # 전경 마스크는 그릇 위쪽 음식만 잡음
    traced = np.zeros((200, 200), bool)
    traced[40:180, 40:160] = True  # 윤곽은 그릇 아래 빈 바닥까지 넘침
    kept = confirmed_outline(photo, found, traced)
    assert kept[60:110].any(1).all()
    assert not kept[130:].any()
