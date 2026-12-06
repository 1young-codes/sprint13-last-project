"""그래픽 카드 없이 인스타그램 비율 맞추기의 틀 계산을 검증합니다."""

from pathlib import Path

import numpy as np
import pytest

from models.generative_ai.usage_examples.insta_ratio import extends, fill_canvas, frame, product_box, warnings
from models.generative_ai.usage_examples.settings import load_settings

RULE = load_settings()["framing"]
RATIOS = load_settings()["ratios"]


def keeps_rule(box, framed):
    """제품이 틀 안에 있고, 위쪽 문구 자리를 침범하지 않는지."""
    left, top, right, bottom = box
    x, y, w, h = framed
    return x <= left and right <= x + w and bottom <= y + h and top >= y + RULE["copy_height"] * h - 1e-6


def test_ratio_table_matches_nearest_sdxl_size():
    sdxl = [(1024, 1024), (1152, 896), (896, 1152), (1216, 832), (832, 1216), (1344, 768), (768, 1344),
            (1536, 640), (640, 1536)]
    assert list(RATIOS) == ["1:1", "4:5", "3:4", "1.91:1", "9:16"]
    for ratio in RATIOS.values():
        w, h = ratio["post"]
        assert w == 1080
        nearest = min(sdxl, key=lambda s: abs(s[0] / s[1] - w / h))
        assert tuple(ratio["sdxl"]) == nearest


@pytest.mark.parametrize("name", list(RATIOS))
def test_small_product_is_cropped_inside_photo(name):
    size = tuple(RATIOS[name]["sdxl"])
    w, h = size
    box = (w * 0.4, h * 0.55, w * 0.6, h * 0.75)  # 아래쪽 가운데의 작은 제품
    ratio = RATIOS[name]["post"][0] / RATIOS[name]["post"][1]
    framed = frame(size, box, ratio, RULE)
    assert not extends(size, framed)
    assert framed[2] / framed[3] == pytest.approx(ratio)
    assert keeps_rule(box, framed)


def test_large_product_extends_only_where_needed():
    size = (896, 1152)
    box = (100, 200, 796, 1100)  # 사진을 거의 채운 제품
    framed = frame(size, box, 0.8, RULE)
    x, y, w, h = framed
    assert extends(size, framed)
    assert keeps_rule(box, framed)
    assert y < 0  # 위쪽 문구 자리를 만들려고 위로 늘림
    assert w <= size[0] / RULE["max_share"] + 1


def test_product_near_top_moves_frame_up():
    size = (1024, 1024)
    box = (400, 20, 600, 300)
    framed = frame(size, box, 1.0, RULE)
    assert framed[1] < 0 and keeps_rule(box, framed)


def test_no_product_is_center_crop_with_warning():
    framed = frame((1344, 768), None, 1080 / 1350, RULE)
    assert framed[2] / framed[3] == pytest.approx(0.8)
    assert framed[0] == pytest.approx((1344 - framed[2]) / 2)
    assert warnings((1344, 768), None, framed, RULE)


def test_product_box_from_mask():
    mask = np.zeros((10, 20), np.float32)
    assert product_box(mask, 0.5) is None
    mask[2:5, 3:9] = 0.9
    assert product_box(mask, 0.5) == (3, 2, 9, 5)


def test_fill_canvas_is_multiple_of_16_and_capped():
    size = (896, 1152)
    framed = frame(size, (100, 200, 796, 1100), 0.8, RULE)
    canvas, photo, (left, top, width, height) = fill_canvas(size, framed, RULE["fill_area"])
    assert canvas[0] % 16 == 0 and canvas[1] % 16 == 0
    assert canvas[0] * canvas[1] <= RULE["fill_area"] * 1.05
    assert width <= canvas[0] and height <= canvas[1]
    assert width / height == pytest.approx(0.8, abs=0.005)
    assert top > 0  # 늘린 위쪽 아래에 사진이 놓임
    assert photo[0] / photo[1] == pytest.approx(size[0] / size[1], abs=0.005)


def test_warnings_for_cut_product_and_large_fill():
    size = (896, 1152)
    box = (0, 200, 896, 1152)  # 양옆과 아래가 잘린 제품
    framed = frame(size, box, 0.8, RULE)
    notes = warnings(size, box, framed, RULE)
    assert any("잘려" in note for note in notes)
    assert any("새로 그린" in note for note in notes)
    small = (400, 700, 500, 900)
    assert warnings(size, small, frame(size, small, 0.8, RULE), RULE) == []


def test_review_page_lists_each_ratio_with_poster_and_warnings(tmp_path):
    import json

    from PIL import Image

    from models.generative_ai.usage_examples.insta_ratio_page import build

    photos, results = tmp_path / "photos", tmp_path / "results"
    photos.mkdir()
    Image.new("RGB", (30, 40)).save(photos / "cake.jpg")
    for ratio, poster in (("4x5", True), ("1x1", False)):
        folder = results / "cake" / ratio
        (folder / "poster" / "final").mkdir(parents=True)
        for file in ("generated.png", "final.png", *(["poster/final/ad.png"] if poster else [])):
            Image.new("RGB", (20, 25)).save(folder / file)
        info = {"sdxl": [896, 1152], "post": [1080, 1350], "extended": poster, "warnings": ["확인"] if poster else []}
        (folder / "result.json").write_text(json.dumps(info), encoding="utf-8")
    page = build(results, photos, tmp_path / "page").read_text(encoding="utf-8")
    assert 'name="cake|4:5"' in page and 'name="cake|1:1"' in page
    assert "cake_4x5_poster.jpg" in page and "cake_1x1_poster.jpg" not in page
    assert "⚠ 확인" in page and "가장자리를 늘려 그림" in page


def test_framing_hint_fills_prompt_from_settings():
    from models.generative_ai.usage_examples.insta_ratio import framing_hint
    from models.generative_ai.usage_examples.settings import read_toml

    hint = framing_hint([1080, 1350], RULE)
    assert hint == {"orientation": "portrait", "share": round(RULE["max_share"] * 100),
                    "bottom": round(RULE["bottom_y"] * 100), "copy": round(RULE["copy_height"] * 100)}
    assert framing_hint([1080, 566], RULE)["orientation"] == "landscape"
    assert framing_hint([1080, 1080], RULE)["orientation"] == "square"
    text = read_toml("prompts.toml")["plan"]["framing_hint"].format(**hint)
    assert f"top {hint['copy']}%" in text and f"{hint['share']}% of the picture width" in text


def test_poster_command_keeps_the_ratio_and_uses_absolute_paths(tmp_path, monkeypatch):
    from models.generative_ai.usage_examples import insta_ratio

    monkeypatch.chdir(tmp_path)
    command = insta_ratio.poster_command(tmp_path.relative_to(tmp_path) / "out", tmp_path.relative_to(tmp_path) / "f.json",
                                         [1080, 1350])
    assert command[1:3] == ["-m", "models.generative_ai.ad_layers.studio"]
    assert command[-2:] == ["--canvas", "1080x1350"]
    assert all(Path(part).is_absolute() for part in command[3:6])
