"""판독 불일치, 의도적인 겹침, 실제 바탕 보존을 포함한 여백 조판 검증."""

import json

import numpy as np
import pytest
from PIL import Image

from models.generative_ai.ad_layers import poster_depth, poster_layout, poster_reframe


def _render(plate, items):
    image = Image.new("RGBA", plate.size)
    masks = []
    for item in items:
        area = tuple(round(x * size) for x, size in zip(item["box"], plate.size * 2))
        ink = Image.new("1", plate.size)
        ink.paste(1, area)
        masks.append(np.asarray(ink))
        image.paste("black" if item.get("badge") == "pill" else "red", area)
    return image, masks


def _example(edge="bottom", tight=False):
    plate = Image.new("RGB", (300, 300), "white")
    title = Image.new("RGBA", plate.size)
    mask = Image.new("1", plate.size)

    def box(a, b, c, d):
        if edge in ("top", "left"):
            b, d = plate.height - d, plate.height - b
        return (b, a, d, c) if edge in ("left", "right") else (a, b, c, d)

    mask.paste(1, box(80, 150, 215, 258))
    plate.paste("green", (0, 0, *plate.size), mask)
    plate.paste("blue", box(120, 210, 186, 223))
    title.paste("brown", box(32, 6 if tight else 80, 259, 146))
    info = {"placed_xyxy": list(title.getbbox()), "scale": 0.9}
    boxes = [
        {"role": "product", "text": "한 상자", "box": [v / 300 for v in box(20, 274, 122, 294)], "badge": "pill"},
        {"role": "price", "text": "1,500원", "box": [v / 300 for v in box(155, 266, 243, 291)]},
    ]
    return plate, title, np.asarray(mask).copy(), info, boxes, _render(plate, boxes)[1], ("product", "price")


@pytest.mark.parametrize("side", ["bottom", "top", "left", "right"])
def test_opposite_space_moves_type_and_photo_without_resampling_or_changing_input(side):
    args = _example(side)
    plate, title, subject, placement, boxes, *_ = args
    before = json.dumps([boxes, placement])
    scene, moved, mask, info, report, labels = poster_reframe.distribute(*args, render=_render)
    assert before == json.dumps([boxes, placement])
    assert report["edge"] == side and tuple(report["new_bounds"]) == Image.fromarray(mask).getbbox()
    assert np.array_equal(np.asarray(scene)[mask], np.asarray(plate)[subject])
    assert moved.crop(moved.getbbox()).tobytes() == title.crop(title.getbbox()).tobytes()
    assert info["placed_xyxy"] == list(moved.getbbox())
    axis = 0 if side in ("left", "right") else 1
    centers = [(b["box"][axis] + b["box"][axis+2]) / 2 for b in labels]
    assert abs(centers[0] - centers[1]) <= 1 / 300
    assert poster_depth.share_margin(moved, mask, dict(info, depth_behind_applied=True), side) is None
    cleared, change = poster_depth.share_margin(moved, mask, info, side)
    assert change["placed_xyxy"] == list(cleared.getbbox()) != info["placed_xyxy"]


def test_tight_frame_preserves_scale_ratio_and_never_exposes_a_cropped_subject():
    args = _example(tight=True)
    scene, _, mask, info, report, labels = poster_reframe.distribute(*args, render=_render, plain=True)
    assert labels[0]["badge"] == "none" and args[4][0]["badge"] == "pill"
    assert 0 < report["scale"] < 1
    assert info["scale"] == pytest.approx(args[3]["scale"] * report["scale"])
    assert list(Image.fromarray(mask).getbbox()) == report["new_bounds"]
    args[2][:, 0] = True
    assert poster_reframe.distribute(*args, render=_render) is None
    args[2][:] = False
    assert poster_reframe.distribute(*args, render=_render) is None


def test_separate_labels_stay_separate():
    args = _example()
    args[4][0]["box"] = [0.1, 0.01, 0.4, 0.08]
    assert poster_reframe.distribute(*args, render=_render) is None


@pytest.mark.parametrize("verdict", ["ready", "support", "malformed", "misread"])
def test_spacing_selection_requires_readable_copy_and_an_independent_choice(tmp_path, monkeypatch, verdict):
    args = _example()
    previous = args[0].copy()

    def vote(ai, views, rule, fixed):
        assert fixed is None  # 촬영 구도까지 서로 다른 경우 공통 바탕이 없습니다.
        if verdict == "malformed":
            return None
        red = [np.count_nonzero((np.asarray(v)[:, :, :3] == (255, 0, 0)).all(axis=2)) for v in views]
        return {"finding": "ready" if verdict == "misread" else verdict, "pick": int(np.argmax(red)) + 1,
                "reason": "상품명과 가격이 잘 읽힌다.", "product_reading": "한상자",
                "price_reading": "1,800원" if verdict == "misread" else "1,500원"}

    monkeypatch.setattr(poster_layout, "_read_choice", vote)
    option, record = poster_reframe.choose_spacing(None, *args, {}, {}, previous, tmp_path, 1, render=_render,
                                                  ink=lambda im, labels, palette: labels)
    assert (tmp_path / record["files"]["base"]).is_file()
    if verdict == "ready":
        assert record["pick"] in ("open", "plain")
        assert option[5][0]["badge"] == "none"
        assert option[6].tobytes() == _render(option[0], option[5])[0].tobytes()
    else:
        assert record["pick"] == "base" and option is None
