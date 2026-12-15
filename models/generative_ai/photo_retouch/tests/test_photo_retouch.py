"""그래픽 카드와 모델 없이 도는 확인: 보정 값 적용, 업종 규칙, 기본 자동 보정, 충실도 검사."""

import numpy as np

from models.generative_ai.photo_retouch.adjustments import apply, apply_regions, clamp_params, luminance
from models.generative_ai.photo_retouch.auto_params import measure
from models.generative_ai.photo_retouch.fidelity import check
from models.generative_ai.photo_retouch.settings import category_rules, load_categories, load_settings

SETTINGS = load_settings()
OPS = SETTINGS["ops"]


def photo(seed=0, size=(64, 96)):
    rng = np.random.default_rng(seed)
    base = np.linspace(0.1, 0.9, size[1], dtype=np.float32)[None, :, None] * np.ones((size[0], 1, 3), np.float32)
    return np.clip(base * np.array([0.9, 0.8, 0.7], np.float32) + rng.normal(0, 0.03, (*size, 3)).astype(np.float32), 0, 1)


def test_empty_params_keep_photo():
    image = photo()
    assert np.abs(apply(image, {}, OPS) - image).max() < 1e-3


def test_each_param_moves_the_right_way():
    image = photo()
    assert luminance(apply(image, {"exposure_ev": 0.5}, OPS)).mean() > luminance(image).mean()
    warm = apply(image, {"temperature": 0.5}, OPS)
    assert warm[..., 0].mean() / warm[..., 2].mean() > image[..., 0].mean() / image[..., 2].mean()
    flat = apply(image, {"saturation": -1}, OPS)
    assert np.ptp(flat, axis=-1).mean() < np.ptp(image, axis=-1).mean()


def test_regions_follow_mask():
    image = photo()
    mask = np.zeros(image.shape[:2], np.float32)
    mask[:, :48] = 1
    out = apply_regions(image, {"product": {"exposure_ev": 0.5}}, mask, OPS)
    assert np.abs(out[:, :48] - image[:, :48]).mean() > 0.02
    assert np.abs(out[:, 60:] - image[:, 60:]).max() < 1e-3


def test_clamp_and_category_bounds():
    rule = category_rules("product")
    assert rule["bounds"]["temperature"] == [-0.3, 0.3]
    assert rule["fidelity"]["max_mean_delta_e"] < SETTINGS["fidelity"]["max_mean_delta_e"]
    assert clamp_params({"temperature": 2, "made_up": 1, "contrast": float("nan")}, rule["bounds"]) == {"temperature": 0.3}
    for name in load_categories():
        assert category_rules(name)["hint"]


def test_measure_finds_blue_cast():
    image = np.clip(photo() * np.array([0.8, 0.95, 1.2], np.float32), 0, 1)
    found = measure(image, SETTINGS["auto"], OPS, category_rules("product")["bounds"])
    assert found["white_balance"]["params"]["temperature"] > 0 and "blue" in found["white_balance"]["finding"]


def test_candidates_apply_only_approved_fixes_plus_look():
    from models.generative_ai.photo_retouch.retouch import make_plan

    found = {"exposure": {"params": {"exposure_ev": 0.4}, "reason": "어두움", "finding": ""},
             "white_balance": {"params": {"temperature": -0.2}, "reason": "노람", "finding": ""}}
    rule = category_rules("food")
    plan = make_plan(found, ["exposure"], rule, {"saturation": -0.15}, "배경 산만", look=True)
    assert plan["plan"]["global"] == {"exposure_ev": 0.4} | rule["look"]
    assert plan["plan"]["background"] == {"saturation": -0.15} and plan["reasons"]["background"]["saturation"] == "배경 산만"
    product_rule = category_rules("product")
    assert make_plan(found, [], product_rule, None, "", look=True)["plan"] == {"global": product_rule["look"]}
    assert make_plan(found, [], product_rule, None, "", look=False)["plan"] == {"global": {}}


def test_fidelity_passes_tone_change_but_catches_drawn_content():
    image = photo()
    rule = category_rules("product")["fidelity"]
    assert check(image, apply(image, {"exposure_ev": 0.1}, OPS), None, rule)["ok"]
    drawn = image.copy()
    drawn[10:40, 20:60] = [0.9, 0.1, 0.1]
    result = check(image, drawn, None, rule)
    assert not result["ok"] and result["problems"]


def test_ai_answer_is_cleaned():
    from models.generative_ai.photo_retouch.interpret import clean_review, parse_json

    answer = 'sure ```json\n{"fix": {"exposure": "어두움", "made_up": "x"}, "keep": {"exposure": "중복", "white_balance": "조명"},' \
             ' "calm_background": " 산만 ", "distractions": [{"label": "컵", "box": [100, 100, 200, 250]}, {"label": "깨짐", "box": [5, 5]}]}\n```'
    review = clean_review(parse_json(answer), {"exposure": {}, "white_balance": {}})
    assert review["fix"] == {"exposure": "어두움"} and review["keep"] == {"white_balance": "조명"}
    assert review["calm_background"] == "산만" and [d["label"] for d in review["distractions"]] == ["컵"]
    assert parse_json("no json") == {} and clean_review({}, {"exposure": {}})["fix"] == {}


def test_cleanup_box_and_light_gradient():
    from models.generative_ai.photo_retouch.cleanup import box_pixels
    from models.generative_ai.photo_retouch.studio_light import light_gradient, size_for

    assert box_pixels([0, 0, 500, 500], 200, 100, 0) == (0, 0, 100, 50)
    assert box_pixels([900, 900, 1000, 1000], 200, 100, 1.0) == (160, 70, 200, 100)
    left = light_gradient("left", 8, 4)
    assert left[0, 0, 0] == 1 and left[0, -1, 0] == 0 and light_gradient("none", 8, 4) is None
    assert light_gradient("bottom", 8, 4)[-1, 0, 0] == 1
    assert size_for(2000, 1344, 768) == (768, 512)


def test_explain_mentions_changes():
    from models.generative_ai.photo_retouch.__main__ import explain

    report = {"category_label": "음식", "subject": "도미", "chosen": "corrected_x1", "chosen_reason": "자연스러움",
              "params": {"global": {"exposure_ev": 0.3}}, "reasons": {"global": {"exposure_ev": "어두워서 밝혔습니다"}},
              "candidates": [{"name": "corrected_x1", "fidelity": {"ok": True, "delta_e": 3.0, "structure": 0.99, "problems": []}}]}
    text = explain(report)
    assert "밝기 +0.30: 어두워서 밝혔습니다" in text and "통과" in text


def test_saturated_color_is_not_clipping():
    orange = np.zeros((32, 32, 3), np.float32) + np.array([0.9, 0.5, 0.2], np.float32)
    deeper = np.zeros_like(orange) + np.array([0.9, 0.45, 0.0], np.float32)
    assert check(orange, deeper, None, SETTINGS["fidelity"])["new_clipping"] == 0


def test_only_lost_detail_counts_as_clipping():
    rule = SETTINGS["fidelity"]
    sparkle = np.full((10, 10, 3), 0.97, np.float32)
    assert check(sparkle, np.ones_like(sparkle), None, rule)["new_clipping"] == 0
    gray = np.full((10, 10, 3), 0.5, np.float32)
    assert check(gray, np.ones_like(gray), None, rule)["new_clipping"] == 1
    assert check(gray, np.zeros_like(gray), None, rule)["new_clipping"] == 1


def test_bright_background_limits_brightening_and_counts_as_clipping():
    image = np.full((40, 40, 3), 0.97, np.float32)  # 거의 하얀 하늘
    image[10:30, 10:30] = 0.15                       # 진한 색 상품
    mask = np.zeros((40, 40), np.float32)
    mask[10:30, 10:30] = 1
    found = measure(image, SETTINGS["auto"], OPS, category_rules("product")["bounds"], mask)
    assert found.get("exposure", {}).get("params", {}).get("exposure_ev", 0) < SETTINGS["auto"]["min_ev"] + 0.05
    sky = np.full((40, 40, 3), 0.8, np.float32)
    blown = sky.copy()
    blown[:20] = 1.0
    assert not check(sky, blown, mask, SETTINGS["fidelity"])["ok"]  # 상품 밖 하늘이 날아가도 탈락


def test_pale_blue_sky_outside_product_is_not_a_color_cast():
    image = np.zeros((40, 40, 3), np.float32) + np.array([0.85, 0.9, 0.95], np.float32)  # 옅은 하늘
    image[10:30, 10:30] = [0.3, 0.4, 0.2]                                                 # 초록 생선
    mask = np.zeros((40, 40), np.float32)
    mask[10:30, 10:30] = 1
    assert "white_balance" not in measure(image, SETTINGS["auto"], OPS, category_rules("product")["bounds"], mask)
    assert "white_balance" in measure(image, SETTINGS["auto"], OPS, category_rules("store")["bounds"])


def test_measure_catches_moderate_cast_chroma_and_muted_vibrance():
    # chroma ~ 0.18 (기존 0.12에서는 놓치던 색 치우침)도 무채색 후보에 포함되어 교정
    warm_gray = np.full((48, 48, 3), [0.70, 0.66, 0.57], np.float32)  # chroma = (0.70-0.57)/0.70 = 0.186
    found = measure(warm_gray, SETTINGS["auto"], OPS, category_rules("food")["bounds"])
    assert "white_balance" in found and found["white_balance"]["params"]["temperature"] < 0
    assert "vibrance" in found and found["vibrance"]["params"]["vibrance"] > 0

    # 완전 흑백 무채색 상품에는 vibrance를 추가하지 않음
    achromatic = np.full((48, 48, 3), 0.5, np.float32)
    found_gray = measure(achromatic, SETTINGS["auto"], OPS, category_rules("product")["bounds"])
    assert "vibrance" not in found_gray


def test_food_look_does_not_cancel_opposite_white_balance():
    from models.generative_ai.photo_retouch.retouch import make_plan

    rule = category_rules("food")
    found_yellow = {"white_balance": {"params": {"temperature": -0.12}, "reason": "노란 빛 교정", "finding": ""}}
    plan_yellow = make_plan(found_yellow, ["white_balance"], rule, None, "", look=True)
    assert plan_yellow["plan"]["global"]["temperature"] == -0.12
    assert plan_yellow["reasons"]["global"]["temperature"] == "노란 빛 교정"
    assert plan_yellow["plan"]["global"]["vibrance"] == rule["look"]["vibrance"]

    found_blue = {"white_balance": {"params": {"temperature": 0.10}, "reason": "푸른 빛 교정", "finding": ""}}
    plan_blue = make_plan(found_blue, ["white_balance"], rule, None, "", look=True)
    assert np.isclose(plan_blue["plan"]["global"]["temperature"], 0.10 + rule["look"]["temperature"])


def test_headroom_limited_exposure_compensates_with_shadows():
    image = np.full((40, 40, 3), 0.97, np.float32)
    image[10:30, 10:30] = 0.15
    mask = np.zeros((40, 40), np.float32)
    mask[10:30, 10:30] = 1.0
    found = measure(image, SETTINGS["auto"], OPS, category_rules("product")["bounds"], mask)
    assert "shadows" in found and found["shadows"]["params"]["shadows"] >= 0.3


def test_shadow_lift_curve_lifts_deep_shadows_and_fixes_black_endpoint():
    black = np.zeros((4, 4, 3), np.float32)
    assert np.allclose(apply(black, {"shadows": 0.5}, OPS), 0.0)
    dark = np.full((8, 8, 3), 0.05, np.float32)
    lifted = apply(dark, {"shadows": 0.3}, OPS)
    assert float(lifted.mean() - dark.mean()) >= 0.025


def test_build_candidates_includes_strong_150_and_clamps_to_bounds():
    from models.generative_ai.photo_retouch.retouch import build_candidates

    image = photo()
    rule = category_rules("food")
    found = {"white_balance": {"params": {"temperature": 0.32}, "reason": "푸름", "finding": ""}}
    candidates = build_candidates(image, found, None, rule, None, SETTINGS)
    names = [c["name"] for c in candidates]
    assert names == ["corrected_x1", "corrected_x1.5", "corrected_x0.7"]
    x15 = candidates[1]["plan"]["global"]
    assert x15["temperature"] <= rule["bounds"]["temperature"][1]
    assert x15["vibrance"] <= rule["bounds"]["vibrance"][1]
