"""사진을 재서 바로잡을 거리를 찾고, 각각의 보정 값을 계산합니다.

값은 여기서만 정합니다. 해석 모델은 이 중 무엇이 진짜 문제인지(일부러 낸 분위기가 아닌지)만 판단합니다.
결과: {이름: {"params": 보정 값, "reason": 한국어 이유, "finding": 해석 모델에게 보여 줄 영어 측정 설명}}
"""

import numpy as np

from .adjustments import clamp_params, luminance, srgb_to_linear


def measure(image: np.ndarray, auto: dict, ops: dict, bounds: dict, mask: np.ndarray | None = None) -> dict:
    lum = luminance(image)
    inside = mask > 0.5 if mask is not None and (mask > 0.5).any() else np.ones(lum.shape, bool)
    subject = lum[inside]
    found = {}

    def add(name, params, reason, finding):
        params = clamp_params(params, bounds)
        if params:
            found[name] = {"params": params, "reason": reason, "finding": finding}

    median = float(np.median(subject))
    band_low, band_high = auto["mid_gray_band"]
    target_low, target_high = auto["mid_gray_targets"]
    if median < band_low:
        target = target_low
    elif median > band_high:
        target = target_high
    else:
        target = median
    raw_ev = float(np.log2(srgb_to_linear(np.float32(target)) / max(srgb_to_linear(np.float32(median)), 1e-4)))
    raw_ev = float(np.clip(raw_ev, -auto["max_auto_ev"], auto["max_auto_ev"]))
    ev = raw_ev
    if ev > 0:
        # 상품이 원래 진한 색이라 어둡게 재져도, 사진 전체(하늘·흰 벽)가 날아가지 않을 만큼만 밝힘
        peak = float(np.percentile(srgb_to_linear(image.max(axis=-1)), auto["headroom_percentile"]))
        ev = min(ev, max(0.0, float(np.log2(1.0 / max(peak, 1e-4)))))
    if abs(ev) >= auto["min_ev"]:
        add("exposure", {"exposure_ev": ev}, f"상품 밝기가 {'어두워' if ev > 0 else '너무 밝아'} {'밝게' if ev > 0 else '어둡게'} 맞췄습니다",
            f"subject median brightness {median:.2f}, would {'brighten' if ev > 0 else 'darken'} by {abs(ev):.2f} stops")

    # 색 치우침은 상품 안에서 원래 무채색이어야 할 화소(흰색·회색에 가까운 곳)로만 잼. 사진 전체로 재면
    # 옅은 하늘이나 바다를 "푸르다"고 잘못 잼. 그런 화소가 적으면 색은 건드리지 않음(상품 영역이 없으면 사진 전체)
    peak = image.max(axis=-1)
    chroma = (peak - image.min(axis=-1)) / np.maximum(peak, 1e-4)
    low, high = auto["neutral_brightness"]
    usable = inside & (lum > low) & (lum < high) & (chroma < auto["neutral_max_chroma"])
    if usable.sum() > auto["min_neutral_share"] * inside.sum():
        r, g, b = srgb_to_linear(image[usable]).mean(axis=0)
        strength = auto["white_balance_strength"]
        temperature = strength * (b - r) / (ops["white_balance_gain"] * (r + b))
        tint = strength * (1 - (r + b) / (2 * g)) / ops["tint_gain"]
        params = {k: float(v) for k, v in (("temperature", temperature), ("tint", tint)) if abs(v) >= auto["min_color_shift"]}
        if params:
            cast = ("blue" if temperature > 0 else "yellow") if "temperature" in params else ("green" if tint > 0 else "magenta")
            add("white_balance", params, f"상품의 흰색·회색 부분이 {'푸르게' if cast == 'blue' else '노랗게' if cast == 'yellow' else '초록빛으로' if cast == 'green' else '자홍빛으로'} 보여 색을 바로잡았습니다",
                f"{cast} color cast measured on near-white/gray parts of the subject, would neutralize it")

    low, high = np.percentile(subject, [auto["low_percentile"], auto["high_percentile"]])
    spread = float(high - low)
    if spread < auto["target_spread"]:
        add("contrast", {"contrast": (auto["target_spread"] - spread) * auto["contrast_per_spread"]},
            "사진이 뿌옇게 보여 대비를 조금 올렸습니다", f"tonal range only {spread:.2f} of full range, looks flat or hazy")

    bright = float((subject > auto["highlight_level"]).mean())
    if bright > auto["highlight_share"]:
        add("highlights", {"highlights": -auto["highlight_strength"]}, "상품의 밝은 곳이 하얗게 날아가려 해 눌렀습니다",
            f"{bright:.0%} of the subject is near white")
    dark = float((subject < auto["shadow_level"]).mean())
    shadow_lift = auto["shadow_strength"] if dark > auto["shadow_share"] else 0.0
    headroom_cut = raw_ev - ev
    if raw_ev > 0 and headroom_cut >= auto["headroom_shadow_min_gap"]:
        shadow_lift = max(shadow_lift, min(auto["headroom_shadow_max"], headroom_cut * auto["headroom_shadow_gain"]))
    if shadow_lift > 0:
        reason = "상품의 어두운 곳이 뭉개져 보여 밝혔습니다" if dark > auto["shadow_share"] else "밝은 배경을 지키면서 어두운 상품이 잘 보이도록 어두운 부분을 살렸습니다"
        finding = (f"{dark:.0%} of the subject is near black"
                   if dark > auto["shadow_share"]
                   else f"bright background limited global exposure by {headroom_cut:.2f} stops, would lift subject shadows")
        add("shadows", {"shadows": shadow_lift}, reason, finding)

    mean_chroma = float(chroma[inside].mean())
    if auto["min_subject_chroma"] <= mean_chroma < auto["target_chroma"]:
        vibrance = (auto["target_chroma"] - mean_chroma) * auto["vibrance_per_chroma"]
        if vibrance >= auto["min_vibrance"]:
            add("vibrance", {"vibrance": vibrance}, "상품의 색감이 다소 밋밋해 생동감을 살렸습니다",
                f"subject mean chroma {mean_chroma:.2f} is muted, would boost vibrance")
    return found


def combine(found: dict, names) -> tuple[dict, dict]:
    """고른 바로잡기들을 (보정 값, 값별 이유)로 합칩니다."""
    params, reasons = {}, {}
    for name in names:
        for key, value in found[name]["params"].items():
            params[key] = params.get(key, 0.0) + value
            reasons[key] = found[name]["reason"]
    return params, reasons
