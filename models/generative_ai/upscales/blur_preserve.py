"""원본의 광학적 아웃포커싱(보케)은 바이큐빅으로 보존하고, 인포커스 피사체에만 PixRestore 복원을 적용합니다.

외부 의존성 없이 표준 라이브러리, numpy, Pillow만 사용합니다(PixRestore 가상환경에는 scipy/cv2가 없음).
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

from .settings import load_settings

_LUMA_WEIGHTS = (0.2126, 0.7152, 0.0722)


def _srgb_luminance(image: Image.Image) -> np.ndarray:
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return (_LUMA_WEIGHTS[0] * rgb[..., 0]
            + _LUMA_WEIGHTS[1] * rgb[..., 1]
            + _LUMA_WEIGHTS[2] * rgb[..., 2])


def _gaussian_blur(array: np.ndarray, radius: float, clip_max: float | None = None) -> np.ndarray:
    """PIL.ImageFilter.GaussianBlur를 이용해 2D float32 배열을 블러 처리합니다."""
    if radius <= 0:
        return array.astype(np.float32, copy=False)
    work = np.clip(array, 0.0, clip_max) if clip_max is not None else array
    low = float(work.min())
    peak = float(work.max())
    span = peak - low
    if span <= 0:
        return np.full_like(array, low, dtype=np.float32)
    u8 = np.clip(np.rint((work - low) / span * 255.0), 0, 255).astype(np.uint8)
    blurred = Image.fromarray(u8, mode="L").filter(ImageFilter.GaussianBlur(radius=float(radius)))
    return np.asarray(blurred, dtype=np.float32) / 255.0 * span + low


def focus_mask(source: Image.Image, config: dict) -> np.ndarray:
    """업스케일 전 원본 이미지에서 인포커스 피사체(1.0)와 아웃포커싱 배경(min_alpha)을 구분하는 부드러운 알파 맵."""
    lum = _srgb_luminance(source)
    height, width = lum.shape
    short_side = min(height, width)

    y_fine = _gaussian_blur(lum, float(config["fine_sigma"]))
    y_coarse = _gaussian_blur(lum, float(config["coarse_sigma"]))
    e_fine = np.abs(lum - y_fine)
    e_coarse = np.abs(y_fine - y_coarse)

    r_pool = int(np.clip(round(short_side * float(config["pool_ratio"])),
                         int(config["pool_min_px"]), int(config["pool_max_px"])))
    energy_cap = float(config["noise_floor"]) * float(config["energy_clip_mult"])
    m_fine = _gaussian_blur(e_fine, r_pool, clip_max=energy_cap)
    m_coarse = _gaussian_blur(e_coarse, r_pool, clip_max=energy_cap * 2.0)

    s_ratio = m_fine / (m_coarse + float(config["ratio_eps"]))
    weight = float(config["sharpness_ratio_weight"])
    score = (1.0 - weight) * m_fine + weight * (float(config["ratio_scale"]) * s_ratio)

    noise_floor = float(config["noise_floor"])
    q_low = float(np.percentile(score, float(config["low_quantile"]) * 100.0))
    q_high = float(np.percentile(score, float(config["high_quantile"]) * 100.0))
    # 전체가 고르게 선명한 사진에서 하위 분위수 영역이 강제로 0이 되지 않도록 low 상한을 두고,
    # 전체가 흐리거나 평탄한 사진에서 노이즈가 증폭되지 않도록 high 하한을 둡니다.
    low = min(max(q_low, noise_floor), noise_floor * float(config["low_cap_mult"]))
    high = min(max(q_high, noise_floor * float(config["high_floor_mult"])),
               noise_floor * float(config["high_cap_mult"]))

    if high <= low + 1e-6:
        t = np.where(score >= noise_floor * float(config["high_floor_mult"]), 1.0, 0.0).astype(np.float32)
    else:
        t = np.clip((score - low) / (high - low), 0.0, 1.0)

    smooth = t * t * (3.0 - 2.0 * t)
    min_alpha = float(config["min_alpha"])
    alpha = min_alpha + (1.0 - min_alpha) * smooth

    r_feather = int(np.clip(round(short_side * float(config["feather_ratio"])),
                            int(config["feather_min_px"]), int(config["feather_max_px"])))
    alpha = _gaussian_blur(alpha.astype(np.float32), r_feather)
    return np.clip(alpha, min_alpha, 1.0).astype(np.float32)


def _resize_mask(mask: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    width, height = size
    arr = np.asarray(mask, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[..., 0]
    if arr.shape == (height, width):
        return np.clip(arr, 0.0, 1.0)
    u8 = np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)
    resized = Image.fromarray(u8, mode="L").resize((width, height), Image.BILINEAR)
    return np.asarray(resized, dtype=np.float32) / 255.0


def preserve_background_blur(
    source: Image.Image,
    bicubic: Image.Image,
    restored: Image.Image,
    config: dict | None = None,
    subject_mask: np.ndarray | None = None,
) -> Image.Image:
    """원본의 초점 마스크를 기준으로 흐린 배경은 bicubic을 유지하고 선명한 피사체는 restored를 반영합니다."""
    cfg = load_settings().get("blur_preserve", {}) if config is None else config
    if not cfg.get("enabled", True):
        return restored

    alpha = _resize_mask(focus_mask(source, cfg), restored.size)
    if subject_mask is not None:
        alpha = np.maximum(alpha, _resize_mask(subject_mask, restored.size))

    restored_arr = np.asarray(restored.convert("RGB"), dtype=np.float32)
    bicubic_arr = np.asarray(bicubic.convert("RGB"), dtype=np.float32)
    alpha_3d = alpha[..., None]
    blended = restored_arr * alpha_3d + bicubic_arr * (1.0 - alpha_3d)
    return Image.fromarray(np.clip(np.rint(blended), 0, 255).astype(np.uint8))
