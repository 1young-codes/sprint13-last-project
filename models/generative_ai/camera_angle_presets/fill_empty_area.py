"""다시 찍은 사진에서 원본이 찍지 않은 빈 곳(표시색)을 생성 모델로 채웁니다."""

import numpy as np
from PIL import Image, ImageFilter
from scipy.ndimage import binary_dilation, distance_transform_edt

from .camera_math import to_uint8_image
from .settings import load_settings


def box_blur(values: np.ndarray, radius: int) -> np.ndarray:
    """가로세로 (2 × radius + 1) 상자 평균. 바깥은 0으로 봅니다. 세 번 겹치면 가우시안 흐림과 비슷합니다."""
    for axis in (0, 1):
        padded = np.pad(values, [(radius + 1, radius) if a == axis else (0, 0) for a in range(values.ndim)])
        total = np.cumsum(padded, axis=axis)
        values = (np.take(total, range(2 * radius + 1, total.shape[axis]), axis=axis)
                  - np.take(total, range(0, total.shape[axis] - 2 * radius - 1), axis=axis)) / (2 * radius + 1)
    return values


def match_colors_to_original(generated: np.ndarray, original: np.ndarray, known: np.ndarray,
                             radius: int) -> np.ndarray:
    """생성 결과의 밝기와 색을 원본에 맞춥니다. 생성 모델은 원본 부분도 조금 다른 색으로 다시 그리므로,
    그 차이(원본 - 생성)를 원본이 있는 곳에서 재서 흐리게 번지게 하고, 원본 가까운 생성 영역에 더합니다.
    원본에서 radius보다 먼 곳은 차이를 알 수 없어 점점 덜 고칩니다. 배열은 모두 0~1 실수입니다."""
    difference, weight = (original - generated) * known[..., None], known
    for _ in range(3):
        difference, weight = box_blur(difference, radius), box_blur(weight, radius)
    offset = difference / np.maximum(weight, 1e-4)[..., None]
    reach = np.clip(weight / weight.max(initial=1e-4) * 4, 0, 1)[..., None]  # 원본에서 멀어질수록 0
    return np.clip(generated + offset * reach, 0, 1)


def invalid_fill(rgb: np.ndarray, alpha: np.ndarray, missing: np.ndarray, edge: np.ndarray) -> bool:
    """새 영역의 투명 배경 또는 원본 경계에 없던 넓은 단색 판을 찾는다."""
    if (alpha[missing] < 230).mean() > .05:
        return True
    pixels = rgb[missing]
    color = np.median(pixels, axis=0).astype(np.float32)
    # 정상적인 단색 배경(흰 스튜디오, 보라색 천 등)은 경계에도 같은 색이 있다.
    flat = (np.abs(pixels - color).max(axis=1) < 30).mean()
    return flat > .55 and (np.abs(edge - color).max(axis=1) < 55).mean() < .05


def extend_background(image: Image.Image, missing: np.ndarray, edge: np.ndarray) -> Image.Image:
    """경계 근처는 가까운 픽셀을 따르고 멀어질수록 경계의 대표색으로 부드럽게 이어간다."""
    distance, nearest = distance_transform_edt(missing, return_indices=True)
    extended = Image.fromarray(np.asarray(image)[tuple(nearest)])
    radius = max(1, min(image.size) / 60)
    # 원본에 닿는 첫 줄은 경계색 그대로 두어 반사광 등에 직선 이음새가 생기지 않게 한다.
    blur_weight = to_uint8_image(np.clip((distance - 1) / radius, 0, 1))
    smooth = Image.composite(extended.filter(ImageFilter.GaussianBlur(radius)), extended, blur_weight)
    weight = to_uint8_image(np.clip((distance - 1) / (radius * 8), 0, 1))
    background = Image.new("RGB", image.size, tuple(np.median(edge, axis=0).astype(int)))
    return Image.composite(background, smooth, weight)


def fill_empty_area(model, image: Image.Image, empty_mask: Image.Image, scene_description: str,
                    seed: int, steps: int) -> Image.Image:
    """빈 곳만 생성 결과로 바꾸고, 원본 픽셀은 그대로 둡니다. 빈 곳이 없으면 생성하지 않습니다."""
    settings = load_settings()["rotate"]
    if not empty_mask.getbbox():
        return image
    model.use_lora(None, 0)
    prompt = settings["fill_prompt"].format(scene=scene_description).strip()
    image = image.convert("RGB")
    missing = np.asarray(empty_mask.convert("L")) > 0
    edge = np.asarray(image)[binary_dilation(missing) & ~missing]
    if not edge.size:
        raise ValueError("배경을 이어 그릴 원본 영역이 없습니다.")
    guide = image
    background = None
    for attempt in range(2):
        # 투명 픽셀의 RGB는 실제 배경색이 아니다. 알파를 확인한 뒤에만 사진으로 사용한다.
        result = model.edit(guide, prompt, seed + attempt, steps, preserve_alpha=True).convert("RGBA")
        result = result.resize(image.size, Image.Resampling.LANCZOS)
        rgba = np.asarray(result)
        if not invalid_fill(rgba[..., :3], rgba[..., 3], missing, edge):
            filled = result.convert("RGB")
            if rgba[..., 3].min() < 255:
                if background is None:
                    background = extend_background(image, missing, edge)
                filled = Image.composite(filled, background, result.getchannel("A"))
            break
        if attempt == 0:
            background = extend_background(image, missing, edge)
            guide = Image.composite(background, image, Image.fromarray(missing))
            prompt = settings["retry_prompt"].format(scene=scene_description).strip()
    else:
        return guide

    original = np.asarray(image, dtype=np.float32) / 255
    generated = np.asarray(filled, dtype=np.float32) / 255
    radius = max(1, round(settings["color_match_ratio"] * image.width / 3))  # 상자 세 번 ≈ 이 폭의 흐림
    filled = to_uint8_image(match_colors_to_original(generated, original, (~missing).astype(np.float32), radius))
    # 빈 곳을 조금 넓힌 뒤 흐리게 해서, 원본과 생성 영역의 경계선이 보이지 않게 섞습니다
    feather = settings["feather_px"]
    mask = empty_mask.convert("L")
    if feather > 0:
        mask = mask.filter(ImageFilter.MaxFilter(2 * feather + 1)).filter(ImageFilter.GaussianBlur(feather / 2))
    return Image.composite(filled, image, mask)
