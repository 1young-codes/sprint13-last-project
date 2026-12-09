"""단색 배경의 연결 영역과 닫힌 구멍을 제거하고 경계색을 복원합니다."""

from pathlib import Path
import warnings

import numpy as np
from PIL import Image, ImageColor, ImageDraw
from scipy import ndimage

from .settings import load_settings, save_json


def estimate_background_color(rgb: np.ndarray, *, patch_ratio: float = 0.06,
                              polarity: str | None = None) -> tuple[np.ndarray, float]:
    if rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size or not 0 < patch_ratio <= .5:
        raise ValueError("RGB 이미지와 0~0.5 모서리 비율이 필요합니다")
    if polarity not in {None, "white", "black"}:
        raise ValueError("잘못된 배경 극성입니다")
    height, width = rgb.shape[:2]
    ph, pw = max(1, round(height * patch_ratio)), max(1, round(width * patch_ratio))
    corners = np.concatenate([rgb[:ph, :pw].reshape(-1, 3), rgb[:ph, -pw:].reshape(-1, 3),
                              rgb[-ph:, :pw].reshape(-1, 3), rgb[-ph:, -pw:].reshape(-1, 3)]).astype(float)
    background = np.median(corners, axis=0)
    return background, float(corners.std(axis=0).mean())


def extract_logo_alpha(image: Image.Image, *, polarity: str | None = None,
                       mask_hint: np.ndarray | None = None, settings: dict | None = None) -> tuple[Image.Image, dict]:
    config = (settings or load_settings())["cutout"]
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    background, std = estimate_background_color(rgb, patch_ratio=config["corner_patch_ratio"], polarity=polarity)
    distance = np.linalg.norm(rgb - background, axis=2)
    low, high = config["bg_distance_threshold"], config["fg_distance_threshold"]
    if not 0 <= config["hole_bg_threshold"] <= low < high:
        raise ValueError("배경/전경 거리 임계값의 순서가 잘못되었습니다")
    protected = np.zeros(distance.shape, bool)
    if mask_hint is not None:
        hint = np.asarray(mask_hint)
        if hint.shape != distance.shape or not np.isfinite(hint).all() or (hint < 0).any() or (hint > 1).any():
            raise ValueError("mask_hint는 이미지와 같은 크기의 0~1 유한 마스크여야 합니다")
        protected = hint >= config["birefnet_protect_threshold"]

    labels, _ = ndimage.label(distance <= low)
    border_labels = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    exterior = np.isin(labels, border_labels[border_labels != 0])
    # 외곽은 마스크와 관계없이 지우고 내부는 보호 마스크가 없는 순수 배경색 구멍만 지웁니다.
    # 내부에 눈·입·글자 같은 전경 섬(island)을 품은 영역은 캐릭터 얼굴·스티커 바탕이므로 구멍으로 지우지 않습니다.
    holes, count = ndimage.label((distance <= config["hole_bg_threshold"]) & ~exterior & ~protected)
    areas = np.bincount(holes.ravel(), minlength=count + 1)
    remove_hole = areas >= config["min_hole_area_px"]
    remove_hole[0] = False
    for index, bounds in enumerate(ndimage.find_objects(holes), start=1):
        if not remove_hole[index] or bounds is None:
            continue
        region = holes[bounds] == index
        islands = ndimage.binary_fill_holes(region) & ~region
        if int(islands.sum()) >= config["min_hole_area_px"]:
            remove_hole[index] = False
    removed = exterior | remove_hole[holes]
    transition = np.clip((distance - low) / (high - low), 0, 1)
    solid = distance >= high
    if solid.any():
        # 가까운 불투명 색을 기준으로 혼합 비율을 추정해야 포화색 가장자리의 흰 테두리가 남지 않습니다.
        indices = ndimage.distance_transform_edt(~solid, return_distances=False, return_indices=True)
        direction = rgb[tuple(indices)] - background
        denominator = np.sum(direction * direction, axis=2)
        transition = np.clip(np.sum((rgb - background) * direction, axis=2) / np.maximum(denominator, 1), 0, 1)
    # 반투명 경계 전환과 배경색 역산은 제거된 배경과 맞닿은 좁은 테두리(edge_radius_px)에만 적용합니다.
    # 로고 내부의 아이보리·파스텔 면은 완전히 불투명하게 보존합니다.
    edge_radius = int(config.get("edge_radius_px", 4))
    near_removed = ndimage.binary_dilation(removed, iterations=edge_radius) if edge_radius > 0 else np.zeros_like(removed)
    edge = near_removed & ~removed & ~protected & (distance > low) & (distance < high)
    alpha = np.ones(distance.shape, dtype=np.float32)
    alpha[removed] = 0
    alpha[edge] = transition[edge]
    alpha[protected & ~exterior] = 1
    # 배경 한가운데 남은 미세 잡음 점(색차가 약하고 면적이 작은 고립 조각)을 정리해 정규화 경계가 틀어지지 않게 합니다.
    specks, speck_count = ndimage.label((alpha > 8 / 255) & ~protected)
    if speck_count > 1:
        speck_areas = np.bincount(specks.ravel(), minlength=speck_count + 1)
        for index, bounds in enumerate(ndimage.find_objects(specks), start=1):
            if bounds is None or speck_areas[index] >= config["min_hole_area_px"]:
                continue
            piece = specks[bounds] == index
            if float(distance[bounds][piece].mean()) < high:
                alpha[bounds][piece] = 0
                edge[bounds][piece] = False
    restored = rgb.copy()
    a = alpha[..., None]
    restored[edge] = ((rgb - (1 - a) * background) / np.maximum(a, .08))[edge].clip(0, 255)
    rgba = np.dstack([np.rint(restored).astype(np.uint8), np.rint(alpha * 255).astype(np.uint8)])
    rgba[alpha == 0, :3] = 0
    foreground = alpha > 8 / 255
    border = np.concatenate([foreground[0], foreground[-1], foreground[:, 0], foreground[:, -1]])
    diagnostics = {"bg_rgb": background.tolist(), "bg_std": std,
                   "foreground_ratio": float(foreground.mean()), "edge_touch_ratio": float(border.mean()),
                   "transparent_ratio": float((alpha == 0).mean()), "used_mask_hint": mask_hint is not None,
                   "empty": not bool(foreground.any())}
    return Image.fromarray(rgba), diagnostics


def normalize_logo_canvas(rgba: Image.Image, *, canvas_size: int = 1024,
                          padding_ratio: float = 0.10) -> Image.Image:
    if canvas_size < 1 or not 0 <= padding_ratio < .5:
        raise ValueError("캔버스 크기와 여백 비율이 잘못되었습니다")
    rgba = rgba.convert("RGBA")
    bbox = Image.fromarray((np.asarray(rgba.getchannel("A")) > 8).astype(np.uint8) * 255).getbbox()
    canvas = Image.new("RGBA", (canvas_size, canvas_size))
    if bbox is None:
        warnings.warn("빈 로고입니다", UserWarning, stacklevel=2)
        canvas.info["empty"] = True
        return canvas
    crop = rgba.crop(bbox)
    available = max(1, int(canvas_size * (1 - 2 * padding_ratio)))
    scale = available / max(crop.size)
    crop = crop.resize(tuple(max(1, round(side * scale)) for side in crop.size), Image.Resampling.LANCZOS)
    canvas.paste(crop, ((canvas_size - crop.width) // 2, (canvas_size - crop.height) // 2))
    canvas.info["empty"] = False
    return canvas


def render_checkerboard(rgba: Image.Image, *, tile: int = 24) -> Image.Image:
    if tile < 1:
        raise ValueError("tile은 양수여야 합니다")
    y, x = np.indices((rgba.height, rgba.width))
    gray = np.where((x // tile + y // tile) % 2, 205, 245).astype(np.uint8)
    background = Image.fromarray(np.repeat(gray[..., None], 3, axis=2)).convert("RGBA")
    return Image.alpha_composite(background, rgba.convert("RGBA")).convert("RGB")


def render_on_solid(rgba: Image.Image, color: str) -> Image.Image:
    return Image.alpha_composite(Image.new("RGBA", rgba.size, ImageColor.getrgb(color) + (255,)),
                                 rgba.convert("RGBA")).convert("RGB")


def render_profile_avatar(rgba: Image.Image, *, size: int = 64, bg_color: str = "#FFFFFF") -> Image.Image:
    image = render_on_solid(rgba, bg_color).resize((size, size), Image.Resampling.LANCZOS).convert("RGBA")
    circle = Image.new("L", (size, size))
    ImageDraw.Draw(circle).ellipse((0, 0, size - 1, size - 1), fill=255)
    image.putalpha(circle)
    return image


def save_previews(rgba: Image.Image, out_dir: Path, *, polarity: str | None = None,
                  settings: dict | None = None) -> dict:
    config = (settings or load_settings())["cutout"]
    normalized = normalize_logo_canvas(rgba, canvas_size=config["canvas_size"], padding_ratio=config["padding_ratio"])
    avatar_light = render_profile_avatar(normalized, bg_color="#FFFFFF")
    avatar_dark = render_profile_avatar(normalized, bg_color="#181818")
    avatar_default = avatar_dark if polarity == "black" else avatar_light
    previews = {"normalized.png": normalized, "checker.png": render_checkerboard(normalized),
                "on_light.png": render_on_solid(normalized, "#FFFFFF"),
                "on_dark.png": render_on_solid(normalized, "#181818"),
                "avatar_64.png": avatar_default,
                "avatar_64_light.png": avatar_light,
                "avatar_64_dark.png": avatar_dark}
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, image in previews.items():
        image.save(out_dir / name)
    return {"empty": normalized.info["empty"]}


def process_logo_image(raw: Image.Image, out_dir: Path, *, polarity: str | None = None,
                       mask_hint: np.ndarray | None = None, settings: dict | None = None) -> dict:
    rgba, diagnostics = extract_logo_alpha(raw, polarity=polarity, mask_hint=mask_hint, settings=settings)
    out_dir.mkdir(parents=True, exist_ok=True)
    rgba.save(out_dir / "transparent.png")
    diagnostics.update(save_previews(rgba, out_dir, polarity=polarity, settings=settings))
    save_json(out_dir / "diagnostics.json", diagnostics)
    return diagnostics
