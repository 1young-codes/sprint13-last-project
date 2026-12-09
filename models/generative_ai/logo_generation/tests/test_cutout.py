import numpy as np
from PIL import Image, ImageDraw
import pytest

from models.generative_ai.logo_generation.cutout import (estimate_background_color, extract_logo_alpha,
    normalize_logo_canvas, process_logo_image, render_checkerboard, render_on_solid, render_profile_avatar)
from models.generative_ai.logo_generation.settings import load_settings


def donut(background="white", foreground="#c02030"):
    image = Image.new("RGB", (128, 128), background)
    draw = ImageDraw.Draw(image)
    draw.ellipse((24, 24, 104, 104), fill=foreground)
    draw.ellipse((48, 48, 80, 80), fill=background)
    return image


def test_white_background_and_closed_hole():
    rgba, diagnostics = extract_logo_alpha(donut())
    alpha = np.asarray(rgba)[..., 3]
    assert alpha[0, 0] == alpha[64, 64] == 0
    assert alpha[35, 64] == 255
    assert diagnostics["bg_rgb"] == [255, 255, 255]
    assert diagnostics["bg_std"] == diagnostics["edge_touch_ratio"] == 0
    assert .1 < diagnostics["foreground_ratio"] < .5


def test_black_background_white_logo():
    rgba, diagnostics = extract_logo_alpha(donut("black", "#fff5de"), polarity="black")
    assert rgba.getpixel((64, 35)) == (255, 245, 222, 255)
    assert rgba.getpixel((64, 64))[3] == 0
    assert diagnostics["bg_rgb"] == [0, 0, 0]


def test_halo_color_decontamination_reduces_white_contamination():
    image = Image.new("RGB", (64, 64), "white")
    pixels = np.asarray(image).copy()
    foreground = np.array([220, 0, 0])
    mixed = np.rint(.15 * foreground + .85 * 255).astype(np.uint8)
    pixels[16:48, 16:48] = foreground
    pixels[15, 16:48] = mixed
    rgba, _ = extract_logo_alpha(Image.fromarray(pixels))
    edge = np.asarray(rgba)[15, 30]
    assert 0 < edge[3] < 255
    assert np.linalg.norm(edge[:3].astype(float) - foreground) < np.linalg.norm(mixed.astype(float) - foreground) * .3


def test_mask_protects_white_interior_and_keeps_true_hole():
    image = donut()
    draw = ImageDraw.Draw(image)
    draw.rectangle((48, 32, 80, 42), fill="white")
    hint = np.zeros((128, 128), dtype=np.float32)
    hint[32:43, 48:81] = 1
    # 외곽 배경은 잘못된 강한 힌트에도 제거해야 합니다.
    hint[:8] = 1
    rgba, diagnostics = extract_logo_alpha(image, mask_hint=hint)
    assert rgba.getpixel((64, 32)) == (255, 255, 255, 255)
    assert rgba.getpixel((64, 64))[3] == rgba.getpixel((0, 0))[3] == 0
    assert diagnostics["used_mask_hint"] is True
    without, _ = extract_logo_alpha(image)
    assert without.getpixel((64, 32))[3] == 0


def test_normalization_preview_sizes_modes_and_empty():
    image = Image.new("RGBA", (120, 80))
    ImageDraw.Draw(image).rectangle((20, 10, 99, 49), fill="red")
    normalized = normalize_logo_canvas(image, canvas_size=100, padding_ratio=.1)
    assert normalized.size == (100, 100) and normalized.mode == "RGBA"
    assert normalized.getbbox() == (10, 30, 90, 70)
    assert render_checkerboard(normalized).size == (100, 100)
    assert render_checkerboard(normalized).mode == render_on_solid(normalized, "black").mode == "RGB"
    avatar = render_profile_avatar(normalized)
    assert avatar.size == (64, 64) and avatar.mode == "RGBA"
    assert avatar.getpixel((0, 0))[3] == 0 and avatar.getpixel((32, 32))[3] == 255
    with pytest.warns(UserWarning, match="빈 로고"):
        empty = normalize_logo_canvas(Image.new("RGBA", (10, 10)), canvas_size=64)
    assert empty.getbbox() is None and empty.info["empty"]


def test_background_estimation_process_and_bad_hint(tmp_path):
    rgb = np.asarray(donut())
    color, std = estimate_background_color(rgb)
    assert color.tolist() == [255, 255, 255] and std == 0
    settings = load_settings()
    settings["cutout"]["canvas_size"] = 128
    result = process_logo_image(donut(), tmp_path, settings=settings)
    assert not result["empty"]
    assert {"transparent.png", "normalized.png", "checker.png", "on_light.png", "on_dark.png", "avatar_64.png",
            "avatar_64_light.png", "avatar_64_dark.png", "diagnostics.json"} <= {path.name for path in tmp_path.iterdir()}
    dark_dir = tmp_path / "dark_polarity"
    process_logo_image(donut("black", "#fff5de"), dark_dir, polarity="black", settings=settings)
    with Image.open(dark_dir / "avatar_64.png") as default_avatar:
        # 검정 배경 극성의 기본 프로필은 어두운 원(#181818) 위에 그려 밝은 로고 시인성을 유지합니다.
        assert default_avatar.getpixel((32, 32))[:3] == (24, 24, 24)
    with Image.open(dark_dir / "avatar_64_light.png") as light_avatar:
        assert light_avatar.getpixel((32, 32))[:3] == (255, 255, 255)
    with Image.open(dark_dir / "avatar_64_dark.png") as dark_avatar:
        assert dark_avatar.getpixel((32, 32))[:3] == (24, 24, 24)
    for hint in (np.ones((4, 4)), np.full((128, 128), np.nan), np.full((128, 128), 2.0)):
        with pytest.raises(ValueError):
            extract_logo_alpha(donut(), mask_hint=hint)


def test_interior_pastel_and_character_face_stay_opaque_while_true_hole_is_removed():
    image = Image.new("RGB", (160, 160), "white")
    draw = ImageDraw.Draw(image)
    # 1. 연한 아이보리(배경과 색차 ~32)로 채워진 캐릭터 얼굴: 경계 밖 내부이므로 완전 불투명해야 합니다.
    draw.ellipse((16, 16, 76, 76), fill=(248, 240, 224), outline=(40, 80, 40), width=5)
    # 2. 순백 얼굴 안에 눈/입 섬이 있는 캐릭터: 전경 섬을 품고 있으므로 구멍으로 지우면 안 됩니다.
    draw.ellipse((84, 16, 144, 76), fill="white", outline=(40, 80, 40), width=5)
    draw.ellipse((100, 38, 108, 46), fill=(40, 40, 40))
    draw.ellipse((120, 38, 128, 46), fill=(40, 40, 40))
    # 3. 내부 섬이 없는 진짜 글자 'O' 구멍: 투명하게 뚫려야 합니다.
    draw.ellipse((50, 92, 110, 152), fill="white", outline=(40, 40, 40), width=8)
    # 4. 배경 한가운데 약한 2x2 압축 잡음 점: 정규화 bbox를 망치지 않도록 제거돼야 합니다.
    draw.rectangle((4, 4, 5, 5), fill=(242, 242, 242))
    rgba, _ = extract_logo_alpha(image)
    assert rgba.getpixel((46, 46)) == (248, 240, 224, 255)
    assert rgba.getpixel((114, 56)) == (255, 255, 255, 255)
    assert rgba.getpixel((80, 122))[3] == 0
    assert rgba.getpixel((4, 4))[3] == 0
    assert rgba.getpixel((0, 0))[3] == 0
