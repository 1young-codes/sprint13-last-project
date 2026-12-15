"""그래픽 카드와 모델 없이 도는 확인: 설정 파일, 실행 명령 만들기, 결과 모으기, 조각 나누기."""

from pathlib import Path

import numpy as np
from PIL import Image

from models.generative_ai.upscales.run_model import build_command, collect_outputs
from models.generative_ai.upscales.settings import load_spec, model_names, PACKAGE_DIR

EXPECTED_MODELS = {"pixrestore"}  # 비교 끝에 고른 모델 하나만 남김


def test_every_model_has_complete_spec():
    assert set(model_names()) == EXPECTED_MODELS
    for name in model_names():
        spec = load_spec(name)
        assert (PACKAGE_DIR / name / "requirements.txt").is_file()
        assert len(spec["code"]["revision"]) == 40
        for key, entry in spec["weights"].items():
            assert len(entry["revision"]) == 40, f"{name}.{key}: 커밋 고정 필요"
        for place, source in spec["links"].items():
            assert not Path(place).is_absolute()
            assert source.partition(":")[0] in spec["weights"]
        assert set(spec["run"]["scales"]) >= {2, 4}


def test_build_command_fills_placeholders(tmp_path):
    spec = {"run": {"command": ["x.py", "-i", "{input_dir}", "-o", "{output_dir}", "--upscale", "{scale}"]}}
    command = build_command("m", spec, tmp_path, tmp_path / "out", 4)
    assert command[1:] == ["x.py", "-i", str(tmp_path.resolve()), "-o", str((tmp_path / "out").resolve()), "--upscale", "4"]


def test_gpu_memory_reads_nvidia_smi(monkeypatch):
    from models.generative_ai.upscales import run_model

    fake = type("R", (), {"stdout": "123, 4096\n456, [N/A]\n"})()
    monkeypatch.setattr(run_model.subprocess, "run", lambda *a, **k: fake)
    assert run_model.gpu_memory_by_pid() == {123: 4096.0}


def test_collect_outputs_matches_names_and_fixes_size(tmp_path):
    source = tmp_path / "photo.png"
    Image.new("RGB", (10, 6)).save(source)
    raw = tmp_path / "raw" / "sub"
    raw.mkdir(parents=True)
    Image.new("RGB", (41, 24)).save(raw / "photo_upscaled.png")
    result = collect_outputs(tmp_path / "raw", tmp_path, [source], 4)
    assert result["photo"]["resized_to"] == [40, 24]
    assert Image.open(tmp_path / "photo.png").size == (40, 24)


def test_tiles_cover_image_and_join_back(tmp_path):
    from models.generative_ai.upscales.run_model import cut_tiles, join_tiles, tile_starts

    assert tile_starts(512, 512, 64) == [0]
    assert tile_starts(1000, 512, 64) == [0, 244, 488]
    assert tile_starts(2000, 512, 64)[-1] == 1488
    source = tmp_path / "photo.png"
    Image.effect_noise((150, 100), 60).convert("RGB").save(source)
    tiles = {"size": 256, "overlap": 32}
    layouts = cut_tiles([source], 4, tiles, tmp_path / "tiles")
    (tmp_path / "raw").mkdir()
    join_tiles(layouts, tiles, tmp_path / "tiles", tmp_path / "raw")  # 모델 대신 조각을 그대로 되돌림
    joined = Image.open(tmp_path / "raw" / "photo.png")
    expected = Image.open(source).resize((600, 400), Image.BICUBIC)
    assert joined.size == (600, 400) and np.array_equal(np.asarray(joined), np.asarray(expected))


def _laplacian_energy(image: Image.Image) -> np.ndarray:
    gray = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
    return np.abs(gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:] - 4.0 * gray[1:-1, 1:-1])


def _sharp_pattern(width: int, height: int) -> np.ndarray:
    yy, xx = np.mgrid[0:height, 0:width]
    pattern = ((xx // 3 + yy // 3) % 2) * 180 + 40
    return np.stack([pattern, pattern, pattern], axis=-1).astype(np.uint8)


def test_blur_preserve_keeps_bokeh_and_preserves_sharp_subject():
    from PIL import ImageFilter

    from models.generative_ai.upscales.blur_preserve import preserve_background_blur

    width, height = 256, 256
    sharp = _sharp_pattern(width, height)
    blurred = np.asarray(Image.fromarray(sharp).filter(ImageFilter.GaussianBlur(radius=6.0)))
    source_arr = np.concatenate([sharp[:, :128], blurred[:, 128:]], axis=1)
    source = Image.fromarray(source_arr)

    bicubic = source.resize((width * 2, height * 2), Image.BICUBIC)
    # PixRestore가 흐린 오른쪽 배경까지 과하게 날카롭게 복원한 상황 모사
    restored = Image.fromarray(_sharp_pattern(width * 2, height * 2))

    out = preserve_background_blur(source, bicubic, restored)
    lap_bic = _laplacian_energy(bicubic)
    lap_res = _laplacian_energy(restored)
    lap_out = _laplacian_energy(out)

    # 왼쪽 선명 영역은 restored 선명도의 85% 이상 유지 (경계 페더링 제외)
    left_keep = lap_out[:, :200].mean() / lap_res[:, :200].mean()
    assert left_keep >= 0.85

    # 오른쪽 흐린 영역은 bicubic과 가깝게 유지되고 과증폭되지 않음
    right_diff = np.abs(np.asarray(out, np.float32)[:, 310:] - np.asarray(bicubic, np.float32)[:, 310:]).mean()
    assert right_diff < 5.0
    assert lap_out[:, 310:].mean() <= lap_bic[:, 310:].mean() * 1.4


def test_blur_preserve_handles_all_sharp_and_flat_images():
    from models.generative_ai.upscales.blur_preserve import focus_mask, preserve_background_blur
    from models.generative_ai.upscales.settings import load_settings

    cfg = load_settings()["blur_preserve"]
    sharp_src = Image.fromarray(_sharp_pattern(256, 256))
    bic = sharp_src.resize((512, 512), Image.BICUBIC)
    res = Image.fromarray(_sharp_pattern(512, 512))
    alpha_sharp = focus_mask(sharp_src, cfg)
    assert alpha_sharp.mean() > 0.90
    out_sharp = preserve_background_blur(sharp_src, bic, res, cfg)
    assert _laplacian_energy(out_sharp).mean() / _laplacian_energy(res).mean() >= 0.90

    flat = Image.new("RGB", (128, 128), (120, 120, 120))
    alpha_flat = focus_mask(flat, cfg)
    assert np.isfinite(alpha_flat).all() and alpha_flat.max() < 0.1


def test_blur_preserve_bypass_and_subject_mask():
    from models.generative_ai.upscales import upscale_photo
    from models.generative_ai.upscales.blur_preserve import preserve_background_blur
    from models.generative_ai.upscales.settings import load_settings

    src = Image.new("RGB", (128, 128), (100, 100, 100))
    bic = src.resize((512, 512), Image.BICUBIC)
    res = Image.fromarray(_sharp_pattern(512, 512))

    cfg_off = load_settings()["blur_preserve"] | {"enabled": False}
    assert np.array_equal(np.asarray(preserve_background_blur(src, bic, res, cfg_off)), np.asarray(res))

    subj = np.zeros((512, 512), np.float32)
    subj[128:384, 128:384] = 1.0
    with_mask = np.asarray(preserve_background_blur(src, bic, res, subject_mask=subj))
    assert np.array_equal(with_mask[200:300, 200:300], np.asarray(res)[200:300, 200:300])

    # upscale_photo preserve_blur=False 바이패스 검증 (가짜 restore_tile)
    fake_models = {"tiles": {"size": 256, "overlap": 32}, "args": type("A", (), {"seed": 0})()}
    orig_restore = upscale_photo.restore_tile
    upscale_photo.restore_tile = lambda m, tile, seed: Image.fromarray(_sharp_pattern(256, 256))
    try:
        bypassed = upscale_photo.upscale(src, fake_models, 2, preserve_blur=False)
        assert np.array_equal(np.asarray(bypassed), _sharp_pattern(256, 256))
        preserved = upscale_photo.upscale(src, fake_models, 2, preserve_blur=True)
        assert np.abs(np.asarray(preserved, np.float32) - np.asarray(src.resize((256, 256), Image.BICUBIC), np.float32)).mean() < 2.0
    finally:
        upscale_photo.restore_tile = orig_restore


def test_blur_preserve_imports_only_numpy_and_pillow():
    import ast

    source = (PACKAGE_DIR / "blur_preserve.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            imported.add(node.module.split(".")[0])
    assert "scipy" not in imported and "cv2" not in imported
    assert {"numpy", "PIL"} <= imported


def test_join_tiles_applies_blur_preserve_when_source_images_passed(tmp_path):
    from models.generative_ai.upscales.run_model import cut_tiles, join_tiles

    src_arr = _sharp_pattern(128, 128)
    src_arr[:, 64:] = 128  # 오른쪽은 완전 평탄한 흐린 배경
    source = tmp_path / "photo.png"
    Image.fromarray(src_arr).save(source)

    tiles = {"size": 256, "overlap": 32}
    layouts = cut_tiles([source], 2, tiles, tmp_path / "tiles")
    # 타일 출력을 인위적 고주파 패턴으로 덮어쓰기
    tile_out = tmp_path / "tiles_out"
    tile_out.mkdir()
    for tile_path in (tmp_path / "tiles").glob("*.png"):
        Image.fromarray(_sharp_pattern(256, 256)).save(tile_out / tile_path.name)

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    join_tiles(layouts, tiles, tile_out, raw_dir, source_images={"photo": source})
    out = np.asarray(Image.open(raw_dir / "photo.png"), np.float32)
    # 오른쪽 평탄 배경은 고주파 노이즈가 억제되어야 함
    assert out[:, 170:].std() < 5.0
