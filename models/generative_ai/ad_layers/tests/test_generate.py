"""단일 레이어 광고 생성 CLI(generate.py) 및 계약 갭 수정 사항 검증."""

from datetime import datetime
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest

from models.generative_ai.ad_layers import creative_brief, generate, layers, make_ad, scene_ad, typeset
from models.generative_ai.ad_layers.layers import UserFacingError, load_settings
from models.generative_ai.photo_retouch import product_mask


def _fake_render_texts(texts, size, folder):
    for item in texts:
        for line in item.get("lines", (item,)):
            Image.new("RGBA", (max(1, int(line["w"])), max(1, int(line["h"]))), (255, 255, 255, 255)).save(
                folder / line["file"]
            )


def _setup_pipeline_mocks(monkeypatch, *, canvas_size=(1024, 1024), empty_scene_mask=False, low_vram_calls=None):
    width, height = canvas_size

    def fake_mask(model, pixels):
        assert model == "mask"
        fg = np.zeros(pixels.shape[:2], np.float32)
        if empty_scene_mask and pixels.shape[:2] == (height, width) and pixels[0, 0, 2] > 0.5:
            return fg
        h, w = pixels.shape[:2]
        fg[int(h * 0.38):int(h * 0.85), int(w * 0.25):int(w * 0.75)] = 1.0
        return fg

    monkeypatch.setattr(product_mask, "product_mask", fake_mask)
    monkeypatch.setattr(scene_ad, "render_texts", _fake_render_texts)
    monkeypatch.setattr(typeset, "render_texts", _fake_render_texts)
    monkeypatch.setattr(
        scene_ad, "fitted_text_sizes", lambda rows, _: {row["role"]: row["max_font_size"] for row in rows}
    )

    class FakeModel:
        def use_lora(self, weights, strength):
            pass

        def edit(self, reference, prompt, seed, steps, *, size):
            assert size == canvas_size
            return Image.new("RGB", size, (30, 40, 200))

    class FakeAI:
        def ask(self, step, images, request, *, model):
            if step == "ad_plan":
                return json.dumps({"message": "산지 직송의 신선함", "evidence": "싱싱한 자연산 도미"})
            if step == "ad_direction":
                return json.dumps({"scene": "Fresh sea bream on dark slate with clean upper backdrop"})
            if step == "ad_headline":
                return json.dumps({"headline": "오늘 들어온 신선함"})
            if step == "ad_art_direction":
                return json.dumps({
                    "theme": "studio",
                    "angle": "three_quarter",
                    "shot_scale": "whole",
                    "lighting": "grazing",
                    "evidence": "은빛 비늘과 맑은 눈",
                    "photo_device": "Side grazing light across the scales with open upper dark slate.",
                })
            if step == "ad_source_framing":
                return json.dumps({"source_crop": None, "reason": "전체 상품이 보입니다"})
            if step == "ad_layout":
                return json.dumps({
                    "concept": "윗부분 빈 여백에 제목을 두고 아래에 상품을 배치합니다",
                    "focus": "product",
                    "background": "#1d2228",
                    "accent": None,
                    "artwork_box": [0, 0, 100, 100],
                    "subject_box": [25, 38, 50, 47],
                    "edge": "framed",
                    "crop": "preserve",
                    "art_direction": "A dark slate surface with generous clean space across the upper third.",
                    "boxes": {
                        "headline": [8, 6, 84, 14],
                        "product_name": [30, 88, 22, 6],
                        "price": [54, 88, 16, 6],
                    },
                    "styles": {
                        "headline": {"font": "black_han_sans", "align": "center", "color": "#FFFFFF", "size": 9, "max_lines": 1},
                        "product_name": {"font": "pretendard", "align": "left", "color": "#FFFFFF", "size": 3.5, "max_lines": 1},
                        "price": {"font": "pretendard", "align": "left", "color": "#FFD966", "size": 3.5, "max_lines": 1},
                    },
                })
            if step == "ad_composition":
                return json.dumps({"ready": True, "revision": None, "reason": "상품과 글자가 겹치지 않습니다"})
            if step == "ad_final_layout":
                return json.dumps({"revision": None})
            if step == "ad_offer_scene_check":
                return json.dumps({"issue": False, "reason": "판매 정보 자리가 깔끔합니다"})
            if step == "ad_crowded_offer_check":
                return json.dumps({"crowded": False, "reason": "여백이 충분합니다"})
            if step == "ad_scene_direction":
                return json.dumps({
                    "scene": "Place the fresh fish on dark slate with clean upper space.",
                    "photo_cue": "Clean metallic scales lit from the side.",
                    "companion": None,
                })
            if step == "ad_photo_observation":
                return json.dumps({"observation": "어두운 슬레이트 위에 도미가 선명합니다."})
            if step == "ad_photo_message":
                return json.dumps({"message_supported": True, "message_observation": "신선한 원물이 잘 보입니다."})
            if step == "ad_photo_cue_check":
                return json.dumps({
                    "visible": True,
                    "observation": "측면광이 비늘을 잘 살립니다.",
                    "identity_matches": True,
                    "identity_observation": "원본 도미와 동일한 형태입니다.",
                    "stray_writing": None,
                    "distractions": [],
                })
            if step == "ad_composition_check":
                return json.dumps({
                    "keeps_relationship": True,
                    "reason": "구도가 유지되었습니다.",
                })
            if step == "ad_visual_type_check":
                return json.dumps({"readable": True, "reason": "글자가 잘 읽힙니다."})
            if step == "ad_photo_regions":
                return json.dumps({"regions": []})
            if step == "ad_draft_photo_copy":
                return json.dumps({"revision": None})
            if step == "ad_type_tone":
                return json.dumps({
                    "tone": "bold",
                    "lead": "",
                    "punch": "오늘 들어온 신선함",
                    "break_after": None,
                    "reason": "힘 있는 고딕이 어울립니다.",
                })
            raise AssertionError(f"예상하지 못한 단계: {step}")

    def fake_load_models(*, low_vram=False):
        if low_vram_calls is not None:
            low_vram_calls.append(low_vram)
        return {"generation": FakeModel(), "mask": "mask", "ai": FakeAI()}

    monkeypatch.setattr(make_ad, "load_models", fake_load_models)
    return fake_load_models


def _write_valid_output_dir(folder: Path) -> dict:
    folder.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), (20, 20, 20)).save(folder / "background.png")
    Image.new("RGB", (64, 64), (40, 60, 80)).save(folder / "scene.png")
    Image.new("RGB", (64, 64), (50, 70, 90)).save(folder / "ad.png")
    Image.new("RGB", (64, 64), (200, 120, 80)).save(folder / "input.png")
    fg = Image.new("L", (64, 64), 0)
    fg.paste(255, (16, 16, 48, 48))
    fg.save(folder / "foreground.png")
    for fname in ("text_headline_1.png", "text_product_name.png", "text_price.png"):
        Image.new("RGBA", (32, 16), (255, 255, 255, 255)).save(folder / fname)

    layout = {
        "size": [64, 64],
        "created": "2026-12-09T14:30:12",
        "fields": {
            "product_name": "자연산 도미",
            "unit": "1마리",
            "price_krw": 25000,
            "usage_example": "회, 소금구이",
            "notes": "",
        },
        "background": {"file": "background.png"},
        "artwork": {"file": "scene.png", "x": 0, "y": 0, "w": 64, "h": 64},
        "texts": [
            {
                "role": "headline",
                "text": "오늘 들어온 신선함",
                "x": 4, "y": 4, "w": 56, "h": 16,
                "lines": [
                    {
                        "role": "headline_1",
                        "text": "오늘 들어온 신선함",
                        "font": "black_han_sans",
                        "color": "rgba(255,255,255,1.0)",
                        "x": 4, "y": 4, "w": 56, "h": 16,
                        "max_font_size": 12, "min_font_size": 10,
                        "file": "text_headline_1.png",
                    }
                ],
            },
            {
                "role": "product_name",
                "text": "자연산 도미",
                "font": "pretendard",
                "color": "rgba(255,255,255,0.92)",
                "x": 4, "y": 44, "w": 24, "h": 12,
                "max_font_size": 8, "min_font_size": 7,
                "file": "text_product_name.png",
            },
            {
                "role": "price",
                "text": "25,000원",
                "font": "pretendard",
                "color": "rgba(255,217,102,1)",
                "x": 32, "y": 44, "w": 24, "h": 12,
                "max_font_size": 8, "min_font_size": 7,
                "file": "text_price.png",
            },
        ],
        "typeset": {"tone": "bold", "info": "stacked"},
    }
    (folder / "layout.json").write_text(json.dumps(layout, ensure_ascii=False, indent=2), encoding="utf-8")
    return layout


def test_cli_main_generates_layered_ad_atomically(tmp_path, monkeypatch, capsys):
    low_vram_calls = []
    _setup_pipeline_mocks(monkeypatch, low_vram_calls=low_vram_calls)

    # EXIF 회전 태그가 있는 사진도 정상 보정 후 input.png로 저장되는지 확인
    photo_path = tmp_path / "photo.jpg"
    raw = Image.new("RGB", (120, 80), (210, 100, 40))
    exif = Image.Exif()
    exif[274] = 6  # Orientation 6: 90도 시계방향 회전 -> 보정 후 (80, 120)
    raw.save(photo_path, exif=exif)

    fields_path = tmp_path / "fields.json"
    fields_path.write_text(
        json.dumps({"product_name": "자연산 도미", "price_krw": 25000}),
        encoding="utf-8",
    )
    output_dir = tmp_path / "ads" / "ad-001"
    stale_staging = output_dir.parent / ".tmp" / f"{output_dir.name}.staging"
    stale_staging.mkdir(parents=True)
    (stale_staging / "leftover.txt").write_text("old", encoding="utf-8")

    generate.main([str(photo_path), str(fields_path), str(output_dir), "--idea", "대리석 위", "--low-vram"])

    captured = capsys.readouterr()
    assert captured.err == ""
    lines = [json.loads(line) for line in captured.out.strip().splitlines()]
    assert lines == [
        {"stage": "brief"},
        {"stage": "scene"},
        {"stage": "typeset"},
        {"stage": "compose"},
        {"status": "ready"},
    ]
    assert low_vram_calls == [True]
    assert not stale_staging.exists()
    assert output_dir.is_dir()

    for required in ("layout.json", "ad.png", "background.png", "scene.png", "foreground.png", "input.png"):
        assert (output_dir / required).is_file(), required
    assert list(output_dir.glob("text_*.png"))

    with Image.open(output_dir / "input.png") as saved_input:
        assert saved_input.size == (80, 120)

    saved_layout = json.loads((output_dir / "layout.json").read_text(encoding="utf-8"))
    datetime.fromisoformat(saved_layout["created"])
    assert saved_layout["fields"] == {
        "product_name": "자연산 도미",
        "unit": "",
        "price_krw": 25000,
        "usage_example": "",
        "notes": "",
    }
    generate.validate_output(output_dir)


def test_validate_output_accepts_valid_folder_and_rejects_missing_files(tmp_path):
    _write_valid_output_dir(tmp_path)
    generate.validate_output(tmp_path)

    for missing in ("ad.png", "background.png", "scene.png", "foreground.png", "input.png",
                    "text_headline_1.png", "text_price.png", "layout.json"):
        case_dir = tmp_path / f"missing_{missing}"
        _write_valid_output_dir(case_dir)
        (case_dir / missing).unlink()
        with pytest.raises(ValueError):
            generate.validate_output(case_dir)


def test_validate_output_rejects_invalid_layout_keys_and_empty_foreground(tmp_path):
    # 1. created 누락
    d1 = tmp_path / "no_created"
    layout = _write_valid_output_dir(d1)
    del layout["created"]
    (d1 / "layout.json").write_text(json.dumps(layout), encoding="utf-8")
    with pytest.raises(ValueError, match="created"):
        generate.validate_output(d1)

    # 2. fields 키 부족
    d2 = tmp_path / "missing_field_key"
    layout = _write_valid_output_dir(d2)
    del layout["fields"]["notes"]
    (d2 / "layout.json").write_text(json.dumps(layout), encoding="utf-8")
    with pytest.raises(ValueError, match="fields"):
        generate.validate_output(d2)

    # 3. typeset.tone 누락
    d3 = tmp_path / "missing_tone"
    layout = _write_valid_output_dir(d3)
    del layout["typeset"]["tone"]
    (d3 / "layout.json").write_text(json.dumps(layout), encoding="utf-8")
    with pytest.raises(ValueError, match="tone"):
        generate.validate_output(d3)

    # 4. texts[].max_font_size 누락 및 min_font_size / typeset.info / size / created 오류
    d4 = tmp_path / "missing_font_size"
    layout = _write_valid_output_dir(d4)
    del layout["texts"][0]["lines"][0]["max_font_size"]
    (d4 / "layout.json").write_text(json.dumps(layout), encoding="utf-8")
    with pytest.raises(ValueError, match="max_font_size"):
        generate.validate_output(d4)

    d4b = tmp_path / "missing_min_font_size"
    layout = _write_valid_output_dir(d4b)
    del layout["texts"][1]["min_font_size"]
    (d4b / "layout.json").write_text(json.dumps(layout), encoding="utf-8")
    with pytest.raises(ValueError, match="min_font_size"):
        generate.validate_output(d4b)

    d4c = tmp_path / "missing_info"
    layout = _write_valid_output_dir(d4c)
    del layout["typeset"]["info"]
    (d4c / "layout.json").write_text(json.dumps(layout), encoding="utf-8")
    with pytest.raises(ValueError, match="info"):
        generate.validate_output(d4c)

    d4d = tmp_path / "bad_created"
    layout = _write_valid_output_dir(d4d)
    layout["created"] = "not-a-timestamp"
    (d4d / "layout.json").write_text(json.dumps(layout), encoding="utf-8")
    with pytest.raises(ValueError, match="ISO 8601"):
        generate.validate_output(d4d)

    d4e = tmp_path / "bad_size"
    layout = _write_valid_output_dir(d4e)
    layout["size"] = [0, 1024]
    (d4e / "layout.json").write_text(json.dumps(layout), encoding="utf-8")
    with pytest.raises(ValueError, match="size"):
        generate.validate_output(d4e)

    # 5. foreground.png 전부 검정(<= 128)
    d5 = tmp_path / "empty_fg"
    _write_valid_output_dir(d5)
    Image.new("L", (64, 64), 128).save(d5 / "foreground.png")
    with pytest.raises(ValueError, match="foreground.png"):
        generate.validate_output(d5)


@pytest.mark.parametrize(
    "bad_fields",
    [
        {"product_name": "", "price_krw": 1000},
        {"product_name": "   ", "price_krw": 1000},
        {"product_name": "사과", "price_krw": 0},
        {"product_name": "사과", "price_krw": -500},
        {"product_name": "사과", "price_krw": "1000"},
        {"product_name": "사과", "price_krw": True},
    ],
)
def test_cli_exits_2_with_user_facing_message_on_invalid_fields(tmp_path, capsys, bad_fields):
    photo_path = tmp_path / "photo.png"
    Image.new("RGB", (64, 64), (100, 100, 100)).save(photo_path)
    fields_path = tmp_path / "fields.json"
    fields_path.write_text(json.dumps(bad_fields), encoding="utf-8")
    output_dir = tmp_path / "ads" / "bad-input"

    with pytest.raises(SystemExit) as exc:
        generate.main([str(photo_path), str(fields_path), str(output_dir)])

    assert exc.value.code == 2
    captured = capsys.readouterr()
    last_line = captured.out.strip().splitlines()[-1]
    assert last_line.startswith(generate.FAILED)
    assert not output_dir.exists()


def test_cli_exits_2_on_pipeline_user_facing_error_and_cleans_staging(tmp_path, monkeypatch, capsys):
    _setup_pipeline_mocks(monkeypatch, empty_scene_mask=True)
    photo_path = tmp_path / "photo.png"
    Image.new("RGB", (100, 100), (120, 80, 40)).save(photo_path)
    fields_path = tmp_path / "fields.json"
    fields_path.write_text(json.dumps({"product_name": "도미", "price_krw": 15000}), encoding="utf-8")
    output_dir = tmp_path / "ads" / "no-fg"
    staging_dir = output_dir.parent / ".tmp" / f"{output_dir.name}.staging"

    with pytest.raises(SystemExit) as exc:
        generate.main([str(photo_path), str(fields_path), str(output_dir)])

    assert exc.value.code == 2
    captured = capsys.readouterr()
    lines = captured.out.strip().splitlines()
    assert lines[-1] == "실패: 생성한 사진에서 제품을 찾지 못했습니다"
    assert not output_dir.exists()
    assert not staging_dir.exists()


def test_cli_exits_1_without_failed_prefix_on_internal_error(tmp_path, monkeypatch, capsys):
    _setup_pipeline_mocks(monkeypatch)
    monkeypatch.setattr(generate, "validate_output", lambda _folder: (_ for _ in ()).throw(RuntimeError("내부 검증 오류")))

    photo_path = tmp_path / "photo.png"
    Image.new("RGB", (100, 100), (120, 80, 40)).save(photo_path)
    fields_path = tmp_path / "fields.json"
    fields_path.write_text(json.dumps({"product_name": "도미", "price_krw": 15000}), encoding="utf-8")
    output_dir = tmp_path / "ads" / "internal-err"
    staging_dir = output_dir.parent / ".tmp" / f"{output_dir.name}.staging"

    with pytest.raises(SystemExit) as exc:
        generate.main([str(photo_path), str(fields_path), str(output_dir)])

    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert generate.FAILED not in captured.out
    assert "RuntimeError: 내부 검증 오류" in captured.err
    assert not output_dir.exists()
    assert not staging_dir.exists()


def test_cli_rejects_existing_output_directory(tmp_path, capsys):
    photo_path = tmp_path / "photo.png"
    Image.new("RGB", (32, 32), (100, 100, 100)).save(photo_path)
    fields_path = tmp_path / "fields.json"
    fields_path.write_text(json.dumps({"product_name": "도미", "price_krw": 15000}), encoding="utf-8")
    output_dir = tmp_path / "ads" / "existing"
    output_dir.mkdir(parents=True)

    with pytest.raises(SystemExit) as exc:
        generate.main([str(photo_path), str(fields_path), str(output_dir)])

    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert generate.FAILED not in captured.out
    assert "FileExistsError" in captured.err


def test_user_facing_error_preserves_value_error_compatibility(tmp_path):
    # 1. layers.cutout_product
    with pytest.raises(ValueError, match="사진에서 제품을 찾지 못했습니다") as exc1:
        layers.cutout_product(Image.new("RGB", (16, 16)), np.zeros((16, 16), np.float32), 0.5)
    assert isinstance(exc1.value, UserFacingError)

    # 2. scene_ad.find_foreground (원본 모듈 함수 직접 호출)
    with pytest.raises(ValueError, match="생성한 사진에서 제품을 찾지 못했습니다") as exc2:
        from models.generative_ai.photo_retouch import product_mask as pm

        orig = pm.product_mask
        try:
            pm.product_mask = lambda _m, pixels: np.zeros(pixels.shape[:2], np.float32)
            scene_ad.find_foreground(Image.new("RGB", (16, 16)), None, 0.5)
        finally:
            pm.product_mask = orig
    assert isinstance(exc2.value, UserFacingError)

    # 3. typeset.typeset (빈 자리가 전혀 없는 경우)
    with pytest.raises(ValueError, match="사진에 제목을 읽히게 놓을 빈 자리가 없습니다") as exc3:
        typeset.typeset(
            Image.new("RGB", (100, 100), (20, 20, 20)),
            np.ones((100, 100), bool),
            {"lead": "", "punch": "가나다", "product_name": "상품", "price": "1,000원"},
            "bold",
        )
    assert isinstance(exc3.value, UserFacingError)


def test_optional_empty_fields_and_canvas_parsing(tmp_path, monkeypatch):
    # --canvas 파싱: 기본값 / 커스텀 / 오류
    settings_canvas = load_settings()["canvas"]
    assert generate.parse_canvas(None) == (settings_canvas["width"], settings_canvas["height"])
    assert generate.parse_canvas("896x1152") == (896, 1152)
    assert generate.parse_canvas(" 800X600 ") == (800, 600)
    for bad in ("", "1024", "0x1024", "-100x200", "1024x1024x3", "abcxdef"):
        with pytest.raises(ValueError):
            generate.parse_canvas(bad)

    # 빈 선택 필드("", --idea "") 입력 호환성 (creative_brief.plan_copy + generate.run)
    custom_size = (896, 1152)
    _setup_pipeline_mocks(monkeypatch, canvas_size=custom_size)
    photo_path = tmp_path / "photo.png"
    Image.new("RGB", (100, 100), (150, 80, 40)).save(photo_path)
    fields_path = tmp_path / "fields.json"
    empty_fields = {
        "product_name": "꿀고구마",
        "unit": "",
        "price_krw": 12000,
        "usage_example": "",
        "notes": "",
    }
    fields_path.write_text(json.dumps(empty_fields), encoding="utf-8")

    # creative_brief.plan_copy 단독 호환 확인
    class BriefAI:
        def ask(self, step, images, request, *, model):
            if step == "ad_plan":
                return json.dumps({"message": "달콤한 간식", "evidence": "노란 속살"})
            if step == "ad_direction":
                return json.dumps({"scene": "Roasted sweet potato on ceramic plate"})
            return json.dumps({"headline": "달콤한 한 입"})

    brief = creative_brief.plan_copy(BriefAI(), Image.new("RGB", (40, 40)), empty_fields, "")
    assert brief["headline"] == "달콤한 한 입"

    output_dir = tmp_path / "ads" / "custom-canvas"
    layout = generate.run(photo_path, fields_path, output_dir, idea="", canvas="896x1152")
    assert layout["size"] == [896, 1152]
    assert layout["fields"] == empty_fields
    assert (output_dir / "ad.png").is_file()


def test_die_with_parent_handles_non_linux_and_linux_orphan(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    generate.die_with_parent()  # 예외·종료 없이 안전 반환

    calls = []

    class FakeLibC:
        def prctl(self, option, sig):
            calls.append((option, sig))
            return 0

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(generate.ctypes, "CDLL", lambda _name: FakeLibC())
    monkeypatch.setattr(generate.os, "getppid", lambda: 1)
    monkeypatch.setattr(generate.signal, "SIGKILL", 9, raising=False)

    with pytest.raises(SystemExit) as exc:
        generate.die_with_parent()
    assert exc.value.code == 1
    assert calls == [(1, 9)]


def test_settings_max_attempts_controls_scene_retry_limit(tmp_path, monkeypatch):
    _setup_pipeline_mocks(monkeypatch)
    base_settings = load_settings()
    custom_settings = {**base_settings, "generation": {**base_settings["generation"], "max_attempts": 1}}
    monkeypatch.setattr(scene_ad, "load_settings", lambda: custom_settings)

    # 사진이 문구를 뒷받침하지 않는 경우 max_attempts=1이면 1회만 생성 후 종료
    orig_load = make_ad.load_models
    models = orig_load()
    shot_count = 0
    orig_edit = models["generation"].edit

    def counted_edit(*args, **kwargs):
        nonlocal shot_count
        shot_count += 1
        return orig_edit(*args, **kwargs)

    models["generation"].edit = counted_edit
    orig_ask = models["ai"].ask

    def failing_message_ask(step, images, request, *, model):
        if step == "ad_photo_message":
            return json.dumps({
                "message_supported": False,
                "message_observation": "연출 부족",
                "correction": "다시 촬영하세요",
                "corrected_photo_cue": "Show scales",
                "repair_kind": "scene",
                "reposition": False,
            })
        return orig_ask(step, images, request, model=model)

    models["ai"].ask = failing_message_ask
    with pytest.raises(ValueError, match="뒷받침하지 않습니다"):
        scene_ad.make_scene_ad(
            Image.new("RGB", (60, 60), "orange"),
            {"product_name": "도미", "unit": "", "price_krw": 10000, "usage_example": "", "notes": ""},
            "",
            models,
            tmp_path / "out",
        )
    assert shot_count == 1
