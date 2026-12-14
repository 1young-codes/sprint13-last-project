"""서빙 서브프로세스에서 호출하는 단일 레이어 광고 생성 CLI.

사진 한 장과 상품 정보 JSON을 받아 고정 스테이징 폴더에서 레이어 광고를 생성·검증한 뒤
최종 출력 폴더로 원자적으로 이동합니다.

    python -m models.generative_ai.ad_layers.generate photo.png fields.json outputs/ads/ad_1
"""

import argparse
import ctypes
from datetime import datetime
import json
import os
from pathlib import Path
import re
import signal
import sys
import traceback

import numpy as np
from PIL import Image, ImageOps

from .layers import UserFacingError, load_settings
from .scene_ad import make_scene_ad

FAILED = "실패: "
REQUIRED_FIELDS = ("product_name", "unit", "price_krw", "usage_example", "notes")
OPTIONAL_FIELDS = ("unit", "usage_example", "notes")
REQUIRED_TEXT_LINE_KEYS = ("file", "x", "y", "w", "h", "font", "color", "max_font_size", "min_font_size")
_CANVAS_RE = re.compile(r"^\s*([1-9]\d*)[xX]([1-9]\d*)\s*$")


def die_with_parent() -> None:
    """부모 서빙 프로세스가 종료되면 자식 생성 프로세스도 즉시 함께 종료합니다."""
    if sys.platform != "linux":
        return
    ctypes.CDLL(None).prctl(1, signal.SIGKILL)
    if os.getppid() == 1:
        sys.exit(1)


def parse_canvas(value: str | None) -> tuple[int, int]:
    """'가로x세로' 문자열을 (width, height)로 파싱합니다. None이면 settings.toml 기본값을 반환합니다."""
    if value is None:
        canvas = load_settings()["canvas"]
        return int(canvas["width"]), int(canvas["height"])
    match = _CANVAS_RE.match(value)
    if match is None:
        raise ValueError(f"캔버스 크기는 '가로x세로' 형식의 양의 정수여야 합니다: {value}")
    return int(match.group(1)), int(match.group(2))


def load_fields(path: Path) -> dict:
    """상품 정보 JSON을 읽어 계약서 5개 키 형식으로 정규화하고 필수 입력을 검증합니다."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("상품 정보 JSON은 객체여야 합니다")

    product_name = raw.get("product_name")
    if not isinstance(product_name, str) or not product_name.strip():
        raise UserFacingError("품목 이름을 입력해 주세요")

    price_krw = raw.get("price_krw")
    if type(price_krw) is not int or price_krw < 1:
        raise UserFacingError("가격은 1원 이상의 정수로 입력해 주세요")

    normalized = {"product_name": product_name.strip(), "price_krw": price_krw}
    for key in OPTIONAL_FIELDS:
        value = raw.get(key)
        if value is None:
            normalized[key] = ""
        elif isinstance(value, str):
            normalized[key] = value.strip()
        else:
            raise ValueError(f"상품 정보의 {key} 항목은 문자열이어야 합니다")

    return {key: normalized[key] for key in REQUIRED_FIELDS}


def _require_nonempty_str(container: dict, key: str, context: str) -> str:
    value = container.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context}의 {key} 항목이 비어 있거나 문자열이 아닙니다")
    return value


def _require_number(container: dict, key: str, context: str) -> int | float:
    value = container.get(key)
    if type(value) not in (int, float):
        raise ValueError(f"{context}의 {key} 항목은 숫자여야 합니다")
    return value


def validate_output(folder: Path) -> None:
    """후수정 및 서빙 계약에 맞춰 출력 폴더의 필수 파일, layout.json 키, 전경 마스크를 검증합니다."""
    layout_path = folder / "layout.json"
    if not layout_path.is_file():
        raise ValueError("layout.json 파일이 없습니다")
    layout = json.loads(layout_path.read_text(encoding="utf-8"))
    if not isinstance(layout, dict):
        raise ValueError("layout.json은 JSON 객체여야 합니다")

    size = layout.get("size")
    if not isinstance(size, list) or len(size) != 2 or any(type(v) is not int or v <= 0 for v in size):
        raise ValueError("layout.json의 size는 양의 정수 2개 리스트여야 합니다")

    created = _require_nonempty_str(layout, "created", "layout.json")
    try:
        datetime.fromisoformat(created)
    except ValueError as error:
        raise ValueError(f"layout.json의 created가 올바른 ISO 8601 형식이 아닙니다: {created}") from error

    fields = layout.get("fields")
    if not isinstance(fields, dict) or any(key not in fields for key in REQUIRED_FIELDS):
        raise ValueError("layout.json의 fields에 필수 5개 키가 모두 있어야 합니다")

    background = layout.get("background")
    if not isinstance(background, dict):
        raise ValueError("layout.json의 background는 객체여야 합니다")
    bg_file = _require_nonempty_str(background, "file", "layout.json.background")

    artwork = layout.get("artwork")
    if not isinstance(artwork, dict):
        raise ValueError("layout.json의 artwork는 객체여야 합니다")
    art_file = _require_nonempty_str(artwork, "file", "layout.json.artwork")

    typeset_meta = layout.get("typeset")
    if not isinstance(typeset_meta, dict):
        raise ValueError("layout.json의 typeset은 객체여야 합니다")
    _require_nonempty_str(typeset_meta, "tone", "layout.json.typeset")
    _require_nonempty_str(typeset_meta, "info", "layout.json.typeset")

    texts = layout.get("texts")
    if not isinstance(texts, list) or not texts:
        raise ValueError("layout.json의 texts는 비어 있지 않은 리스트여야 합니다")

    text_files: list[str] = []
    for index, entry in enumerate(texts):
        if not isinstance(entry, dict):
            raise ValueError(f"layout.json.texts[{index}]는 객체여야 합니다")
        if "lines" in entry:
            lines = entry["lines"]
            if not isinstance(lines, list) or not lines:
                raise ValueError(f"layout.json.texts[{index}].lines는 비어 있지 않은 리스트여야 합니다")
        else:
            lines = [entry]
        for line_index, line in enumerate(lines):
            if not isinstance(line, dict):
                raise ValueError(f"layout.json.texts[{index}] 줄[{line_index}]은 객체여야 합니다")
            ctx = f"layout.json.texts[{index}] 줄[{line_index}]"
            missing = [key for key in REQUIRED_TEXT_LINE_KEYS if key not in line]
            if missing:
                raise ValueError(f"{ctx}에 필수 키가 빠졌습니다: {', '.join(missing)}")
            text_files.append(_require_nonempty_str(line, "file", ctx))
            _require_nonempty_str(line, "font", ctx)
            _require_nonempty_str(line, "color", ctx)
            for num_key in ("x", "y", "w", "h", "max_font_size", "min_font_size"):
                _require_number(line, num_key, ctx)

    required_files = ["layout.json", "ad.png", "background.png", bg_file, art_file, "foreground.png", "input.png"]
    required_files.extend(text_files)
    for filename in dict.fromkeys(required_files):
        if not (folder / filename).is_file():
            raise ValueError(f"필수 출력 파일이 없습니다: {filename}")

    with Image.open(folder / "foreground.png") as fg:
        mask = np.asarray(fg.convert("L"))
    if not (mask > 128).any():
        raise ValueError("foreground.png 피사체 마스크가 비어 있습니다")


def _emit_json(payload: dict) -> None:
    print(json.dumps(payload, ensure_ascii=False), flush=True)


def run(photo_path: Path, fields_path: Path, output: Path, *, idea: str = "", canvas: str | None = None,
        low_vram: bool = False, models: dict | None = None) -> dict:
    """레이어 광고를 고정 스테이징 폴더에서 생성·검증한 뒤 output으로 원자적 이동합니다."""
    if output.exists():
        raise FileExistsError(f"출력 폴더가 이미 존재합니다: {output}")

    canvas_size = parse_canvas(canvas)
    fields = load_fields(fields_path)
    with Image.open(photo_path) as source:
        photo = ImageOps.exif_transpose(source).convert("RGB")

    if models is None:
        from .make_ad import load_models

        models = load_models(low_vram=low_vram)

    staging_dir = output.parent / ".tmp" / f"{output.name}.staging"

    def on_stage(stage: str) -> None:
        _emit_json({"stage": stage})

    def before_rename(staging: Path, _layout: dict) -> None:
        photo.save(staging / "input.png")
        validate_output(staging)

    layout = make_scene_ad(
        photo,
        fields,
        idea,
        models,
        output,
        keep_failed=False,
        canvas_size=canvas_size,
        staging_dir=staging_dir,
        on_stage=on_stage,
        before_rename=before_rename,
    )
    _emit_json({"status": "ready"})
    return layout


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("photo", type=Path, help="입력 제품 사진 경로")
    parser.add_argument("fields", type=Path, help="상품 정보 JSON 파일 경로")
    parser.add_argument("output", type=Path, help="결과를 저장할 광고 폴더 경로 (미존재)")
    parser.add_argument("--idea", default="", help="사장님이 적은 분위기·장면 한 줄")
    parser.add_argument("--canvas", default=None, help="캔버스 크기 (예: 1024x1024)")
    parser.add_argument("--low-vram", action="store_true", help="가중치를 나눠 올려 그래픽 메모리를 절약하기")
    args = parser.parse_args(argv)
    try:
        run(
            args.photo,
            args.fields,
            args.output,
            idea=args.idea,
            canvas=args.canvas,
            low_vram=args.low_vram,
        )
    except UserFacingError as error:
        print(FAILED + str(error), flush=True)
        sys.exit(2)
    except Exception:
        traceback.print_exc(file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    die_with_parent()
    main()
