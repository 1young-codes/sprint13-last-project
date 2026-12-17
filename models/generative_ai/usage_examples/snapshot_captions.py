"""무보정 아이폰 스냅샷 데이터셋 캡셔닝(short/medium/long) 및 ai-toolkit/Kohya 내보내기.

스타일·카메라 단어(iPhone, candid, realistic, sharp 등)를 배제한 순수 사실 관찰 캡션을 생성해,
추론 시 트리거 워드 없이도 모든 프롬프트에 실사 스냅샷 광학 특성이 자동 적용되도록 합니다.

사용 예:
    # 1) OpenAI Vision 모델로 3단계 길이(short/medium/long) 캡션 생성 (중단 시 이어받기 지원)
    python -m models.generative_ai.usage_examples.snapshot_captions caption "./iphone-snapshots-600" --workers 6

    # 2) 생성된 캡션의 금지어·길이·오염률 자동 감사
    python -m models.generative_ai.usage_examples.snapshot_captions audit "./iphone-snapshots-600"

    # 3) ai-toolkit 학습용(단일 줄 .txt, short 35% / medium 45% / long 20% 계층 분배) 내보내기
    python -m models.generative_ai.usage_examples.snapshot_captions export "./iphone-snapshots-600" "./iphone-snapshots-train" --mode mixed
"""

from __future__ import annotations

import argparse
import base64
import collections
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import io
import json
import os
import random
import re
import shutil
import statistics
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
RULES_PATH = HERE / "texture_prompts" / "snapshot_caption_rules.md"
DEFAULT_MODEL = "gpt-6-luna"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

FORBIDDEN_STYLE_PATTERNS = [
    r"\biphone\b",
    r"\bsmartphone\b",
    r"\bphone camera\b",
    r"\bcandid\b",
    r"\bsnapshot\b",
    r"\bamateur\b",
    r"\bphotorealistic\b",
    r"\bhyperrealistic\b",
    r"\brealistic\b",
    r"\bhigh detail\b",
    r"\bhigh resolution\b",
    r"\b4k\b",
    r"\b8k\b",
    r"\braw photo\b",
    r"\bunedited\b",
    r"\bdepth of field\b",
    r"\bbokeh\b",
    r"\bfilm grain\b",
    r"\bhdr\b",
]
FORBIDDEN_RE = re.compile("|".join(FORBIDDEN_STYLE_PATTERNS), re.IGNORECASE)
CONTAMINATION_RE = re.compile(
    r"\b(out of focus|blurred background|softly blurred|white background|studio background|soft diffuse)\b",
    re.IGNORECASE,
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def save_json_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def load_env_if_present() -> None:
    if os.environ.get("OPENAI_API_KEY"):
        return
    for parent in [Path.cwd(), *HERE.parents]:
        env_file = parent / ".env"
        if env_file.is_file():
            for line in env_file.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, _, v = line.partition("=")
                k = k.strip()
                v = v.strip().strip('"').strip("'")
                if k and k not in os.environ:
                    os.environ[k] = v
            if os.environ.get("OPENAI_API_KEY"):
                return


def load_dataset_rows(dataset_dir: Path) -> list[dict[str, Any]]:
    manifest_path = dataset_dir / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        rows = []
        for rec in manifest.get("images", []):
            p = dataset_dir / rec["file"]
            if p.is_file():
                rows.append({
                    "id": rec["id"],
                    "domain": rec.get("domain", "general"),
                    "path": p,
                    "rel": rec["file"],
                    "sha256": rec.get("sha256") or sha256_bytes(p.read_bytes()),
                    "orientation": rec.get("orientation", "unknown"),
                })
        return rows

    files = sorted(p for p in dataset_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    rows = []
    for idx, p in enumerate(files, 1):
        rel = p.relative_to(dataset_dir).as_posix()
        dom = p.parent.name if p.parent != dataset_dir else "general"
        rows.append({
            "id": p.stem or f"IMG-{idx:04d}",
            "domain": dom,
            "path": p,
            "rel": rel,
            "sha256": sha256_bytes(p.read_bytes()),
            "orientation": "unknown",
        })
    return rows


def encode_image_data_url(path: Path, max_side: int = 1024) -> str:
    with Image.open(path) as raw:
        im = ImageOps.exif_transpose(raw).convert("RGB")
    im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=88, subsampling=0)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def clean_single_line(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def caption_one(
    row: dict[str, Any],
    captions_dir: Path,
    client: Any,
    model: str,
    rules: str,
    overwrite: bool = False,
) -> dict[str, Any]:
    out_path = captions_dir / f"{row['id']}.json"
    if not overwrite and out_path.is_file():
        saved = json.loads(out_path.read_text(encoding="utf-8"))
        if saved.get("status") == "ready" and saved.get("sha256") == row["sha256"]:
            return saved

    data_url = encode_image_data_url(row["path"], max_side=1024)
    schema = {
        "type": "object",
        "properties": {
            "short": {"type": "string"},
            "medium": {"type": "string"},
            "long": {"type": "string"},
        },
        "required": ["short", "medium", "long"],
        "additionalProperties": False,
    }
    response = client.responses.create(
        model=model,
        instructions=rules,
        reasoning={"effort": "low"},
        input=[
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "Write the short, medium, and long factual captions for this photograph."},
                    {"type": "input_image", "image_url": data_url, "detail": "high"},
                ],
            }
        ],
        text={
            "format": {
                "type": "json_schema",
                "name": "snapshot_captions",
                "strict": True,
                "schema": schema,
            }
        },
    )
    if response.status != "completed" or not response.output_text:
        raise RuntimeError(f"Empty response for {row['id']} (status={response.status})")

    parsed = json.loads(response.output_text)
    cleaned = {k: clean_single_line(parsed[k]) for k in ("short", "medium", "long")}
    if any(not v for v in cleaned.values()):
        raise RuntimeError(f"Empty caption field returned for {row['id']}")

    usage = response.usage.model_dump() if getattr(response, "usage", None) is not None else None
    result = {
        "id": row["id"],
        "domain": row["domain"],
        "file": row["rel"],
        "sha256": row["sha256"],
        "status": "ready",
        "model": response.model,
        "request_id": getattr(response, "_request_id", None),
        "usage": usage,
        "captions": cleaned,
    }
    save_json_atomic(out_path, result)
    return result


def cmd_caption(
    dataset_dir: Path,
    model: str,
    workers: int,
    limit: int | None,
    overwrite: bool,
) -> None:
    load_env_if_present()
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY 환경 변수(또는 루트 .env)가 필요합니다.")

    from openai import OpenAI

    rows = load_dataset_rows(dataset_dir)
    if limit is not None:
        rows = rows[:limit]
    if not rows:
        raise SystemExit(f"캡셔닝할 이미지가 없습니다: {dataset_dir}")

    captions_dir = dataset_dir / "captions"
    captions_dir.mkdir(parents=True, exist_ok=True)
    rules = RULES_PATH.read_text(encoding="utf-8")

    # Skip already completed before spinning threads
    todo = []
    skipped = 0
    for row in rows:
        p = captions_dir / f"{row['id']}.json"
        if not overwrite and p.is_file():
            try:
                saved = json.loads(p.read_text(encoding="utf-8"))
                if saved.get("status") == "ready" and saved.get("sha256") == row["sha256"]:
                    skipped += 1
                    continue
            except Exception:
                pass
        todo.append(row)

    print(f"캡셔닝 대상: 전체 {len(rows)}장 | 기존 캐시 {skipped}장 | 신규 생성 {len(todo)}장 | 모델: {model}", flush=True)
    if not todo:
        return

    client = OpenAI(max_retries=3, timeout=180.0)
    ok, failed = 0, 0
    total_in, total_out = 0, 0

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = {pool.submit(caption_one, row, captions_dir, client, model, rules, overwrite): row for row in todo}
        for idx, fut in enumerate(as_completed(futs), 1):
            row = futs[fut]
            try:
                res = fut.result()
                ok += 1
                u = res.get("usage") or {}
                total_in += int(u.get("input_tokens", 0))
                total_out += int(u.get("output_tokens", 0))
                if idx % 20 == 0 or idx == len(todo):
                    print(
                        f"  [{idx:3d}/{len(todo)}] 완료 {ok} · 실패 {failed} · 누적 토큰 in={total_in:,} out={total_out:,}",
                        flush=True,
                    )
            except Exception as err:
                failed += 1
                print(f"  [오류] {row['id']}: {err}", file=sys.stderr, flush=True)

    print(f"캡셔닝 종료: 기존 {skipped} + 신규 {ok} = {skipped + ok}/{len(rows)}장 (실패 {failed}장)", flush=True)


def cmd_audit(dataset_dir: Path) -> None:
    rows = load_dataset_rows(dataset_dir)
    captions_dir = dataset_dir / "captions"
    ready = 0
    missing = 0
    lengths: dict[str, list[int]] = {"short": [], "medium": [], "long": []}
    forbidden_hits = collections.Counter()
    contam_hits = collections.Counter()
    bad_ids: list[tuple[str, list[str]]] = []

    for row in rows:
        p = captions_dir / f"{row['id']}.json"
        if not p.is_file():
            missing += 1
            continue
        rec = json.loads(p.read_text(encoding="utf-8"))
        if rec.get("status") != "ready" or rec.get("sha256") != row["sha256"]:
            missing += 1
            continue
        ready += 1
        caps = rec["captions"]
        row_forb: list[str] = []
        for style in ("short", "medium", "long"):
            txt = caps[style]
            lengths[style].append(len(txt.split()))
            for m in FORBIDDEN_RE.finditer(txt):
                w = m.group(0).lower()
                forbidden_hits[w] += 1
                row_forb.append(w)
            for m in CONTAMINATION_RE.finditer(txt):
                contam_hits[m.group(0).lower()] += 1
        if row_forb:
            bad_ids.append((row["id"], sorted(set(row_forb))))

    print(f"=== 캡션 감사: {dataset_dir} ===", flush=True)
    print(f"준비 완료: {ready} / {len(rows)}장 (미완료/해시불일치: {missing}장)", flush=True)
    for style in ("short", "medium", "long"):
        vals = lengths[style]
        if vals:
            print(
                f"  {style:6s} 단어 수: min={min(vals)} med={statistics.median(vals):.1f} "
                f"mean={statistics.mean(vals):.1f} max={max(vals)}",
                flush=True,
            )
    print(f"스타일 금지어 포함 사진: {len(bad_ids)}장 {dict(forbidden_hits.most_common(10))}", flush=True)
    print(f"보케·누끼·소프트광 언급: {dict(contam_hits.most_common(10))}", flush=True)
    if bad_ids:
        print("  금지어 샘플:", bad_ids[:10], flush=True)


def sanitize_style_words(text: str) -> str:
    """Optional light cleanup if exporting with --strip-style-words."""
    cleaned = FORBIDDEN_RE.sub("", text)
    cleaned = re.sub(r"\s+([,.;:])", r"\1", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def cmd_export(
    dataset_dir: Path,
    out_dir: Path,
    mode: str,
    seed: int,
    strip_style_words: bool,
    also_kohya: bool,
) -> None:
    rows = load_dataset_rows(dataset_dir)
    captions_dir = dataset_dir / "captions"

    ready_items: list[tuple[dict[str, Any], dict[str, str]]] = []
    for row in rows:
        p = captions_dir / f"{row['id']}.json"
        if not p.is_file():
            continue
        rec = json.loads(p.read_text(encoding="utf-8"))
        if rec.get("status") == "ready" and rec.get("sha256") == row["sha256"]:
            ready_items.append((row, rec["captions"]))

    if not ready_items:
        raise SystemExit("내보낼 캡션 완료 이미지가 없습니다. 먼저 caption 명령을 실행하세요.")

    # Stratified short(35%) / medium(45%) / long(20%) assignment per domain for ai-toolkit single-line .txt
    rng = random.Random(seed)
    by_dom: dict[str, list[tuple[dict[str, Any], dict[str, str]]]] = collections.defaultdict(list)
    for item in ready_items:
        by_dom[item[0]["domain"]].append(item)

    aitk_train = out_dir / "ai-toolkit" / "train"
    aitk_train.mkdir(parents=True, exist_ok=True)
    kohya_train = out_dir / "kohya-multiline" / "train"
    if also_kohya:
        kohya_train.mkdir(parents=True, exist_ok=True)

    chosen_styles = collections.Counter()
    exported_rows: list[dict[str, Any]] = []

    for dom in sorted(by_dom):
        items = list(by_dom[dom])
        rng.shuffle(items)
        n = len(items)
        n_short = round(n * 0.35)
        n_med = round(n * 0.45)
        style_plan = ["short"] * n_short + ["medium"] * n_med + ["long"] * max(0, n - n_short - n_med)
        while len(style_plan) < n:
            style_plan.append("medium")
        style_plan = style_plan[:n]

        for (row, caps), chosen in zip(items, style_plan):
            style_key = chosen if mode == "mixed" else mode
            txt = caps[style_key]
            if strip_style_words:
                txt = sanitize_style_words(txt)
            txt = clean_single_line(txt)
            if not txt:
                raise ValueError(f"Empty exported caption for {row['id']}")

            ext = row["path"].suffix.lower()
            dst_img = aitk_train / f"{row['id']}{ext}"
            if not dst_img.exists() or dst_img.stat().st_size != row["path"].stat().st_size:
                shutil.copyfile(row["path"], dst_img)
            dst_img.with_suffix(".txt").write_text(txt + "\n", encoding="utf-8")

            if also_kohya:
                k_img = kohya_train / f"{row['id']}{ext}"
                if not k_img.exists() or k_img.stat().st_size != row["path"].stat().st_size:
                    shutil.copyfile(row["path"], k_img)
                parts = [
                    clean_single_line(sanitize_style_words(caps[k]) if strip_style_words else caps[k])
                    for k in ("short", "medium", "long")
                ]
                k_img.with_suffix(".txt").write_text("\n---===---\n".join(parts) + "\n", encoding="utf-8")

            chosen_styles[style_key] += 1
            exported_rows.append({
                "id": row["id"],
                "domain": dom,
                "file": dst_img.name,
                "sha256": row["sha256"],
                "orientation": row["orientation"],
                "caption_style": style_key,
                "word_count": len(txt.split()),
            })

    summary = {
        "source_dir": str(dataset_dir.resolve()),
        "total_exported": len(exported_rows),
        "mode": mode,
        "caption_style_counts": dict(chosen_styles),
        "domain_counts": dict(collections.Counter(r["domain"] for r in exported_rows)),
        "orientation_counts": dict(collections.Counter(r["orientation"] for r in exported_rows)),
        "dataset_sha256": sha256_bytes(
            json.dumps(exported_rows, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ),
        "images": exported_rows,
    }
    save_json_atomic(out_dir / "ai-toolkit" / "export-manifest.json", summary)

    print(f"=== 학습 폴더 내보내기 완료: {aitk_train} ===", flush=True)
    print(f"총 {len(exported_rows)}장 | 캡션 길이 분포: {dict(chosen_styles)}", flush=True)
    print(f"도메인 분포: {summary['domain_counts']}", flush=True)
    print(f"화면비 분포: {summary['orientation_counts']}", flush=True)
    if also_kohya:
        print(f"Kohya 멀티라인 폴더도 함께 생성됨: {kohya_train}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="무보정 아이폰 스냅샷 캡셔닝 및 ai-toolkit 내보내기")
    sub = parser.add_subparsers(dest="command", required=True)

    p_cap = sub.add_parser("caption", help="OpenAI Vision으로 short/medium/long 사실 캡션 생성")
    p_cap.add_argument("dataset_dir", type=Path)
    p_cap.add_argument("--model", default=DEFAULT_MODEL)
    p_cap.add_argument("--workers", type=int, default=6)
    p_cap.add_argument("--limit", type=int, default=None)
    p_cap.add_argument("--overwrite", action="store_true")

    p_aud = sub.add_parser("audit", help="생성된 캡션의 금지어·길이·오염률 감사")
    p_aud.add_argument("dataset_dir", type=Path)

    p_exp = sub.add_parser("export", help="ai-toolkit 학습용 단일 줄 .txt 폴더 내보내기")
    p_exp.add_argument("dataset_dir", type=Path)
    p_exp.add_argument("out_dir", type=Path)
    p_exp.add_argument(
        "--mode",
        choices=["mixed", "short", "medium", "long"],
        default="mixed",
        help="mixed(권장): 도메인별 short 35% / medium 45% / long 20% 계층 분배",
    )
    p_exp.add_argument("--seed", type=int, default=20261211)
    p_exp.add_argument("--strip-style-words", action="store_true", help="내보낼 때 스타일 금지어 자동 제거")
    p_exp.add_argument("--also-kohya", action="store_true", help="Kohya 멀티라인(---===---) 폴더도 함께 내보내기")

    args = parser.parse_args()
    if args.command == "caption":
        cmd_caption(args.dataset_dir, args.model, args.workers, args.limit, args.overwrite)
    elif args.command == "audit":
        cmd_audit(args.dataset_dir)
    elif args.command == "export":
        cmd_export(args.dataset_dir, args.out_dir, args.mode, args.seed, args.strip_style_words, args.also_kohya)


if __name__ == "__main__":
    main()
