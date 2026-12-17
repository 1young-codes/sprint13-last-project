"""Wikimedia Commons 무보정 아이폰 스냅샷 자동 수집 + EXIF·광학·CLIP 시각 검증 필터.

기존 Realistic Snapshot V1을 대체하는 범용 실사 LoRA/LoKr 학습용 데이터셋을
일관된 광학 특성(무보정 스마트폰 스냅, 깊은 심도, 선명한 미세 질감, 누끼·보케 배제)과
CLIP 시각 분류 검증(차량·열차·화면·옛사진·표지판 차단 + 실제 내용 기준 도메인 라우팅)으로
수집·정제합니다.

사용 예:
    # 1) 기존 수집 폴더를 CLIP 시각 검증으로 잡사진 제거 + 실제 내용 기준 도메인 재분류
    python -m models.generative_ai.usage_examples.iphone_snapshot_dataset reclassify "./iphone-snapshots-600"

    # 2) 부족한 도메인만 Wikimedia Commons에서 무보정 아이폰 스냅샷 추가 수집 (CLIP 시각 검증 포함)
    python -m models.generative_ai.usage_examples.iphone_snapshot_dataset collect "./iphone-snapshots-600" --target-count 600

    # 3) 내 PC의 로컬 사진 폴더를 같은 기준으로 감사(+ 통과분만 복사)
    python -m models.generative_ai.usage_examples.iphone_snapshot_dataset audit "C:/photos/my_iphone" --out-dir outputs/my_audit --copy-passed outputs/my_passed

    # 4) 오프라인 리뷰 갤러리 생성 및 수동 제외 반영
    python -m models.generative_ai.usage_examples.iphone_snapshot_dataset review "./iphone-snapshots-600"
    python -m models.generative_ai.usage_examples.iphone_snapshot_dataset prune "./iphone-snapshots-600" exclude.json
"""

from __future__ import annotations

import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
import hashlib
import html
import io
import json
import math
import os
import random
import re
import shutil
import sys
import time
import tomllib
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
from PIL import ExifTags, Image, ImageFilter, ImageOps

DEFAULT_CONFIG = Path(__file__).with_suffix(".toml")
API_ENDPOINT = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = (
    "TilefishSnapshotCollector/1.1 "
    "(https://github.com/1young-codes/sprint13-last-project; LoRA dataset curation)"
)
PURE_IOS_RE = re.compile(r"^\s*\d+(?:\.\d+){1,2}\s*$")
IPHONE_MODEL_RE = re.compile(r"\biPhone\s*(\d+)", re.IGNORECASE)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
EXIF_TAG_NAMES = {tag_id: name for tag_id, name in ExifTags.TAGS.items()}


def load_config(path: Path) -> dict[str, Any]:
    with path.open("rb") as f:
        return tomllib.load(f)


def parse_rational(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, str):
        s = value.strip()
        if "/" in s:
            num, _, den = s.partition("/")
            try:
                d = float(den)
                return float(num) / d if d != 0 else None
            except ValueError:
                return None
        try:
            return float(s)
        except ValueError:
            return None
    if hasattr(value, "numerator") and hasattr(value, "denominator"):
        return float(value.numerator) / float(value.denominator) if value.denominator else None
    return None


def classify_orientation(width: int, height: int) -> str:
    ratio = width / max(height, 1)
    if ratio > 1.05:
        return "landscape"
    if ratio < 0.95:
        return "portrait"
    return "square"


def strip_html(text: str) -> str:
    clean = re.sub(r"<[^>]+>", " ", text or "")
    return re.sub(r"\s+", " ", html.unescape(clean)).strip()


def compute_dhash(image: Image.Image) -> int:
    small = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    arr = np.asarray(small, dtype=np.int16)
    bits = (arr[:, 1:] > arr[:, :-1]).flatten()
    val = 0
    for bit in bits:
        val = (val << 1) | int(bit)
    return val


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def resize_to_area(image: Image.Image, target_side: int) -> Image.Image:
    w, h = image.size
    scale = math.sqrt((target_side * target_side) / max(w * h, 1))
    if scale >= 1.0:
        return image
    nw = max(16, round(w * scale))
    nh = max(16, round(h * scale))
    return image.resize((nw, nh), Image.Resampling.LANCZOS)


def measure_optical(image: Image.Image, optical_cfg: dict[str, Any]) -> dict[str, float]:
    rgb = resize_to_area(image.convert("RGB"), int(optical_cfg["eval_area_side"]))
    gray_im = rgb.convert("L")
    g = np.asarray(gray_im, dtype=np.float32)
    arr = np.asarray(rgb, dtype=np.float32)

    lap = g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4.0 * g[1:-1, 1:-1]
    lap_var = float(lap.var())

    blur = np.asarray(gray_im.filter(ImageFilter.GaussianBlur(radius=1.5)), dtype=np.float32)
    hf = g - blur
    hf_all = float(np.sqrt(np.mean(hf * hf)))

    h, w = g.shape
    c_hf = hf[h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4]
    hf_center = float(np.sqrt(np.mean(c_hf * c_hf)))

    bg_mask = np.ones((h, w), dtype=bool)
    bg_mask[h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4] = False
    bg_hf = hf[bg_mask]
    hf_bg = float(np.sqrt(np.mean(bg_hf * bg_hf)))
    bokeh_ratio = hf_center / max(hf_bg, 1e-4)

    my, mx = max(4, int(h * 0.08)), max(4, int(w * 0.08))
    bmask = np.ones((h, w), dtype=bool)
    bmask[my : h - my, mx : w - mx] = False
    border_rgb = arr[bmask]
    border_gray = g[bmask]
    border_std = float(border_gray.std())
    white_border_ratio = float(np.mean(np.all(border_rgb >= 245.0, axis=-1)))
    black_border_ratio = float(np.mean(np.all(border_rgb <= 5.0, axis=-1)))

    mean_luma = float(g.mean())
    contrast = float(g.std())

    return {
        "lap_var": round(lap_var, 2),
        "hf_all": round(hf_all, 3),
        "hf_center": round(hf_center, 3),
        "hf_bg": round(hf_bg, 3),
        "bokeh_ratio": round(bokeh_ratio, 3),
        "border_std": round(border_std, 2),
        "white_border_ratio": round(white_border_ratio, 4),
        "black_border_ratio": round(black_border_ratio, 4),
        "mean_luma": round(mean_luma, 2),
        "contrast": round(contrast, 2),
    }


def check_optical(metrics: dict[str, float], cfg: dict[str, Any]) -> str | None:
    if metrics["lap_var"] < cfg["min_lap_var"]:
        return f"low_sharpness(lap_var={metrics['lap_var']})"
    if metrics["lap_var"] > cfg["max_lap_var"]:
        return f"excessive_highfreq(lap_var={metrics['lap_var']})"
    if metrics["hf_all"] < cfg["min_hf_all"]:
        return f"low_microtexture(hf_all={metrics['hf_all']})"
    if metrics["hf_center"] < cfg["min_hf_center"]:
        return f"soft_subject(hf_center={metrics['hf_center']})"
    if metrics["hf_bg"] < cfg["min_hf_bg"]:
        return f"blurred_background(hf_bg={metrics['hf_bg']})"
    if metrics["bokeh_ratio"] > cfg["max_bokeh_ratio"] and metrics["hf_bg"] < cfg["min_hf_bg"] * 1.4:
        return f"shallow_dof_bokeh(ratio={metrics['bokeh_ratio']},bg={metrics['hf_bg']})"
    if metrics["border_std"] < cfg["min_border_std"]:
        return f"solid_border_cutout(border_std={metrics['border_std']})"
    if metrics["white_border_ratio"] > cfg["max_white_border_ratio"]:
        return f"white_bg_cutout(ratio={metrics['white_border_ratio']})"
    if metrics["black_border_ratio"] > cfg["max_black_border_ratio"]:
        return f"black_letterbox(ratio={metrics['black_border_ratio']})"
    if metrics["mean_luma"] < cfg["min_mean_luma"]:
        return f"underexposed(luma={metrics['mean_luma']})"
    if metrics["mean_luma"] > cfg["max_mean_luma"]:
        return f"overexposed_or_white(luma={metrics['mean_luma']})"
    if metrics["contrast"] < cfg["min_contrast"]:
        return f"flat_faded(contrast={metrics['contrast']})"
    return None


def check_exif(
    exif: dict[str, Any],
    width: int,
    height: int,
    exif_cfg: dict[str, Any],
    require_iphone: bool = True,
) -> str | None:
    if min(width, height) < exif_cfg["min_short_side"]:
        return f"low_resolution({width}x{height})"
    ar = width / max(height, 1)
    if ar < exif_cfg["min_aspect_ratio"] or ar > exif_cfg["max_aspect_ratio"]:
        return f"extreme_aspect({ar:.2f})"

    make = str(exif.get("Make") or "").strip()
    model = str(exif.get("Model") or "").strip()
    software = str(exif.get("Software") or "").strip()
    lens = str(exif.get("LensModel") or "").strip()
    focal35 = parse_rational(exif.get("FocalLengthIn35mmFilm"))

    if require_iphone and exif_cfg.get("require_apple_iphone", True):
        if "apple" not in make.lower() and "iphone" not in model.lower():
            return f"not_apple_iphone(make={make!r},model={model!r})"
        if re.search(r"\biPhone\s*SE\s*\((?:2nd|3rd)", model, re.IGNORECASE):
            pass  # iPhone SE 2nd/3rd gen (2020/2022) use modern Smart HDR 12MP sensor
        else:
            m = IPHONE_MODEL_RE.search(model)
            if not m:
                return f"unrecognized_iphone_model({model!r})"
            if int(m.group(1)) < int(exif_cfg["min_iphone_generation"]):
                return f"old_iphone_gen({model!r})"

    if exif_cfg.get("strict_ios_software", True) and software:
        if not PURE_IOS_RE.match(software):
            return f"edited_software({software!r})"

    if exif_cfg.get("reject_front_camera", True) and lens:
        low_lens = lens.lower()
        if "front" in low_lens or "truedepth" in low_lens:
            return f"front_camera({lens!r})"

    if exif_cfg.get("reject_portrait_mode", True):
        cr = parse_rational(exif.get("CustomRendered"))
        if cr is not None and int(round(cr)) in {7, 8}:
            return f"iphone_portrait_mode(CustomRendered={int(round(cr))})"

    if focal35 is not None and focal35 > 0:
        if focal35 < exif_cfg["min_focal_35mm"]:
            return f"ultrawide_distortion({focal35:.0f}mm)"
        if focal35 > exif_cfg["max_focal_35mm"]:
            return f"extreme_telephoto({focal35:.0f}mm)"

    return None


def extract_pil_exif(image: Image.Image) -> dict[str, Any]:
    out: dict[str, Any] = {}
    exif_obj = image.getexif()
    if not exif_obj:
        return out
    for tag_id, val in exif_obj.items():
        name = EXIF_TAG_NAMES.get(tag_id, str(tag_id))
        out[name] = val
    try:
        sub = exif_obj.get_ifd(0x8769)
        for tag_id, val in sub.items():
            name = EXIF_TAG_NAMES.get(tag_id, str(tag_id))
            out[name] = val
    except Exception:
        pass
    return out


class VisualGate:
    """Zero-shot CLIP visual verifier: rejects junk and assigns true visual domain."""

    def __init__(self, vision_cfg: dict[str, Any]) -> None:
        import torch
        from transformers import AutoModel, AutoProcessor

        self.torch = torch
        self.cfg = vision_cfg
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        model_id = str(vision_cfg["model_id"])
        print(f"CLIP 시각 검증기 불러오는 중: {model_id} ({self.device})...", flush=True)
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).to(self.device).eval()

        self.domain_labels = list(vision_cfg["domain_prompts"].keys())
        self.junk_labels = list(vision_cfg["junk_prompts"].keys())
        self.flat_texts: list[str] = []
        self.text_to_label: list[str] = []
        for lbl, prompts in list(vision_cfg["domain_prompts"].items()) + list(vision_cfg["junk_prompts"].items()):
            if not isinstance(prompts, list) or not all(isinstance(p, str) for p in prompts):
                raise ValueError(f"vision prompt config must be a list of strings: {lbl!r}")
            for pr in prompts:
                self.flat_texts.append(pr)
                self.text_to_label.append(lbl)

        # Pre-compute normalized text features once
        text_inputs = self.processor(text=self.flat_texts, padding=True, truncation=True, return_tensors="pt").to(
            self.device
        )
        with torch.inference_mode():
            text_feats = self.model.get_text_features(**text_inputs)
            self.text_feats = text_feats / text_feats.norm(dim=-1, keepdim=True)
            self.logit_scale = self.model.logit_scale.exp().detach()
        print("CLIP 시각 검증기 준비 완료.", flush=True)

    def classify_batch(self, images: list[Image.Image], batch_size: int = 16) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        torch = self.torch
        min_domain_score = float(self.cfg["min_domain_score"])
        max_junk_total = float(self.cfg["max_junk_total"])

        for start in range(0, len(images), batch_size):
            chunk = images[start : start + batch_size]
            img_inputs = self.processor(images=chunk, return_tensors="pt").to(self.device)
            with torch.inference_mode():
                img_feats = self.model.get_image_features(**img_inputs)
                img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True)
                logits = self.logit_scale * (img_feats @ self.text_feats.T)
                probs = torch.softmax(logits, dim=-1).cpu().numpy()

            for row in probs:
                # Sum prompt probabilities belonging to each label so multi-prompt domains don't split mass
                label_scores: dict[str, float] = {}
                for lbl in self.domain_labels + self.junk_labels:
                    idxs = [i for i, x in enumerate(self.text_to_label) if x == lbl]
                    label_scores[lbl] = float(sum(row[i] for i in idxs))

                best_label, best_score = max(label_scores.items(), key=lambda kv: kv[1])
                junk_total = sum(label_scores[j] for j in self.junk_labels)
                top_junk, top_junk_score = max(((j, label_scores[j]) for j in self.junk_labels), key=lambda kv: kv[1])
                best_domain, best_domain_score = max(
                    ((d, label_scores[d]) for d in self.domain_labels), key=lambda kv: kv[1]
                )

                reject_reason = None
                if best_label in self.junk_labels:
                    reject_reason = f"visual_{best_label}({best_score:.2f})"
                elif junk_total > max_junk_total:
                    reject_reason = f"visual_junk_sum({top_junk}={top_junk_score:.2f},sum={junk_total:.2f})"
                elif best_domain_score < min_domain_score:
                    reject_reason = f"visual_low_conf({best_domain}={best_domain_score:.2f})"

                results.append(
                    {
                        "domain": best_domain,
                        "score": round(best_domain_score, 4),
                        "junk_total": round(junk_total, 4),
                        "top_junk": top_junk,
                        "top_junk_score": round(top_junk_score, 4),
                        "scores": {k: round(v, 4) for k, v in sorted(label_scores.items(), key=lambda kv: -kv[1])[:4]},
                        "reject_reason": reject_reason,
                    }
                )
        return results


def http_get_json(params: dict[str, Any], delay: float = 0.25, retries: int = 4) -> dict[str, Any]:
    url = API_ENDPOINT + "?" + urllib.parse.urlencode(params)
    for attempt in range(retries):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=25) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            if delay > 0:
                time.sleep(delay)
            return data
        except urllib.error.HTTPError as err:
            if err.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                wait = min(30.0, (2 ** attempt) * 1.5)
                print(f"  [retry {attempt+1}] HTTP {err.code}, waiting {wait:.1f}s...", file=sys.stderr, flush=True)
                time.sleep(wait)
                continue
            raise
        except (urllib.error.URLError, TimeoutError):
            if attempt < retries - 1:
                time.sleep((2 ** attempt) * 1.5)
                continue
            raise
    raise RuntimeError("Wikimedia API request failed after retries")


def http_download_bytes(url: str, max_bytes: int, delay: float = 0.15, retries: int = 3) -> bytes | None:
    for attempt in range(retries):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                cl = resp.headers.get("Content-Length")
                if cl and int(cl) > max_bytes:
                    return None
                chunks = []
                total = 0
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > max_bytes:
                        return None
                    chunks.append(chunk)
            if delay > 0:
                time.sleep(delay)
            return b"".join(chunks)
        except urllib.error.HTTPError as err:
            if err.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                time.sleep(min(25.0, (2 ** attempt) * 2.0))
                continue
            return None
        except (urllib.error.URLError, TimeoutError):
            if attempt < retries - 1:
                time.sleep((2 ** attempt) * 1.5)
                continue
            return None
    return None


def compute_quotas(weights: dict[str, float], total: int) -> dict[str, int]:
    s = sum(weights.values())
    raw = {k: (v / s) * total for k, v in weights.items()}
    floored = {k: int(math.floor(val)) for k, val in raw.items()}
    rem = total - sum(floored.values())
    order = sorted(raw, key=lambda k: raw[k] - floored[k], reverse=True)
    for k in order[:rem]:
        floored[k] += 1
    return floored


def save_json_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def license_ok(lic: str, allowed: list[str]) -> bool:
    low = (lic or "").strip().lower()
    return any(tok in low for tok in allowed)


def compile_blocked_regex(blocked: list[str]) -> re.Pattern[str] | None:
    cleaned = [kw.strip() for kw in blocked if kw.strip()]
    if not cleaned:
        return None
    parts = [r"\b" + re.escape(kw) + r"\b" for kw in cleaned]
    return re.compile("|".join(parts), re.IGNORECASE)


def blocked_text_hit(text: str, pattern: re.Pattern[str] | None) -> str | None:
    if pattern is None or not text:
        return None
    m = pattern.search(text)
    return m.group(0).lower() if m else None


def effective_dimensions(width: int, height: int, exif: dict[str, Any]) -> tuple[int, int]:
    ori = parse_rational(exif.get("Orientation"))
    if ori is not None and int(round(ori)) in {5, 6, 7, 8}:
        return height, width
    return width, height


def resize_for_storage(image: Image.Image, max_long_side: int) -> Image.Image:
    w, h = image.size
    long_side = max(w, h)
    if long_side <= max_long_side:
        return image
    scale = max_long_side / long_side
    return image.resize((max(16, round(w * scale)), max(16, round(h * scale))), Image.Resampling.LANCZOS)


def next_item_id(records: list[dict[str, Any]], domain: str) -> str:
    used = {r["id"] for r in records}
    dom_tag = domain.split("_")[0][:4].upper()
    n = 1
    while f"{dom_tag}-{n:04d}" in used:
        n += 1
    return f"{dom_tag}-{n:04d}"


def reclassify_dataset(out_dir: Path, cfg: dict[str, Any], target_count: int | None = None) -> None:
    """Visually verify all existing images with CLIP, drop junk, move to true domains, trim over-quota domains."""
    manifest_path = out_dir / "manifest.json"
    rejected_path = out_dir / "rejected.jsonl"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = manifest.get("images", [])
    if not records:
        print("재분류할 이미지가 없습니다.", flush=True)
        return

    total_target = target_count if target_count is not None else int(manifest.get("target_count", cfg["target_count"]))
    domains_cfg = cfg["domains"]
    domain_quotas = compute_quotas({k: float(v["weight"]) for k, v in domains_cfg.items()}, total_target)
    orient_quotas = compute_quotas({k: float(v) for k, v in cfg["orientations"].items()}, total_target)

    gate = VisualGate(cfg["vision"])
    loaded_pairs: list[tuple[dict[str, Any], Image.Image]] = []
    missing_count = 0
    for rec in records:
        img_path = out_dir / rec["file"]
        if not img_path.is_file():
            missing_count += 1
            continue
        with Image.open(img_path) as im:
            loaded_pairs.append((rec, im.convert("RGB").copy()))

    print(f"기존 {len(loaded_pairs)}장 CLIP 시각 검증 실행 중...", flush=True)
    preds = gate.classify_batch([im for _, im in loaded_pairs], batch_size=16)

    valid_by_domain: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = collections.defaultdict(list)
    reject_reasons = collections.Counter()
    moved_count = 0

    for (rec, _), pred in zip(loaded_pairs, preds):
        if pred["reject_reason"]:
            reject_reasons[pred["reject_reason"].split("(")[0]] += 1
            (out_dir / rec["file"]).unlink(missing_ok=True)
            append_jsonl(
                rejected_path,
                {
                    "title": rec["title"],
                    "domain": rec["domain"],
                    "reason": pred["reject_reason"],
                    "vision": pred,
                },
            )
            continue
        valid_by_domain[pred["domain"]].append((rec, pred))

    # Keep up to domain quota per domain, prioritizing highest visual confidence
    kept: list[dict[str, Any]] = []
    trimmed_count = 0
    for dom in domains_cfg:
        items = sorted(valid_by_domain.get(dom, []), key=lambda pair: -pair[1]["score"])
        quota = domain_quotas[dom]
        for idx, (rec, pred) in enumerate(items):
            old_path = out_dir / rec["file"]
            if idx >= quota:
                trimmed_count += 1
                old_path.unlink(missing_ok=True)
                append_jsonl(
                    rejected_path,
                    {
                        "title": rec["title"],
                        "domain": dom,
                        "reason": f"reclassify_over_quota({dom})",
                        "vision": pred,
                    },
                )
                continue
            old_dom = rec["domain"]
            if old_dom != dom:
                moved_count += 1
            dom_tag = dom.split("_")[0][:4].upper()
            new_id = f"{dom_tag}-{idx + 1:04d}"
            ext = old_path.suffix or ".jpg"
            new_rel = Path("images") / dom / f"{new_id}{ext}"
            new_path = out_dir / new_rel
            new_path.parent.mkdir(parents=True, exist_ok=True)
            if old_path.resolve() != new_path.resolve():
                # Avoid filename collision with another record still to be moved
                tmp_path = out_dir / "images" / f"_tmp_{rec['sha256'][:12]}{ext}"
                shutil.move(str(old_path), str(tmp_path))
                rec["_tmp_path"] = str(tmp_path)
                rec["_dst_path"] = str(new_path)
            rec["id"] = new_id
            rec["domain"] = dom
            rec["file"] = new_rel.as_posix()
            rec["vision"] = {
                "domain": pred["domain"],
                "score": pred["score"],
                "junk_total": pred["junk_total"],
                "scores": pred["scores"],
            }
            kept.append(rec)

    # Finalize moves cleanly
    for rec in kept:
        tmp = rec.pop("_tmp_path", None)
        dst = rec.pop("_dst_path", None)
        if tmp and dst:
            shutil.move(tmp, dst)

    domain_counts = collections.Counter(r["domain"] for r in kept)
    orient_counts = collections.Counter(r["orientation"] for r in kept)
    save_json_atomic(
        manifest_path,
        {
            "target_count": total_target,
            "collected_count": len(kept),
            "domain_quotas": domain_quotas,
            "domain_counts": dict(domain_counts),
            "orientation_quotas": orient_quotas,
            "orientation_counts": dict(orient_counts),
            "vision_verified": True,
            "images": kept,
        },
    )
    build_review_page(out_dir)

    print("\n=== CLIP 시각 재분류 및 정제 완료 ===", flush=True)
    print(f"원래 {len(loaded_pairs)}장 -> 유지 {len(kept)}장 | 잡사진 삭제 {sum(reject_reasons.values())}장 | 쿼터 초과 정리 {trimmed_count}장 | 도메인 이동 {moved_count}장", flush=True)
    print(f"유지 도메인 분포: {dict(domain_counts)}", flush=True)
    print(f"부족 수량(추가 수집 필요): { {d: domain_quotas[d] - domain_counts[d] for d in domains_cfg} }", flush=True)
    print(f"유지 화면비 분포: {dict(orient_counts)}", flush=True)
    print(f"잡사진 탈락 내역: {dict(reject_reasons.most_common())}", flush=True)


def collect_dataset(
    out_dir: Path,
    cfg: dict[str, Any],
    target_count: int | None = None,
    max_per_author: int | None = None,
    delay: float | None = None,
    seed: int = 20261210,
    no_vision: bool = False,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    total_target = target_count if target_count is not None else int(cfg["target_count"])
    author_cap = max_per_author if max_per_author is not None else int(cfg["max_per_author"])
    req_delay = delay if delay is not None else float(cfg["request_delay_sec"])
    max_bytes = int(float(cfg["download_max_mb"]) * 1024 * 1024)

    domains_cfg: dict[str, dict[str, Any]] = cfg["domains"]
    domain_quotas = compute_quotas({k: float(v["weight"]) for k, v in domains_cfg.items()}, total_target)
    orient_quotas = compute_quotas({k: float(v) for k, v in cfg["orientations"].items()}, total_target)
    orient_caps = {
        "landscape": orient_quotas["landscape"] + max(3, int(total_target * 0.04)),
        "portrait": orient_quotas["portrait"] + max(3, int(total_target * 0.04)),
        "square": orient_quotas["square"] + max(2, int(total_target * 0.02)),
    }

    vision_enabled = bool(cfg.get("vision", {}).get("enabled", True)) and not no_vision
    visual_gate = VisualGate(cfg["vision"]) if vision_enabled else None

    manifest_path = out_dir / "manifest.json"
    rejected_path = out_dir / "rejected.jsonl"
    seen_path = out_dir / "seen_titles.jsonl"

    records: list[dict[str, Any]] = []
    if manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        records = existing.get("images", [])

    seen_titles: set[str] = {r["title"] for r in records}
    if seen_path.is_file():
        for line in seen_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    seen_titles.add(json.loads(line)["title"])
                except Exception:
                    pass

    domain_counts = collections.Counter(r["domain"] for r in records)
    orient_counts = collections.Counter(r["orientation"] for r in records)
    author_counts = collections.Counter(r["author"] for r in records)
    dhashes: list[int] = [int(r["dhash"], 16) for r in records]
    sha_set: set[str] = {r["sha256"] for r in records}
    reject_reasons = collections.Counter()

    print(
        f"목표: {total_target}장 | 기존 수집: {len(records)}장 | 작성자당 상한: {author_cap}장 | CLIP 검증: {vision_enabled}",
        flush=True,
    )
    print(f"도메인 목표: {domain_quotas}", flush=True)
    print(f"현재 도메인: {dict(domain_counts)}", flush=True)
    print(f"화면비 목표: {orient_quotas} | 현재: {dict(orient_counts)}", flush=True)

    rng = random.Random(seed)
    iphone_cats = list(cfg["iphone_categories"])
    allowed_lics = [s.lower() for s in cfg["allowed_licenses"]]
    blocked_re = compile_blocked_regex(cfg["exif"].get("blocked_keywords", []))
    exif_cfg = cfg["exif"]
    optical_cfg = cfg["optical"]
    dhash_thresh = int(optical_cfg["dhash_max_distance"])
    save_fmt = str(cfg.get("save_format", "jpg")).lower()
    jpeg_q = int(cfg.get("jpeg_quality", 95))
    max_side = int(cfg.get("max_long_side", 1600))
    dl_workers = max(1, int(cfg.get("download_workers", 3)))
    search_excl = str(cfg.get("search_exclusions", "")).strip()

    domain_schedules: dict[str, list[tuple[str, str, int]]] = {}
    for dom, dcfg in domains_cfg.items():
        first_page = [(cat, q, 0) for q in dcfg["queries"] for cat in iphone_cats]
        later_pages = [(cat, q, off) for off in (35, 70) for q in dcfg["queries"] for cat in iphone_cats]
        rng.shuffle(first_page)
        rng.shuffle(later_pages)
        domain_schedules[dom] = first_page + later_pages

    domain_cursors = {dom: 0 for dom in domains_cfg}
    exhausted_pairs: set[tuple[str, str]] = set()
    domain_order = list(domains_cfg.keys())
    rr_idx = 0

    def persist_manifest() -> None:
        save_json_atomic(
            manifest_path,
            {
                "target_count": total_target,
                "collected_count": len(records),
                "domain_quotas": domain_quotas,
                "domain_counts": dict(domain_counts),
                "orientation_quotas": orient_quotas,
                "orientation_counts": dict(orient_counts),
                "vision_verified": vision_enabled,
                "images": records,
            },
        )

    def record_reject(title: str, domain: str, reason: str, extra: dict[str, Any] | None = None) -> None:
        key = reason.split("(")[0]
        reject_reasons[key] += 1
        entry = {"title": title, "domain": domain, "reason": reason}
        if extra:
            entry.update(extra)
        append_jsonl(rejected_path, entry)

    while len(records) < total_target:
        pending_domains = [
            d for d in domains_cfg
            if domain_counts[d] < domain_quotas[d] and domain_cursors[d] < len(domain_schedules[d])
        ]
        if not pending_domains:
            print("더 이상 탐색할 쿼리가 없습니다.", file=sys.stderr, flush=True)
            break

        # Round-robin across pending domains so one slower domain never starves the others
        dom = None
        for _ in range(len(domain_order)):
            cand_dom = domain_order[rr_idx % len(domain_order)]
            rr_idx += 1
            if cand_dom in pending_domains:
                dom = cand_dom
                break
        if dom is None:
            break

        cat, query, offset = domain_schedules[dom][domain_cursors[dom]]
        domain_cursors[dom] += 1
        if offset > 0 and (cat, query) in exhausted_pairs:
            continue

        if query.startswith("deepcategory:") or not search_excl:
            search_str = f'incategory:"{cat}" {query}'
        else:
            search_str = f'incategory:"{cat}" {search_excl} {query}'

        try:
            resp = http_get_json(
                {
                    "action": "query",
                    "format": "json",
                    "generator": "search",
                    "gsrnamespace": 6,
                    "gsrlimit": 35,
                    "gsroffset": offset,
                    "gsrsearch": search_str,
                    "prop": "imageinfo",
                    "iiprop": "url|size|mime|metadata|extmetadata|user",
                },
                delay=req_delay,
            )
        except Exception as err:
            print(f"  [API 오류] {dom} | {search_str}: {err}", file=sys.stderr, flush=True)
            continue

        pages = list(resp.get("query", {}).get("pages", {}).values())
        if len(pages) < 35:
            exhausted_pairs.add((cat, query))
        rng.shuffle(pages)

        candidates: list[dict[str, Any]] = []
        batch_author_pending: collections.Counter[str] = collections.Counter()
        max_batch = min(18, max(6, (total_target - len(records)) * 2))

        for page in pages:
            if len(candidates) >= max_batch:
                break

            title = page.get("title", "")
            if not title or title in seen_titles:
                continue
            seen_titles.add(title)
            append_jsonl(seen_path, {"title": title})

            infos = page.get("imageinfo") or []
            if not infos:
                continue
            ii = infos[0]

            mime = str(ii.get("mime") or "").lower()
            if mime not in {"image/jpeg", "image/png", "image/webp"}:
                record_reject(title, dom, f"mime({mime})")
                continue

            url = ii.get("url")
            size_bytes = int(ii.get("size") or 0)
            if not url or size_bytes > max_bytes:
                record_reject(title, dom, f"file_too_large({size_bytes})")
                continue

            ext = ii.get("extmetadata") or {}
            lic = strip_html(ext.get("LicenseShortName", {}).get("value", ""))
            if not license_ok(lic, allowed_lics):
                record_reject(title, dom, f"license({lic})")
                continue

            author = strip_html(ext.get("Artist", {}).get("value", "")) or str(ii.get("user") or "unknown")
            author_key = author[:80].lower()
            if author_counts[author_key] + batch_author_pending[author_key] >= author_cap:
                record_reject(title, dom, f"author_cap({author_key})")
                continue

            desc = strip_html(ext.get("ImageDescription", {}).get("value", ""))
            cats_txt = strip_html(ext.get("Categories", {}).get("value", ""))
            kw_hit = blocked_text_hit(f"{title} {desc} {cats_txt}", blocked_re)
            if kw_hit:
                record_reject(title, dom, f"blocked_keyword({kw_hit})")
                continue

            wm_exif = {
                m["name"]: m["value"]
                for m in (ii.get("metadata") or [])
                if isinstance(m, dict) and "name" in m
            }
            w, h = int(ii.get("width") or 0), int(ii.get("height") or 0)
            ew, eh = effective_dimensions(w, h, wm_exif)
            exif_err = check_exif(wm_exif, ew, eh, exif_cfg, require_iphone=True)
            if exif_err:
                record_reject(title, dom, exif_err)
                continue

            pre_orient = classify_orientation(ew, eh)
            if orient_counts[pre_orient] >= orient_caps[pre_orient]:
                record_reject(title, dom, f"orientation_full({pre_orient})")
                continue

            batch_author_pending[author_key] += 1
            candidates.append({
                "title": title, "url": url, "lic": lic, "author_key": author_key, "wm_exif": wm_exif,
            })

        if not candidates:
            continue

        def fetch_one(cand: dict[str, Any]) -> tuple[dict[str, Any], bytes | None]:
            return cand, http_download_bytes(cand["url"], max_bytes=max_bytes, delay=0.15)

        if dl_workers > 1 and len(candidates) > 1:
            with ThreadPoolExecutor(max_workers=dl_workers) as pool:
                fetched = list(pool.map(fetch_one, candidates))
        else:
            fetched = [fetch_one(c) for c in candidates]

        # Stage 2b: optical + EXIF check on downloaded images
        opt_passed: list[dict[str, Any]] = []
        for cand, raw_bytes in fetched:
            title = cand["title"]
            if not raw_bytes:
                record_reject(title, dom, "download_failed")
                continue
            try:
                with Image.open(io.BytesIO(raw_bytes)) as raw_im:
                    pil_exif = extract_pil_exif(raw_im)
                    im = ImageOps.exif_transpose(raw_im).convert("RGB")
            except Exception as err:
                record_reject(title, dom, f"decode_failed({err})")
                continue

            merged_exif = dict(cand["wm_exif"])
            for k in ("Make", "Model", "Software", "LensModel", "FocalLengthIn35mmFilm", "FNumber", "CustomRendered"):
                if k not in merged_exif and k in pil_exif:
                    merged_exif[k] = pil_exif[k]
            tw, th = im.size
            exif_err2 = check_exif(merged_exif, tw, th, exif_cfg, require_iphone=True)
            if exif_err2:
                record_reject(title, dom, exif_err2)
                continue

            orient = classify_orientation(tw, th)
            if orient_counts[orient] >= orient_caps[orient]:
                record_reject(title, dom, f"orientation_full({orient})")
                continue

            metrics = measure_optical(im, optical_cfg)
            opt_err = check_optical(metrics, optical_cfg)
            if opt_err:
                record_reject(title, dom, opt_err, {"metrics": metrics})
                continue

            dh = compute_dhash(im)
            if any(hamming_distance(dh, prev) <= dhash_thresh for prev in dhashes):
                record_reject(title, dom, "near_duplicate_dhash")
                continue

            opt_passed.append({
                **cand,
                "im": im,
                "merged_exif": merged_exif,
                "tw": tw,
                "th": th,
                "orient": orient,
                "metrics": metrics,
                "dhash": dh,
            })

        if not opt_passed:
            continue

        # Stage 3: CLIP visual verification + dynamic routing to TRUE visual domain
        preds = (
            visual_gate.classify_batch([x["im"] for x in opt_passed], batch_size=16)
            if visual_gate is not None
            else [{"domain": dom, "score": 1.0, "junk_total": 0.0, "scores": {}, "reject_reason": None} for _ in opt_passed]
        )

        for item, pred in zip(opt_passed, preds):
            if len(records) >= total_target:
                break

            title = item["title"]
            author_key = item["author_key"]
            if pred["reject_reason"]:
                record_reject(title, dom, pred["reject_reason"], {"vision": pred})
                continue

            true_dom = pred["domain"]
            if domain_counts[true_dom] >= domain_quotas[true_dom]:
                record_reject(title, true_dom, f"visual_domain_full({true_dom})")
                continue

            if author_counts[author_key] >= author_cap:
                record_reject(title, true_dom, f"author_cap({author_key})")
                continue

            orient = item["orient"]
            if orient_counts[orient] >= orient_caps[orient]:
                record_reject(title, true_dom, f"orientation_full({orient})")
                continue

            dh = item["dhash"]
            if any(hamming_distance(dh, prev) <= dhash_thresh for prev in dhashes):
                record_reject(title, true_dom, "near_duplicate_dhash")
                continue

            stored = resize_for_storage(item["im"], max_side)
            buf = io.BytesIO()
            ext_out = ".png" if save_fmt == "png" else ".jpg"
            if save_fmt == "png":
                stored.save(buf, format="PNG", compress_level=2)
            else:
                stored.save(buf, format="JPEG", quality=jpeg_q, subsampling=0, optimize=True)
            out_bytes = buf.getvalue()
            digest = hashlib.sha256(out_bytes).hexdigest()
            if digest in sha_set:
                record_reject(title, true_dom, "exact_duplicate_sha256")
                continue

            item_id = next_item_id(records, true_dom)
            rel_path = Path("images") / true_dom / f"{item_id}{ext_out}"
            abs_path = out_dir / rel_path
            abs_path.parent.mkdir(parents=True, exist_ok=True)
            abs_path.write_bytes(out_bytes)

            merged_exif = item["merged_exif"]
            metrics = item["metrics"]
            rec = {
                "id": item_id,
                "domain": true_dom,
                "file": rel_path.as_posix(),
                "title": title,
                "url": item["url"],
                "author": author_key,
                "license": item["lic"],
                "category_source": cat,
                "query": query,
                "original_size": [item["tw"], item["th"]],
                "saved_size": list(stored.size),
                "orientation": orient,
                "sha256": digest,
                "dhash": f"{dh:016x}",
                "exif": {
                    "make": str(merged_exif.get("Make") or ""),
                    "model": str(merged_exif.get("Model") or ""),
                    "software": str(merged_exif.get("Software") or ""),
                    "lens": str(merged_exif.get("LensModel") or ""),
                    "focal_35mm": parse_rational(merged_exif.get("FocalLengthIn35mmFilm")),
                    "f_number": parse_rational(merged_exif.get("FNumber")),
                },
                "metrics": metrics,
                "vision": {
                    "domain": pred["domain"],
                    "score": pred["score"],
                    "junk_total": pred["junk_total"],
                    "scores": pred["scores"],
                },
            }
            records.append(rec)
            domain_counts[true_dom] += 1
            orient_counts[orient] += 1
            author_counts[author_key] += 1
            dhashes.append(dh)
            sha_set.add(digest)
            persist_manifest()

            routed_note = f" [routed:{dom}->{true_dom}]" if true_dom != dom else ""
            print(
                f"[{len(records):3d}/{total_target}] {item_id} ({true_dom}:{pred['score']:.2f}, {orient}) "
                f"{rec['exif']['model']} lap={metrics['lap_var']:.0f} hf={metrics['hf_all']:.1f}{routed_note}",
                flush=True,
            )

    persist_manifest()
    print("\n=== 수집 완료 요약 ===", flush=True)
    print(f"수집 수량: {len(records)} / {total_target}", flush=True)
    print(f"도메인 분포: {dict(domain_counts)}", flush=True)
    print(f"화면비 분포: {dict(orient_counts)}", flush=True)
    print(f"상위 탈락 사유: {dict(reject_reasons.most_common(12))}", flush=True)
    build_review_page(out_dir)


def audit_folder(
    folder: Path,
    cfg: dict[str, Any],
    out_dir: Path,
    copy_passed: Path | None = None,
    require_iphone: bool = False,
) -> None:
    files = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if not files:
        raise ValueError(f"이미지 파일이 없습니다: {folder}")

    exif_cfg = cfg["exif"]
    optical_cfg = cfg["optical"]
    dhash_thresh = int(optical_cfg["dhash_max_distance"])

    passed: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    reasons = collections.Counter()
    dhashes: list[tuple[int, str]] = []

    for path in files:
        rel = path.relative_to(folder).as_posix()
        try:
            with Image.open(path) as raw_im:
                pil_exif = extract_pil_exif(raw_im)
                im = ImageOps.exif_transpose(raw_im).convert("RGB")
        except Exception as err:
            reasons["decode_failed"] += 1
            rejected.append({"file": rel, "reason": f"decode_failed({err})"})
            continue

        w, h = im.size
        orient = classify_orientation(w, h)
        metrics = measure_optical(im, optical_cfg)
        err = check_exif(pil_exif, w, h, exif_cfg, require_iphone=require_iphone)
        if not err:
            err = check_optical(metrics, optical_cfg)
        dh = compute_dhash(im)
        if not err:
            dup = next((prev_rel for prev_dh, prev_rel in dhashes if hamming_distance(dh, prev_dh) <= dhash_thresh), None)
            if dup is not None:
                err = f"near_duplicate({dup})"

        entry = {
            "file": rel,
            "abs_path": str(path.resolve()),
            "size": [w, h],
            "orientation": orient,
            "exif": {
                "make": str(pil_exif.get("Make") or ""),
                "model": str(pil_exif.get("Model") or ""),
                "software": str(pil_exif.get("Software") or ""),
                "focal_35mm": parse_rational(pil_exif.get("FocalLengthIn35mmFilm")),
            },
            "metrics": metrics,
        }
        if err:
            reasons[err.split("(")[0]] += 1
            rejected.append(entry | {"reason": err})
        else:
            dhashes.append((dh, rel))
            passed.append(entry)
            if copy_passed is not None:
                dst = copy_passed / path.relative_to(folder)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, dst)

    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "source_folder": str(folder.resolve()),
        "total": len(files),
        "passed": len(passed),
        "rejected": len(rejected),
        "pass_rate": round(len(passed) / len(files), 4),
        "passed_orientations": dict(collections.Counter(r["orientation"] for r in passed)),
        "reject_reasons": dict(reasons.most_common()),
        "passed_items": passed,
        "rejected_items": rejected,
    }
    save_json_atomic(out_dir / "audit-report.json", report)
    write_audit_html(out_dir / "audit-review.html", report)

    print(f"=== 감사 완료: {folder} ===", flush=True)
    print(f"전체 {len(files)}장 | 통과 {len(passed)}장 ({100*len(passed)/len(files):.1f}%) | 탈락 {len(rejected)}장", flush=True)
    print(f"통과 화면비: {report['passed_orientations']}", flush=True)
    if passed:
        med_lap = float(np.median([r["metrics"]["lap_var"] for r in passed]))
        med_hf = float(np.median([r["metrics"]["hf_all"] for r in passed]))
        med_bg = float(np.median([r["metrics"]["hf_bg"] for r in passed]))
        print(f"통과분 중앙값: lap_var={med_lap:.1f} | hf_all={med_hf:.2f} | hf_bg={med_bg:.2f}", flush=True)
    print(f"탈락 사유: {dict(reasons.most_common(12))}", flush=True)
    print(f"리뷰 페이지: {out_dir / 'audit-review.html'}", flush=True)


def write_audit_html(path: Path, report: dict[str, Any]) -> None:
    def card(item: dict[str, Any], badge: str, ok: bool) -> str:
        m = item.get("metrics", {})
        src = Path(item["abs_path"]).as_uri()
        info = (
            f"{item['file']} · {item['size'][0]}x{item['size'][1]} ({item['orientation']})"
            f"<br>lap={m.get('lap_var','-')} · hf={m.get('hf_all','-')} · bg={m.get('hf_bg','-')} · bokeh={m.get('bokeh_ratio','-')}"
            f"<br><b>{html.escape(badge)}</b>"
        )
        cls = "card ok" if ok else "card bad"
        return f'<article class="{cls}"><a href="{src}" target="_blank"><img src="{src}" loading="lazy"></a><p>{info}</p></article>'

    passed_cards = "".join(card(x, "PASS", True) for x in report["passed_items"][:300])
    rej_cards = "".join(card(x, x["reason"], False) for x in report["rejected_items"][:300])
    page = f"""<!doctype html><html lang="ko"><meta charset="utf-8">
<title>데이터셋 광학·EXIF 감사 결과</title>
<style>
body{{font:14px/1.5 system-ui,sans-serif;background:#f5f6f8;color:#1b2530;max-width:1500px;margin:auto;padding:20px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:14px}}
.card{{background:#fff;border:2px solid #d0d7df;border-radius:8px;overflow:hidden}}
.card.ok{{border-color:#2e8540}}.card.bad{{border-color:#c6362c}}
.card img{{width:100%;height:190px;object-fit:cover;display:block;background:#e6eaef}}
.card p{{margin:8px 10px;font-size:12px;word-break:break-all}}
</style>
<h1>데이터셋 감사: {html.escape(report['source_folder'])}</h1>
<p>전체 {report['total']}장 · 통과 {report['passed']}장 ({report['pass_rate']*100:.1f}%) · 탈락 {report['rejected']}장</p>
<h2>탈락 ({len(report['rejected_items'])}장 중 최대 300장 표시)</h2><section class="grid">{rej_cards}</section>
<h2>통과 ({len(report['passed_items'])}장 중 최대 300장 표시)</h2><section class="grid">{passed_cards}</section>
</html>"""
    path.write_text(page, encoding="utf-8")


def build_review_page(out_dir: Path) -> Path:
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    images = manifest.get("images", [])
    data_json = json.dumps(images, ensure_ascii=False).replace("</", "<\\/")
    page = f"""<!doctype html><html lang="ko"><meta charset="utf-8">
<title>수집된 아이폰 스냅샷 검수 ({len(images)}장)</title>
<style>
body{{font:14px/1.5 system-ui,sans-serif;background:#f5f6f8;color:#1d2631;max-width:1600px;margin:auto;padding:20px}}
.bar{{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin:14px 0}}
select,button{{padding:8px 12px;border:1px solid #c5cdd6;border-radius:6px;background:#fff;cursor:pointer}}
button.primary{{background:#174f92;color:#fff;border-color:#174f92}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(270px,1fr));gap:14px}}
.card{{background:#fff;border:2px solid #d0d7df;border-radius:8px;overflow:hidden;cursor:pointer}}
.card.excluded{{border-color:#c6362c;opacity:.45}}
.card img{{width:100%;height:200px;object-fit:cover;display:block;background:#e5e9ee}}
.meta{{padding:8px 10px;font-size:12px}}
.meta b{{font-size:13px}}
</style>
<h1>아이폰 스냅샷 수집 검수 ({len(images)}장 · CLIP 시각 검증)</h1>
<p>카드를 클릭하면 <b>제외 표시(빨간 테두리)</b> 됩니다. 검수가 끝나면 제외 목록 JSON을 저장한 뒤 <code>prune</code> 명령으로 정리하세요.</p>
<div class="bar">
  <select id="dom"><option value="">모든 도메인</option></select>
  <select id="ori"><option value="">모든 비율</option><option value="landscape">가로</option><option value="portrait">세로</option><option value="square">정사각</option></select>
  <button id="export" class="primary">제외 목록 JSON 저장 (0장)</button>
  <span id="stats"></span>
</div>
<section class="grid" id="grid"></section>
<script>
const ITEMS = {data_json};
const excluded = new Set(JSON.parse(localStorage.getItem('iphone-snap-excluded-v2') || '[]'));
const domSel = document.getElementById('dom');
const oriSel = document.getElementById('ori');
const grid = document.getElementById('grid');
const exportBtn = document.getElementById('export');
const stats = document.getElementById('stats');
for (const d of [...new Set(ITEMS.map(x => x.domain))].sort()) {{
  const opt = document.createElement('option'); opt.value = d; opt.textContent = d; domSel.append(opt);
}}
function updateBtn() {{
  exportBtn.textContent = `제외 목록 JSON 저장 (${{excluded.size}}장)`;
  localStorage.setItem('iphone-snap-excluded-v2', JSON.stringify([...excluded]));
}}
function render() {{
  const d = domSel.value, o = oriSel.value;
  const shown = ITEMS.filter(x => (!d || x.domain === d) && (!o || x.orientation === o));
  stats.textContent = `표시 ${{shown.length}} / 전체 ${{ITEMS.length}}장`;
  grid.replaceChildren();
  for (const x of shown) {{
    const card = document.createElement('article');
    card.className = 'card' + (excluded.has(x.id) ? ' excluded' : '');
    const m = x.metrics, e = x.exif, v = x.vision || {{}};
    const vtxt = v.score !== undefined ? `CLIP=${{v.score.toFixed(2)}}` : '';
    card.innerHTML = `<img src="${{x.file}}" loading="lazy"><div class="meta"><b>${{x.id}}</b> · ${{x.domain}} ${{vtxt}} · ${{x.orientation}}<br>${{e.model}} (iOS ${{e.software || '-'}}, ${{e.focal_35mm || '-'}}mm)<br>lap=${{m.lap_var}} · hf=${{m.hf_all}} · bg=${{m.hf_bg}} · ${{x.license}}</div>`;
    card.onclick = () => {{ excluded.has(x.id) ? excluded.delete(x.id) : excluded.add(x.id); card.classList.toggle('excluded'); updateBtn(); }};
    grid.append(card);
  }}
}}
exportBtn.onclick = () => {{
  const blob = new Blob([JSON.stringify({{exclude_ids: [...excluded].sort()}}, null, 2)], {{type: 'application/json'}});
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = 'exclude.json'; a.click();
}};
domSel.onchange = render; oriSel.onchange = render; updateBtn(); render();
</script></html>"""
    review_path = out_dir / "review.html"
    review_path.write_text(page, encoding="utf-8")
    print(f"리뷰 갤러리 생성: {review_path}", flush=True)
    return review_path


def prune_dataset(out_dir: Path, exclude_file: Path) -> None:
    manifest_path = out_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw_exc = json.loads(exclude_file.read_text(encoding="utf-8"))
    exclude_ids = set(raw_exc["exclude_ids"] if isinstance(raw_exc, dict) else raw_exc)
    kept, removed = [], []
    for rec in manifest["images"]:
        if rec["id"] in exclude_ids:
            (out_dir / rec["file"]).unlink(missing_ok=True)
            removed.append(rec["id"])
        else:
            kept.append(rec)
    manifest["images"] = kept
    manifest["collected_count"] = len(kept)
    manifest["domain_counts"] = dict(collections.Counter(r["domain"] for r in kept))
    manifest["orientation_counts"] = dict(collections.Counter(r["orientation"] for r in kept))
    save_json_atomic(manifest_path, manifest)
    build_review_page(out_dir)
    print(f"제외 완료: {len(removed)}장 삭제, {len(kept)}장 유지", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="무보정 아이폰 스냅샷 데이터셋 수집 및 EXIF·광학·CLIP 시각 검증")
    sub = parser.add_subparsers(dest="command", required=True)

    p_col = sub.add_parser("collect", help="Wikimedia Commons에서 무보정 아이폰 스냅샷 수집 (CLIP 시각 검증 포함)")
    p_col.add_argument("out_dir", type=Path)
    p_col.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p_col.add_argument("--target-count", type=int, default=None)
    p_col.add_argument("--max-per-author", type=int, default=None)
    p_col.add_argument("--delay", type=float, default=None)
    p_col.add_argument("--seed", type=int, default=20261210)
    p_col.add_argument("--no-vision", action="store_true", help="CLIP 시각 검증 비활성화")

    p_rec = sub.add_parser("reclassify", help="기존 수집 폴더에 CLIP 시각 검증을 적용해 잡사진 삭제 및 도메인 재분류")
    p_rec.add_argument("out_dir", type=Path)
    p_rec.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p_rec.add_argument("--target-count", type=int, default=None)

    p_aud = sub.add_parser("audit", help="로컬 사진 폴더에 EXIF·보케·누끼·중복 품질 게이트 적용")
    p_aud.add_argument("folder", type=Path)
    p_aud.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p_aud.add_argument("--out-dir", type=Path, required=True)
    p_aud.add_argument("--copy-passed", type=Path, default=None)
    p_aud.add_argument("--require-iphone", action="store_true", help="로컬 감사 시에도 아이폰 EXIF 필수 체크")

    p_rev = sub.add_parser("review", help="수집 폴더의 오프라인 HTML 검수 페이지 재생성")
    p_rev.add_argument("out_dir", type=Path)

    p_pru = sub.add_parser("prune", help="리뷰에서 선택한 제외 ID 목록 반영")
    p_pru.add_argument("out_dir", type=Path)
    p_pru.add_argument("exclude_json", type=Path)

    args = parser.parse_args()
    if args.command == "collect":
        collect_dataset(
            args.out_dir,
            load_config(args.config),
            args.target_count,
            args.max_per_author,
            args.delay,
            args.seed,
            args.no_vision,
        )
    elif args.command == "reclassify":
        reclassify_dataset(args.out_dir, load_config(args.config), args.target_count)
    elif args.command == "audit":
        audit_folder(args.folder, load_config(args.config), args.out_dir, args.copy_passed, args.require_iphone)
    elif args.command == "review":
        build_review_page(args.out_dir)
    elif args.command == "prune":
        prune_dataset(args.out_dir, args.exclude_json)


if __name__ == "__main__":
    main()
