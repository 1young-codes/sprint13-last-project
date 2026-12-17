"""MOSS LoRA 비교(이전 LoRA vs 새 LoRA) 및 Epoch별 정량 지표 벤치마크.

Style LoRA(T2I)와 복원 LoRA(Paired Edit)를 모두 지원합니다.
- 입력 방식 1 (usage_examples 구조): --run <실험폴더> (plans.json과 images/<조건>/ 자동 연동)
- 입력 방식 2 (임의 폴더 나열): --candidate base=폴더 --candidate prev_lora=폴더 --candidate ep4=폴더 ...
  (두 방식을 함께 써서 --run의 기존 결과에 새 epoch 폴더만 덧붙일 수도 있습니다.)

예시 1 — Style LoRA epoch 비교 (이전 LoRA 대비):
    python -m evaluation.lora_benchmark --mode style \\
      --run /data/outputs/usage_examples/lora-compare \\
      --candidate ep4=/data/outputs/style/ep4 \\
      --candidate ep8=/data/outputs/style/ep8 \\
      --candidate ep12=/data/outputs/style/ep12 \\
      --base original --compare-to lora1 \\
      --out evaluation/results/style_lora_compare

예시 2 — 복원 LoRA(Paired) 비교 (마스크 내/외 분리 + 대조군 보존):
    python -m evaluation.lora_benchmark --mode restore \\
      --target-dir /data/datasets/texture_val/target \\
      --mask-dir /data/datasets/texture_val/mask \\
      --candidate input=/data/datasets/texture_val/reference \\
      --candidate ep4=/data/outputs/restore/ep4 \\
      --candidate ep8=/data/outputs/restore/ep8 \\
      --base input --compare-to input \\
      --out evaluation/results/restore_lora_compare
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import tomllib
from pathlib import Path
from typing import Any

import numpy as np

from evaluation.lora_metrics import (
    DEFAULT_CLIP_MODEL,
    DEFAULT_DINO_MODEL,
    DEFAULT_LPIPS_NET,
    DEFAULT_PICKSCORE_MODEL,
    DEFAULT_PICKSCORE_PROCESSOR,
    MetricBackends,
    cosine_similarity,
    l2_normalize,
    load_mask_array,
    load_rgb_array,
    paired_fidelity_metrics,
    rbf_mmd2,
)
from evaluation.lora_vlm import VLM_SCORE_KEYS, evaluate_vlm_pairs, load_vlm_interpreter

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# 지표 방향 (higher_is_better: True면 클수록 좋음, False면 작을수록 좋음)
METRIC_DIRECTIONS: dict[str, bool] = {
    "cmmd": False,
    "dino_mmd": False,
    "clip_score": True,
    "pick_score": True,
    "dino_vs_base": True,
    "lpips": False,
    "lpips_in": False,
    "lpips_out": False,
    "structure": True,
    "structure_in": True,
    "structure_out": True,
    "delta_e": False,
    "delta_e_in": False,
    "delta_e_out": False,
    "psnr": True,
    "psnr_in": True,
    "psnr_out": True,
    "vlm_win_rate": True,
    "vlm_weighted_win_rate": True,
    "vlm_natural_texture": True,
    "vlm_no_artifacts": True,
    "vlm_prompt_and_structure": True,
    "vlm_mean_score": True,
}


def scan_images(folder: Path) -> dict[str, Path]:
    """폴더 안 이미지를 stem(확장자 제외 파일명) -> 경로 딕셔너리로 수집합니다."""
    if not folder.is_dir():
        raise FileNotFoundError(f"이미지 폴더가 없습니다: {folder}")
    found: dict[str, Path] = {}
    for path in sorted(folder.iterdir()):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            found[path.stem] = path
    return found


def parse_candidate_arg(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        raise ValueError(f"--candidate는 '라벨=폴더경로' 형식이어야 합니다: {spec!r}")
    label, raw_path = spec.split("=", 1)
    label = label.strip()
    if not label:
        raise ValueError(f"후보 라벨이 비어 있습니다: {spec!r}")
    return label, Path(raw_path.strip())


def load_plans_info(plans_path: Path, categories: list[str] | None = None) -> tuple[dict[str, str], dict[str, str], Path | None]:
    """usage_examples의 plans.json에서 (prompts, categories_by_id, photos_dir)을 읽습니다."""
    data = json.loads(plans_path.read_text(encoding="utf-8"))
    prompts: dict[str, str] = {}
    cats: dict[str, str] = {}
    for plan in data.get("plans", []):
        cat = str(plan.get("category") or "")
        if categories and cat not in categories:
            continue
        sample_id = str(plan["id"])
        option = plan.get("option") or (plan.get("options") or [{}])[0]
        prompt = str(option.get("prompt") or "").strip()
        if prompt:
            prompts[sample_id] = prompt
        cats[sample_id] = cat
    raw_photos = data.get("photos_dir")
    photos_dir: Path | None = None
    if raw_photos:
        candidate_dir = Path(raw_photos)
        if not candidate_dir.is_absolute():
            candidate_dir = PROJECT_ROOT / candidate_dir
        if candidate_dir.is_dir():
            photos_dir = candidate_dir
    return prompts, cats, photos_dir


def load_prompts_file(path: Path) -> dict[str, str]:
    """JSON / CSV / TOML 프롬프트 파일을 {id: prompt}로 읽습니다."""
    suffix = path.suffix.lower()
    if suffix == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            if "plans" in raw and isinstance(raw["plans"], list):
                prompts, _, _ = load_plans_info(path)
                return prompts
            return {str(k): str(v).strip() for k, v in raw.items() if isinstance(v, str)}
        if isinstance(raw, list):
            return {
                str(item["id"]): str(item.get("prompt") or item.get("caption") or "").strip()
                for item in raw if isinstance(item, dict) and "id" in item
            }
        raise ValueError(f"지원하지 않는 JSON 프롬프트 구조입니다: {path}")
    if suffix == ".csv":
        prompts: dict[str, str] = {}
        with open(path, encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            for row in reader:
                sample_id = (row.get("id") or "").strip()
                prompt = (row.get("prompt") or row.get("caption") or "").strip()
                if sample_id and prompt:
                    prompts[sample_id] = prompt
        return prompts
    if suffix == ".toml":
        with open(path, "rb") as file:
            raw = tomllib.load(file)
        if isinstance(raw.get("prompts"), dict):
            return {str(k): str(v).strip() for k, v in raw["prompts"].items()}
        return {str(k): str(v).strip() for k, v in raw.items() if isinstance(v, str)}
    raise ValueError(f"지원하지 않는 프롬프트 파일 형식입니다: {path}")


def read_sidecar_prompt(image_path: Path, extra_dirs: list[Path] | None = None) -> str:
    """이미지 옆 .txt / .caption 사이드카 파일에서 프롬프트를 읽습니다."""
    search_dirs = [image_path.parent, *(extra_dirs or [])]
    stem = image_path.stem
    for directory in search_dirs:
        for ext in (".txt", ".caption"):
            sidecar = directory / f"{stem}{ext}"
            if sidecar.is_file():
                text = sidecar.read_text(encoding="utf-8").strip()
                if text:
                    return text
    return ""


def load_control_ids(path: Path | None) -> set[str]:
    if path is None:
        return set()
    return {line.strip() for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")}


def pick_default_base(labels: list[str]) -> str:
    for preferred in ("original", "base", "epoch0", "ep0", "input"):
        for label in labels:
            if label.casefold() == preferred:
                return label
    return labels[0]


def _mean_or_none(values: list[float | None]) -> float | None:
    clean = [float(v) for v in values if v is not None]
    if not clean:
        return None
    return float(np.mean(clean))


def _round_opt(value: float | None, digits: int = 4) -> float | None:
    return None if value is None else round(float(value), digits)


def collect_candidates(
    *,
    run_dir: Path | None,
    run_conditions: list[str] | None,
    candidate_specs: list[str],
) -> list[tuple[str, Path]]:
    """--run과 --candidate 입력을 합쳐 순서가 보존된 (라벨, 폴더) 목록을 만듭니다."""
    ordered: dict[str, Path] = {}
    if run_dir is not None:
        images_root = run_dir / "images"
        if not images_root.is_dir():
            raise FileNotFoundError(f"--run 안에 images 폴더가 없습니다: {images_root}")
        subdirs = {p.name: p for p in sorted(images_root.iterdir()) if p.is_dir()}
        chosen_names = run_conditions if run_conditions else list(subdirs)
        for name in chosen_names:
            if name not in subdirs:
                raise FileNotFoundError(f"--run/images 안에 조건 '{name}' 폴더가 없습니다")
            ordered[name] = subdirs[name]

    for spec in candidate_specs:
        label, path = parse_candidate_arg(spec)
        if not path.is_dir():
            raise FileNotFoundError(f"후보 '{label}' 폴더가 없습니다: {path}")
        ordered[label] = path

    if not ordered:
        raise ValueError("비교할 후보가 없습니다. --run 또는 --candidate 라벨=폴더 를 지정하세요")
    return list(ordered.items())


def load_aitoolkit_run(
    run_dir: Path,
    *,
    conditions: list[str] | None = None,
) -> tuple[dict[str, dict[str, Path]], dict[str, str], dict[str, str]]:
    """AI Toolkit 학습 run 폴더의 samples/*__<step>_<idx>.jpg와 evaluation-plan.json을 읽습니다."""
    samples_dir = run_dir / "samples"
    eval_plan_path = run_dir / "evaluation-plan.json"
    if not samples_dir.is_dir():
        raise FileNotFoundError(f"--aitoolkit-run 안에 samples 폴더가 없습니다: {samples_dir}")

    sample_prompts: list[str] = []
    step_to_epoch: dict[int, int] = {0: 0}
    sample_every: int | None = None
    if eval_plan_path.is_file():
        plan = json.loads(eval_plan_path.read_text(encoding="utf-8"))
        sample_cfg = plan.get("sample") or {}
        sample_every = sample_cfg.get("sample_every")
        for item in sample_cfg.get("samples", []):
            sample_prompts.append(str(item.get("prompt") or "").strip())
        for cand in plan.get("candidates", []):
            if "step" in cand and "epoch" in cand:
                step_to_epoch[int(cand["step"])] = int(cand["epoch"])

    by_step: dict[int, dict[str, Path]] = {}
    for path in sorted(samples_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        if "__" not in path.stem:
            continue
        tail = path.stem.split("__", 1)[1]
        parts = tail.rsplit("_", 1)
        if len(parts) != 2 or not parts[0].isdigit() or not parts[1].isdigit():
            continue
        step = int(parts[0])
        idx = int(parts[1])
        sid = f"sample_{idx:02d}"
        by_step.setdefault(step, {})[sid] = path

    if not by_step:
        raise ValueError(f"samples 폴더에서 AI Toolkit 형식 이미지(*__<step>_<idx>.jpg)를 찾지 못했습니다: {samples_dir}")

    # step -> epoch 라벨 매핑 (evaluation-plan.json의 step_to_epoch 우선, 없으면 sample_every로 추론)
    step_per_2ep = int(sample_every) if sample_every else None
    step_labels: list[tuple[str, dict[str, Path]]] = []
    for step in sorted(by_step):
        if step in step_to_epoch:
            label = f"ep{step_to_epoch[step]:02d}"
        elif step == 0:
            label = "ep00"
        elif step_per_2ep and step % step_per_2ep == 0:
            # evaluation-plan에서 epoch 6이 step 1206 (= 3 * 402)이므로 402스텝당 2에포크
            known_ratios = [ep / st for st, ep in step_to_epoch.items() if st > 0]
            if known_ratios:
                ep = round(step * known_ratios[0])
                label = f"ep{ep:02d}"
            else:
                label = f"step{step:05d}"
        else:
            label = f"step{step:05d}"
        step_labels.append((label, by_step[step]))

    if conditions:
        label_map = dict(step_labels)
        missing = [c for c in conditions if c not in label_map]
        if missing:
            raise ValueError(f"요청한 조건 {missing}이 samples({list(label_map)})에 없습니다")
        candidate_maps = {c: label_map[c] for c in conditions}
    else:
        candidate_maps = dict(step_labels)

    prompts = {f"sample_{i:02d}": text for i, text in enumerate(sample_prompts) if text}
    return candidate_maps, prompts, {}


def load_flat_run(
    flat_run_dir: Path,
    *,
    conditions: list[str] | None = None,
    categories: list[str] | None = None,
) -> tuple[dict[str, dict[str, Path]], dict[str, str], dict[str, str]]:
    """plan.json + results/<id>_<tag>.png 평탄 구조의 비교 폴더(또는 plan*.json 파일)를 읽습니다."""
    if flat_run_dir.is_file():
        plan_path = flat_run_dir
        results_dir = flat_run_dir.parent / "results"
    else:
        plan_path = flat_run_dir / "plan.json"
        results_dir = flat_run_dir / "results"
    if not plan_path.is_file():
        raise FileNotFoundError(f"--flat-run 안에 plan.json이 없습니다: {plan_path}")
    if not results_dir.is_dir():
        raise FileNotFoundError(f"--flat-run 안에 results 폴더가 없습니다: {results_dir}")

    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    case_names = list(plan.get("cases", {}).keys())
    if not case_names:
        raise ValueError(f"plan.json에 cases 항목이 없습니다: {plan_path}")
    chosen = conditions if conditions else case_names
    for name in chosen:
        if name not in case_names:
            raise ValueError(f"plan.json cases({case_names})에 조건 '{name}'이 없습니다")

    prompts: dict[str, str] = {}
    cats: dict[str, str] = {}
    jobs = plan.get("jobs", [])
    job_ids: list[str] = []
    for job in jobs:
        cat = str(job.get("category") or "")
        if categories and cat not in categories:
            continue
        sid = str(job["id"])
        job_ids.append(sid)
        prompt = str(job.get("prompt") or "").strip()
        if prompt:
            prompts[sid] = prompt
        cats[sid] = cat

    candidate_maps: dict[str, dict[str, Path]] = {name: {} for name in chosen}
    for sid in job_ids:
        for name in chosen:
            for ext in (".png", ".jpg", ".jpeg", ".webp"):
                candidate_file = results_dir / f"{sid}_{name}{ext}"
                if candidate_file.is_file():
                    candidate_maps[name][sid] = candidate_file
                    break
    return candidate_maps, prompts, cats


def evaluate_benchmark(
    *,
    mode: str,
    candidates: list[tuple[str, Path]] | None = None,
    candidate_maps_override: dict[str, dict[str, Path]] | None = None,
    out_dir: Path,
    base_label: str | None = None,
    compare_to_label: str | None = None,
    prompts: dict[str, str] | None = None,
    categories_by_id: dict[str, str] | None = None,
    real_dir: Path | None = None,
    target_dir: Path | None = None,
    reference_dir: Path | None = None,
    mask_dir: Path | None = None,
    control_ids: set[str] | None = None,
    backends: MetricBackends | None = None,
    vlm_ai: Any | None = None,
    vlm_model: str | None = None,
    vlm_reasoning_effort: str | None = None,
    skip_clip: bool = False,
    skip_dino: bool = False,
    skip_pickscore: bool = False,
    skip_lpips: bool = False,
    skip_vlm: bool = False,
) -> dict[str, Any]:
    """LoRA 후보들을 공통 샘플 기준으로 일괄 평가하고 CSV/JSON/Markdown 리포트를 저장합니다."""
    if mode not in ("style", "restore"):
        raise ValueError(f"mode는 'style' 또는 'restore'여야 합니다: {mode!r}")

    candidate_maps: dict[str, dict[str, Path]] = {}
    candidate_sources: dict[str, str] = {}
    if candidate_maps_override:
        for label, mapping in candidate_maps_override.items():
            candidate_maps[label] = dict(mapping)
            sample_parent = next(iter(mapping.values())).parent if mapping else Path(".")
            candidate_sources[label] = str(sample_parent)
    for label, folder in (candidates or []):
        candidate_maps[label] = scan_images(folder)
        candidate_sources[label] = str(folder)
    if not candidate_maps:
        raise ValueError("비교할 후보가 없습니다.")

    labels = list(candidate_maps.keys())
    resolved_base = base_label or pick_default_base(labels)
    if resolved_base not in labels:
        raise ValueError(f"--base '{resolved_base}'가 후보 목록({labels})에 없습니다")
    resolved_compare = compare_to_label or resolved_base
    if resolved_compare not in labels:
        raise ValueError(f"--compare-to '{resolved_compare}'가 후보 목록({labels})에 없습니다")

    common_ids = sorted(set.intersection(*(set(m) for m in candidate_maps.values())))
    if categories_by_id:
        filtered = [sid for sid in common_ids if sid in categories_by_id]
        if filtered:
            common_ids = filtered

    target_map = scan_images(target_dir) if target_dir is not None else {}
    if mode == "restore" and target_map:
        common_ids = [sid for sid in common_ids if sid in target_map]
    if not common_ids:
        raise ValueError("후보 폴더들 사이에 파일명(stem)이 일치하는 공통 이미지가 없습니다")

    reference_map = scan_images(reference_dir) if reference_dir is not None else {}
    mask_map = scan_images(mask_dir) if mask_dir is not None else {}
    real_paths = list(scan_images(real_dir).values()) if real_dir is not None else (
        [target_map[sid] for sid in common_ids] if target_map else []
    )

    extra_prompt_dirs = [d for d in (target_dir, reference_dir) if d is not None]
    prompt_map: dict[str, str] = {}
    for sid in common_ids:
        text = (prompts or {}).get(sid, "").strip()
        if not text:
            text = read_sidecar_prompt(candidate_maps[resolved_base][sid], extra_prompt_dirs)
        prompt_map[sid] = text
    has_prompts = any(prompt_map.values())

    engine = backends or MetricBackends()
    all_candidate_paths = [candidate_maps[label][sid] for label in labels for sid in common_ids]
    out_dir.mkdir(parents=True, exist_ok=True)
    vlm_cache_path = out_dir / "vlm_pairs.json"

    # VLM 블라인드 비교(네트워크 I/O)는 로컬 임베딩/스코어(CPU/GPU)와 병렬로 진행
    def _run_all_vlm() -> dict[str, dict[str, Any]]:
        if skip_vlm or len(labels) < 2:
            return {}
        ai = vlm_ai or load_vlm_interpreter(model=vlm_model)
        out_vlm: dict[str, dict[str, Any]] = {}
        for label in labels:
            if label == resolved_compare:
                continue
            vlm_samples = [
                {
                    "id": sid,
                    "prompt": prompt_map[sid],
                    "baseline_path": candidate_maps[resolved_compare][sid],
                    "candidate_path": candidate_maps[label][sid],
                    "reference_path": reference_map.get(sid) or target_map.get(sid),
                }
                for sid in common_ids
            ]
            out_vlm[label] = evaluate_vlm_pairs(
                ai=ai,
                mode=mode,
                baseline_label=resolved_compare,
                candidate_label=label,
                samples=vlm_samples,
                cache_path=vlm_cache_path,
                model=vlm_model,
                reasoning_effort=vlm_reasoning_effort,
            )
        return out_vlm

    vlm_pool = ThreadPoolExecutor(max_workers=1) if (not skip_vlm and len(labels) >= 2) else None
    vlm_future = vlm_pool.submit(_run_all_vlm) if vlm_pool is not None else None

    try:
        # 1) CLIP 임베딩 (CMMD + CLIPScore)
        clip_img_embeds: dict[Path, np.ndarray] = {}
        clip_txt_embeds: dict[str, np.ndarray] = {}
        if not skip_clip and (real_paths or has_prompts):
            print(f"[CLIP] 이미지 {len(all_candidate_paths) + len(real_paths)}장 임베딩 계산 중...", flush=True)
            clip_img_embeds, clip_txt_embeds = engine.clip_embed_images_and_texts(
                [*all_candidate_paths, *real_paths],
                [prompt_map[sid] for sid in common_ids if prompt_map[sid]],
            )

        # 2) DINOv2 임베딩 (Base 대비 보존도 + 실사 분포 거리)
        dino_embeds: dict[Path, np.ndarray] = {}
        if not skip_dino:
            print(f"[DINOv2] 이미지 {len(all_candidate_paths) + len(real_paths)}장 임베딩 계산 중...", flush=True)
            dino_embeds = engine.dino_embed_images([*all_candidate_paths, *real_paths])

        # 3) PickScore (Style 모드 기본 활성, Restore 모드도 프롬프트 있으면 계산 가능)
        pick_scores: dict[tuple[Path, str], float] = {}
        if not skip_pickscore and has_prompts:
            pairs = [
                (candidate_maps[label][sid], prompt_map[sid])
                for label in labels
                for sid in common_ids
                if prompt_map[sid]
            ]
            if pairs:
                print(f"[PickScore] 이미지-프롬프트 {len(pairs)}쌍 점수 계산 중...", flush=True)
                pick_scores = engine.pickscore_pairs(pairs)

        # 4) LPIPS (Restore 모드에서 target_dir가 있을 때)
        lpips_results: dict[tuple[Path, Path, Path | None], dict[str, float | None]] = {}
        if mode == "restore" and target_map and not skip_lpips:
            lpips_items = [
                (target_map[sid], candidate_maps[label][sid], mask_map.get(sid))
                for label in labels
                for sid in common_ids
            ]
            print(f"[LPIPS] 이미지 {len(lpips_items)}쌍 지각 거리 계산 중...", flush=True)
            lpips_results = engine.lpips_pairs(lpips_items)

        # 6) VLM 결과 수거
        vlm_summaries: dict[str, dict[str, Any]] = vlm_future.result() if vlm_future is not None else {}
    finally:
        if vlm_pool is not None:
            vlm_pool.shutdown(wait=True)

    # 5) 샘플별 행 구성
    explicit_controls = set(control_ids or ())
    per_image_rows: list[dict[str, Any]] = []
    target_cache: dict[str, np.ndarray] = {}
    mask_cache: dict[str, np.ndarray | None] = {}
    if mode == "restore" and target_map:
        for sid in common_ids:
            arr = load_rgb_array(target_map[sid])
            target_cache[sid] = arr
            if sid in mask_map:
                mask_cache[sid] = load_mask_array(mask_map[sid], size=(arr.shape[1], arr.shape[0]))
            else:
                mask_cache[sid] = None

    for label in labels:
        for sid in common_ids:
            cand_path = candidate_maps[label][sid]
            base_path = candidate_maps[resolved_base][sid]
            prompt = prompt_map[sid]

            clip_score_val: float | None = None
            if prompt and cand_path in clip_img_embeds and prompt in clip_txt_embeds:
                clip_score_val = round(100.0 * cosine_similarity(clip_img_embeds[cand_path], clip_txt_embeds[prompt]), 4)

            dino_vs_base_val: float | None = None
            if cand_path in dino_embeds and base_path in dino_embeds:
                dino_vs_base_val = round(cosine_similarity(dino_embeds[base_path], dino_embeds[cand_path]), 4)

            pick_val = pick_scores.get((cand_path, prompt))
            row: dict[str, Any] = {
                "candidate": label,
                "id": sid,
                "category": (categories_by_id or {}).get(sid, ""),
                "is_control": sid in explicit_controls,
                "clip_score": clip_score_val,
                "pick_score": _round_opt(pick_val, 4),
                "dino_vs_base": dino_vs_base_val,
            }

            if mode == "restore" and sid in target_cache:
                target_arr = target_cache[sid]
                cand_arr = load_rgb_array(cand_path, size=(target_arr.shape[1], target_arr.shape[0]))
                mask_arr = mask_cache[sid]
                if mask_arr is not None and not (mask_arr > 0.5).any():
                    row["is_control"] = True
                fid = paired_fidelity_metrics(target_arr, cand_arr, mask_arr)
                for key, value in fid.items():
                    row[key] = _round_opt(value, 4)
                lp = lpips_results.get((target_map[sid], cand_path, mask_map.get(sid)), {})
                row["lpips"] = _round_opt(lp.get("lpips"), 4)
                row["lpips_in"] = _round_opt(lp.get("lpips_in"), 4)
                row["lpips_out"] = _round_opt(lp.get("lpips_out"), 4)
            per_image_rows.append(row)

    # 7) 후보별 요약 집계
    real_clip_mat = np.stack([clip_img_embeds[p] for p in real_paths if p in clip_img_embeds]) if real_paths and clip_img_embeds else None
    real_dino_mat = np.stack([dino_embeds[p] for p in real_paths if p in dino_embeds]) if real_paths and dino_embeds else None

    summary_rows: list[dict[str, Any]] = []
    for label in labels:
        rows = [r for r in per_image_rows if r["candidate"] == label]
        control_rows = [r for r in rows if r["is_control"]]
        cand_paths = [candidate_maps[label][sid] for sid in common_ids]

        cmmd_val: float | None = None
        if real_clip_mat is not None and all(p in clip_img_embeds for p in cand_paths):
            gen_mat = np.stack([clip_img_embeds[p] for p in cand_paths])
            cmmd_val = round(rbf_mmd2(real_clip_mat, gen_mat, sigma=10.0, scale=1000.0), 4)

        dino_mmd_val: float | None = None
        if real_dino_mat is not None and all(p in dino_embeds for p in cand_paths):
            gen_mat = np.stack([dino_embeds[p] for p in cand_paths])
            # DINOv2 raw 임베딩은 노름이 커(80~100) sigma=10에서 RBF가 0으로 수렴하므로 L2 정규화 후 계산
            dino_mmd_val = round(rbf_mmd2(l2_normalize(real_dino_mat), l2_normalize(gen_mat), sigma=1.0, scale=1000.0), 4)

        entry: dict[str, Any] = {
            "candidate": label,
            "n_images": len(rows),
            "is_base": label == resolved_base,
            "is_compare_to": label == resolved_compare,
            "cmmd": cmmd_val,
            "dino_mmd": dino_mmd_val,
            "clip_score": _round_opt(_mean_or_none([r["clip_score"] for r in rows]), 4),
            "pick_score": _round_opt(_mean_or_none([r["pick_score"] for r in rows]), 4),
            "dino_vs_base": _round_opt(_mean_or_none([r["dino_vs_base"] for r in rows]), 4),
        }

        if mode == "restore":
            for key in ("lpips", "lpips_in", "lpips_out", "structure", "structure_in", "structure_out",
                        "delta_e", "delta_e_in", "delta_e_out", "psnr", "psnr_in", "psnr_out"):
                entry[key] = _round_opt(_mean_or_none([r.get(key) for r in rows]), 4)
            entry["n_control"] = len(control_rows)
            entry["control_lpips"] = _round_opt(_mean_or_none([r.get("lpips") for r in control_rows]), 4)
            entry["control_structure"] = _round_opt(_mean_or_none([r.get("structure") for r in control_rows]), 4)
            entry["control_delta_e"] = _round_opt(_mean_or_none([r.get("delta_e") for r in control_rows]), 4)

        vlm = vlm_summaries.get(label)
        if vlm:
            entry["vlm_wins"] = vlm["wins"]
            entry["vlm_losses"] = vlm["losses"]
            entry["vlm_ties"] = vlm["ties"]
            entry["vlm_win_rate"] = vlm["win_rate"]
            entry["vlm_weighted_win_rate"] = vlm["weighted_win_rate"]
            for key in VLM_SCORE_KEYS:
                entry[f"vlm_{key}"] = vlm["candidate_means"][key]
            entry["vlm_mean_score"] = vlm["mean_score"]
        else:
            entry["vlm_wins"] = None
            entry["vlm_losses"] = None
            entry["vlm_ties"] = None
            entry["vlm_win_rate"] = None
            entry["vlm_weighted_win_rate"] = None
            for key in VLM_SCORE_KEYS:
                entry[f"vlm_{key}"] = None
            entry["vlm_mean_score"] = None

        summary_rows.append(entry)

    # 8) 기준선(--compare-to) 대비 변화량(delta_*) 부착
    ref_row = next(r for r in summary_rows if r["candidate"] == resolved_compare)
    delta_keys = ["cmmd", "dino_mmd", "clip_score", "pick_score", "dino_vs_base"]
    if mode == "restore":
        delta_keys.extend(["lpips", "lpips_in", "lpips_out", "structure", "structure_out", "delta_e", "delta_e_out", "psnr_out"])
    for row in summary_rows:
        for key in delta_keys:
            cur, base_v = row.get(key), ref_row.get(key)
            row[f"delta_{key}"] = round(cur - base_v, 4) if (cur is not None and base_v is not None) else None

    # 9) 카테고리별 요약 집계 (업종이 2개 이상일 때)
    distinct_cats = sorted({r["category"] for r in per_image_rows if r.get("category")})
    by_category: dict[str, list[dict[str, Any]]] = {}
    if len(distinct_cats) >= 2:
        for cat in distinct_cats:
            cat_rows_list: list[dict[str, Any]] = []
            for label in labels:
                c_rows = [r for r in per_image_rows if r["candidate"] == label and r["category"] == cat]
                cat_rows_list.append({
                    "candidate": label,
                    "n_images": len(c_rows),
                    "clip_score": _round_opt(_mean_or_none([r["clip_score"] for r in c_rows]), 4),
                    "pick_score": _round_opt(_mean_or_none([r["pick_score"] for r in c_rows]), 4),
                    "dino_vs_base": _round_opt(_mean_or_none([r["dino_vs_base"] for r in c_rows]), 4),
                })
            by_category[cat] = cat_rows_list

    # 10) 파일 출력 (per_image.csv, summary.csv, summary.json, report.md)
    _write_csv(out_dir / "per_image.csv", per_image_rows)
    _write_csv(out_dir / "summary.csv", summary_rows)

    result_doc = {
        "mode": mode,
        "base": resolved_base,
        "compare_to": resolved_compare,
        "n_common_images": len(common_ids),
        "sample_ids": common_ids,
        "candidates": candidate_sources,
        "real_dir": str(real_dir) if real_dir else None,
        "target_dir": str(target_dir) if target_dir else None,
        "mask_dir": str(mask_dir) if mask_dir else None,
        "summary": summary_rows,
        "by_category": by_category,
        "vlm": {label: {k: v for k, v in doc.items() if k != "entries"} for label, doc in vlm_summaries.items()},
    }
    (out_dir / "summary.json").write_text(json.dumps(result_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report_text = render_markdown_report(result_doc)
    (out_dir / "report.md").write_text(report_text, encoding="utf-8")
    return result_doc


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _fmt(value: Any, digits: int = 3, *, signed: bool = False) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"
    return str(value)


def _fmt_with_delta(value: float | None, delta: float | None, *, digits: int = 3, show_delta: bool = True) -> str:
    if value is None:
        return "-"
    text = f"{value:.{digits}f}"
    if show_delta and delta is not None:
        text += f" ({delta:+.{digits}f})"
    return text


def detect_warnings(result_doc: dict[str, Any]) -> list[str]:
    """Epoch별 과적합/붕괴 또는 비편집 영역 손상 경고를 뽑습니다."""
    notes: list[str] = []
    summary = result_doc["summary"]
    base_row = next((r for r in summary if r["is_base"]), summary[0])
    mode = result_doc["mode"]

    for row in summary:
        name = row["candidate"]
        if row["is_base"]:
            continue
        if row.get("clip_score") is not None and base_row.get("clip_score") is not None:
            drop = base_row["clip_score"] - row["clip_score"]
            if drop >= 2.0:
                notes.append(f"`{name}`: CLIPScore가 Base 대비 {drop:.2f} 하락 — 프롬프트 정합성 저하(과적합) 의심")
        if row.get("dino_vs_base") is not None and row["dino_vs_base"] < 0.80:
            notes.append(f"`{name}`: Base 대비 DINOv2 유사도가 {row['dino_vs_base']:.3f}로 낮음 — 구도/피사체 변동 과다 주의")
        if mode == "restore":
            if row.get("delta_e_out") is not None and row["delta_e_out"] > 4.0:
                notes.append(f"`{name}`: 비편집 영역 색차(ΔE_out)가 {row['delta_e_out']:.2f}로 큼 — 배경/보존 영역 변형 주의")
            if row.get("structure_out") is not None and row["structure_out"] < 0.95:
                notes.append(f"`{name}`: 비편집 영역 구조(structure_out)가 {row['structure_out']:.3f}로 낮음")
            if row.get("control_delta_e") is not None and row["control_delta_e"] > 3.0:
                notes.append(f"`{name}`: 대조군(변경 금지) 평균 ΔE가 {row['control_delta_e']:.2f} — 자연스러운 사진 손상 주의")
    return notes


def render_markdown_report(result_doc: dict[str, Any]) -> str:
    mode = result_doc["mode"]
    compare_to = result_doc["compare_to"]
    base = result_doc["base"]
    summary = result_doc["summary"]

    lines = [
        f"# LoRA 정량 비교 리포트 ({'Style LoRA · T2I' if mode == 'style' else 'Restore LoRA · Paired Edit'})",
        "",
        f"- 공통 평가 이미지 수: **{result_doc['n_common_images']}장**",
        f"- 구도 보존 기준(`--base`): `{base}`",
        f"- 개선 비교 기준(`--compare-to`, 괄호 안 `Δ`·VLM 1:1 기준): `{compare_to}`",
        "",
        "## 핵심 지표 요약",
        "",
    ]

    if mode == "style":
        lines.append("| 후보 | CMMD ↓ (실사 거리) | DINO MMD ↓ | CLIPScore ↑ | PickScore ↑ | DINO vs Base ↑ | VLM 가중승률 ↑ (승/무/패) | VLM 평균 ↑ |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for row in summary:
            show_d = row["candidate"] != compare_to
            tag = row["candidate"] + (" *(기준)*" if row["candidate"] == compare_to else "")
            if row["vlm_weighted_win_rate"] is not None:
                vlm_cell = f"{row['vlm_weighted_win_rate'] * 100:.1f}% ({row['vlm_wins']}/{row['vlm_ties']}/{row['vlm_losses']})"
            else:
                vlm_cell = "기준선" if row["candidate"] == compare_to else "-"
            lines.append(
                f"| {tag} "
                f"| {_fmt_with_delta(row['cmmd'], row['delta_cmmd'], digits=3, show_delta=show_d)} "
                f"| {_fmt_with_delta(row['dino_mmd'], row['delta_dino_mmd'], digits=3, show_delta=show_d)} "
                f"| {_fmt_with_delta(row['clip_score'], row['delta_clip_score'], digits=2, show_delta=show_d)} "
                f"| {_fmt_with_delta(row['pick_score'], row['delta_pick_score'], digits=2, show_delta=show_d)} "
                f"| {_fmt_with_delta(row['dino_vs_base'], row['delta_dino_vs_base'], digits=3, show_delta=show_d)} "
                f"| {vlm_cell} "
                f"| {_fmt(row['vlm_mean_score'], 2)} |"
            )
    else:
        lines.append("| 후보 | LPIPS ↓ (전체) | LPIPS_in ↓ (편집) | LPIPS_out ↓ (보존) | ΔE_out ↓ | Struct_out ↑ | PSNR_out ↑ | CMMD ↓ | VLM 가중승률 ↑ |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for row in summary:
            show_d = row["candidate"] != compare_to
            tag = row["candidate"] + (" *(기준)*" if row["candidate"] == compare_to else "")
            if row["vlm_weighted_win_rate"] is not None:
                vlm_cell = f"{row['vlm_weighted_win_rate'] * 100:.1f}% ({row['vlm_wins']}/{row['vlm_ties']}/{row['vlm_losses']})"
            else:
                vlm_cell = "기준선" if row["candidate"] == compare_to else "-"
            lines.append(
                f"| {tag} "
                f"| {_fmt_with_delta(row.get('lpips'), row.get('delta_lpips'), digits=3, show_delta=show_d)} "
                f"| {_fmt_with_delta(row.get('lpips_in'), row.get('delta_lpips_in'), digits=3, show_delta=show_d)} "
                f"| {_fmt_with_delta(row.get('lpips_out'), row.get('delta_lpips_out'), digits=3, show_delta=show_d)} "
                f"| {_fmt_with_delta(row.get('delta_e_out'), row.get('delta_delta_e_out'), digits=2, show_delta=show_d)} "
                f"| {_fmt_with_delta(row.get('structure_out'), row.get('delta_structure_out'), digits=3, show_delta=show_d)} "
                f"| {_fmt_with_delta(row.get('psnr_out'), row.get('delta_psnr_out'), digits=2, show_delta=show_d)} "
                f"| {_fmt_with_delta(row.get('cmmd'), row.get('delta_cmmd'), digits=3, show_delta=show_d)} "
                f"| {vlm_cell} |"
            )

        if any(row.get("n_control", 0) > 0 for row in summary):
            lines.extend(["", "## 대조군(변경 금지 원본) 보존 지표", "",
                          "| 후보 | 대조군 수 | LPIPS ↓ | Structure ↑ | ΔE76 ↓ |",
                          "| --- | ---: | ---: | ---: | ---: |"])
            for row in summary:
                lines.append(
                    f"| {row['candidate']} | {row.get('n_control', 0)} "
                    f"| {_fmt(row.get('control_lpips'), 3)} "
                    f"| {_fmt(row.get('control_structure'), 3)} "
                    f"| {_fmt(row.get('control_delta_e'), 2)} |"
                )

    vlm_rows = [r for r in summary if r.get("vlm_mean_score") is not None]
    if vlm_rows:
        lines.extend(["", f"## VLM 블라인드 항목별 점수 (`{compare_to}` 대비 1:1)", "",
                      "| 후보 | 자연스러운 질감 ↑ | 오류/아티팩트 없음 ↑ | 프롬프트·구도 보존 ↑ | 평균 ↑ | 순승률 | 가중승률(무승부 0.5) |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for row in vlm_rows:
            lines.append(
                f"| {row['candidate']} "
                f"| {_fmt(row['vlm_natural_texture'], 2)} "
                f"| {_fmt(row['vlm_no_artifacts'], 2)} "
                f"| {_fmt(row['vlm_prompt_and_structure'], 2)} "
                f"| {_fmt(row['vlm_mean_score'], 2)} "
                f"| {row['vlm_win_rate'] * 100:.1f}% "
                f"| {row['vlm_weighted_win_rate'] * 100:.1f}% |"
            )

    by_cat = result_doc.get("by_category") or {}
    if by_cat:
        lines.extend(["", "## 업종별 세부 비교", "",
                      "| 업종 | 후보 | 장수 | CLIPScore ↑ | PickScore ↑ | DINO vs Base ↑ |",
                      "| --- | --- | ---: | ---: | ---: | ---: |"])
        for cat, rows in by_cat.items():
            for row in rows:
                lines.append(
                    f"| {cat} | {row['candidate']} | {row['n_images']} "
                    f"| {_fmt(row['clip_score'], 2)} | {_fmt(row['pick_score'], 2)} | {_fmt(row['dino_vs_base'], 3)} |"
                )

    warnings = detect_warnings(result_doc)
    lines.extend(["", "## 자동 진단 (과적합·보존 점검)", ""])
    if warnings:
        lines.extend(f"- ⚠️ {w}" for w in warnings)
    else:
        lines.append("- 특이한 과적합·구도 붕괴 경고 없음 (최종 채택 전 `review_page.py` 등 사람 블라인드 교차 확인 권장).")

    lines.extend([
        "",
        "## 지표 읽는 법",
        "",
        "- **CMMD / DINO MMD (↓ 낮을수록 좋음)**: 실사 레퍼런스 분포와의 거리. 표본 20~40장에서도 FID보다 안정적입니다.",
        "- **CLIPScore (↑ 높을수록 좋음)**: 프롬프트 정합성. Epoch가 올라가다 이 값이 꺾이면 스타일 과적합 신호입니다.",
        "- **PickScore (↑ 높을수록 좋음)**: 동일 프롬프트·시드에서 사람 선호 예측 점수.",
        "- **DINO vs Base (↑ 높을수록 구도 유지)**: Base 대비 피사체·구도 보존도. 너무 급락하면 원본 구도 붕괴 의심.",
        "- **VLM 가중승률 (↑ 50% 초과 시 기준선 대비 우세)**: 과한 매끈함·반복 무늬·생선 눈·양초 불꽃 등 도메인 결함 중심 블라인드 1:1 판정.",
    ])
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="MOSS LoRA 비교 및 Epoch별 정량 지표 벤치마크")
    p.add_argument("--mode", choices=("style", "restore"), default="style",
                   help="style: 생성용 Style LoRA (T2I), restore: 복원 LoRA (Paired Edit)")
    p.add_argument("--run", type=Path, help="usage_examples 실험 폴더 (plans.json 및 images/<조건>/ 자동 연동)")
    p.add_argument("--flat-run", type=Path, help="plan.json + results/<id>_<tag>.png 평탄 구조 비교 폴더")
    p.add_argument("--aitoolkit-run", type=Path, help="AI Toolkit 학습 run 폴더 (samples/*__<step>_<idx>.jpg + evaluation-plan.json)")
    p.add_argument("--conditions", nargs="+", help="--run / --flat-run / --aitoolkit-run 안에서 평가할 조건 이름과 순서")
    p.add_argument("--candidate", action="append", default=[], metavar="LABEL=DIR",
                   help="비교할 후보 폴더 추가 (예: --candidate ep4=outputs/ep4). 여러 번 지정 가능")
    p.add_argument("--base", help="DINO vs Base 기준 후보 라벨 (기본: original/base/input 자동 선택 또는 첫 후보)")
    p.add_argument("--compare-to", help="개선량(Δ)과 VLM 1:1 승률 비교 기준 후보 라벨 (예: 이전 LoRA 이름)")
    p.add_argument("--plans", type=Path, help="usage_examples plans.json 경로 (--run 미사용 시)")
    p.add_argument("--prompts", type=Path, help="프롬프트 파일 경로 (.json / .csv / .toml)")
    p.add_argument("--category", nargs="+", help="plans.json 사용 시 평가할 업종만 필터링")
    p.add_argument("--real-dir", type=Path, help="실사 레퍼런스 폴더 (CMMD / DINO MMD 기준)")
    p.add_argument("--target-dir", type=Path, help="[restore] 정답 실사 이미지 폴더")
    p.add_argument("--reference-dir", type=Path, help="[restore] 원본 입력(열화) 이미지 폴더 (VLM 참고용)")
    p.add_argument("--mask-dir", type=Path, help="[restore] 편집 마스크 폴더 (흰색=편집, 검정=보존)")
    p.add_argument("--control-ids", type=Path, help="[restore] 대조군(변경 금지) 샘플 ID 목록 텍스트 파일")
    p.add_argument("--out", type=Path, required=True, help="결과 저장 폴더 (per_image.csv, summary.csv, report.md)")

    p.add_argument("--device", help="강제 디바이스 지정 (예: cuda, cpu). 기본 자동")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--clip-model", default=DEFAULT_CLIP_MODEL)
    p.add_argument("--dino-model", default=DEFAULT_DINO_MODEL)
    p.add_argument("--pickscore-model", default=DEFAULT_PICKSCORE_MODEL)
    p.add_argument("--pickscore-processor", default=DEFAULT_PICKSCORE_PROCESSOR)
    p.add_argument("--lpips-net", default=DEFAULT_LPIPS_NET)
    p.add_argument("--vlm-model", help="VLM 비교 모델 오버라이드 (기본: photo_retouch/settings.toml model)")
    p.add_argument("--vlm-reasoning-effort", help="VLM reasoning_effort 지정 (예: low, medium, high)")

    p.add_argument("--skip-clip", action="store_true", help="CLIP (CMMD, CLIPScore) 계산 생략")
    p.add_argument("--skip-dino", action="store_true", help="DINOv2 계산 생략")
    p.add_argument("--skip-pickscore", action="store_true", help="PickScore 계산 생략")
    p.add_argument("--skip-lpips", action="store_true", help="LPIPS 계산 생략")
    p.add_argument("--skip-vlm", action="store_true", help="OpenAI VLM 블라인드 비교 생략")
    return p


def main(argv: list[str] | None = None, *, backends: MetricBackends | None = None, vlm_ai: Any | None = None) -> int:
    args = build_parser().parse_args(argv)
    prompts: dict[str, str] = {}
    categories_by_id: dict[str, str] = {}
    auto_real_dir: Path | None = None
    flat_maps: dict[str, dict[str, Path]] | None = None

    if args.aitoolkit_run is not None:
        flat_maps, ai_prompts, ai_cats = load_aitoolkit_run(
            args.aitoolkit_run, conditions=args.conditions,
        )
        prompts.update(ai_prompts)
        categories_by_id.update(ai_cats)

    if args.flat_run is not None:
        f_maps, flat_prompts, flat_cats = load_flat_run(
            args.flat_run, conditions=args.conditions, categories=args.category,
        )
        flat_maps = {**(flat_maps or {}), **f_maps}
        prompts.update(flat_prompts)
        categories_by_id.update(flat_cats)

    candidates: list[tuple[str, Path]] = []
    if args.run is not None or args.candidate:
        candidates = collect_candidates(
            run_dir=args.run,
            run_conditions=None if (args.flat_run is not None or args.aitoolkit_run is not None) else args.conditions,
            candidate_specs=args.candidate,
        )
    elif flat_maps is None:
        raise ValueError("비교할 후보가 없습니다. --run, --flat-run, --aitoolkit-run 또는 --candidate 라벨=폴더 를 지정하세요")

    plans_path = args.plans or (args.run / "plans.json" if args.run and (args.run / "plans.json").is_file() else None)
    if plans_path is not None:
        p_map, c_map, auto_real_dir = load_plans_info(plans_path, categories=args.category)
        prompts.update(p_map)
        categories_by_id.update(c_map)
    if args.prompts is not None:
        prompts.update(load_prompts_file(args.prompts))

    real_dir = args.real_dir or auto_real_dir
    engine = backends or MetricBackends(
        device=args.device,
        clip_model=args.clip_model,
        dino_model=args.dino_model,
        pickscore_model=args.pickscore_model,
        pickscore_processor=args.pickscore_processor,
        lpips_net=args.lpips_net,
        batch_size=args.batch_size,
    )

    doc = evaluate_benchmark(
        mode=args.mode,
        candidates=candidates,
        candidate_maps_override=flat_maps,
        out_dir=args.out,
        base_label=args.base,
        compare_to_label=args.compare_to,
        prompts=prompts,
        categories_by_id=categories_by_id or None,
        real_dir=real_dir,
        target_dir=args.target_dir,
        reference_dir=args.reference_dir,
        mask_dir=args.mask_dir,
        control_ids=load_control_ids(args.control_ids),
        backends=engine,
        vlm_ai=vlm_ai,
        vlm_model=args.vlm_model,
        vlm_reasoning_effort=args.vlm_reasoning_effort,
        skip_clip=args.skip_clip,
        skip_dino=args.skip_dino,
        skip_pickscore=args.skip_pickscore,
        skip_lpips=args.skip_lpips,
        skip_vlm=args.skip_vlm,
    )
    print(f"평가 완료 ({doc['n_common_images']}장, 후보 {len(doc['candidates'])}개) → {args.out / 'report.md'}")
    print(render_markdown_report(doc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
