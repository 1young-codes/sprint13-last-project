"""이전 LoRA(또는 Base) 대비 새 체크포인트의 VLM 블라인드 1:1 비교 모듈.

- 모델 이름을 숨기고 샘플·쌍별 고정 해시로 A/B 순서를 섞어 위치 편향을 줄입니다.
- 일반 화질 지표가 놓치기 쉬운 '과하게 매끈한 AI 질감', '반복 무늬', '생선 눈·불꽃 등 물리 오류'를
  항목별 1~5점과 1:1 승패로 기록합니다.
- 건마다 캐시 파일(vlm_pairs.json)에 원자적으로 저장해 중간에 끊겨도 이어서 실행합니다.
"""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import io
import json
from pathlib import Path
import threading
from typing import Any

import numpy as np

from evaluation.lora_metrics import load_rgb_array
from models.generative_ai.photo_retouch.adjustments import to_image
from models.generative_ai.photo_retouch.interpret import parse_json

VLM_SCORE_KEYS = ("natural_texture", "no_artifacts", "prompt_and_structure")

STYLE_PROMPT = """You are a strict photography quality reviewer comparing two AI-generated commercial product photos (Image A first, Image B second) made from the same prompt.
Focus especially on whether AI-looking artifacts were removed without breaking the scene.

Prompt:
{prompt}

Score BOTH A and B independently from 1 (very poor) to 5 (indistinguishable from a real photograph) on:
- natural_texture: Natural surface micro-texture and realistic light/reflections (penalize overly smooth, waxy, plastic, or airbrushed AI textures).
- no_artifacts: Freedom from repetitive patterns, unnatural reflections, physics/anatomy errors (e.g., glossy raw-looking eyes on cooked fish, waxy/paper-burning candle flames, melted shapes, fused objects).
- prompt_and_structure: Faithfulness to the prompt, natural composition, and coherent object geometry/count.

Then pick overall winner ("A", "B", or "tie") prioritizing photorealistic texture and absence of obvious AI artifacts.

Return ONLY valid JSON with this exact schema:
{{
  "winner": "A" | "B" | "tie",
  "A": {{"natural_texture": 1-5, "no_artifacts": 1-5, "prompt_and_structure": 1-5}},
  "B": {{"natural_texture": 1-5, "no_artifacts": 1-5, "prompt_and_structure": 1-5}},
  "reason_ko": "한국어 1~2문장 비교 근거"
}}
"""

RESTORE_PROMPT = """You are a strict photography quality reviewer comparing two texture-restored outputs from the same source image.
{image_order_desc}
Prompt / restoration intent:
{prompt}

Score BOTH A and B independently from 1 (very poor) to 5 (excellent real photo) on:
- natural_texture: Natural micro-texture restoration without synthetic smoothness, over-sharpening, or artificial grain.
- no_artifacts: Freedom from hallucinated textures, repeating patterns, unnatural reflections, or physics/anatomy errors (fish eyes, candle flames, food surfaces).
- prompt_and_structure: Preservation of untouched regions, lighting direction, color balance, and object identity/composition.

Then pick overall winner ("A", "B", or "tie") prioritizing realistic restoration without damaging preserved areas.

Return ONLY valid JSON with this exact schema:
{{
  "winner": "A" | "B", "tie" -> choose one of "A" | "B" | "tie",
  "A": {{"natural_texture": 1-5, "no_artifacts": 1-5, "prompt_and_structure": 1-5}},
  "B": {{"natural_texture": 1-5, "no_artifacts": 1-5, "prompt_and_structure": 1-5}},
  "reason_ko": "한국어 1~2문장 비교 근거"
}}
""".replace('"winner": "A" | "B", "tie" -> choose one of "A" | "B" | "tie"', '"winner": "A" | "B" | "tie"')


def _save_json_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def blind_order(sample_id: str, baseline_label: str, candidate_label: str) -> tuple[str, str]:
    """고정 해시로 A/B 순서를 섞습니다 (위치 편향 제거, 재현성 유지)."""
    digest = hashlib.sha256(f"{sample_id}:{baseline_label}:{candidate_label}".encode("utf-8")).digest()
    if digest[0] % 2 == 0:
        return baseline_label, candidate_label
    return candidate_label, baseline_label


def validate_vlm_answer(answer: dict[str, Any]) -> dict[str, Any]:
    winner = answer.get("winner")
    if winner not in ("A", "B", "tie"):
        raise ValueError(f"VLM 응답의 winner가 잘못되었습니다: {winner!r}")
    for slot in ("A", "B"):
        scores = answer.get(slot)
        if not isinstance(scores, dict):
            raise ValueError(f"VLM 응답에 {slot} 점수가 없습니다")
        for key in VLM_SCORE_KEYS:
            value = scores.get(key)
            if type(value) is not int or not (1 <= value <= 5):
                raise ValueError(f"VLM {slot}.{key}는 1~5 정수여야 합니다: {value!r}")
    reason = str(answer.get("reason_ko") or "").strip()
    if not reason:
        raise ValueError("VLM 응답에 reason_ko가 비어 있습니다")
    return {
        "winner": winner,
        "A": {k: answer["A"][k] for k in VLM_SCORE_KEYS},
        "B": {k: answer["B"][k] for k in VLM_SCORE_KEYS},
        "reason_ko": reason,
    }


def load_vlm_interpreter(model: str | None = None):
    """기존 photo_retouch.interpret.Interpreter를 재사용합니다 (기본 모델: photo_retouch/settings.toml)."""
    from models.generative_ai.photo_retouch.interpret import Interpreter

    ai = Interpreter()
    if model:
        ai.settings = ai.settings | {"review_model": model, "model": model}
    else:
        ai.settings = ai.settings | {"review_model": ai.settings["model"]}
    return ai


def ask_vlm(
    ai: Any,
    images: list[np.ndarray],
    text: str,
    *,
    model: str | None = None,
    reasoning_effort: str | None = None,
) -> str:
    """Interpreter.ask와 같은 형식으로 VLM을 호출하되, reasoning_effort를 지원합니다."""
    if not reasoning_effort or not hasattr(ai, "client"):
        return ai.ask("lora_vlm_compare", images, text, model=model)

    settings = getattr(ai, "settings", {})
    long_side = int(settings.get("image_long_side", 1024))
    jpeg_quality = int(settings.get("jpeg_quality", 90))
    detail = settings.get("detail", "high")
    content: list[dict[str, Any]] = []
    for image in images:
        picture = to_image(image)
        picture.thumbnail((long_side, long_side))
        buffer = io.BytesIO()
        picture.save(buffer, "JPEG", quality=jpeg_quality)
        url = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()
        content.append({"type": "image_url", "image_url": {"url": url, "detail": detail}})
    content.append({"type": "text", "text": text})
    response = ai.client.chat.completions.create(
        model=model or settings.get("review_model") or settings.get("model"),
        reasoning_effort=reasoning_effort,
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": content}],
    )
    if getattr(response, "usage", None) and hasattr(ai, "usage"):
        ai.usage.append({
            "step": "lora_vlm_compare",
            "input_tokens": response.usage.prompt_tokens,
            "output_tokens": response.usage.completion_tokens,
        })
    return response.choices[0].message.content or ""


def evaluate_vlm_pairs(
    *,
    ai: Any,
    mode: str,
    baseline_label: str,
    candidate_label: str,
    samples: list[dict[str, Any]],
    cache_path: Path,
    model: str | None = None,
    reasoning_effort: str | None = None,
    max_workers: int = 6,
) -> dict[str, Any]:
    """baseline_label 대비 candidate_label을 샘플별 블라인드 1:1 평가합니다.

    samples 항목: {"id", "prompt", "baseline_path", "candidate_path", "reference_path"(선택)}
    """
    cache: dict[str, Any] = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.is_file() else {"pairs": {}}
    review_model = model or getattr(ai, "settings", {}).get("review_model")
    effort_tag = f"__{reasoning_effort}" if reasoning_effort else ""
    pair_key = f"{baseline_label}__vs__{candidate_label}__{review_model}{effort_tag}"
    pair_store: dict[str, Any] = cache.setdefault("pairs", {}).setdefault(pair_key, {})

    todo = [item for item in samples if item["id"] not in pair_store]
    total = len(samples)
    done_count = total - len(todo)
    if todo:
        print(
            f"[VLM] {baseline_label} vs {candidate_label}: {len(todo)}/{total}쌍 평가 시작 "
            f"(model={review_model}, reasoning_effort={reasoning_effort or 'default'})",
            flush=True,
        )

    cache_lock = threading.Lock()

    def _run_one(item: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        sample_id = item["id"]
        slot_a, slot_b = blind_order(sample_id, baseline_label, candidate_label)
        mapping = {"A": slot_a, "B": slot_b}
        path_by_label = {baseline_label: Path(item["baseline_path"]), candidate_label: Path(item["candidate_path"])}
        img_a = load_rgb_array(path_by_label[slot_a])
        img_b = load_rgb_array(path_by_label[slot_b])

        prompt_text = (item.get("prompt") or "").strip() or "(no prompt provided)"
        images: list[np.ndarray]
        if mode == "restore":
            ref_path = item.get("reference_path")
            if ref_path is not None and Path(ref_path).is_file():
                images = [load_rgb_array(Path(ref_path)), img_a, img_b]
                order_desc = "The FIRST image is the reference/source image. The SECOND is Candidate A. The THIRD is Candidate B."
            else:
                images = [img_a, img_b]
                order_desc = "The FIRST image is Candidate A. The SECOND is Candidate B."
            request = RESTORE_PROMPT.format(image_order_desc=order_desc, prompt=prompt_text)
        else:
            images = [img_a, img_b]
            request = STYLE_PROMPT.format(prompt=prompt_text)

        raw_text = ask_vlm(ai, images, request, model=review_model, reasoning_effort=reasoning_effort)
        parsed = validate_vlm_answer(parse_json(raw_text))

        winner_label = "tie" if parsed["winner"] == "tie" else mapping[parsed["winner"]]
        scores_by_label = {mapping["A"]: parsed["A"], mapping["B"]: parsed["B"]}
        return sample_id, {
            "sample_id": sample_id,
            "baseline": baseline_label,
            "candidate": candidate_label,
            "model": review_model,
            "reasoning_effort": reasoning_effort,
            "mapping": mapping,
            "winner_slot": parsed["winner"],
            "winner": winner_label,
            "scores": scores_by_label,
            "reason_ko": parsed["reason_ko"],
        }

    workers = max(1, min(int(max_workers), len(todo))) if todo else 1
    if workers == 1:
        for item in todo:
            sample_id, record = _run_one(item)
            pair_store[sample_id] = record
            done_count += 1
            _save_json_atomic(cache_path, cache)
            if done_count % 10 == 0 or done_count == total:
                print(f"  [VLM] {baseline_label} vs {candidate_label}: {done_count}/{total}", flush=True)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_run_one, item): item["id"] for item in todo}
            for fut in as_completed(futures):
                sample_id, record = fut.result()
                with cache_lock:
                    pair_store[sample_id] = record
                    done_count += 1
                    _save_json_atomic(cache_path, cache)
                    if done_count % 10 == 0 or done_count == total:
                        print(f"  [VLM] {baseline_label} vs {candidate_label}: {done_count}/{total}", flush=True)

    entries = [pair_store[item["id"]] for item in samples if item["id"] in pair_store]
    return summarize_vlm_entries(entries, baseline_label=baseline_label, candidate_label=candidate_label)


def summarize_vlm_entries(
    entries: list[dict[str, Any]],
    *,
    baseline_label: str,
    candidate_label: str,
) -> dict[str, Any]:
    total = len(entries)
    if total == 0:
        return {
            "total": 0,
            "wins": 0,
            "losses": 0,
            "ties": 0,
            "win_rate": None,
            "weighted_win_rate": None,
            "candidate_means": {k: None for k in VLM_SCORE_KEYS},
            "baseline_means": {k: None for k in VLM_SCORE_KEYS},
            "mean_score": None,
            "baseline_mean_score": None,
            "entries": [],
        }

    wins = sum(1 for e in entries if e["winner"] == candidate_label)
    losses = sum(1 for e in entries if e["winner"] == baseline_label)
    ties = sum(1 for e in entries if e["winner"] == "tie")

    cand_means = {
        k: float(np.mean([e["scores"][candidate_label][k] for e in entries]))
        for k in VLM_SCORE_KEYS
    }
    base_means = {
        k: float(np.mean([e["scores"][baseline_label][k] for e in entries]))
        for k in VLM_SCORE_KEYS
    }
    return {
        "total": total,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "win_rate": round(wins / total, 4),
        "weighted_win_rate": round((wins + 0.5 * ties) / total, 4),
        "candidate_means": {k: round(v, 3) for k, v in cand_means.items()},
        "baseline_means": {k: round(v, 3) for k, v in base_means.items()},
        "mean_score": round(float(np.mean(list(cand_means.values()))), 3),
        "baseline_mean_score": round(float(np.mean(list(base_means.values()))), 3),
        "entries": entries,
    }
