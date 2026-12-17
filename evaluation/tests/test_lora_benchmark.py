"""GPU와 OpenAI 키 없이 LoRA 벤치마크 지표·VLM 블라인드 비교·CLI 전체를 검증합니다."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from evaluation import lora_benchmark as lb
from evaluation import lora_metrics as lm
from evaluation import lora_vlm as lv


def save_rgb(path: Path, array: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(array * 255.0, 0, 255).round().astype(np.uint8)).save(path)
    return path


def save_mask(path: Path, array: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(array * 255.0, 0, 255).round().astype(np.uint8), mode="L").save(path)
    return path


def make_photo(seed: int, *, tone: float = 0.5, noise: float = 0.05, size: tuple[int, int] = (48, 64)) -> np.ndarray:
    rng = np.random.default_rng(seed)
    h, w = size
    base = np.full((h, w, 3), tone, dtype=np.float32)
    base[10:38, 12:52, 0] = np.clip(tone + 0.25, 0, 1)
    base[10:38, 12:52, 2] = np.clip(tone - 0.2, 0, 1)
    return np.clip(base + rng.normal(0, noise, base.shape).astype(np.float32), 0, 1)


class FakeBackends(lm.MetricBackends):
    """이미지 평균 RGB·표준편차로 결정론적인 임베딩과 점수를 만드는 테스트용 백엔드."""

    def _feat(self, path: Path) -> np.ndarray:
        arr = lm.load_rgb_array(path)
        return np.array([
            arr[..., 0].mean(), arr[..., 1].mean(), arr[..., 2].mean(),
            arr.std() * 5.0, arr[:24].mean(), arr[24:].mean(),
        ], dtype=np.float64)

    def clip_embed_images_and_texts(self, image_paths: list[Path], texts: list[str]):
        img_embeds = {p: self._feat(p) for p in dict.fromkeys(image_paths)}
        # 텍스트 임베딩은 실사(tone=0.5, high std) 방향을 가리키게 고정
        target_vec = np.array([0.6, 0.5, 0.4, 0.5, 0.5, 0.5], dtype=np.float64)
        txt_embeds = {t: target_vec for t in dict.fromkeys(texts) if t}
        return img_embeds, txt_embeds

    def dino_embed_images(self, image_paths: list[Path]):
        return {p: self._feat(p) * 1.5 for p in dict.fromkeys(image_paths)}

    def pickscore_pairs(self, pairs: list[tuple[Path, str]]):
        # noise(std)가 높고 tone이 0.5에 가까울수록 높은 점수
        out = {}
        for path, text in dict.fromkeys(pairs):
            arr = lm.load_rgb_array(path)
            out[(path, text)] = round(20.0 + float(arr.std()) * 10.0 - abs(float(arr.mean()) - 0.5) * 5.0, 4)
        return out

    def lpips_pairs(self, items: list[tuple[Path, Path, Path | None]]):
        out = {}
        for target_path, cand_path, mask_path in dict.fromkeys(items):
            t = lm.load_rgb_array(target_path)
            c = lm.load_rgb_array(cand_path, size=(t.shape[1], t.shape[0]))
            dist_map = np.mean(np.abs(t - c), axis=-1)
            entry = {"lpips": float(dist_map.mean()), "lpips_in": None, "lpips_out": None}
            if mask_path is not None and mask_path.is_file():
                m = lm.load_mask_array(mask_path, size=(t.shape[1], t.shape[0]))
                edit, keep = m > 0.5, m <= 0.5
                if edit.any():
                    entry["lpips_in"] = float(dist_map[edit].mean())
                if keep.any():
                    entry["lpips_out"] = float(dist_map[keep].mean())
            out[(target_path, cand_path, mask_path)] = entry
        return out


class FakeVLM:
    """표준편차(미세 질감)가 더 큰 이미지를 자연스럽다고 판정하는 가짜 VLM."""

    def __init__(self):
        self.calls = 0
        self.settings = {"review_model": "fake-vlm"}

    def ask(self, step: str, images: list[np.ndarray], text: str, *, model: str | None = None) -> str:
        self.calls += 1
        # style 모드: [A, B], restore 모드: [ref, A, B]
        img_a, img_b = images[-2], images[-1]
        std_a, std_b = float(img_a.std()), float(img_b.std())
        if abs(std_a - std_b) < 1e-4:
            winner = "tie"
            sa, sb = 4, 4
        elif std_a > std_b:
            winner = "A"
            sa, sb = 5, 3
        else:
            winner = "B"
            sa, sb = 3, 5
        return json.dumps({
            "winner": winner,
            "A": {"natural_texture": sa, "no_artifacts": sa, "prompt_and_structure": 4},
            "B": {"natural_texture": sb, "no_artifacts": sb, "prompt_and_structure": 4},
            "reason_ko": "미세 질감 자연스러움 비교 결과입니다.",
        }, ensure_ascii=False)


def test_cmmd_same_distribution_near_zero_and_shifted_larger():
    rng = np.random.default_rng(42)
    ref = rng.normal(0.0, 0.5, size=(30, 16))
    same = rng.normal(0.0, 0.5, size=(30, 16))
    far = rng.normal(2.5, 0.5, size=(30, 16))

    d_exact = lm.rbf_mmd2(ref, ref, sigma=10.0, scale=1000.0)
    d_same = lm.rbf_mmd2(ref, same, sigma=10.0, scale=1000.0)
    d_far = lm.rbf_mmd2(ref, far, sigma=10.0, scale=1000.0)
    assert d_exact == 0.0
    assert d_same < 5.0
    assert d_far > d_same * 20


def test_paired_fidelity_separates_in_and_out_regions():
    target = make_photo(1, tone=0.5, noise=0.04)
    cand = target.copy()
    mask = np.zeros(target.shape[:2], dtype=np.float32)
    mask[10:30, 10:30] = 1.0
    # 마스크 내부를 완전히 다른 무늬로 덮어쓰고 외부는 원본 유지
    cand[10:30, 10:30] = make_photo(99, tone=0.8, noise=0.15)[10:30, 10:30]

    m = lm.paired_fidelity_metrics(target, cand, mask)
    assert m["delta_e_out"] < 1e-3
    assert m["psnr_out"] == 100.0
    assert m["structure_out"] > 0.9
    assert m["structure_out"] > m["structure_in"]
    assert m["delta_e_in"] > 15.0


def test_detect_warnings_flags_overfitting_and_outside_damage():
    doc = {
        "mode": "restore",
        "summary": [
            {"candidate": "base", "is_base": True, "clip_score": 30.0, "dino_vs_base": 1.0},
            {
                "candidate": "ep16",
                "is_base": False,
                "clip_score": 26.5,
                "dino_vs_base": 0.72,
                "delta_e_out": 5.5,
                "structure_out": 0.91,
                "control_delta_e": 4.2,
            },
        ],
    }
    warnings = lb.detect_warnings(doc)
    assert len(warnings) == 5


def test_load_prompts_file_supports_json_csv_and_toml(tmp_path: Path):
    j = tmp_path / "p.json"
    j.write_text(json.dumps({"a": "prompt a"}), encoding="utf-8")
    assert lb.load_prompts_file(j) == {"a": "prompt a"}

    c = tmp_path / "p.csv"
    c.write_text("id,prompt\nb,prompt b\n", encoding="utf-8")
    assert lb.load_prompts_file(c) == {"b": "prompt b"}

    t = tmp_path / "p.toml"
    t.write_text('[prompts]\nc = "prompt c"\n', encoding="utf-8")
    assert lb.load_prompts_file(t) == {"c": "prompt c"}


def test_vlm_blind_order_deterministic_and_resumes_from_cache(tmp_path: Path):
    p1 = save_rgb(tmp_path / "base.png", make_photo(1, noise=0.01))
    p2 = save_rgb(tmp_path / "ep8.png", make_photo(2, noise=0.10))
    order1 = lv.blind_order("sample_01", "prev_lora", "ep8")
    order2 = lv.blind_order("sample_01", "prev_lora", "ep8")
    assert order1 == order2
    assert set(order1) == {"prev_lora", "ep8"}

    ai = FakeVLM()
    cache = tmp_path / "vlm_pairs.json"
    samples = [{"id": "s1", "prompt": "grilled fish", "baseline_path": p1, "candidate_path": p2}]

    res1 = lv.evaluate_vlm_pairs(ai=ai, mode="style", baseline_label="prev_lora", candidate_label="ep8",
                                 samples=samples, cache_path=cache)
    assert ai.calls == 1
    assert res1["wins"] == 1 and res1["win_rate"] == 1.0

    # 두 번째 실행은 캐시에서 읽어 API 호출 0회
    res2 = lv.evaluate_vlm_pairs(ai=ai, mode="style", baseline_label="prev_lora", candidate_label="ep8",
                                 samples=samples, cache_path=cache)
    assert ai.calls == 1
    assert res2["wins"] == 1


def test_style_mode_with_run_and_extra_epoch_candidates(tmp_path: Path):
    run_dir = tmp_path / "run"
    real_dir = tmp_path / "real"
    ep8_dir = tmp_path / "ep8"

    plans = []
    for idx, sid in enumerate(("dish_01", "dish_02", "dish_03"), start=1):
        save_rgb(real_dir / f"{sid}.png", make_photo(idx, tone=0.5, noise=0.12))
        save_rgb(run_dir / "images" / "original" / f"{sid}.png", make_photo(idx + 10, tone=0.5, noise=0.02))
        save_rgb(run_dir / "images" / "lora1" / f"{sid}.png", make_photo(idx + 20, tone=0.5, noise=0.05))
        save_rgb(ep8_dir / f"{sid}.png", make_photo(idx + 30, tone=0.5, noise=0.11))
        plans.append({"id": sid, "category": "food", "option": {"prompt": f"photorealistic korean dish {idx}"}})

    (run_dir / "plans.json").write_text(
        json.dumps({"photos_dir": str(real_dir), "plans": plans}, ensure_ascii=False),
        encoding="utf-8",
    )

    out_dir = tmp_path / "out_style"
    ai = FakeVLM()
    rc = lb.main(
        [
            "--mode", "style",
            "--run", str(run_dir),
            "--conditions", "original", "lora1",
            "--candidate", f"ep8={ep8_dir}",
            "--base", "original",
            "--compare-to", "lora1",
            "--out", str(out_dir),
        ],
        backends=FakeBackends(),
        vlm_ai=ai,
    )
    assert rc == 0
    assert (out_dir / "per_image.csv").is_file()
    assert (out_dir / "summary.csv").is_file()
    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "report.md").is_file()

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    by_name = {row["candidate"]: row for row in summary["summary"]}
    # ep8은 실사(noise=0.12)에 가장 가까워 CMMD가 lora1보다 작고 VLM 승률도 100%
    assert by_name["ep8"]["cmmd"] < by_name["lora1"]["cmmd"]
    assert by_name["ep8"]["delta_cmmd"] < 0
    assert by_name["ep8"]["vlm_win_rate"] == 1.0
    assert by_name["original"]["dino_vs_base"] == pytest.approx(1.0, abs=1e-4)

    report = (out_dir / "report.md").read_text(encoding="utf-8")
    assert "lora1" in report and "ep8" in report and "VLM 가중승률" in report


def test_restore_mode_with_masks_and_control_group(tmp_path: Path):
    target_dir = tmp_path / "target"
    mask_dir = tmp_path / "mask"
    input_dir = tmp_path / "input"
    ep4_dir = tmp_path / "ep4"

    # edited_01: 마스크 내부만 열화 → ep4가 복원
    t1 = make_photo(1, tone=0.5, noise=0.06)
    m1 = np.zeros(t1.shape[:2], dtype=np.float32)
    m1[12:36, 12:52] = 1.0
    in1 = t1.copy()
    in1[12:36, 12:52] = 0.5  # 내부 질감 손실
    ep1 = t1.copy()
    ep1[12:36, 12:52] = np.clip(t1[12:36, 12:52] + 0.02, 0, 1)  # 거의 복원

    save_rgb(target_dir / "edited_01.png", t1)
    save_mask(mask_dir / "edited_01.png", m1)
    save_rgb(input_dir / "edited_01.png", in1)
    save_rgb(ep4_dir / "edited_01.png", ep1)
    (target_dir / "edited_01.txt").write_text("Restore natural surface texture", encoding="utf-8")

    # control_01: 마스크 전부 검정(변경 금지 대조군) → ep4도 그대로 보존
    t2 = make_photo(2, tone=0.5, noise=0.06)
    m2 = np.zeros(t2.shape[:2], dtype=np.float32)
    save_rgb(target_dir / "control_01.png", t2)
    save_mask(mask_dir / "control_01.png", m2)
    save_rgb(input_dir / "control_01.png", t2)
    save_rgb(ep4_dir / "control_01.png", t2)
    (target_dir / "control_01.txt").write_text("Keep natural photograph unchanged", encoding="utf-8")

    out_dir = tmp_path / "out_restore"
    rc = lb.main(
        [
            "--mode", "restore",
            "--target-dir", str(target_dir),
            "--mask-dir", str(mask_dir),
            "--candidate", f"input={input_dir}",
            "--candidate", f"ep4={ep4_dir}",
            "--base", "input",
            "--compare-to", "input",
            "--skip-vlm",
            "--out", str(out_dir),
        ],
        backends=FakeBackends(),
    )
    assert rc == 0

    rows = list(csv.DictReader(open(out_dir / "per_image.csv", encoding="utf-8")))
    ep4_ctrl = next(r for r in rows if r["candidate"] == "ep4" and r["id"] == "control_01")
    assert ep4_ctrl["is_control"] == "True"
    assert float(ep4_ctrl["delta_e"]) < 0.01

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    by_name = {row["candidate"]: row for row in summary["summary"]}
    assert by_name["ep4"]["lpips_in"] < by_name["input"]["lpips_in"]
    assert by_name["ep4"]["n_control"] == 1
    assert by_name["ep4"]["control_delta_e"] < 0.01

    report = (out_dir / "report.md").read_text(encoding="utf-8")
    assert "대조군(변경 금지 원본) 보존 지표" in report


def test_flat_run_with_multiple_categories(tmp_path: Path):
    flat = tmp_path / "flat"
    real = tmp_path / "real"
    save_rgb(real / "r1.png", make_photo(1, noise=0.1))
    jobs = [
        {"id": "b-001", "category": "food", "prompt": "a bowl of bibimbap"},
        {"id": "b-002", "category": "cosmetic", "prompt": "a jar of face cream"},
    ]
    for idx, job in enumerate(jobs, start=1):
        save_rgb(flat / "results" / f"{job['id']}_V1.png", make_photo(idx + 10, noise=0.02))
        save_rgb(flat / "results" / f"{job['id']}_E14-06.png", make_photo(idx + 20, noise=0.09))
    (flat / "plan.json").write_text(
        json.dumps({"cases": {"V1": [], "E14-06": []}, "jobs": jobs}, ensure_ascii=False),
        encoding="utf-8",
    )

    out_dir = tmp_path / "out_flat"
    rc = lb.main(
        [
            "--mode", "style",
            "--flat-run", str(flat),
            "--real-dir", str(real),
            "--base", "V1",
            "--compare-to", "V1",
            "--skip-vlm",
            "--out", str(out_dir),
        ],
        backends=FakeBackends(),
    )
    assert rc == 0
    doc = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert set(doc["by_category"].keys()) == {"food", "cosmetic"}
    report = (out_dir / "report.md").read_text(encoding="utf-8")
    assert "업종별 세부 비교" in report


def test_aitoolkit_run_loads_epochs_and_prompts(tmp_path: Path):
    run = tmp_path / "ai_run"
    for step in (0, 402, 804):
        save_rgb(run / "samples" / f"1700000000__00000{step:04d}_0.jpg", make_photo(step + 1, noise=0.05))
        save_rgb(run / "samples" / f"1700000001__00000{step:04d}_1.jpg", make_photo(step + 2, noise=0.08))
    (run / "evaluation-plan.json").write_text(
        json.dumps({
            "sample": {
                "sample_every": 402,
                "samples": [{"prompt": "bibimbap photo"}, {"prompt": "candle photo"}],
            },
            "candidates": [{"epoch": 2, "step": 402}, {"epoch": 4, "step": 804}],
        }),
        encoding="utf-8",
    )
    maps, prompts, _ = lb.load_aitoolkit_run(run)
    assert list(maps.keys()) == ["ep00", "ep02", "ep04"]
    assert prompts == {"sample_00": "bibimbap photo", "sample_01": "candle photo"}
