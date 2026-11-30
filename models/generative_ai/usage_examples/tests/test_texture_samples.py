import json
from collections import Counter

import pytest
from PIL import Image

from models.generative_ai.usage_examples import texture_samples as samples


@pytest.fixture
def baseline():
    return samples.baseline_plan(samples.read_toml(samples.CONFIG), samples.conditions(["lora2"])[0])


def test_baseline_freezes_distribution_and_prompts(baseline, tmp_path):
    jobs = baseline["jobs"]
    assert Counter(job["category"] for job in jobs) == dict.fromkeys(
        ["food", "cosmetic", "household", "product", "store"], 80)
    assert set(Counter(job["prompt"] for job in jobs).values()) == {2}
    assert len({job["seed"] for job in jobs}) == 400
    assert all(job["prompt"].startswith("cndamiph, ") for job in jobs)
    assert baseline["generation"]["mag_cache"] is False

    path = tmp_path / "baseline.json"
    samples.save_json(path, baseline)
    saved, digest = samples.read_plan(path)
    path.write_text(json.dumps(saved), encoding="utf-8")
    assert samples.read_plan(path) == (baseline, digest)
    with pytest.raises(ValueError, match="새 경로"):
        samples.save_json(path, baseline | {"followup_count": 99})


def test_followup_uses_baseline_settings_and_new_seeds(baseline):
    themes = {"themes": [
        {"name": "유리 반사", "count": 55, "scenes": [
            {"category": "food", "prompt": "A clear pitcher."},
            {"category": "cosmetic", "prompt": "A glass toner bottle."},
        ]},
        {"name": "섬유", "count": 45, "scenes": [{"category": "product", "prompt": "A knitted cap."}]},
    ]}
    followup = samples.followup_plan(baseline, themes)
    jobs = followup["jobs"]
    assert followup["generation"] == baseline["generation"]
    assert followup["model"] == baseline["model"]
    assert followup["reference_lora"] == baseline["reference_lora"]
    assert Counter(job["theme"] for job in jobs) == {"유리 반사": 55, "섬유": 45}
    assert Counter(job["category"] for job in jobs) == {"food": 28, "cosmetic": 27, "product": 45}
    assert min(job["seed"] for job in jobs) == max(job["seed"] for job in baseline["jobs"]) + 1
    themes["themes"][0]["count"] = 50
    with pytest.raises(ValueError, match="100장"):
        samples.followup_plan(baseline, themes)


def test_same_plan_renders_with_two_adapters_and_resumes(baseline, tmp_path, monkeypatch):
    import torch

    from models.generative_ai.fast_image_generation import moss_image_model as moss

    calls = []

    class FakeModel:
        merged_layers = 1

        def __init__(self, adapter, strength, ratios_file):
            assert ratios_file is None
            self.adapter = (adapter.name, strength)

        def generate(self, *args):
            calls.append((self.adapter, args))
            return Image.new("RGB", (2, 2))

    monkeypatch.setattr(moss, "MossImageModel", FakeModel)
    monkeypatch.setattr(moss, "encode_prompts", lambda prompts, folder: {prompt: prompt for prompt in prompts})
    monkeypatch.setattr(torch, "load", lambda item: item)
    monkeypatch.setattr(samples, "project_path", lambda name: tmp_path)
    reference = baseline["reference_lora"]
    existing, new = tmp_path / reference["file"], tmp_path / "new.safetensors"
    existing.write_bytes(b"old")
    new.write_bytes(b"new")
    reference["sha256"] = samples.sha256_of(existing)
    baseline["jobs"] = baseline["jobs"][:2]
    path = tmp_path / "baseline.json"
    samples.save_json(path, baseline)
    plan, digest = samples.read_plan(path)

    before, after = tmp_path / "before", tmp_path / "after"
    samples.render(plan, digest, before, None, None)
    samples.render(plan, digest, after, new, None)
    samples.render(plan, digest, before, None, None)
    assert [adapter for adapter, _ in calls] == [(existing.name, 1.0)] * 2 + [(new.name, 1.0)] * 2
    assert [args for _, args in calls[:2]] == [args for _, args in calls[2:]]
    assert sorted(item.name for item in before.glob("*.png")) == ["baseline-001.png", "baseline-002.png"]
    assert sorted(item.name for item in after.glob("*.png")) == ["baseline-001.png", "baseline-002.png"]
    with pytest.raises(ValueError, match="새 경로"):
        samples.render(plan, digest, before, new, None)
