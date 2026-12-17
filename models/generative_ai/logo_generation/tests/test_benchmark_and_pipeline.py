import ast
from collections import Counter
import json
import math
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw
import pytest

from models.generative_ai.logo_generation.brief import compile_job
from models.generative_ai.logo_generation.compare import build_comparison_board, build_html_report, evaluate_pairs
from models.generative_ai.logo_generation.generate import run_generation
from models.generative_ai.logo_generation.settings import PACKAGE_DIR, load_settings


def test_benchmark_distribution():
    cases = json.loads((PACKAGE_DIR / "benchmark_30.json").read_text(encoding="utf-8"))
    assert len(cases) == len({case["id"] for case in cases}) == 30
    assert Counter(case["group"] for case in cases) == dict.fromkeys(
        ["cafe_bakery", "food_dining", "fresh_grocery", "beauty_lifestyle", "pet_hobby", "local_service"], 5)
    assert Counter(case["logo_type"] for case in cases) == {"symbol_only": 12, "symbol_with_text": 18}
    assert Counter(case["text_lang"] for case in cases) == {"none": 12, "en": 10, "ko": 8}
    assert Counter(case["mood"] for case in cases) == dict.fromkeys(["minimal", "warm_craft", "retro", "cute", "luxury"], 6)
    assert Counter(case["expected_polarity"] for case in cases) == {"white": 24, "black": 6}
    assert sum(bool(case.get("avoid")) for case in cases) >= 8
    for case in cases:
        assert (case["text_lang"] == "none") == (case["logo_type"] == "symbol_only")
        if case["text_lang"] == "en":
            assert case["store_name"].isascii()
        elif case["text_lang"] == "ko":
            assert any("가" <= char <= "힣" for char in case["store_name"])


def qwen_edit_without_gpu_imports():
    """실제 메서드 구문을 그대로 실행하되 torch 데코레이터/난수 발생기만 대체합니다."""
    source = PACKAGE_DIR.parent / "fast_image_generation" / "qwen_image_model.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "QwenImageModel")
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "edit")
    method.decorator_list = []
    generator = SimpleNamespace(manual_seed=lambda seed: seed)
    namespace = {"Image": Image, "math": math,
                 "aligned_size": lambda width, height: (max(32, round(width / 32) * 32), max(32, round(height / 32) * 32)),
                 "simple_sigmas": lambda steps: [1.] * steps,
                 "torch": SimpleNamespace(Generator=lambda **kwargs: generator)}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])), str(source), "exec"), namespace)
    return namespace["edit"]


def test_qwen_edit_backward_compatibility_and_guidance_alpha():
    calls = []

    def pipe(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(images=[Image.new("RGBA", (64, 64), (12, 34, 56, 78))])

    model = SimpleNamespace(pipe=pipe, run_steps=lambda generate, steps: generate(), low_vram=False, reuse_condition_cache=True)
    edit = qwen_edit_without_gpu_imports()
    old = edit(model, Image.new("RGB", (64, 64)), "test", 42, 25)
    assert old.mode == "RGB" and old.getpixel((0, 0)) == (12, 34, 56)
    assert "negative_prompt" not in calls[0] and calls[0]["true_cfg_scale"] == 1
    assert calls[0]["width"] == calls[0]["height"] == 64 and calls[0]["generator"] == 42
    edit(model, Image.new("RGB", (64, 64)), "test", 42, 25, true_cfg_scale=.5)
    assert calls[-1]["true_cfg_scale"] == 1
    new = edit(model, Image.new("RGB", (64, 64)), "test", 42, 25, negative_prompt="watermark",
               true_cfg_scale=3.5, preserve_alpha=True, size=(96, 64))
    assert new.mode == "RGBA" and new.getpixel((0, 0))[3] == 78
    assert calls[-1]["negative_prompt"] == "watermark" and calls[-1]["true_cfg_scale"] == 3.5
    assert calls[-1]["width"] == 96
    with pytest.raises(ValueError, match="true_cfg_scale"):
        edit(model, Image.new("RGB", (32, 32)), "x", 1, 1, negative_prompt="watermark")


def jobs():
    settings = load_settings()
    settings["generation"]["size"] = 128
    result = []
    for index, text in enumerate((False, True)):
        owner = {"store_name": "달빛문고" if text else "CAFE", "category": "독립서점" if text else "카페",
                 "logo_type": "symbol_with_text" if text else "symbol_only"}
        brief = {"concept_ko": "단순한 한 개의 심볼", "motif": ["circle"], "style": "minimal", "palette": ["red"],
                 "background_polarity": "black" if text else "white", "include_text": text,
                 "exact_text": owner["store_name"] if text else "", "subject_prompt_en": "Red circular logo", "extra_negative_en": ""}
        result.append(compile_job({"id": f"case-{index}", "group": "pet_hobby" if text else "cafe_bakery", **owner}, brief, settings, seed=42))
    return {"jobs": result}


class MockQwen:
    def __init__(self, calls, **kwargs):
        self.calls = calls

    def edit(self, canvas, prompt, seed, steps, **kwargs):
        self.calls.append({"prompt": prompt, "seed": seed, **kwargs})
        image = canvas.convert("RGBA") if kwargs["preserve_alpha"] else canvas.copy()
        if kwargs["preserve_alpha"]:
            image = Image.new("RGBA", canvas.size)
        ImageDraw.Draw(image).ellipse((24, 24, 104, 104), fill=(200, 20, 30, 128) if kwargs["preserve_alpha"] else "#c8141e")
        return image


class MockMoss:
    def __init__(self, calls):
        self.calls = calls

    def generate(self, embeds, negative, width, height, seed, steps, cfg):
        self.calls.append({"prompt": embeds, "negative_prompt": negative, "seed": seed})
        image = Image.new("RGB", (width, height), "white")
        ImageDraw.Draw(image).rectangle((24, 24, 104, 104), fill="#c8141e")
        return image


def test_step_reporting_for_both_pipelines():
    from models.generative_ai.logo_generation.generate import LogoSteps

    events = []
    bar = LogoSteps(lambda *values: events.append(values))
    with bar(total=2) as progress:
        progress.update()
        progress.update()
    assert list(bar([3, 1])) == [3, 1]
    assert events == [("drawing", i, 2) for i in (0, 1, 2)] * 2


def test_mock_pipeline_resume_report_and_native_alpha(tmp_path, monkeypatch):
    monkeypatch.setenv("LOGO_GEN_CUTOUT_CANVAS_SIZE", "128")
    data, calls, encoded = jobs(), [], []

    def encode(texts, cache_dir):
        encoded.extend(texts)
        return {text: text for text in texts}

    factories = {"qwen": lambda **kwargs: MockQwen(calls), "qwen_rgba": lambda **kwargs: MockQwen(calls),
                 "moss": lambda: MockMoss(calls), "encode_prompts": encode}
    models = ("qwen", "moss", "qwen_rgba")
    summary = run_generation(data, tmp_path, models=models, model_factories=factories)
    assert len(calls) == 6 and len(encoded) == 4
    assert all(stats["generated"] == 2 and stats["error"] is None for stats in summary["models"].values())
    for job in data["jobs"]:
        for name in models:
            directory = tmp_path / job["id"] / name
            assert all((directory / file).is_file() for file in ["raw.png", "transparent.png", "checker.png",
                        "on_light.png", "on_dark.png", "avatar_64.png", "avatar_64_light.png", "avatar_64_dark.png",
                        "diagnostics.json"])
        with Image.open(tmp_path / job["id"] / "qwen_rgba" / "raw.png") as raw:
            with Image.open(tmp_path / job["id"] / "qwen_rgba" / "transparent.png") as transparent:
                assert np.array_equal(np.asarray(raw), np.asarray(transparent))
    resumed = run_generation(data, tmp_path, models=models, model_factories={name: lambda **kwargs: pytest.fail("loaded on resume") for name in models})
    assert len(calls) == 6 and all(stats["skipped"] == 2 for stats in resumed["models"].values())
    assert all(len(stats["parameters"]) == 2 for stats in resumed["models"].values())
    path = build_html_report(data, tmp_path, models)
    page = path.read_text(encoding="utf-8")
    assert "업종군 필터" in page and "negative" not in page and "부정 지시" in page
    assert "avatar_64_light.png" in page and "avatar_64_dark.png" in page and "data-group" in page
    with Image.open(tmp_path / "boards" / "case-0.png") as board:
        assert board.width == 1024 and board.height > 500
        # 64px 프로필은 흰 원과 어두운 원 두 개를 확대하지 않고 나란히 배치합니다 (x=824..887, 간격 16px, x=904..967).
        assert board.getpixel((856, 210)) != (238, 238, 238)
        assert board.getpixel((896, 210)) == (238, 238, 238)
        assert board.getpixel((936, 210)) != (238, 238, 238)
        assert board.getpixel((980, 210)) == (238, 238, 238)
    assert json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))["complete_cases"] == 2
    assert build_comparison_board("missing", {}, {"qwen": tmp_path / "missing"}, tmp_path / "missing.png").exists()


def test_evaluation_is_blind_validated_and_resumable(tmp_path, monkeypatch):
    monkeypatch.setenv("LOGO_GEN_CUTOUT_CANVAS_SIZE", "128")
    data = jobs()
    run_generation(data, tmp_path, model_factories={"qwen": lambda **kwargs: MockQwen([]), "moss": lambda: MockMoss([])})

    class Judge:
        calls = 0

        def ask(self, step, images, text, **kwargs):
            self.calls += 1
            assert len(images) == 2
            assert "qwen" not in text.lower() and "moss" not in text.lower()
            assert kwargs["model"] == "gpt-6-luna"
            return json.dumps({"candidates": {label: {"industry_fit": 4, "simplicity": 5, "clean_background": 4,
                "text_accuracy": 3, "no_extra_text": 5, "cutout_quality": 4, "comment_ko": "깔끔하고 간결합니다"} for label in "AB"}})

    ai = Judge()
    result = evaluate_pairs(ai, data, tmp_path, ("qwen", "moss"))
    assert ai.calls == 2 and result["model_means"]["qwen"]["industry_fit"] == 4
    assert result["model_means"]["qwen"]["no_extra_text"] == 5
    evaluate_pairs(ai, data, tmp_path, ("qwen", "moss"))
    assert ai.calls == 2


def test_imports_and_cli_work_without_gpu_libraries():
    script = '''
import sys
class NoGPU:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'diffusers', 'transformers'}:
            raise RuntimeError('GPU library imported: ' + fullname)
sys.meta_path.insert(0, NoGPU())
from models.generative_ai.logo_generation import brief, cutout, compare, generate, __main__
__main__.main(['--help'])
'''
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert result.returncode == 0, result.stderr


def test_invalid_saved_job_is_rejected_before_model_load(tmp_path):
    data = jobs()
    data["jobs"][0]["negative_prompt"] = ""
    with pytest.raises(ValueError, match="네거티브"):
        run_generation(data, tmp_path, model_factories={"qwen": lambda **kwargs: pytest.fail("model loaded")})


def test_cli_cutout_without_gpu_or_llm(tmp_path, monkeypatch):
    from models.generative_ai.logo_generation.__main__ import main

    monkeypatch.setenv("LOGO_GEN_CUTOUT_CANVAS_SIZE", "128")
    image = Image.new("RGB", (128, 128), "white")
    ImageDraw.Draw(image).ellipse((32, 32, 96, 96), fill="red")
    image.save(tmp_path / "shop.png")
    main(["cutout", "--input-dir", str(tmp_path)])
    assert (tmp_path / "shop" / "transparent.png").exists()
    assert (tmp_path / "shop" / "avatar_64.png").exists()


def test_failed_generation_saves_progress_and_retries_only_unfinished(tmp_path, monkeypatch):
    monkeypatch.setenv("LOGO_GEN_CUTOUT_CANVAS_SIZE", "128")
    data, calls = jobs(), []

    class Failing(MockQwen):
        def edit(self, *args, **kwargs):
            if self.calls:
                raise RuntimeError("interrupted")
            return super().edit(*args, **kwargs)

    with pytest.raises(RuntimeError, match="interrupted"):
        run_generation(data, tmp_path, models=("qwen",), model_factories={"qwen": lambda **kwargs: Failing(calls)})
    saved = json.loads((tmp_path / "run_summary.json").read_text(encoding="utf-8"))
    assert saved["models"]["qwen"]["generated"] == 1
    assert "interrupted" in saved["models"]["qwen"]["error"]
    resumed = run_generation(data, tmp_path, models=("qwen",), model_factories={"qwen": lambda **kwargs: MockQwen(calls)})
    assert len(calls) == 2
    assert resumed["models"]["qwen"]["generated"] == resumed["models"]["qwen"]["skipped"] == 1
