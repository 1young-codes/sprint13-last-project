import json

import pytest

from models.generative_ai.logo_generation.brief import (compile_job, compile_negative_prompt, compile_positive_prompt,
                                                        interpret_brief, merge_negatives, normalize_owner_input,
                                                        plan_benchmark)
from models.generative_ai.logo_generation.settings import load_settings


def owner(logo_type="symbol_only"):
    return {"store_name": "달빛문고", "category": "독립서점", "mood": "warm_craft", "note": "작은 책 모임",
            "logo_type": logo_type, "colors": "짙은 파랑", "avoid": ""}


def brief(logo_type="symbol_only", **changes):
    text = logo_type != "symbol_only"
    return {"concept_ko": "달과 책 한 권", "motif": ["moon", "book"], "style": "flat minimal",
            "palette": ["navy"], "background_polarity": "white", "include_text": text,
            "exact_text": "달빛문고" if text else "", "subject_prompt_en": "Simple navy crescent and book icon",
            "extra_negative_en": "", **changes}


class MockInterpreter:
    def __init__(self, answer=None):
        self.answer = answer or brief()
        self.calls = []

    def ask(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return "```json\n" + json.dumps(self.answer, ensure_ascii=False) + "\n```"


def test_owner_compatible_fields_and_defaults():
    result = normalize_owner_input({"store_name": "  달빛문고 ", "category": "독립서점", "mood": "차분한", "note": " 책 모임 "})
    assert result == {"store_name": "달빛문고", "category": "독립서점", "mood": "차분한", "note": "책 모임",
                      "logo_type": "symbol_only", "colors": "", "avoid": ""}
    assert normalize_owner_input({"store_name": "A", "category": "B"})["mood"] == "minimal"


@pytest.mark.parametrize("raw", [{}, {"store_name": "x"}, {"store_name": " ", "category": "x"},
                                 {"store_name": 2, "category": "x"}, {**owner(), "colors": []},
                                 {**owner(), "logo_type": "invalid"}])
def test_invalid_owner(raw):
    with pytest.raises(ValueError):
        normalize_owner_input(raw)


@pytest.mark.parametrize("logo_type", ["symbol_only", "symbol_with_text", "wordmark"])
def test_interpret_validates_exact_text_and_calls_model(logo_type):
    ai = MockInterpreter(brief(logo_type))
    assert interpret_brief(ai, owner(logo_type)) == brief(logo_type)
    assert ai.calls[0][1]["model"] == "gpt-6-luna"
    assert "64x64" in ai.calls[0][0][2]


@pytest.mark.parametrize("changes", [{"motif": []}, {"motif": ["one", "two", "three"]},
                                     {"palette": "navy"}, {"background_polarity": "blue"},
                                     {"include_text": 0}, {"include_text": True}, {"exact_text": "typo"},
                                     {"subject_prompt_en": ""}, {"unexpected": "field"}])
def test_invalid_llm_output(changes):
    with pytest.raises(ValueError):
        interpret_brief(MockInterpreter(brief(**changes)), owner())


def test_text_name_must_be_exact_and_black_polarity_allowed():
    with pytest.raises(ValueError):
        interpret_brief(MockInterpreter(brief("symbol_with_text", exact_text="달빛 문고")), owner("symbol_with_text"))
    assert interpret_brief(MockInterpreter(brief(background_polarity="black")), owner())["background_polarity"] == "black"


@pytest.mark.parametrize("logo_type", ["symbol_only", "symbol_with_text"])
@pytest.mark.parametrize("extra", ["", "MOCKUP, low quality, sector photo"])
@pytest.mark.parametrize("avoid", ["", "Mockup, sector photo", "복잡한 배경"])
def test_default_negatives_are_unconditional_and_deduplicated(logo_type, extra, avoid):
    settings = load_settings()
    result = compile_negative_prompt(brief(logo_type, extra_negative_en=extra), {**owner(logo_type), "avoid": avoid}, settings)
    baseline = merge_negatives(settings["negative_prompts"]["quality"], settings["negative_prompts"]["logo_domain"])
    assert result.startswith(baseline)
    tokens = [token.strip().casefold() for token in result.split(",")]
    assert len(tokens) == len(set(tokens))
    assert ("hangul" in tokens) == (logo_type == "symbol_only")


def test_nontext_brief_also_adds_symbol_negative():
    settings = load_settings()
    assert "hangul" in compile_negative_prompt(brief(), owner("symbol_with_text"), settings)
    assert merge_negatives(" x, Y, ", "X, z,y") == "x, Y, z"


def test_compile_shared_job_and_positive_defenses():
    settings = load_settings()
    job = compile_job({"id": "case-1", **owner()}, brief(), settings, seed=3)
    for name in ("qwen", "moss", "qwen_rgba"):
        assert job["models"][name]["prompt"] == job["prompt"]
        assert job["models"][name]["negative_prompt"] == job["negative_prompt"]
    assert job["models"]["qwen"]["true_cfg_scale"] >= 3.5
    assert "strictly no text" in job["prompt"] and "white (#FFFFFF)" in job["prompt"]
    positive = compile_positive_prompt(brief("wordmark", background_polarity="black"), owner("wordmark"), settings)
    assert 'exact lettering "달빛문고"' in positive and "black (#000000)" in positive


def test_plan_resumes_and_preserves_completed_ids(tmp_path):
    path = tmp_path / "briefs.json"
    ai = MockInterpreter()
    first = plan_benchmark(ai, [{"id": "case-1", **owner()}], path)
    result = plan_benchmark(ai, [{"id": "case-1", **owner()}, {"id": "case-2", **owner()}], path)
    assert len(ai.calls) == 2
    assert result["jobs"][0] == first["jobs"][0]
    assert len(result["jobs"]) == 2 and not path.with_suffix(".json.tmp").exists()
    with pytest.raises(ValueError):
        plan_benchmark(ai, [{"id": "../bad", **owner()}], path)


def test_environment_overrides_and_isolation(monkeypatch):
    monkeypatch.setenv("LOGO_GEN_OUTPUT_DIR", "elsewhere")
    monkeypatch.setenv("LOGO_GEN_GENERATION_QWEN_STEPS", "7")
    settings = load_settings()
    assert settings["paths"]["output_dir"] == "elsewhere"
    assert settings["generation"]["qwen"]["steps"] == 7
    settings["negative_prompts"]["quality"] = "changed"
    assert load_settings()["negative_prompts"]["quality"] != "changed"
