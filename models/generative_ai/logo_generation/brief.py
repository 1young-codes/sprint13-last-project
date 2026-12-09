"""가게 입력을 엄격한 브리프와 두 모델이 공유하는 생성 지시로 컴파일합니다."""

import json
from pathlib import Path
import re

from ..photo_retouch.interpret import parse_json
from .settings import load_settings, read_toml, save_json


def normalize_owner_input(raw: dict) -> dict:
    if not isinstance(raw, dict):
        raise ValueError("가게 정보는 객체여야 합니다")
    result = {}
    for key in ("store_name", "category", "mood", "note", "logo_type", "colors", "avoid"):
        value = raw.get(key, "")
        if value is None and key not in ("store_name", "category"):
            value = ""
        if not isinstance(value, str):
            raise ValueError(f"{key}는 문자열이어야 합니다")
        result[key] = " ".join(value.split())
    if not result["store_name"] or not result["category"]:
        raise ValueError("store_name과 category가 필요합니다")
    result["logo_type"] = result["logo_type"] or "symbol_only"
    if result["logo_type"] not in {"symbol_only", "symbol_with_text", "wordmark"}:
        raise ValueError("지원하지 않는 logo_type입니다")
    result["mood"] = result["mood"] or "minimal"
    return result


def validate_brief(brief: dict, owner: dict) -> dict:
    fields = {"concept_ko", "motif", "style", "palette", "background_polarity", "include_text",
              "exact_text", "subject_prompt_en", "extra_negative_en"}
    if not isinstance(brief, dict) or set(brief) != fields:
        raise ValueError("브리프 필드가 스키마와 다릅니다")
    for key in ("concept_ko", "style", "subject_prompt_en", "extra_negative_en", "exact_text"):
        if not isinstance(brief[key], str) or (key not in {"extra_negative_en", "exact_text"} and not brief[key].strip()):
            raise ValueError(f"브리프 {key}가 잘못되었습니다")
    for key, maximum in (("motif", 2), ("palette", 4)):
        values = brief[key]
        if (not isinstance(values, list) or not 1 <= len(values) <= maximum
                or any(not isinstance(value, str) or not value.strip() for value in values)):
            raise ValueError(f"브리프 {key}는 1~{maximum}개 문자열이어야 합니다")
    if brief["background_polarity"] not in {"white", "black"}:
        raise ValueError("배경 극성은 white 또는 black이어야 합니다")
    text = owner["logo_type"] != "symbol_only"
    if type(brief["include_text"]) is not bool or brief["include_text"] != text:
        raise ValueError("로고 유형과 include_text가 다릅니다")
    if brief["exact_text"] != (owner["store_name"] if text else ""):
        raise ValueError("상호를 정확히 유지해야 합니다")
    return brief


def interpret_brief(ai, owner_input: dict, *, settings: dict | None = None) -> dict:
    settings = settings or load_settings()
    owner = normalize_owner_input(owner_input)
    prompts = read_toml("prompts.toml")["brief"]
    payload = {"owner_input": owner, "logo_type": settings["logo_types"][owner["logo_type"]],
               "mood": settings["moods"].get(owner["mood"], owner["mood"])}
    answer = ai.ask("logo_brief", [], prompts["system"] + "\n" + prompts["user"] + "\n"
                    + json.dumps(payload, ensure_ascii=False), model=settings["interpret"]["model"])
    return validate_brief(parse_json(answer), owner)


def merge_negatives(*parts: str) -> str:
    seen, tokens = set(), []
    for part in parts:
        for token in part.split(","):
            token = token.strip()
            if token and token.casefold() not in seen:
                seen.add(token.casefold())
                tokens.append(token)
    return ", ".join(tokens)


def compile_negative_prompt(brief: dict, owner_input: dict, settings: dict) -> str:
    base = settings["negative_prompts"]
    # 기본 두 묶음은 LLM 응답이나 사용자 선택에 관계없이 항상 맨 앞에 둡니다.
    if not base["quality"].strip() or not base["logo_domain"].strip():
        raise ValueError("기본 네거티브를 비울 수 없습니다")
    symbol = owner_input.get("logo_type", "symbol_only") == "symbol_only" or not brief["include_text"]
    avoid = owner_input.get("avoid", "")
    return merge_negatives(base["quality"], base["logo_domain"], base["symbol_only"] if symbol else "",
                           brief.get("extra_negative_en", ""), avoid if avoid.isascii() else "")


def compile_positive_prompt(brief: dict, owner_input: dict, settings: dict) -> str:
    polarity = brief["background_polarity"]
    if polarity not in {"white", "black"}:
        raise ValueError("잘못된 배경 극성입니다")
    parts = [brief["subject_prompt_en"]]
    if owner_input.get("logo_type", "symbol_only") == "symbol_only" or not brief["include_text"]:
        parts.append("Pure icon symbol only, strictly no text, no letters, no numbers.")
    else:
        exact = owner_input["store_name"]
        parts.append(f'Include the exact lettering "{exact}" cleanly integrated into the logo with legible typography. '
                     f'Strictly no extra subtitle, tagline, slogan, or additional words beyond "{exact}".')
    background = "white (#FFFFFF)" if polarity == "white" else "black (#000000)"
    parts.append(f"Centered single isolated flat 2D logo mark on a completely flat pure solid {background} "
                 "background, generous even margin on all sides, crisp vector-like edges, no mockup, "
                 "no shadow, no gradient background, no texture.")
    return " ".join(parts)


def case_id(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", value):
        raise ValueError("case id는 영문, 숫자, 밑줄, 하이픈으로 구성해야 합니다")
    return value


def compile_job(case: dict, brief: dict, settings: dict, *, seed: int) -> dict:
    owner = normalize_owner_input(case.get("owner_input", case))
    validate_brief(brief, owner)
    prompt = compile_positive_prompt(brief, owner, settings)
    negative = compile_negative_prompt(brief, owner, settings)
    models = {}
    for name in ("qwen", "qwen_rgba", "moss"):
        parameters = dict(settings["generation"][name])
        if name.startswith("qwen"):
            parameters["true_cfg_scale"] = max(3.5, parameters["true_cfg_scale"])
        models[name] = parameters | {"prompt": prompt, "negative_prompt": negative}
    return {"id": case_id(case["id"]), "group": case.get("group", "single"), "owner_input": owner,
            "brief": brief, "prompt": prompt, "negative_prompt": negative,
            "background_polarity": brief["background_polarity"],
            "canvas_color": "#FFFFFF" if brief["background_polarity"] == "white" else "#000000",
            "seed": seed, "size": settings["generation"]["size"], "models": models}


def plan_benchmark(ai, cases: list[dict], output_file: Path, *, settings: dict | None = None) -> dict:
    settings = settings or load_settings()
    identifiers = [case_id(case["id"]) for case in cases]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("중복된 case id입니다")
    data = json.loads(output_file.read_text(encoding="utf-8")) if output_file.exists() else {"jobs": []}
    done = {job["id"] for job in data["jobs"]}
    for case in cases:
        if case["id"] in done:
            continue
        owner = case.get("owner_input", case)
        brief = interpret_brief(ai, owner, settings=settings)
        data["jobs"].append(compile_job(case, brief, settings, seed=settings["generation"]["seed"]))
        save_json(output_file, data)
    return data
