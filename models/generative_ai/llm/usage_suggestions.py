import json
import logging
import re
import unicodedata
from pathlib import Path
from time import monotonic
from typing import TypedDict

from openai import APIStatusError, OpenAI, OpenAIError


logger = logging.getLogger(__name__)
PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "usage_suggestions.md"
MAX_SUGGESTIONS = 3


class UsageSuggestion(TypedDict):
    name: str
    reason: str


def _usage_key(text: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFC", text)).casefold()


def generate_usage_suggestions(product_name: str) -> list[str]:
    """품목명에 어울리는 한국어 활용 예시를 최대 세 개 반환합니다."""
    return [suggestion["name"] for suggestion in generate_usage_suggestions_with_reasons(product_name)]


def generate_usage_suggestions_with_reasons(product_name: str) -> list[UsageSuggestion]:
    """품목명에 어울리는 활용 예시와 짧은 추천 이유를 최대 세 개 반환합니다."""
    product_name = product_name.strip()
    if not product_name:
        return []

    try:
        instructions = PROMPT_PATH.read_text(encoding="utf-8")
        with OpenAI(max_retries=0) as client:
            response = None
            started = monotonic()
            try:
                response = client.responses.create(
                    model="gpt-5-mini",
                    instructions=instructions,
                    input=json.dumps({"product_name": product_name}, ensure_ascii=False),
                    text={
                        "format": {
                            "type": "json_schema",
                            "name": "usage_suggestions",
                            "strict": True,
                            "schema": {
                                "type": "object",
                                "properties": {
                                    "suggestions": {
                                        "type": "array",
                                        "items": {
                                            "type": "object",
                                            "properties": {
                                                "name": {"type": "string"},
                                                "reason": {"type": "string"},
                                            },
                                            "required": ["name", "reason"],
                                            "additionalProperties": False,
                                        },
                                    },
                                },
                                "required": ["suggestions"],
                                "additionalProperties": False,
                            },
                        },
                    },
                )
            finally:
                _log_request_metrics(monotonic() - started, getattr(response, "usage", None))
    except APIStatusError as error:
        logger.warning("활용 예시 추천 요청 실패 (HTTP %s)", error.status_code)
        return []
    except (OpenAIError, OSError, UnicodeError) as error:
        logger.warning("활용 예시 추천 요청 실패 (%s)", type(error).__name__)
        return []

    if response.status != "completed" or not response.output_text:
        logger.warning("활용 예시 추천 응답이 완료되지 않았거나 비어 있습니다.")
        return []

    try:
        result = json.loads(response.output_text)
    except (TypeError, ValueError):
        logger.warning("활용 예시 추천 응답을 JSON으로 읽지 못했습니다.")
        return []

    raw = result.get("suggestions") if isinstance(result, dict) else None
    if not isinstance(raw, list) or any(
        not isinstance(item, dict) or not isinstance(item.get("name"), str) for item in raw
    ):
        logger.warning("활용 예시 추천 응답에 이름이 있는 후보 목록이 없습니다.")
        return []

    suggestions: dict[str, UsageSuggestion] = {}
    for item in raw:
        name = " ".join(item["name"].split())
        key = _usage_key(name)
        if not key or key in suggestions:
            continue
        reason = item.get("reason")
        suggestions[key] = {"name": name, "reason": " ".join(reason.split()) if isinstance(reason, str) else ""}
        if len(suggestions) == MAX_SUGGESTIONS:
            break
    return list(suggestions.values())


def _log_request_metrics(elapsed_seconds: float, usage: object) -> None:
    output_details = getattr(usage, "output_tokens_details", None)
    counters = (
        ("input_tokens", getattr(usage, "input_tokens", None)),
        ("output_tokens", getattr(usage, "output_tokens", None)),
        ("reasoning_tokens", getattr(output_details, "reasoning_tokens", None)),
    )
    metrics = [f"elapsed_ms={elapsed_seconds * 1000:.1f}"]
    metrics.extend(f"{name}={value}" for name, value in counters if type(value) is int)
    logger.info("usage_suggestions_openai %s", " ".join(metrics))
