import json
import logging
import re
from pathlib import Path
from time import monotonic

from openai import APIStatusError, OpenAI, OpenAIError


logger = logging.getLogger(__name__)
PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "store_bios.md"
MAX_BIOS = 3
MAX_BIO_LENGTH = 150  # 인스타그램 소개 칸 길이 제한


def _without_shop(text: str, name: str) -> str:
    """상호와 문장 부호만 덧붙인 후보를 구분한다."""
    compact = re.sub(r"[\s.,!?·|:~]+", "", text)
    shop = re.sub(r"[\s.,!?·|:~]+", "", name)
    if shop:
        compact = re.sub(rf"^{re.escape(shop)}(?:은|는|이|가)?|{re.escape(shop)}$", "", compact)
    return compact


def generate_store_bios(store_name: str, category: str = "", mood: str = "", note: str = "") -> list[str]:
    """가게 이름과 사장님이 적은 정보로 인스타그램 소개글 후보를 최대 세 개 반환합니다. 실패하면 빈 목록입니다."""
    name = store_name.strip()
    if not name:
        return []

    details = {
        key: " ".join(value.split())
        for key, value in (("category", category), ("mood", mood), ("note", note))
        if value.strip()
    }
    if not details:
        if len(name) > MAX_BIO_LENGTH:
            return []
        bio = f"{name}입니다."
        return [bio if len(bio) <= MAX_BIO_LENGTH else name]

    store = {"store_name": " ".join(name.split()), **details}

    try:
        instructions = PROMPT_PATH.read_text(encoding="utf-8")
        with OpenAI(max_retries=0) as client:
            response = None
            started = monotonic()
            try:
                response = client.responses.create(
                    model="gpt-6-luna",
                    instructions=instructions,
                    input=json.dumps(store, ensure_ascii=False),
                    text={
                        "format": {
                            "type": "json_schema",
                            "name": "store_bios",
                            "strict": True,
                            "schema": {
                                "type": "object",
                                "properties": {"bios": {"type": "array", "items": {"type": "string"}}},
                                "required": ["bios"],
                                "additionalProperties": False,
                            },
                        },
                    },
                )
            finally:
                _log_request_metrics(monotonic() - started, getattr(response, "usage", None))
    except APIStatusError as error:
        logger.warning("가게 소개글 요청 실패 (HTTP %s)", error.status_code)
        return []
    except (OpenAIError, OSError, UnicodeError) as error:
        logger.warning("가게 소개글 요청 실패 (%s)", type(error).__name__)
        return []

    if response.status != "completed" or not response.output_text:
        logger.warning("가게 소개글 응답이 완료되지 않았거나 비어 있습니다.")
        return []

    try:
        result = json.loads(response.output_text)
    except (TypeError, ValueError):
        logger.warning("가게 소개글 응답을 JSON으로 읽지 못했습니다.")
        return []

    raw = result.get("bios") if isinstance(result, dict) else None
    if not isinstance(raw, list) or any(not isinstance(item, str) for item in raw):
        logger.warning("가게 소개글 응답에 소개글 목록이 없습니다.")
        return []

    bios: list[str] = []
    draft = _without_shop(note, name)
    for item in raw:
        bio = " ".join(item.split())  # 줄바꿈과 겹친 빈칸을 한 칸으로
        # 150자를 넘으면 인스타그램에 붙여 넣을 수 없다. 자르면 문장이 끊기므로 그 후보는 뺀다
        if not bio or len(bio) > MAX_BIO_LENGTH or bio in bios:
            continue
        if draft and _without_shop(bio, name) == draft:
            continue
        bios.append(bio)
        if len(bios) == MAX_BIOS:
            break
    return bios


def _log_request_metrics(elapsed_seconds: float, usage: object) -> None:
    output_details = getattr(usage, "output_tokens_details", None)
    counters = (
        ("input_tokens", getattr(usage, "input_tokens", None)),
        ("output_tokens", getattr(usage, "output_tokens", None)),
        ("reasoning_tokens", getattr(output_details, "reasoning_tokens", None)),
    )
    metrics = [f"elapsed_ms={elapsed_seconds * 1000:.1f}"]
    metrics.extend(f"{name}={value}" for name, value in counters if type(value) is int)
    logger.info("store_bios_openai %s", " ".join(metrics))
