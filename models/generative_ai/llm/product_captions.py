import json
import os
import re
from pathlib import Path

from openai import OpenAI


CAPTION_PROPERTIES = {
    "product_caption": {"type": "string"},
    "usage_caption": {"type": "string"},
}

DEFAULT_MODEL = "gpt-6-luna"
PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "product_captions.md"
REWRITE_PROMPT_PATH = PROMPT_PATH.with_name("rewrite_product_captions.md")
REWRITE_FIELDS = {
    "product_photo": ("product_caption",),
    "usage_example": ("usage_caption",),
    "both": tuple(CAPTION_PROPERTIES),
}


def generate_product_captions(
    product_name: str,
    unit: str,
    price_krw: int,
    usage_example: str,
    notes: str = "",
    *,
    usage_selections: list[str] | None = None,
    usage_note: str | None = None,
    tone: str = "",
) -> dict[str, str]:
    """판매자가 입력한 상품 정보로 한국어 상품 소개와 활용 원고를 생성합니다."""
    data = _product_data(product_name, unit, price_krw, usage_example, notes, usage_selections, usage_note, tone)
    captions = _request_captions(data, PROMPT_PATH.read_text(encoding="utf-8"), CAPTION_PROPERTIES)
    if "usage_selections" in data:
        _validate_usage_selections(data["usage_selections"], captions["usage_caption"])
    price_line = _format_price_line(unit.strip(), price_krw)
    body = _strip_trailing_price(captions["product_caption"], price_line)
    if not body.strip():
        raise ValueError("product_caption에 비어 있지 않은 문구가 필요합니다.")
    captions["product_caption"] = _append_price(body, price_line)
    return captions


def rewrite_product_captions(
    product_name: str,
    unit: str,
    price_krw: int,
    usage_example: str,
    notes: str = "",
    *,
    target: str,
    revision_request: str = "",
    current_captions: dict[str, str] | None = None,
    usage_selections: list[str] | None = None,
    usage_note: str | None = None,
    tone: str = "",
) -> dict[str, str]:
    """선택한 게시글의 문구만 다시 씁니다.

    current_captions는 product_caption, usage_caption 중 있는 원고만 담습니다.
    잘못된 입력이나 불완전한 모델 응답은 ValueError를 발생시킵니다.
    OpenAI 호출 실패는 SDK의 예외를 그대로 전달합니다.
    """
    if not isinstance(target, str) or target not in REWRITE_FIELDS:
        raise ValueError("target은 product_photo, usage_example, both 중 하나여야 합니다.")
    if not isinstance(revision_request, str):
        raise ValueError("revision_request는 문자열이어야 합니다.")
    if current_captions is not None and (
        not isinstance(current_captions, dict)
        or any(key not in CAPTION_PROPERTIES or not isinstance(value, str)
               for key, value in current_captions.items())
    ):
        raise ValueError("current_captions에는 기존 원고를 문자열로 넣어야 합니다.")

    data = _product_data(product_name, unit, price_krw, usage_example, notes, usage_selections, usage_note, tone)
    price_line = _format_price_line(unit.strip(), price_krw)
    drafts = {key: value.strip() for key, value in (current_captions or {}).items() if value.strip()}
    if "product_caption" in drafts:
        body = _strip_trailing_price(drafts.pop("product_caption"), price_line)
        if body:
            drafts["product_caption"] = body
    data.update(
        target=target,
        revision_request=revision_request.strip(),
        current_captions=drafts,
    )
    properties = {field: CAPTION_PROPERTIES[field] for field in REWRITE_FIELDS[target]}
    instructions = (
        PROMPT_PATH.read_text(encoding="utf-8")
        + "\n\n"
        + REWRITE_PROMPT_PATH.read_text(encoding="utf-8")
    )
    generated = _request_captions(data, instructions, properties)
    captions = {field: generated[field] for field in properties}
    if "usage_caption" in captions:
        selections = data.get("usage_selections")
        if selections is None:
            # Older jobs contain only the combined string. Keep their existing check.
            selections = [item for item in re.split(r"[,，、·]", data["usage_example"]) if item.strip()]
            if not selections:
                raise ValueError("usage_caption에 확정한 활용 예시가 필요합니다.")
        _validate_usage_selections(selections, captions["usage_caption"])
    if "product_caption" in captions:
        body = _strip_trailing_price(captions["product_caption"], price_line)
        if not body.strip():
            raise ValueError("product_caption에 비어 있지 않은 문구가 필요합니다.")
        captions["product_caption"] = _append_price(body, price_line)
    return captions


def _validate_usage_selections(selections: list[str], caption: str) -> None:
    generated_use = "".join(caption.split())
    for selection in selections:
        # Older recommendation labels can join alternatives with a middle dot.
        parts = ["".join(part.split()) for part in selection.split("·") if part.strip()]
        if not parts or any(part not in generated_use for part in parts):
            raise ValueError("usage_caption에 확정한 활용 예시가 필요합니다.")


def _product_data(
    product_name: str,
    unit: str,
    price_krw: int,
    usage_example: str,
    notes: str,
    usage_selections: list[str] | None,
    usage_note: str | None,
    tone: str,
) -> dict:
    for field, value in (
        ("product_name", product_name),
        ("unit", unit),
        ("usage_example", usage_example),
    ):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field}에 비어 있지 않은 문자열이 필요합니다.")
    if isinstance(price_krw, bool) or not isinstance(price_krw, int) or price_krw <= 0:
        raise ValueError("price_krw는 양의 정수여야 합니다.")
    if not isinstance(notes, str):
        raise ValueError("notes는 문자열이어야 합니다.")

    data = {
        "product_name": product_name.strip(),
        "unit": unit.strip(),
        "price_krw": price_krw,
        "usage_example": usage_example.strip(),
        "notes": notes.strip(),
    }
    if not isinstance(tone, str):
        raise ValueError("tone은 문자열이어야 합니다.")
    if tone.strip():
        data["tone"] = tone.strip()
    if usage_selections is not None or usage_note is not None:
        if usage_selections is not None and (
            not isinstance(usage_selections, list)
            or any(not isinstance(item, str) or not item.strip() for item in usage_selections)
        ):
            raise ValueError("usage_selections에는 비어 있지 않은 문자열을 넣어야 합니다.")
        if usage_note is not None and not isinstance(usage_note, str):
            raise ValueError("usage_note는 문자열이어야 합니다.")
        data["usage_selections"] = [item.strip() for item in usage_selections or []]
        data["usage_note"] = (usage_note or "").strip()
        if not data["usage_selections"] and not data["usage_note"]:
            raise ValueError("선택한 활용 예시나 직접 입력한 메모가 필요합니다.")
    return data


def _format_price_line(unit: str, price_krw: int) -> str:
    display_unit = "1kg" if unit == "kg" else unit
    return f"{display_unit}당 {price_krw:,}원"


def _append_price(caption: str, price_line: str) -> str:
    return f"{caption.rstrip()}\n{price_line}"


def _strip_trailing_price(caption: str, price_line: str) -> str:
    while True:
        body, _, last_line = caption.rstrip().rpartition("\n")
        if last_line != price_line:
            return caption
        caption = body.rstrip()


def _request_captions(data: dict, instructions: str, properties: dict) -> dict[str, str]:
    model = os.environ.get("OPENAI_CAPTION_MODEL", "").strip() or DEFAULT_MODEL
    effort = os.environ.get("OPENAI_CAPTION_REASONING_EFFORT", "").strip()
    reasoning_options = {"reasoning": {"effort": effort}} if effort else {}

    # OpenAI SDK reads OPENAI_API_KEY from the environment.
    with OpenAI(max_retries=0) as client:
        response = client.responses.create(
            model=model,
            instructions=instructions,
            input=json.dumps(data, ensure_ascii=False),
            text={
                "format": {
                    "type": "json_schema",
                    "name": "product_captions",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": properties,
                        "required": list(properties),
                        "additionalProperties": False,
                    },
                }
            },
            **reasoning_options,
        )

    if response.status != "completed" or not response.output_text:
        raise ValueError("상품 문구 생성 응답을 완료하지 못했습니다.")

    captions = json.loads(response.output_text)
    if not isinstance(captions, dict):
        raise ValueError("상품 문구 생성 응답은 JSON 객체여야 합니다.")
    for field in properties:
        value = captions.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field}에 비어 있지 않은 문구가 필요합니다.")
    return captions
