import json
import logging
import os
import re
from pathlib import Path

from openai import OpenAI, OpenAIError


CAPTION_PROPERTIES = {
    "product_caption": {"type": "string"},
    "usage_caption": {"type": "string"},
}

DEFAULT_MODEL = "gpt-6.1-terra"
PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "product_captions.md"
REWRITE_PROMPT_PATH = PROMPT_PATH.with_name("rewrite_product_captions.md")
REWRITE_FIELDS = {
    "product_photo": ("product_caption",),
    "usage_example": ("usage_caption",),
    "both": tuple(CAPTION_PROPERTIES),
}


class CaptionLengthError(ValueError):
    """상품 소개 분량을 맞추기 위한 재시도까지 끝났다."""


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
    return _write_captions(data, CAPTION_PROPERTIES)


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
    return _write_captions(data, properties)


def _style(data: dict) -> str:
    # 길이만 고칠 때는 저장한 말투를 유지한다.
    for key in ("revision_request", "tone", "notes"):
        preference = data.get(key, "")
        if key == "notes" and not re.search("말투|문체|톤|쓰|써|작성|표현|친근하게|밝게|차분하게|간결하게", preference):
            continue
        for pattern, style in (
            ("신뢰|믿음직|차분|정중", "trust"),
            ("단골|친근|다정|따뜻한 말투|따뜻하게|친밀|친숙", "regular"),
            ("밝[은게고]|활기|경쾌|발랄|신나게", "bright"),
            ("담백|간결|간단한 말투", "plain"),
        ):
            if re.search(pattern, preference):
                return style
        if preference and (key == "tone" or re.search("말투|문체|톤으로", preference)):
            return "default"
    return "default"


def _short_requested(data: dict) -> bool:
    for key in ("revision_request", "tone", "notes"):
        text = data.get(key, "")
        if re.search(r"길게|자세히|늘려|짧게\s*(?:말고|하지\s*마)|(?:[89]|\d{2,})\s*문장", text):
            return False
        if re.search(r"짧게|짧은\s*(?:글|문구|소개|게시글)|줄여|요약|간략하게|"
                     r"(?<!\d)(?:[1-7]|한|두|세|네|다섯|여섯|일곱)\s*(?:문장|줄)(?!\s*(?:이상|씩|포장|판매|구매|단위))|"
                     r"\d+\s*(?:자|글자)\s*(?:이내|이하|미만|로|만)", text):
            return True
    return False


def _has_four_paragraphs(body: str) -> bool:
    paragraphs = re.split(r"\n\s*\n", body.strip())
    # 연속 문장 부호와 소수점은 별도의 문장으로 세지 않는다.
    return len(paragraphs) == 4 and all(
        len(re.findall(r"[가-힣A-Za-z0-9][^.!?。！？]*[.!?。！？]+(?!\d)", p)) >= 2
        for p in paragraphs
    )


def _write_captions(data: dict, properties: dict) -> dict[str, str]:
    parts = [
        PROMPT_PATH.read_text(encoding="utf-8"),
        PROMPT_PATH.with_name(f"caption_{_style(data)}.md").read_text(encoding="utf-8"),
    ]
    if "target" in data:
        parts.append(REWRITE_PROMPT_PATH.read_text(encoding="utf-8"))
    long_form = "product_caption" in properties and not _short_requested(data)
    if "product_caption" in properties and not long_form:
        parts.append("이번 상품 소개는 명시적인 단문 요청이 있으므로 4문단과 8문장 규칙을 해제하고 요청한 분량을 지킨다.")
    instructions = "\n\n".join(parts)
    # 가격과 판매 단위는 마지막 한 줄에서만 쓴다. 모델이 본문에 중복해서 넣지 않게 한다.
    price = _format_price_line(data["unit"], data["price_krw"])
    data = {k: v for k, v in data.items() if k not in ("unit", "price_krw")}
    draft = _request_captions(data, instructions, properties)
    if "product_caption" in draft:
        draft["product_caption"] = _strip_trailing_price(draft["product_caption"], price)
    review = ""
    try:
        review = PROMPT_PATH.with_name("caption_review.md").read_text(encoding="utf-8")
        edited = _request_captions({**data, "draft": draft}, instructions + "\n\n" + review, properties)
        if "product_caption" in edited:
            edited["product_caption"] = _strip_trailing_price(edited["product_caption"], price)
    except (OpenAIError, OSError, ValueError):
        logging.getLogger(__name__).warning("게시글 검수 실패, 원래 문구를 확인합니다.")
        edited = {}
    for key in properties:
        if key == "product_caption" and long_form and not _has_four_paragraphs(edited.get(key, "")):
            edited.pop(key, None)
        if key in edited and _keeps_details(draft[key], edited[key], data["product_name"]):
            try:
                _check_body(key, edited[key], data)
            except ValueError:
                logging.getLogger(__name__).warning("검수한 %s에서 필수 정보가 누락됐습니다.", key)
            else:
                draft[key] = edited[key]
                continue
        _check_body(key, draft[key], data)
    if long_form and not _has_four_paragraphs(draft["product_caption"]):
        retry = _request_captions(
            {**data, "draft": draft},
            instructions + "\n\n" + review + "\n상품 소개 분량 미달. 빈 줄로 구분한 4문단, 각 2문장 이상으로 다시 쓴다.",
            {"product_caption": CAPTION_PROPERTIES["product_caption"]},
        )
        body = _strip_trailing_price(retry["product_caption"], price)
        if not _has_four_paragraphs(body) or not _keeps_details(draft["product_caption"], body, data["product_name"]):
            raise CaptionLengthError("product_caption에 상품 정보를 유지한 4문단, 최소 8문장이 필요합니다.")
        draft["product_caption"] = body
    if "product_caption" in draft:
        draft["product_caption"] = _append_price(draft["product_caption"], price)
    return {key: draft[key] for key in properties}


def _keeps_details(before: str, after: str, name: str) -> bool:
    # 검수하면서 조리 시간·수량을 바꾸거나 품목명만 남기지 않게 한다.
    numbers = r"\d+(?:[.,]\d+)*(?:\s*(?:초|분|시간|일|개|원|kg|g|ml|도))?"
    if re.findall(numbers, before) != re.findall(numbers, after):
        return False
    if name in before and name not in after:
        return False
    slogans = ("오늘의 주인공", "식탁을 풍성하게", "특별한 순간", "완벽한 선택", "취향에 맞게 즐겨 보세요")
    if any(phrase in after and phrase not in before for phrase in slogans):
        return False
    return not re.fullmatch(re.escape(name) + r"(?:입니다|이에요|예요)?[.!\s]*", after.strip())


def _check_body(key: str, body: str, data: dict) -> None:
    if not body.strip():
        raise ValueError(f"{key}에 비어 있지 않은 문구가 필요합니다.")
    if key == "usage_caption":
        selections = data.get("usage_selections")
        if selections is None and "target" in data:
            selections = [item for item in re.split(r"[,，、·]", data["usage_example"]) if item.strip()]
            if not selections:
                raise ValueError("usage_caption에 확정한 활용 예시가 필요합니다.")
        _validate_usage_selections(selections or [], body)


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
