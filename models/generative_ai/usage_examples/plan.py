"""원본 사진 → 해석 모델 두 번 → 생성할 장면.

1. 인식: 사진을 보고 객체가 무엇인지 생성 모델이 다시 그릴 수 있을 만큼 자세히 영어로 묘사합니다.
2. 분류와 장면: 그 묘사만 보고 업종을 고르고, 업종별 장면 방향(categories.toml의 example_scene)에 맞는
   활용 예시 후보를 여러 개 냅니다. 첫 번째가 가장 어울리는 것입니다.
   생성 모델도 사진 없이 이 묘사만 보므로, 2번도 사진 없이 묘사만 보게 해서 둘이 같은 정보를 쓰게 합니다.
"""

import json
import re

from PIL import Image

from ..photo_retouch.adjustments import to_array
from ..photo_retouch.interpret import parse_json
from .settings import load_categories, load_settings, read_toml

OPTIONS = 3  # 장면 후보 수
FALLBACK_CATEGORY = "product"


def category_listing(categories: dict) -> str:
    return "\n".join(f"- {key}: {rule['hint']} Scene direction: {rule['example_scene']}"
                     for key, rule in categories.items())


def clean_plan(seen: dict, answer: dict, categories: dict) -> dict:
    """두 답을 합쳐 다듬습니다. 모르는 업종은 상품으로, 빈 후보는 버립니다. 후보가 하나도 없으면 오류."""
    category = answer.get("category") if answer.get("category") in categories else FALLBACK_CATEGORY
    options = []
    for raw in answer.get("options") or []:
        if not isinstance(raw, dict) or not isinstance(raw.get("prompt"), str) or not raw["prompt"].strip():
            continue
        negative = raw.get("negative_prompt", load_settings()["generation"]["negative_prompt"])
        if not isinstance(negative, str):
            raise ValueError("장면의 negative_prompt는 문자열이어야 합니다")
        options.append({"name_ko": str(raw.get("name_ko") or "").strip(), "prompt": raw["prompt"].strip(),
                        "negative_prompt": negative.strip()})
    if not options:
        raise ValueError(f"해석 모델이 장면 후보를 내지 않았습니다: {answer}")
    return {"name_ko": str(seen.get("name_ko") or ""), "state": str(seen.get("state") or ""),
            "description": str(seen.get("description") or ""), "category": category,
            "category_label": categories[category]["label"], "options": options}


class Planner:
    def __init__(self):
        from ..photo_retouch.interpret import Interpreter

        self.ai = Interpreter()  # 보정 기능의 OpenAI 호출을 그대로 쓰고, 모델과 이미지 설정만 이 기능 것으로 바꿉니다
        self.ai.settings = self.ai.settings | load_settings()["interpret"]
        self.prompts = read_toml("prompts.toml")

    def plan(self, photo: Image.Image, usage: str = "", framing: dict | None = None) -> dict:
        """usage: 사장님이 고르거나 직접 입력한 활용 예시(예: "회"). 있으면 첫 번째 후보가 그것을 보여 줍니다.
        framing: 포스터 구도로 생성할 때 framing_hint의 값(orientation, share, bottom, copy)."""
        return self.scene(self.see(photo), usage, framing)

    def see(self, photo: Image.Image) -> dict:
        """1. 인식. 활용 예시를 여러 개 고르면 한 번만 보고 장면마다 같은 묘사를 씁니다."""
        seen = parse_json(self.ai.ask("recognize", [to_array(photo)], self.prompts["recognize"]["text"]))
        if not seen.get("description"):
            raise ValueError(f"해석 모델이 사진을 묘사하지 못했습니다: {seen}")
        return seen

    def scene(self, seen: dict, usage: str = "", framing: dict | None = None) -> dict:
        """2. 분류와 장면."""
        categories = load_categories()
        text = self.prompts["plan"]["text"].format(name_ko=seen.get("name_ko", ""), state=seen.get("state", ""),
                                                   description=seen["description"], options=OPTIONS,
                                                   categories=category_listing(categories))
        if re.search(r"통구이|통째|통으로|\bwhole\s+(?:grilled\s+)?fish\b", usage, flags=re.IGNORECASE):
            text += self.prompts["plan"]["whole_fish_hint"]
        if usage.strip():
            text += self.prompts["plan"]["usage_hint"].format(usage=usage.strip())
        if framing:
            text += self.prompts["plan"]["framing_hint"].format(**framing)
        return clean_plan(seen, parse_json(self.ai.ask("plan", [], text)), categories)

    def check(self, photo: Image.Image, option: dict) -> dict:
        """완성 사진의 명확한 형태 불일치만 검사합니다. 작은 질감 차이는 재생성 사유가 아닙니다."""
        text = self.prompts["check"]["text"].format(prompt=option["prompt"])
        answer = parse_json(self.ai.ask("usage_check", [to_array(photo)], text,
                                       model=self.ai.settings["review_model"], max_completion_tokens=2048))
        defects = answer.get("defects")
        if not isinstance(defects, list) or any(not isinstance(item, str) or not item.strip() for item in defects):
            raise ValueError("활용 사진 검사 결과의 defects는 문자열 목록이어야 합니다")
        return {"matches": not defects, "defects": defects}

    def revise(self, option: dict, defects: list[str]) -> dict:
        """실제로 확인된 실패를 반영하되 요청한 요리와 부위는 유지합니다."""
        text = self.prompts["revise"]["text"].format(
            option=json.dumps(option, ensure_ascii=False), defects=json.dumps(defects, ensure_ascii=False))
        answer = parse_json(self.ai.ask("usage_revise", [], text,
                                       model=self.ai.settings["review_model"], max_completion_tokens=2048))
        if not isinstance(answer.get("negative_prompt"), str):
            raise ValueError("수정한 장면의 negative_prompt는 문자열이어야 합니다")
        return clean_plan({}, {"options": [answer]}, load_categories())["options"][0]
