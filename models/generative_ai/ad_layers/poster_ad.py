"""언어모델이 디자인 콘셉트를 짜고, Qwen-Image 2.1이 제품 사진을 보고 글자까지 포스터를 한 번에 그립니다.

    python -m models.generative_ai.ad_layers.poster_ad items.json 사진폴더 출력폴더

상품마다 출력폴더/NN_이름/ 아래에 plan.json(기획과 콘셉트)과 c1/, c2/ ...(ad.png, poster.json)을 만듭니다.
이미 있는 기획과 포스터는 다시 만들지 않습니다.

장면·글자·제품을 따로 만들어 이어 붙이면 단계마다 디자인이 깎여 "사진 위에 글자만 얹은" 결과가 됐습니다(12/7 케이크).
그래서 한 번에 그리고, 그려진 한글만 언어모델이 읽어 확인합니다. 틀리면 시드를 바꿔 다시 그립니다.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from PIL import Image, ImageOps

from .layers import load_settings, to_float


DRAWN = ("layout", "lettering", "palette", "backdrop", "accents")


def squeeze(text: str) -> str:
    return "".join(text.split())


def poster_texts(fields: dict, headline: str) -> list[str]:
    return [headline, fields["product_name"], f"{fields['price_krw']:,}원"]


def plan_concepts(ai, photo: Image.Image, fields: dict, brief: dict, rule: dict) -> list[dict]:
    from ..photo_retouch.interpret import parse_json
    from .creative_brief import MODEL

    texts = poster_texts(fields, brief["headline"])
    request = rule["concept_prompt"].format(product=fields["product_name"], message=brief["message"], count=rule["concepts"],
                                            texts=", ".join(f'"{text}"' for text in texts))
    concepts = parse_json(ai.ask("poster_concepts", [to_float(photo)], request, model=MODEL)).get("concepts") or []
    for concept in concepts:  # 줄을 나누다 제목 글자를 바꾼 콘셉트는 한 줄 제목으로 되돌립니다
        if squeeze("".join(concept.get("headline_lines") or [])) != squeeze(brief["headline"]):
            concept["headline_lines"] = [brief["headline"]]
    if not concepts:
        raise ValueError("디자인 콘셉트를 받지 못했습니다")
    return concepts[:rule["concepts"]]


def draw_request(concept: dict, texts: list[str], rule: dict) -> str:
    return rule["draw_prompt"].format(
        # 이름과 한 줄 요약은 뺍니다: 그림 모델이 포스터에 글자로 그렸습니다
        concept=json.dumps({key: concept[key] for key in DRAWN if key in concept}, ensure_ascii=False, indent=1),
        headline=texts[0],
        lines=" / ".join(concept["headline_lines"]), others=" and ".join(f'"{text}"' for text in texts[1:]))


def wrong_lettering(ai, poster: Image.Image, texts: list[str], rule: dict) -> str | None:
    """그려진 글자가 정해진 문구와 다르면 읽힌 글자를 돌려줍니다. 맞으면 None."""
    from ..photo_retouch.interpret import parse_json

    seen = parse_json(ai.ask("poster_lettering", [to_float(poster)], rule["check_prompt"],
                             model=rule["check_model"])).get("lettering") or []
    # ponytail: 글자 구성만 비교합니다(읽는 순서는 배치마다 달라 믿을 수 없음). 글자 순서만 뒤바뀐 오타는 못 잡습니다.
    return None if Counter(squeeze("".join(seen))) == Counter(squeeze("".join(texts))) else " / ".join(seen)


def make_poster(model, ai, photo: Image.Image, concept: dict, texts: list[str], size: tuple[int, int], settings: dict,
                folder: Path) -> bool:
    rule, generation = settings["poster"], settings["generation"]
    prompt, misreads = draw_request(concept, texts, rule), []
    for attempt in range(rule["tries"]):
        poster = model.edit(photo, prompt, generation["seed"] + attempt, generation["steps"], size=size).resize(size)
        wrong = wrong_lettering(ai, poster, texts, rule)
        if wrong is None:
            break
        misreads.append(wrong)
    # 끝까지 틀리면 마지막 장을 그대로 남기고 기록합니다 (검토는 사람이 합니다)
    folder.mkdir(parents=True, exist_ok=True)
    poster.save(folder / "ad.png")
    (folder / "poster.json").write_text(json.dumps(
        {"concept": concept, "texts": texts, "prompt": prompt, "seed": generation["seed"] + attempt,
         "steps": generation["steps"], "text_ok": wrong is None, "misreads": misreads}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    return wrong is None


def main() -> None:
    from ..fast_image_generation.qwen_image_model import QwenImageModel
    from ..photo_retouch.interpret import Interpreter
    from .creative_brief import plan_copy
    from .scene_ad import TracedAI

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("items", type=Path, help="파일명, 장면 한 줄, 상품 정보를 담은 JSON (scene_ad와 같은 형식)")
    parser.add_argument("photos", type=Path, help="제품 사진 폴더")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    settings = load_settings()
    size = (settings["canvas"]["width"], settings["canvas"]["height"])
    ai = TracedAI(Interpreter())

    works = []  # 기획을 먼저 모두 끝내고 모델을 올립니다
    for index, item in enumerate(json.loads(args.items.read_text(encoding="utf-8")), 1):
        folder = args.output / f"{index:02d}_{Path(item['file']).stem}"
        folder.mkdir(parents=True, exist_ok=True)
        ai.path = folder / "trace.jsonl"
        with Image.open(args.photos / item["file"]) as source:
            photo = ImageOps.exif_transpose(source).convert("RGB")
        if not (folder / "plan.json").is_file():
            try:
                brief = plan_copy(ai, photo, item["fields"], item.get("idea", ""))
                plan = {"brief": brief, "concepts": plan_concepts(ai, photo, item["fields"], brief, settings["poster"])}
            except ValueError as error:  # 한 상품이 실패해도 나머지 상품은 만듭니다
                print(f"실패 {folder.name}: {error}", flush=True)
                continue
            (folder / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
        works.append((folder, photo, item["fields"], json.loads((folder / "plan.json").read_text(encoding="utf-8"))))

    model = QwenImageModel()
    model.use_lora(None, 0)
    for folder, photo, fields, plan in works:
        ai.path = folder / "trace.jsonl"
        for number, concept in enumerate(plan["concepts"], 1):
            if (folder / f"c{number}" / "ad.png").is_file():
                continue
            ok = make_poster(model, ai, photo, concept, poster_texts(fields, plan["brief"]["headline"]), size, settings,
                             folder / f"c{number}")
            print(folder / f"c{number}" / "ad.png", "" if ok else "(글자 확인 실패)", flush=True)


if __name__ == "__main__":
    main()
