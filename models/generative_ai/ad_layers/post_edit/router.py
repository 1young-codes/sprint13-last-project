"""사장님의 자연어 수정 요청을 수정 분기로 보내는 라우터입니다.

1. 언어모델이 요청을 한 가지씩 바꾸는 조각으로 나눕니다("배경은 바다로, 제목은 크게" → 두 조각).
   조각마다 무엇의 어떤 속성을 바꾸는지 표준 표현으로 다시 쓴 검색용 문장도 받습니다("측면 샷" → 촬영 각도).
2. 조각마다 branches.toml의 설명서와 예시 요청문에서 가까운 분기 3개를 찾습니다.
   사장님 말과 다시 쓴 문장 각각의 임베딩 검색, BM25(형태소 단위) 순위를 RRF로 합칩니다.
3. 언어모델이 광고 그림을 보고 후보 중 하나를 고르고 인자를 채웁니다. 모호하면 고르지 않고 되물을 질문을 냅니다.

실행은 하지 않습니다. 돌려준 계획을 사장님이 확인한 뒤 분기별 실행기가 고칩니다.
"""

import hashlib
import json
import math
import tomllib
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path

import numpy as np
from PIL import Image

from ..creative_brief import ask_stage
from ..layers import load_layout, load_settings, to_float

PACKAGE_DIR = Path(__file__).resolve().parent
EMBED_MODEL = "text-embedding-3-small"
TOP_K = 3
RRF_K = 60
TOKEN_TAGS = ("NN", "VV", "VA", "XR", "SL", "SN")  # 명사, 동사·형용사 어간, 어근, 외국어, 숫자

SPLIT = """Split the shop owner's Korean edit request for a finished ad poster into atomic edits.
Each part changes one thing (one photo aspect or one text aspect). Keep text in the owner's own Korean words.
Do not add edits the owner did not ask for. A single edit stays one part.
For each part also write query: one plain Korean sentence that names what is changed (사진 or 글자),
which attribute changes (for example 촬영 각도, 배경, 구도, 제품 모양, 소품, 그림자, 조명, 질감, 색감, 문구 내용,
글자 추가·삭제, 폰트, 글자 크기, 글자 위치, 줄바꿈·정렬, 글자 색, 부분 강조색) and how.
Return JSON {"parts": [{"text": "...", "query": "..."}]}."""

SELECT = """You route a shop owner's edit requests for the finished Korean ad poster in the image.
For each part, choose exactly one branch from that part's candidates and fill every argument of that branch.
Respect each argument's choices when given. Read colors as #RRGGBB. Use the current texts to resolve which role
the owner means ("제목" is headline, "가격" is price, "상품명" is product_name).
If a part is vague about which kind of change it wants (for example "더 예쁘게", "고급스럽게") or two candidates
fit equally well, do not guess: put it in clarify with one short Korean question and the 2-3 candidate keys worth
offering, best first. Do not ask back only because a named object, word or color is not in this poster: route the
kind of change and fill the arguments from the owner's words. The editor reports anything it cannot find.
summary is one plain Korean sentence telling the owner what will change.
Return JSON {"steps": [{"part": index, "branch": key, "arguments": {...}, "summary": "..."}],
"clarify": [{"part": index, "question": "...", "choices": [key, ...]}]}."""


@cache
def load_branches() -> dict:
    with open(PACKAGE_DIR / "branches.toml", "rb") as file:
        return {branch["key"]: branch for branch in tomllib.load(file)["branches"]}


@cache
def documents() -> tuple[tuple[str, str], ...]:
    """검색 문서 (분기, 글). 분기마다 설명서 한 개와 예시 요청문들입니다."""
    return tuple((key, text) for key, branch in load_branches().items()
                 for text in (f"{branch['label']}: {branch['guide']}", *branch["examples"]))


@cache
def kiwi():
    from kiwipiepy import Kiwi

    return Kiwi()


def tokens(text: str) -> list[str]:
    """조사·어미를 뗀 형태소. '글씨를 키워줘'와 '글씨 키우기'가 같은 낱말(글씨, 키우)로 만납니다."""
    return [token.form for token in kiwi().tokenize(text) if token.tag.startswith(TOKEN_TAGS)]


def bm25_ranking(query: str, texts: list[str], k1: float = 1.5, b: float = 0.75) -> list[int]:
    """BM25 점수가 0보다 큰 문서 번호를 높은 순으로."""
    docs = [Counter(tokens(text)) for text in texts]
    lengths = [sum(doc.values()) for doc in docs]
    average = sum(lengths) / len(docs)
    frequency = Counter(term for doc in docs for term in doc)
    idf = {term: math.log(1 + (len(docs) - n + 0.5) / (n + 0.5)) for term, n in frequency.items()}
    scores = [sum(idf[term] * doc[term] * (k1 + 1) / (doc[term] + k1 * (1 - b + b * length / average))
                  for term in set(tokens(query)) if term in doc)
              for doc, length in zip(docs, lengths)]
    return sorted((i for i, score in enumerate(scores) if score > 0), key=lambda i: -scores[i])


def openai_embedder(client):
    def embed(texts: list[str]) -> np.ndarray:
        response = client.embeddings.create(model=EMBED_MODEL, input=texts)
        return np.array([item.embedding for item in response.data], np.float32)
    return embed


def unit(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


class Retriever:
    """분기 문서를 임베딩해 두고, 요청마다 하이브리드 검색으로 분기 후보를 돌려줍니다.

    cache를 주면 문서 임베딩을 그 폴더에 저장해 다음 실행에서 다시 부르지 않습니다(문서가 바뀌면 새로 만듦).
    """

    def __init__(self, embed, cache: Path | None = None):
        self.embed = embed
        self.texts = [text for _, text in documents()]
        digest = hashlib.sha256(json.dumps([EMBED_MODEL, self.texts], ensure_ascii=False).encode()).hexdigest()[:16]
        path = cache / f"branches_{digest}.npy" if cache else None
        if path and path.is_file():
            self.vectors = np.load(path)
        else:
            self.vectors = unit(embed(self.texts))
            if path:
                path.parent.mkdir(parents=True, exist_ok=True)
                np.save(path, self.vectors)

    def search(self, *queries: str, k: int = TOP_K) -> list[str]:
        """사장님 말과 언어모델이 다시 쓴 질의를 같이 찾아, 질의마다 임베딩·BM25 순위를 모두 RRF로 합칩니다."""
        queries = [query for query in queries if query]
        rankings = []
        for vector in unit(self.embed(queries)):
            scores = self.vectors @ vector
            rankings.append([int(i) for i in np.argsort(-scores, kind="stable") if scores[i] > 0])
        rankings += [bm25_ranking(query, self.texts) for query in queries]
        fused = defaultdict(float)
        for ranking in rankings:
            for rank, index in enumerate(ranking):
                fused[int(index)] += 1 / (RRF_K + rank + 1)
        branches = []
        for index in sorted(fused, key=lambda i: -fused[i]):  # 분기 점수 = 그 분기에서 가장 가까운 문서
            key = documents()[index][0]
            if key not in branches:
                branches.append(key)
                if len(branches) == k:
                    break
        for key in load_branches():  # 일치하는 문서가 k개 미만이어도 후보 수를 채운다
            if len(branches) == k:
                break
            if key not in branches:
                branches.append(key)
        return branches


def text_roles(layout: dict) -> dict:
    return {text["role"]: text["text"] for text in layout.get("texts", [])}


def dynamic_choices(layout: dict) -> dict:
    roles = list(text_roles(layout))
    return {"viewpoints": {name: view["label"] for name, view in load_settings()["post_edit"]["viewpoints"].items()},
            "tones": {key: tone["label"] for key, tone in load_settings()["type"]["tones"].items()},
            "roles": roles,
            "roles_or_all": [*roles, "all"]}


def branch_card(key: str, dynamic: dict) -> dict:
    branch = load_branches()[key]
    choices = {name: dynamic[value] if isinstance(value, str) else value
               for name, value in branch.get("choices", {}).items()}
    return {"key": key, "label": branch["label"], "guide": branch["guide"],
            "arguments": branch["arguments"], "choices": choices}


NUMBER_ARGUMENTS = {"zoom", "strength", "scale", "brightness", "warmth", "saturation", "contrast"}


def numbers(arguments):
    """언어모델이 배율을 "1.2"처럼 글자로 줄 때가 있어 실행기가 "크기 배율을 알 수 없어요"로 멈췄습니다(12/7 향초
    가격 크기). 숫자 인자의 숫자 모양 글자는 숫자로 바꿉니다. 넣을 문구 "2024" 같은 글자 인자는 그대로 둡니다."""
    if not isinstance(arguments, dict):
        return arguments
    fixed = {}
    for name, value in arguments.items():
        if name in NUMBER_ARGUMENTS and isinstance(value, str):
            try:
                number = float(value.strip())
            except ValueError:
                number = None
            if number is not None and math.isfinite(number):
                value = int(number) if number.is_integer() and "." not in value else number
        fixed[name] = value
    return fixed


def valid_arguments(card: dict, arguments) -> bool:
    if not isinstance(arguments, dict) or arguments.keys() != card["arguments"].keys():
        return False
    return all(arguments[name] in allowed for name, allowed in card["choices"].items())


def split_request(ai, request: str) -> list[dict]:
    """[{"text": 사장님 말, "query": 검색용으로 다시 쓴 문장}]. 답이 깨지면 요청 전체를 한 조각으로 씁니다."""
    parts = ask_stage(ai, "post_edit_split", SPLIT, {"request": request}).get("parts")
    parts = [{"text": part["text"].strip(), "query": str(part.get("query") or "").strip()}
             for part in parts if isinstance(part, dict) and isinstance(part.get("text"), str) and part["text"].strip()
             ] if isinstance(parts, list) else []
    return parts or [{"text": request, "query": ""}]


def plan_parts(ai, retriever: Retriever, folder: Path, parts: list[dict]) -> dict:
    """조각마다 분기를 고릅니다. 조각에 branches가 있으면 검색 대신 그 분기들만 후보로 씁니다(되물은 답).

    parts: [{"text": 사장님 말, "query": 다시 쓴 문장(없어도 됨), "branches": [분기](없어도 됨)}]
    돌려주는 값: {"steps": [실행 순서대로 {part, branch, label, layer, arguments, summary}],
                 "clarify": [{part, question, choices: [{branch, label}]}]}
    """
    layout = load_layout(folder)
    dynamic = dynamic_choices(layout)
    candidates = [part.get("branches") or retriever.search(part["text"], part.get("query", "")) for part in parts]
    texts = [part["text"] for part in parts]
    for i, text in enumerate(texts):
        if ("branches" not in parts[i] and any(w in text for w in ("글자", "글씨", "제목", "텍스트", "레터링", "타이포"))
                and any(w in text for w in ("광고처럼", "광고 포스터", "상업", "레터링", "입체", "질감", "새로 그", "타이포", "외곽선", "음영"))):
            candidates[i] = ["text_lettering"]
    cards = [[branch_card(key, dynamic) for key in keys] for keys in candidates]
    with Image.open(folder / "ad.png") as poster:
        image = to_float(poster.convert("RGB"))
    answer = ask_stage(ai, "post_edit_select", SELECT,
                       {"texts": text_roles(layout),
                        "parts": [{"index": i, "request": text, "candidates": part_cards}
                                  for i, (text, part_cards) in enumerate(zip(texts, cards))]},
                       [image])
    order = list(load_branches())
    steps, clarify, done = [], [], set()
    for step in answer.get("steps") or []:
        i = step.get("part") if isinstance(step, dict) else None
        if type(i) is not int or not 0 <= i < len(texts) or i in done:
            continue
        step["arguments"] = numbers(step.get("arguments"))
        card = next((card for card in cards[i] if card["key"] == step.get("branch")), None)
        if card is None or not valid_arguments(card, step.get("arguments")):
            continue  # 깨진 답은 아래에서 되묻기로 돌립니다
        done.add(i)
        branch = load_branches()[card["key"]]
        steps.append({"part": texts[i], "branch": card["key"], "label": card["label"], "layer": branch["layer"],
                      "arguments": step["arguments"], "summary": str(step.get("summary") or card["label"])})
    asked = {item.get("part"): item for item in answer.get("clarify") or [] if isinstance(item, dict)}
    for i, text in enumerate(texts):
        if i in done:
            continue
        item = asked.get(i) or {}
        keys = [key for key in item.get("choices") or [] if key in candidates[i]] or candidates[i]
        question = item.get("question") if isinstance(item.get("question"), str) else ""
        clarify.append({"part": text, "question": question or f"'{text}'에서 무엇을 바꿀까요?",
                        "choices": [{"branch": key, "label": load_branches()[key]["label"]} for key in keys]})
    steps.sort(key=lambda step: order.index(step["branch"]))
    return {"steps": steps, "clarify": clarify}


def plan(ai, retriever: Retriever, folder: Path, request: str) -> dict:
    return {"request": request} | plan_parts(ai, retriever, folder, split_request(ai, request))
