"""두 주제씩 순환하며 자동 판정을 보기 전에 남긴 포스터 검수 기록을 대조합니다.

각 상품 폴더의 blind.png는 검수할 한 장입니다. record_review에는 그림을 본 사람의 판단과
관찰 근거를 넘깁니다. compare_review는 그 뒤에만 자동 판정과 배포 파일을 열어 대조합니다.
"""

from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import random

from PIL import Image, ImageChops, ImageOps


def shuffled_pairs(themes: dict[str, str], seed=None, *, previous=()):
    """사진별 주제에서 한 바퀴의 순서를 정합니다. 마지막 쌍까지 서로 다른 주제를 남깁니다."""
    if not themes or len(themes) % 2:
        raise ValueError("한 회차에 두 장씩, 짝수 장의 서로 다른 사진이 필요합니다")
    rng = random.Random(seed)
    pending = sorted(themes)
    covered = set()
    pairs = []
    while pending:
        counts = Counter(themes[key] for key in pending)
        if max(counts.values()) > len(pending) // 2:
            raise ValueError("다른 주제와 짝지을 사진이 부족합니다")
        # 남은 사진의 절반을 차지하는 주제는 이번 쌍에서 반드시 한 장 써야 합니다.
        required = {theme for theme in counts if counts[theme] == len(pending) // 2}
        choices = [(a, b) for a, b in combinations(pending, 2)
                   if themes[a] != themes[b] and required <= {themes[a], themes[b]}]
        if not pairs and previous:
            choices = [pair for pair in choices if set(previous).isdisjoint(pair)] or choices
        # 한 바퀴의 초반에는 아직 만나지 않은 주제를 우선하되, 같은 우선순위 안에서는 무작위입니다.
        fresh = [len({themes[a], themes[b]} - covered) for a, b in choices]
        priority = max(fresh)
        pair = list(rng.choice([pair for pair, count in zip(choices, fresh) if count == priority]))
        covered.update(themes[key] for key in pair)
        rng.shuffle(pair)
        for key in pair:
            pending.remove(key)
        pairs.append(tuple(pair))
    return pairs


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _blind_files(folder):
    return {p.parent.name: p for p in folder.glob("*/blind.png")}


def _source_evidence(files, sources):
    if set(sources) != set(files):
        raise ValueError("검수하는 두 상품의 원본 경로가 필요합니다")
    evidence = {}
    for key, path in files.items():
        with Image.open(sources[key]) as photo:
            rgb = ImageOps.exif_transpose(photo).convert("RGB")
            digest = sha256(rgb.tobytes()).hexdigest()
        fields = _json(path.parent / "plan.json").get("fields")
        if (not isinstance(fields, dict) or not isinstance(fields.get("product_name"), str)
                or not fields["product_name"].strip() or type(fields.get("price_krw")) is not int):
            raise ValueError("생성 전 요청의 상품명과 가격이 필요합니다")
        evidence[key] = {"photo": digest, "product_name": fields["product_name"], "price_krw": fields["price_krw"]}
    if len({data["photo"] for data in evidence.values()}) != len(files):
        raise ValueError("중복 원본을 두 상품으로 검수할 수 없습니다")
    return evidence


def _verify_inputs(result, expected, visible):
    """모델에 보낸 원고와 실제로 읽은 문구를 원본 사진과 판매자 요청에 연결합니다."""
    errors = []
    texts = result.get("texts")
    valid = isinstance(texts, list) and len(texts) == 3 and all(isinstance(v, str) for v in texts)
    if expected:
        if result.get("input_photo_rgb_sha256") != expected["photo"]:
            errors.append("검수 원본과 생성에 사용한 사진이 다름")
        if not valid or texts[1:] != [expected["product_name"], f"{expected['price_krw']:,}원"]:
            errors.append("판매자 요청과 출력의 상품명 또는 가격이 다름")
    if visible:
        for index, role in enumerate(("제목", "상품명", "가격")):
            if not valid or "".join(visible[index].split()) != "".join(texts[index].split()):
                errors.append(f"직접 읽은 {role}과 출력 원고가 다름")
    return errors


def record_review(folder: Path, decisions: dict[str, str], observation: str, *, sources=None, transcribed=None):
    """결과를 바꾸거나 이미 작성한 판정을 실수로 덮어쓰지 않도록 검수 이미지와 연결합니다."""
    files = _blind_files(folder)
    if len(files) != 2 or files.keys() != decisions.keys():
        raise ValueError("서로 다른 두 상품의 사진과 직접 판정이 모두 필요합니다")
    if not observation.strip() or not all(d in ("publish", "revise", "needs_input") for d in decisions.values()):
        raise ValueError("사진에서 확인한 근거와 게시, 수정, 입력 확인 중 한 판정이 필요합니다")
    receipt = {"decisions": decisions, "observation": observation,
               "image_sha256": {k: sha256(p.read_bytes()).hexdigest() for k, p in files.items()}}
    if sources is not None:
        receipt["inputs"] = _source_evidence(files, sources)
    if transcribed is not None:
        published = {key for key, decision in decisions.items() if decision == "publish"}
        if (transcribed.keys() != published or any(
                not isinstance(parts, list) or len(parts) != 3
                or not all(isinstance(value, str) and value.strip() for value in parts)
                for parts in transcribed.values())):
            raise ValueError("게시할 포스터에서 직접 읽은 제목과 상품명, 가격을 순서대로 기록해야 합니다")
        receipt["transcribed"] = transcribed
    with (folder / "human_review.json").open("x", encoding="utf-8") as handle:
        json.dump(receipt, handle, ensure_ascii=False, indent=2)


def _publication_errors(path, approval):
    # 파일 일관성만 확인합니다. 조형이나 가독성은 검수한 사람이 판단합니다.
    errors = []
    if not all(approval.get(k) is True for k in ("product_verified", "text_ok", "style_verified")):
        errors.append("승인 근거 누락")
    try:
        if path.read_bytes() != (path.parent / "ad.png").read_bytes():
            errors.append("게시 파일과 검수본 불일치")
        with Image.open(path) as final, Image.open(path.parent / "plate.png") as scene, \
                Image.open(path.parent / "text_layer.png") as layer:
            merged = Image.alpha_composite(scene.convert("RGBA"), layer.convert("RGBA")).convert("RGB")
            if merged.size != final.size or ImageChops.difference(merged, final.convert("RGB")).getbbox():
                errors.append("저장한 레이어로 검수본 재현 불가")
    except (OSError, ValueError):
        errors.append("게시 파일이나 레이어 손상")
    return errors


def compare_review(folder: Path):
    receipt = _json(folder / "human_review.json")
    files = _blind_files(folder)
    if len(files) != 2 or files.keys() != receipt["decisions"].keys():
        raise ValueError("검수한 두 상품이 아닙니다")
    comparisons = {}
    for key, path in files.items():
        if sha256(path.read_bytes()).hexdigest() != receipt["image_sha256"][key]:
            raise ValueError(f"{key} 검수 뒤 이미지가 바뀌었습니다")
        result = _json(path.parent / "poster.json")
        errors = []
        if result.get("ok") is True:
            automatic = "publish"
            errors = _publication_errors(path, result)
        else:
            automatic = "needs_input" if result.get("status") == "needs_input" else "revise"
            if (path.parent / "ad.png").exists():
                errors.append("보류한 시안의 게시 파일이 남음")
            if automatic == "needs_input":
                info = result.get("input_conflict") or {}
                if not info.get("action") or not info.get("evidence"):
                    errors.append("확인 요청의 이유나 조치 누락")
        errors.extend(_verify_inputs(result, receipt.get("inputs", {}).get(key),
                                     receipt.get("transcribed", {}).get(key)))
        direct = receipt["decisions"][key]
        comparisons[key] = {"direct": direct, "automatic": automatic, "agree": direct == automatic,
                            "publishable": direct == automatic == "publish" and not errors,
                            "source": result.get("input_photo_rgb_sha256"), "errors": errors}
    return comparisons


def record_diagnosis(folder: Path, reviews: dict):
    """두 검수의 보류 사유와 해결 방법을 직접 대조한 뒤에만 원인까지 일치한 것으로 기록합니다."""
    checks = compare_review(folder)
    pending = {k for k, v in checks.items() if v["direct"] != "publish" or v["automatic"] != "publish"}
    if not reviews or reviews.keys() != pending:
        raise ValueError("보류나 수정이 필요한 상품마다 진단 비교를 남겨 주세요")
    for key, row in reviews.items():
        if (not isinstance(row, dict) or type(row.get("cause")) is not bool or type(row.get("action")) is not bool
                or not isinstance(row.get("observation"), str) or not row["observation"].strip()):
            raise ValueError("원인과 수정 방향을 대조한 근거가 필요합니다")
        if not checks[key]["agree"] and row["cause"] and row["action"]:
            raise ValueError("게시 판단이 다르면 검수 성공으로 볼 수 없습니다")
    with (folder / "diagnosis.json").open("x", encoding="utf-8") as handle:
        json.dump(reviews, handle, ensure_ascii=False, indent=2)


def recent_evidence(folders):
    """최근 다섯 쌍에 대한 사실만 집계합니다. 다른 목표와 작품의 질은 반드시 원본으로 검토합니다."""
    window = list(folders)[-5:]
    seen = set()
    disagreements, unconfirmed, incomplete = [], [], []
    for folder in window:
        path = folder / "diagnosis.json"
        diagnosis = _json(path) if path.exists() else {}
        for key, check in compare_review(folder).items():
            name = f"{folder.name}/{key}"
            source = check["source"]
            if not source or source in seen or check["errors"] or not check["publishable"]:
                incomplete.append(name)
            if not check["agree"]:
                disagreements.append(name)
            elif check["direct"] != "publish":
                detail = diagnosis.get(key, {})
                if detail.get("cause") is not True or detail.get("action") is not True or not detail.get("observation"):
                    unconfirmed.append(name)
            if source:
                seen.add(source)
    return {"rounds": len(window), "unique_sources": len(seen), "disagreements": disagreements,
            "unconfirmed_repairs": unconfirmed, "incomplete": incomplete,
            "ten_reviewed_publications": len(window) == 5 and not incomplete}
