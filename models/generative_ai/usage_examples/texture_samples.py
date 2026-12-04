"""질감 진단용 사진을 후처리 없이 만듭니다. 프로젝트 루트에서 실행합니다.

    python -m models.generative_ai.usage_examples.texture_samples plan outputs/texture/baseline.json --condition lora1
    python -m models.generative_ai.usage_examples.texture_samples generate outputs/texture/baseline.json --out outputs/texture/existing/baseline
    python -m models.generative_ai.usage_examples.texture_samples followup outputs/texture/baseline.json themes.toml outputs/texture/followup.json
    python -m models.generative_ai.usage_examples.texture_samples generate outputs/texture/baseline.json --lora new.safetensors --out outputs/texture/new/baseline

추가 100장도 두 로라에서 같은 followup.json으로 생성합니다. themes.toml 예시:

    [[themes]]
    name = "유리 반사"
    count = 100
    scenes = [
        {category = "food", prompt = "A glass of iced tea reflecting light from a side window on a cafe table."},
        {category = "cosmetic", prompt = "A glass toner bottle reflecting the light above a bathroom mirror."},
    ]

테마별 count의 합은 100이어야 합니다. 장면별로 수량을 고르게 나누고 시드를 바꿉니다.
새 로라에도 기존 로라의 트리거를 포함한 동일한 프롬프트를 사용합니다.
"""

import argparse
import hashlib
import itertools
import json
import math
import os
import re
import tempfile
import tomllib
from collections import Counter
from pathlib import Path

from ..fast_image_generation.model_files import read_sources, sha256_of
from .settings import condition_prompt, conditions, project_path

CONFIG = Path(__file__).with_suffix(".toml")
MOSS_SOURCES = Path(__file__).resolve().parents[1] / "fast_image_generation" / "moss_model_sources.toml"


def model_source(path: Path, key: str) -> dict:
    entry = read_sources(path)["models"][key]
    return {"repo": entry["repo"], "revision": entry["revision"]}


def read_toml(path: Path) -> dict:
    with path.open("rb") as file:
        return tomllib.load(file)


def make_jobs(phase: str, scenes, first_seed: int, reference_lora: dict) -> list[dict]:
    return [dict(scene, id=f"{phase}-{index:03}", seed=first_seed + index - 1,
                 prompt=condition_prompt(reference_lora, scene["prompt"]))
            for index, scene in enumerate(scenes, 1)]


def baseline_plan(config: dict, reference_lora: dict) -> dict:
    scenes = (
        {"category": category, "subject": subject, "lighting": light, "framing": frame,
         "prompt": f"{subject} {lighting} {framing}"}
        for category, subjects in config["subjects"].items()
        for subject, (light, lighting), (frame, framing) in itertools.product(
            subjects, config["lighting"].items(), config["framing"].items())
        for _ in range(config["seeds_per_prompt"])
    )
    return {"version": 1, "phase": "baseline", "followup_count": config["followup_count"],
            "model": model_source(MOSS_SOURCES, "moss_sft"),
            "generation": config["generation"] | {"mag_cache": False},
            "reference_lora": {key: reference_lora[key] for key in ("file", "sha256", "strength", "trigger")},
            "jobs": make_jobs("baseline", scenes, config["first_seed"], reference_lora)}


def followup_plan(baseline: dict, config: dict) -> dict:
    if baseline["phase"] != "baseline":
        raise ValueError("추가 계획에는 1차 계획 파일이 필요합니다")
    themes = config["themes"]
    categories = {job["category"] for job in baseline["jobs"]}
    reference_lora = baseline["reference_lora"]
    prompts = {job["prompt"] for job in baseline["jobs"]}
    names = set()
    scenes = []
    target = baseline["followup_count"]
    if not 1 <= len(themes) <= 4:
        raise ValueError("추가 테마는 1개에서 4개까지 지정하세요")
    for theme in themes:
        name, count, examples = theme["name"].strip(), theme["count"], theme["scenes"]
        if not name or name in names or type(count) is not int or not 1 <= len(examples) <= count:
            raise ValueError("테마마다 고유한 이름과 양의 수량, 수량 이내의 장면이 필요합니다")
        if len(scenes) + count > target:
            raise ValueError(f"추가 테마의 수량 합은 {target}장이어야 합니다")
        names.add(name)
        theme_scenes = []
        for scene in examples:
            prompt = scene["prompt"].strip()
            full_prompt = condition_prompt(reference_lora, prompt)
            if scene["category"] not in categories or not prompt or full_prompt in prompts:
                raise ValueError(f"{name}: 1차에 있던 분야와 중복 없는 새 프롬프트를 지정하세요")
            theme_scenes.append({"category": scene["category"], "prompt": prompt, "theme": name})
            prompts.add(full_prompt)
        scenes.extend(theme_scenes[i % len(theme_scenes)] for i in range(count))

    if len(scenes) != target:
        raise ValueError(f"추가 테마의 수량 합은 {target}장이어야 합니다")
    first_seed = max(job["seed"] for job in baseline["jobs"]) + 1
    return baseline | {"phase": "followup", "jobs": make_jobs("followup", scenes, first_seed, reference_lora)}


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        pending = Path(folder) / "pending.json"
        pending.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        try:
            os.link(pending, path)
        except FileExistsError:
            if json.loads(path.read_text(encoding="utf-8")) != data:
                raise ValueError(f"다른 계획이나 로라로 저장한 기록이 있습니다. 새 경로를 사용하세요: {path}") from None


def read_plan(path: Path) -> tuple[dict, str]:
    plan = json.loads(path.read_text(encoding="utf-8"))
    jobs = plan["jobs"]
    if plan["version"] != 1 or not jobs:
        raise ValueError("지원하는 버전의 작업 목록이 필요합니다")
    ids = [job["id"] for job in jobs]
    if len(set(ids)) != len(ids) or any(not re.fullmatch(r"(?:baseline|followup)-[0-9]+", job_id) for job_id in ids):
        raise ValueError("사진 번호의 형식이 잘못됐거나 중복됩니다")
    canonical = json.dumps(plan, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return plan, hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def render(plan: dict, digest: str, out: Path, lora: Path | None, strength: float | None) -> None:
    import torch

    from ..fast_image_generation.moss_image_model import MODEL_KEY, SOURCES_FILE, MossImageModel, encode_prompts

    generation = plan["generation"]
    if plan["model"] != model_source(SOURCES_FILE, MODEL_KEY) or generation["mag_cache"] is not False:
        raise ValueError("현재 모델 버전 또는 생성 방식이 계획과 다릅니다")
    reference = plan["reference_lora"]
    adapter = lora or project_path("lora_dir") / reference["file"]
    if adapter.suffix.lower() != ".safetensors":
        raise ValueError("로라 파일은 safetensors 형식이어야 합니다")
    adapter_hash = sha256_of(adapter)
    if lora is None and adapter_hash != reference["sha256"]:
        raise ValueError(f"기존 로라가 계획에 기록된 버전과 다릅니다: {adapter}")
    weight = reference["strength"] if strength is None else strength
    if not math.isfinite(weight) or weight <= 0:
        raise ValueError("로라 세기는 0보다 큰 유한한 수여야 합니다")

    save_json(out / "plan.json", plan)
    save_json(out / "run.json", {"plan_sha256": digest, "lora": adapter.name,
                                "lora_sha256": adapter_hash, "strength": weight})
    todo = [job for job in plan["jobs"] if not (out / f"{job['id']}.png").is_file()]
    if not todo:
        return

    negative_prompt = generation["negative_prompt"]
    with tempfile.TemporaryDirectory(dir=out) as folder:
        scratch = Path(folder)
        embeddings = encode_prompts([negative_prompt, *(job["prompt"] for job in todo)], scratch / "embeddings")
        negative = torch.load(embeddings[negative_prompt])
        model = MossImageModel(adapter, weight, ratios_file=None)
        if model.merged_layers == 0:
            raise ValueError(f"모델에 적용된 로라 가중치가 없습니다: {adapter}")
        pending = scratch / "pending.png"
        for job in todo:
            image = model.generate(torch.load(embeddings[job["prompt"]]), negative, generation["width"],
                                   generation["height"], job["seed"], generation["steps"], generation["cfg"])
            image.save(pending)
            try:
                os.link(pending, out / f"{job['id']}.png")
            except FileExistsError:
                pass  # 같은 조건의 동시 실행에서 먼저 저장한 결과를 씁니다.
            pending.unlink()
            print(f"{job['id']}: 저장 완료", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="새 로라와 비교할 활용 예시 사진 생성")
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan", help="1차 사진 계획 저장")
    plan.add_argument("plan", type=Path)
    plan.add_argument("--condition", choices=[c["name"] for c in conditions() if "file" in c], required=True)
    followup = commands.add_parser("followup", help="1차 계획과 테마 파일로 추가 사진 계획 저장")
    followup.add_argument("baseline", type=Path)
    followup.add_argument("themes", type=Path)
    followup.add_argument("plan", type=Path)
    generate = commands.add_parser("generate", help="저장된 계획으로 원본 PNG 생성")
    generate.add_argument("plan", type=Path)
    generate.add_argument("--out", type=Path, required=True)
    generate.add_argument("--lora", type=Path, help="비교할 새 로라 파일 (생략하면 계획의 기존 로라)")
    generate.add_argument("--strength", type=float, help="비교할 새 로라 세기 (기본값은 기존 로라와 동일)")
    args = parser.parse_args()

    try:
        if args.command == "generate":
            if args.lora is None and args.strength is not None:
                parser.error("--strength로 세기를 바꿀 때는 --lora를 함께 지정하세요")
            plan, digest = read_plan(args.plan)
            render(plan, digest, args.out, args.lora, args.strength)
            return
        if args.command == "plan":
            plan = baseline_plan(read_toml(CONFIG), conditions([args.condition])[0])
        else:
            baseline, _ = read_plan(args.baseline)
            plan = followup_plan(baseline, read_toml(args.themes))
        save_json(args.plan, plan)
    except (KeyError, OSError, ValueError) as error:
        parser.error(str(error))
    counts = Counter(job.get("theme", job["category"]) for job in plan["jobs"])
    print(f"{args.plan} · {len(plan['jobs'])}장 · " + ", ".join(f"{group} {count}장" for group, count in counts.items()))


if __name__ == "__main__":
    main()
