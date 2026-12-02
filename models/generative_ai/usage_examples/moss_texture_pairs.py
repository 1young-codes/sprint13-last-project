"""Prepare, render, caption and export aligned texture-restoration experiments."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
from io import BytesIO
import json
import re
import sys
from pathlib import Path, PurePosixPath
from shutil import copyfile
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image, ImageOps

from surface_texture import (
    apply_full_texture, full_frame_metrics, image_canvas, png_bytes,
)

HERE = Path(__file__).resolve().parent
PROMPTS = HERE / "texture_prompts"
PROFILES = ("qwen-image-2.1", "flux-3", "moss-image-sft")
BACKENDS = ("local", "gpt-image-2")
IMAGE_MODEL = "gpt-image-2-2026-04-21"
CAPTION_MODEL = "gpt-6-luna"
SEED = 20261202
PILOT = {"음식·음료": 15, "화장품": 6, "생활용품·가전": 4, "일반 상품": 3, "매장": 2}
GLOSS = {"스테인리스", "도자기", "용기", "육류·조리 생선", "음료·얼음"}
GRAIN = {"면·데님", "직조 케이블", "종이·목재"}
EDIT = {
    "uniform": "Make fine relief slightly more even, as if the surfaces were softly molded.",
    "gloss": "Make existing reflections slightly broader and more continuous in their original direction.",
    "grain": "Make the existing fine grain slightly more regular while following its original direction.",
    "pores": "Make the fine relief slightly more uniform. On exposed bread crumb, make pore sizes more alike while keeping their centers.",
}
RESTORE = ("Restore natural photographic texture variation throughout the image. "
           "Preserve the scene, objects, people, text, camera angle, lighting direction and composition.")



def digest(data):
    return sha256(data).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def recipe_hash(path):
    return digest(path.read_text(encoding="utf-8").rstrip().encode("utf-8"))


def write_bytes(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp = Path(tmp.name)
        try:
            tmp.write(data)
        except BaseException:
            tmp.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def write_json(path, data):
    write_bytes(path, (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))


def source_rows(dataset):
    rows = read_json(dataset / "검증.json")["photos"]
    if Counter(r["split"] for r in rows) != {"train": 270, "verification": 30}:
        raise ValueError("Expected 270 train and 30 verification sources")
    if len({r["ref"] for r in rows}) != 300 or len({r["sha256"] for r in rows}) != 300:
        raise ValueError("The source manifest contains duplicate images")
    by_owner = defaultdict(set)
    for row in rows:
        ref = row["ref"]
        if not ref.isascii() or not ref.replace("-", "").isalnum():
            raise ValueError(f"Invalid photo ID: {ref}")
        rel = PurePosixPath(row["relative_path"])
        folder = "학습용" if row["split"] == "train" else "검증용"
        path = dataset.joinpath(*rel.parts).resolve()
        if rel.parts[0] != folder or not path.is_relative_to(dataset):
            raise ValueError(f"Invalid source path: {ref}")
        if digest(path.read_bytes()) != row["sha256"]:
            raise ValueError(f"Source changed: {ref}")
        by_owner[row["owner_id"]].add(row["split"])
    if any(len(splits) != 1 for splits in by_owner.values()):
        raise ValueError("A source group spans both dataset splits")
    return sorted(rows, key=lambda row: row["ref"])


def select_pilot(rows):
    # The held-out originals stay out of the prompt and strength pilot.
    selected = []
    for category, count in PILOT.items():
        choices = [r for r in rows if r["split"] == "train" and r["category"] == category]
        choices.sort(key=lambda r: digest(f'{SEED}/{r["ref"]}'.encode()))
        if category == "음식·음료":
            special = next(r for r in choices if r.get("candidate_group") == "B1")
            choices.remove(special)
            choices.insert(0, special)
        if category == "생활용품·가전":
            special = next(r for r in choices if r.get("candidate_group") == "A1")
            choices.remove(special)
            choices.insert(0, special)
        selected.extend(choices[:count])
    return selected


def texture_kind(row):
    material = row["material"]
    title = row["title"].casefold()
    if material == "밥·빵·면" and any(word in title for word in ("sandwich bread", "sourdough", "bread crumb")):
        return "pores"
    if material in GRAIN:
        return "grain"
    return "gloss" if material in GLOSS else "uniform"


def artifact_path(root, kind, ref):
    return root / "shared" / kind / f"{ref}.png"


def record_path(root, kind, ref):
    return root / "shared" / kind / f"{ref}.json"


def link_asset(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        try:
            target.hardlink_to(source)
        except OSError:
            copyfile(source, target)


def plan(dataset, root, pilot, image_model, reuse):
    rows = source_rows(dataset)
    if pilot:
        rows = select_pilot(rows)
    version_files = [Path(__file__), HERE / "surface_texture.py", *sorted(PROMPTS.glob("*.md"))]
    config = {
        "schema": 4, "scope": "full-frame", "pilot": pilot, "seed": SEED,
        "dataset_sha256": digest((dataset / "검증.json").read_bytes()), "image_model": image_model,
        "caption_model": CAPTION_MODEL, "image_quality": "high", "strength": 2.4,
        "versions": {p.name: recipe_hash(p) for p in version_files},
    }
    state = root / "pairs.json"
    if state.exists() and read_json(state)["config"] != config:
        raise ValueError("Use a new output directory for a changed recipe")
    previous = read_json(reuse / "pairs.json") if reuse else {"pairs": [], "config": {}}
    previous_rows = {r["id"]: r for r in previous["pairs"]}
    reusable_captions = (
        previous["config"].get("caption_model") == CAPTION_MODEL and all(
            previous["config"].get("versions", {}).get(file) == config["versions"][file]
            for file in ("caption_examples.md", "caption_rules.md")
        )
    )
    masks = {}
    pairs = []
    for index, source in enumerate(rows, 1):
        ref = source["ref"]
        target = artifact_path(root, "target", ref)
        existing = previous_rows.get(ref)
        if existing and existing["sha256"] == source["sha256"]:
            old_target = artifact_path(reuse, "target", ref)
            target_sha = digest(old_target.read_bytes())
            if target_sha != existing["target_sha256"]:
                raise ValueError(f"Prepared source changed: {ref}")
            link_asset(old_target, target)
            width, height = existing["width"], existing["height"]
            caption_path = record_path(reuse, "captions", ref)
            if reusable_captions and caption_path.is_file():
                caption = read_json(caption_path)
                if caption.get("target_sha256") == target_sha and caption.get("status") == "ready":
                    link_asset(caption_path, record_path(root, "captions", ref))
        else:
            with Image.open(dataset / source["relative_path"]) as raw:
                image = ImageOps.exif_transpose(raw).convert("RGB")
            width, height = image.size
            native = png_bytes(image)
            target_sha = digest(native)
            write_bytes(target, native)
        size = (width, height)
        if size not in masks:
            masks[size] = png_bytes(Image.new("L", size, 255))
        # The existing training loader expects this sidecar. Editing never reads it.
        mask = masks[size]
        write_bytes(artifact_path(root, "mask", ref), mask)
        pairs.append({
            "id": ref, "ref": ref, "split": source["split"], "owner_id": source["owner_id"],
            "category": source["category"], "material": source["material"],
            "angle": source["angle"], "sha256": source["sha256"],
            "width": width, "height": height, "family": texture_kind(source),
            "target_sha256": target_sha, "mask_sha256": digest(mask), "restore": RESTORE,
        })
        if index % 30 == 0:
            print(f"plan {index}/{len(rows)}", flush=True)
    document = {"config": config, "pairs": pairs}
    write_json(state, document)
    return document


def load_source(root, row):
    original = artifact_path(root, "target", row["id"]).read_bytes()
    if digest(original) != row["target_sha256"]:
        raise ValueError(f"Prepared source changed: {row['id']}")
    return Image.open(BytesIO(original))


def open_client():
    from openai import OpenAI

    return OpenAI(max_retries=2, timeout=240.0)


def render_one(root, document, row, backend, client):
    key = row["id"]
    record = record_path(root, backend, key)
    output = artifact_path(root, backend, key)
    saved = read_json(record) if record.exists() else {}
    current_strength = document["config"].get("strength") if backend == "local" else None
    if saved.get("output_sha256") and output.is_file():
        if saved.get("scope") != "full-frame" or saved["output_sha256"] != digest(output.read_bytes()):
            raise ValueError(f"Saved output changed: {key}")
        if backend != "local" or saved.get("strength") == current_strength:
            return saved
    with load_source(root, row) as photo:
        image = photo.convert("RGB")
    original = np.asarray(image)
    info = {"id": key, "backend": backend, "family": row["family"], "scope": "full-frame",
            "target_sha256": row["target_sha256"], "mask_sha256": row["mask_sha256"]}
    if backend == "local":
        info["strength"] = current_strength
        result = Image.fromarray(apply_full_texture(original, row["family"], current_strength))
    else:
        import base64

        canvas, content = image_canvas(image)
        width, height = canvas.size
        template = (PROMPTS / "gpt_image_edit.md").read_text(encoding="utf-8")
        prompt = template.format(material=row["material"], edit=EDIT[row["family"]])
        raw_path = artifact_path(root, "gpt-raw", key)
        raw_info = record_path(root, "gpt-raw", key)
        if raw_path.is_file() and raw_info.is_file():
            raw = raw_path.read_bytes()
            run = read_json(raw_info)
            if run["raw_sha256"] != digest(raw) or run["prompt"] != prompt or run.get("scope") != "full-frame":
                raise ValueError(f"Cached API response changed: {key}")
        else:
            response = client.images.edit(
                model=document["config"]["image_model"], n=1,
                image=("photograph.png", png_bytes(canvas), "image/png"),
                prompt=prompt, size=f"{width}x{height}", quality=document["config"]["image_quality"],
                output_format="png",
            )
            raw = base64.b64decode(response.data[0].b64_json, validate=True)
            run = {"model": document["config"]["image_model"], "prompt": prompt, "size": [width, height],
                   "content_box": content, "scope": "full-frame", "mask_sent": False,
                   "request_id": response._request_id, "raw_sha256": digest(raw)}
            if response.usage is not None:
                run["usage"] = response.usage.model_dump()
            write_bytes(raw_path, raw)
            write_json(raw_info, run)
        info.update(run)
        with Image.open(BytesIO(raw)) as candidate:
            if candidate.size != (width, height):
                info.update({"status": "wrong-api-size", "returned_size": candidate.size})
                write_json(record, info)
                return info
            result = candidate.convert("RGB").crop(content).resize(image.size, Image.Resampling.LANCZOS)
    info.update(full_frame_metrics(image, result))
    info["status"] = "ready" if (
        info["rgb_rms"] >= .18 and info["structure_correlation"] >= .70
        and info["changed_grid_cells"] >= 7
    ) else "review"
    encoded = png_bytes(result)
    info["output_sha256"] = digest(encoded)
    write_bytes(output, encoded)
    write_json(record, info)
    return info


def caption_assets():
    rules = (PROMPTS / "caption_rules.md").read_text(encoding="utf-8")
    sections = {}
    current = None
    for line in (PROMPTS / "caption_examples.md").read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            current = line[3:]
            if current in sections:
                raise ValueError(f"Duplicate caption example section: {current}")
            sections[current] = []
        elif current:
            sections[current].append(line)
    if set(sections) != set(PROFILES) or not all(sections.values()):
        raise ValueError("Caption examples must contain exactly one section per profile")
    blocks = {name: re.findall(r"^~~~text\n(.*?)^~~~$", "\n".join(lines), re.M | re.S)
              for name, lines in sections.items()}
    if any(len(parts) != 1 or not parts[0].strip() for parts in blocks.values()):
        raise ValueError("Each profile needs one nonempty fenced example block")
    examples = "\n".join(f"PROFILE {name}\n{blocks[name][0]}" for name in PROFILES)
    return rules, examples


def object_schema(properties):
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


def caption_one(root, document, row, client, rules, examples):
    import base64

    path = record_path(root, "captions", row["id"])
    if path.exists():
        return read_json(path)
    with load_source(root, row) as source:
        original = source.convert("RGB")
    original.thumbnail((1536, 1536), Image.Resampling.LANCZOS)
    image_url = "data:image/png;base64," + base64.b64encode(png_bytes(original)).decode("ascii")
    word = {"type": "string"}
    size_fields = object_schema({style: word for style in ("short", "medium", "long")})
    schema = object_schema({"facts": {"type": "array", "items": word},
                            PROFILES[0]: word, PROFILES[1]: word, PROFILES[2]: size_fields})
    response = client.responses.create(
        model=document["config"]["caption_model"], instructions=rules, reasoning={"effort": "low"},
        input=[{"role": "user", "content": [
            {"type": "input_text", "text": examples},
            {"type": "input_image", "image_url": image_url, "detail": "high"},
        ]}], text={"format": {"type": "json_schema", "name": "texture_captions",
                              "strict": True, "schema": schema}},
    )
    if response.status != "completed" or not response.output_text:
        raise ValueError("Luna did not return a caption")
    captions = json.loads(response.output_text)
    strings = [captions[k] for k in PROFILES[:2]] + list(captions[PROFILES[2]].values())
    if len(strings) != 5 or any(not isinstance(t, str) or not t.strip() for t in strings):
        raise ValueError("Luna returned an empty caption")
    value = {"id": row["id"], "status": "ready", "target_sha256": row["target_sha256"],
             "model": response.model, "request_id": response._request_id, "captions": captions}
    write_json(path, value)
    return value


def verify_recipe(document):
    for filename, fingerprint in document["config"]["versions"].items():
        path = (PROMPTS if filename.endswith(".md") else HERE) / filename
        if recipe_hash(path) != fingerprint:
            raise ValueError(f"Recipe changed after planning: {filename}")


def execute(root, document, backend, workers, limit, ids):
    from contextlib import nullcontext

    verify_recipe(document)
    rules, examples = caption_assets() if backend == "captions" else (None, None)
    rows = [r for r in document["pairs"] if not ids or r["id"] in ids]
    if ids and set(ids) != {r["id"] for r in rows}:
        raise ValueError("Unknown image ID")
    rows = rows[:limit]
    results = Counter()
    with (nullcontext() if backend == "local" else open_client()) as client:
        def run(row):
            try:
                if backend == "captions":
                    return caption_one(root, document, row, client, rules, examples)
                return render_one(root, document, row, backend, client)
            except Exception as error:
                http_status = getattr(error, "status_code", None)
                code = getattr(error, "code", None)
                message = f"{type(error).__name__} HTTP {http_status} {code}" if http_status else str(error)
                result = {"id": row["id"], "status": "error", "message": message}
                if backend in BACKENDS and http_status:
                    result.update({"target_sha256": row["target_sha256"], "mask_sha256": row["mask_sha256"],
                                   "scope": "full-frame", "http_status": http_status, "code": code,
                                   "request_id": getattr(error, "request_id", None)})
                    write_json(record_path(root, backend, row["id"]), result)
                return result
        with ThreadPoolExecutor(max_workers=workers) as pool:
            jobs = [pool.submit(run, row) for row in rows]
            for completed, job in enumerate(as_completed(jobs), 1):
                result = job.result()
                results[result["status"]] += 1
                if result["status"] == "error":
                    print(result["id"], result["message"], file=sys.stderr, flush=True)
                if completed % 20 == 0:
                    print(f"{backend} {completed}/{len(rows)} {dict(results)}", flush=True)
    print(backend, dict(results), flush=True)
    return set(results) <= {"ready", "review"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    planner = commands.add_parser("plan")
    planner.add_argument("dataset", type=Path)
    planner.add_argument("output", type=Path)
    planner.add_argument("--pilot", action="store_true")
    planner.add_argument("--image-model", default=IMAGE_MODEL)
    planner.add_argument("--reuse", type=Path, help="Reuse verified originals and matching captions")
    for sub in ("render", "caption", "export", "compare"):
        action = commands.add_parser(sub)
        action.add_argument("output", type=Path)
        if sub in ("render", "caption"):
            action.add_argument("--workers", type=int, default=2, choices=range(1, 33))
            action.add_argument("--limit", type=int)
            action.add_argument("--id", action="append")
        if sub == "render":
            action.add_argument("backend", choices=BACKENDS)
    args = parser.parse_args()
    root = args.output.resolve()
    if args.command == "plan":
        document = plan(args.dataset.resolve(), root, args.pilot, args.image_model, args.reuse)
        print(f"Planned {len(document['pairs'])} full-frame source photos")
        return 0
    document = read_json(root / "pairs.json")
    if args.command in ("export", "compare"):
        from surface_texture_export import compare, export

        (export if args.command == "export" else compare)(root, document)
        return 0
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    target = args.backend if args.command == "render" else "captions"
    if document["config"].get("scope") != "full-frame":
        parser.error("Plan a new output directory for full-frame edits")
    return 0 if execute(root, document, target, args.workers, args.limit, args.id) else 1


if __name__ == "__main__":
    raise SystemExit(main())
