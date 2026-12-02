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
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image, ImageOps

from surface_texture import (
    apply_texture, blend, png_bytes, region_mask, structure_metrics, suggest_region, transport_tile,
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
    "uniform": ("Make the existing fine surface relief more even and subtly molded. "
                "Keep some fine detail and the current sheen."),
    "gloss": ("Broaden and connect the existing highlight slightly along its existing direction. "
              "Keep fine relief visible beneath it and retain the material and light color."),
    "grain": ("Make the spacing and contrast of the existing fine grain slightly more regular. "
              "Keep the local direction, coarse pattern, and object seams."),
    "pores": ("Make the existing crumb pores within the bread cut surface slightly more alike in size. "
              "Keep their centers, the crumb outline, and crust fixed."),
}
RESTORE = {
    "uniform": "Restore the naturally uneven fine surface relief.",
    "gloss": "Restore natural local variation in the strength and width of the reflection.",
    "grain": "Restore natural variation in the spacing and contrast of the material grain.",
    "pores": "Restore the natural variation in the size of the existing bread pores.",
}
KEEP = " Preserve the subject, object geometry, text, camera angle, light direction, shadows, and background."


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


def mask_for(image, box, protected):
    mask = region_mask(np.asarray(image.crop(box)))
    left, top, right, bottom = box
    for boundary in protected:
        x0, y0, x1, y1 = (round(v * image.size[i % 2]) for i, v in enumerate(boundary))
        a, b = max(left, x0), max(top, y0)
        c, d = min(right, x1), min(bottom, y1)
        if c > a and d > b:
            mask[b-top:d-top, a-left:c-left] = 0
    return mask


def texture_seed(ref, trait):
    return int(digest(f"{SEED}/{ref}/{trait}".encode())[:16], 16)


def available_texture(patch, mask, requested, ref, strength):
    for trait in dict.fromkeys((requested, "uniform", "grain")):
        try:
            result = apply_texture(patch, mask, trait, strength, texture_seed(ref, trait))
        except ValueError:
            continue
        if np.any(blend(patch, result, mask) != patch):
            return trait
    raise ValueError(f"No usable material texture in the planned region: {ref}")


def plan(dataset, root, pilot, image_model, roi_file):
    rows = source_rows(dataset)
    regions = read_json(roi_file) if roi_file else {}
    if set(regions) - {r["ref"] for r in rows}:
        raise ValueError("The ROI file refers to an unknown source")
    if pilot:
        rows = select_pilot(rows)
    version_files = [Path(__file__), HERE / "surface_texture.py", *sorted(PROMPTS.glob("*.md"))]
    config = {
        "schema": 3, "pilot": pilot, "seed": SEED,
        "dataset_sha256": digest((dataset / "검증.json").read_bytes()), "image_model": image_model,
        "caption_model": CAPTION_MODEL, "image_quality": "high", "strength": .72,
        "versions": {p.name: recipe_hash(p) for p in version_files},
        "roi_spec_sha256": recipe_hash(roi_file) if roi_file else None,
    }
    state = root / "pairs.json"
    if state.exists():
        existing = read_json(state)
        if existing["config"] != config:
            raise ValueError("Use a new output directory for a changed recipe")
        return existing
    pairs = []
    for index, source in enumerate(rows, 1):
        ref = source["ref"]
        with Image.open(dataset / source["relative_path"]) as raw:
            image = ImageOps.exif_transpose(raw).convert("RGB")
        item = regions.get(ref)
        box = suggest_region(image) if item is None else tuple(
            round(v * image.size[i % 2]) for i, v in enumerate(item["box"])
        )
        if not (0 <= box[0] < box[2] <= image.width and 0 <= box[1] < box[3] <= image.height
                and 32 <= box[2]-box[0] <= 640 and 32 <= box[3]-box[1] <= 640):
            raise ValueError(f"Invalid native surface region: {ref} {box}")
        trait = item.get("trait", texture_kind(source)) if item else texture_kind(source)
        if trait not in EDIT:
            raise ValueError(f"Unknown texture trait: {trait}")
        native = png_bytes(image)
        protected = item.get("protect", []) if item else []
        mask = mask_for(image, box, protected)
        requested_trait = trait
        trait = available_texture(np.asarray(image.crop(box)), mask, trait, ref, config["strength"])
        mask_image = Image.new("L", image.size)
        mask_image.paste(Image.fromarray(mask), box)
        mask_bytes = png_bytes(mask_image)
        write_bytes(artifact_path(root, "target", ref), native)
        write_bytes(artifact_path(root, "mask", ref), mask_bytes)
        pairs.append({
            "id": ref, "ref": ref, "split": source["split"], "owner_id": source["owner_id"],
            "category": source["category"], "material": source["material"],
            "angle": source["angle"], "sha256": source["sha256"],
            "width": image.width, "height": image.height, "box": list(box),
            "family": trait, "level": config["strength"], "roi_source": "manual" if item else "suggested",
            "protected": protected,
            "requested_family": requested_trait,
            "target_sha256": digest(native), "mask_sha256": digest(mask_bytes),
            "restore": RESTORE[trait] + KEEP,
        })
        if index % 30 == 0:
            print(f"plan {index}/{len(rows)}", flush=True)
    document = {"config": config, "pairs": pairs}
    write_json(state, document)
    return document


def bundle(root, row):
    subject = row["id"]
    original = artifact_path(root, "target", subject).read_bytes()
    mask = artifact_path(root, "mask", subject).read_bytes()
    if digest(original) != row["target_sha256"] or digest(mask) != row["mask_sha256"]:
        raise ValueError(f"Prepared source or mask changed: {subject}")
    return Image.open(BytesIO(original)), Image.open(BytesIO(mask))


def open_client():
    from openai import OpenAI

    return OpenAI(max_retries=2, timeout=240.0)


def render_one(root, document, row, backend, client):
    key = row["id"]
    record = record_path(root, backend, key)
    output = artifact_path(root, backend, key)
    saved = read_json(record) if record.exists() else None
    if saved and saved.get("output_sha256") and output.is_file():
        if saved["output_sha256"] == digest(output.read_bytes()):
            return saved
        raise ValueError(f"Saved output changed: {key}")
    image, mask_image = bundle(root, row)
    box = tuple(row["box"])
    original = np.asarray(image.crop(box))
    mask = np.asarray(mask_image.crop(box))
    info = {"id": key, "backend": backend, "family": row["family"], "target_sha256": row["target_sha256"],
            "mask_sha256": row["mask_sha256"]}
    if (mask > 60).sum() < 64:
        info.update({"status": "unusable-mask"})
        write_json(record, info)
        return info
    if backend == "local":
        seed = texture_seed(key, row["family"])
        try:
            edited = apply_texture(original, mask, row["family"], row["level"], seed)
        except ValueError as error:
            info.update({"status": "unusable-surface", "reason": str(error)})
            write_json(record, info)
            return info
        info["seed"] = seed
    else:
        import base64

        api_image, api_mask, roi = transport_tile(image, box, mask)
        width, height = api_image.size
        template = (PROMPTS / "gpt_image_edit.md").read_text(encoding="utf-8")
        prompt = template.format(material=row["material"], edit=EDIT[row["family"]])
        raw_path = artifact_path(root, "gpt-raw", key)
        raw_info = record_path(root, "gpt-raw", key)
        if raw_path.is_file() and raw_info.is_file():
            raw = raw_path.read_bytes()
            run = read_json(raw_info)
            if run["raw_sha256"] != digest(raw) or run["prompt"] != prompt:
                raise ValueError(f"Cached API response changed: {key}")
        else:
            response = client.images.edit(
                model=document["config"]["image_model"], n=1,
                image=("surface.png", png_bytes(api_image), "image/png"),
                mask=("mask.png", png_bytes(api_mask), "image/png"),
                prompt=prompt, size=f"{width}x{height}", quality=document["config"]["image_quality"],
                output_format="png",
            )
            raw = base64.b64decode(response.data[0].b64_json, validate=True)
            run = {"model": document["config"]["image_model"], "prompt": prompt, "size": [width, height],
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
            api_output = np.asarray(candidate.convert("RGB"))
        api_before = np.asarray(api_image)
        outside = np.asarray(api_mask)[..., 3] != 0
        info["raw_outside_rms"] = round(float(np.sqrt(np.mean(
            (api_output[outside].astype(np.float32)-api_before[outside])**2
        ))), 4)
        edited = api_output[roi]
    merged = blend(original, edited, mask)
    info.update(structure_metrics(original, merged, mask))
    info["status"] = "ready" if info["rgb_rms"] >= .18 and info["structure_correlation"] >= .70 else "review"
    assert np.array_equal(merged[mask == 0], original[mask == 0])
    image.paste(Image.fromarray(merged), box)
    encoded = png_bytes(image)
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
    original, _ = bundle(root, row)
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


def execute(root, document, backend, workers, limit):
    from contextlib import nullcontext

    verify_recipe(document)
    rules, examples = caption_assets() if backend == "captions" else (None, None)
    rows = document["pairs"][:limit] if limit is not None else document["pairs"]
    results = Counter()
    with (nullcontext() if backend == "local" else open_client()) as client:
        def run(row):
            try:
                if backend == "captions":
                    return caption_one(root, document, row, client, rules, examples)
                return render_one(root, document, row, backend, client)
            except Exception as error:
                # Error bodies may contain request details; retain the retryable status only.
                code = getattr(error, "status_code", None)
                message = f'{type(error).__name__} HTTP {code}' if code else str(error)
                return {"id": row["id"], "status": "error", "message": message}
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
    planner.add_argument("--rois", type=Path, default=PROMPTS / "surface_rois.json")
    for sub in ("render", "caption", "export", "compare"):
        action = commands.add_parser(sub)
        action.add_argument("output", type=Path)
        if sub in ("render", "caption"):
            action.add_argument("--workers", type=int, default=2, choices=range(1, 33))
            action.add_argument("--limit", type=int)
        if sub == "render":
            action.add_argument("backend", choices=BACKENDS)
    args = parser.parse_args()
    root = args.output.resolve()
    if args.command == "plan":
        document = plan(args.dataset.resolve(), root, args.pilot, args.image_model, args.rois)
        print(f"Planned {len(document['pairs'])} native-resolution source photos")
        return 0
    document = read_json(root / "pairs.json")
    if args.command in ("export", "compare"):
        from surface_texture_export import compare, export

        (export if args.command == "export" else compare)(root, document)
        return 0
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    target = args.backend if args.command == "render" else "captions"
    return 0 if execute(root, document, target, args.workers, args.limit) else 1


if __name__ == "__main__":
    raise SystemExit(main())
