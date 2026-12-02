"""Export portable trainer folders and a blinded preview of the paired edits."""

from collections import Counter
from hashlib import sha256
from html import escape
from pathlib import Path
import shutil

from PIL import Image, ImageOps

from moss_texture_pairs import (
    BACKENDS, PROFILES, artifact_path, digest, read_json, record_path, write_bytes, write_json,
)


STYLE_BUCKETS = """
[general]
caption_extension = ".txt"
shuffle_caption = false
enable_bucket = true
bucket_reso_steps = 64
bucket_no_upscale = true

[[datasets]]
resolution = [1024, 1024]
batch_size = 1

[[datasets.subsets]]
image_dir = "train"
num_repeats = 1
"""

# This is a model-specific preset for sd-scripts' MOSS text-to-image training.
MOSS_MEMORY = """
mixed_precision = "bf16"
gradient_checkpointing = true
network_train_unet_only = true
cache_latents = true
cache_latents_to_disk = true
cache_text_encoder_outputs = true
cache_text_encoder_outputs_to_disk = true
blocks_to_swap = 20
block_swap_h2d_only = true
text_encoder_blocks_to_swap = 28
max_data_loader_n_workers = 2
persistent_data_loader_workers = true
"""


def copy_image(src, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if digest(src.read_bytes()) != digest(target.read_bytes()):
            raise ValueError(f"Exported image already differs: {target}")
        return
    try:
        target.hardlink_to(src)
    except OSError:
        shutil.copyfile(src, target)


def caption_for(record, profile):
    value = record["captions"][profile]
    return value["long"] if profile == "moss-image-sft" else value


def ready_records(root, row):
    kind_records = {}
    for kind in ("captions", *BACKENDS):
        path = record_path(root, kind, row["id"])
        if not path.exists():
            continue
        record = read_json(path)
        if record.get("target_sha256") != row["target_sha256"]:
            raise ValueError(f"Results refer to a different original: {row['id']}")
        if kind != "captions":
            if record.get("mask_sha256") != row["mask_sha256"]:
                raise ValueError(f"Results refer to a different mask: {row['id']}")
            expected = record.get("output_sha256")
            if expected:
                path = artifact_path(root, kind, row["id"])
                if not path.is_file() or expected != sha256(path.read_bytes()).hexdigest():
                    raise ValueError(f"Result image changed: {row['id']} {kind}")
        kind_records[kind] = record
    return kind_records


def export(root, document):
    rows = document["pairs"]
    labels, matched = [], []
    for row in rows:
        records = ready_records(root, row)
        caption = records.get("captions")
        if caption is not None and caption["status"] == "ready":
            labels.append((row, caption))
            if all(records.get(backend, {}).get("status") == "ready" for backend in BACKENDS):
                matched.append((row, caption, {b: records[b]["output_sha256"] for b in BACKENDS}))
    for profile in PROFILES:
        folder = root / profile
        style = folder / "style"
        style_rows = []
        for row, caption in labels:
            ref, split = row["id"], row["split"]
            image = style / split / f"{ref}.png"
            copy_image(artifact_path(root, "target", ref), image)
            text = (caption_for(caption, profile) + "\n").encode("utf-8")
            write_bytes(image.with_suffix(".txt"), text)
            style_rows.append({"id": ref, "split": split, "source_sha256": row["sha256"],
                               "target_sha256": row["target_sha256"], "caption_sha256": digest(text),
                               "image": f"{split}/{ref}.png"})
            write_json(folder / "captions" / f"{ref}.json", {
                "facts": caption["captions"]["facts"], "model": caption["model"],
                "source_sha256": row["sha256"], "caption": caption["captions"][profile],
            })
        write_json(style / "images.json", {"profile": profile, "pilot": document["config"]["pilot"],
                                          "images": style_rows})
        write_bytes(style / "dataset.toml", STYLE_BUCKETS.lstrip().encode("utf-8"))
        if profile == "moss-image-sft":
            write_bytes(style / "kohya-low-vram.toml", MOSS_MEMORY.lstrip().encode("utf-8"))
        for backend in BACKENDS:
            arm = folder / backend
            for row, caption, _ in matched:
                ref, split = row["id"], row["split"]
                for dst, src in (("target", "target"), ("reference", backend), ("mask", "mask")):
                    copy_image(artifact_path(root, src, ref), arm / split / dst / f"{ref}.png")
                stem = arm / split / "target" / ref
                write_bytes(stem.with_suffix(".txt"), (row["restore"] + "\n").encode("utf-8"))
                write_bytes(stem.with_suffix(".caption"), (caption_for(caption, profile) + "\n").encode("utf-8"))
            write_json(arm / "pairs.json", {
                "profile": profile, "backend": backend,
                "experiment": document["config"], "pairs": [
                    row | {"reference_sha256": hashes[backend]} for row, _, hashes in matched
                ],
            })
    status = {
        "planned": len(rows), "labeled": len(labels), "paired_in_both_arms": len(matched),
        "matched_splits": dict(Counter(row["split"] for row, _, _ in matched)),
    }
    write_json(root / "export-summary.json", status)
    print(status)


def review_thumbnail(root, assets, row, source, filename, zoom):
    picture = artifact_path(root, source, row["id"])
    if not picture.is_file():
        return '<span class="unavailable">결과 없음</span>'
    with Image.open(picture) as image:
        if zoom:
            x0, y0, x1, y1 = row["box"]
            pad = max(x1-x0, y1-y0) // 8
            image = image.crop((max(0, x0-pad), max(0, y0-pad),
                                min(image.width, x1+pad), min(image.height, y1+pad)))
        copy = ImageOps.contain(image.convert("RGB"), (560, 420), Image.Resampling.LANCZOS)
    copy.save(assets / filename, quality=93, subsampling=0)
    return f'<a href="assets/{filename}"><img src="assets/{filename}" loading="lazy" alt=""></a>'


def compare(root, document):
    review = root / "review"
    assets = review / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    columns_spec = (
        ("A", "target", "실사 원본"),
        ("B", "local", "로컬 열화본"),
        ("C", "gpt-image-2", "GPT-Image 열화본"),
    )
    order = {label: source for label, source, _ in columns_spec}
    key, cards = [], []
    for row in document["pairs"]:
        columns = []
        records = {}
        for label, source, name in columns_spec:
            record = record_path(root, source, row["id"])
            if record.exists():
                records[label] = read_json(record)["status"]
            else:
                records[label] = "ready" if artifact_path(root, source, row["id"]).is_file() else "missing"
            slug = f"{row['id']}-{label}"
            zoom = review_thumbnail(root, assets, row, source, f"{slug}-detail.jpg", True)
            full = review_thumbnail(root, assets, row, source, f"{slug}-full.jpg", False)
            columns.append(f"<div><h3>{label} · {name}</h3>{zoom}"
                           f"<details><summary>전체 구도</summary>{full}</details></div>")
        cards.append(f"<article><h2>{escape(row['id'])} · {escape(row['material'])}</h2>"
                     f'<div class="images">{"".join(columns)}</div></article>')
        key.append({"id": row["id"], "options": order, "statuses": records})
    page = """<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>실사 표면 비교</title>
<style>
body{font:16px/1.5 system-ui,sans-serif;background:#f4f5f6;color:#1b2530;max-width:1240px;margin:auto;padding:24px}
h1{font-size:28px}h2{font-size:18px}h3{margin:0 0 8px}article{background:white;border:1px solid #d8dde4;border-radius:10px;padding:16px;margin:18px 0}
.images{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}img{width:100%;display:block;object-fit:contain}
summary{margin-top:8px;cursor:pointer}.unavailable{display:block;padding:24px 0;color:#566272}
</style>
<h1>실사 표면 비교</h1>
<p>A 실사 원본 · B 로컬 열화본 · C GPT-Image 열화본</p>
"""
    write_bytes(review / "index.html", (page + "".join(cards) + "</html>\n").encode("utf-8"))
    write_json(review / "comparison-key.json", key)
    print(review / "index.html")
