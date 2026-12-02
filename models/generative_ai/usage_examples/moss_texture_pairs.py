"""Build aligned 1024-area pairs for the MOSS-Image-SFT texture experiment."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
from PIL import Image, ImageOps, __version__ as pillow_version

SIDE = 1024
SEED = 20261202

# Source-image annotations from the revised collection, in rendered pixels.
# Each record starts with the preview bounds. Eye: x, y, rx, ry. Flame: x, top, wick, half-width.
EYES = {
    "B1-D002": ((10, 60, 400, 300), (127, 138, 9, 7)),
    "B1-D006": ((491, 2, 277, 416), (598, 326, 12, 14)),
    "B1-G016": ((850, 76, 400, 267), (973, 292, 11, 9)),
    "B1-G019": ((10, 520, 400, 300), (136, 662, 17, 13)),
    "B1-M004": ((491, 462, 277, 416), (560, 639, 9, 7)),
    "B1-M010": ((911, 462, 277, 416), (1135, 513, 8, 10)),
    "B1-S001": ((48, 2, 323, 416), (270, 174, 7, 6)),
    "B1-S004": ((491, 2, 277, 416), (579, 305, 10, 9)),
    "B2-D003": ((850, 10, 400, 400), (1147, 251, 10, 9)),
    "B2-G016": ((10, 547, 400, 246), (71, 689, 12, 8)),
    "B2-T001": ((491, 462, 277, 416), (632, 583, 11, 8)),
    "B2-V001": ((883, 462, 333, 416), (927, 719, 10, 13)),
}
FLAMES = {
    "A1-M016": ((25, 2, 370, 416), (215, 116, 161, 10)),
    "A1-M044": ((430, 10, 400, 400), (605, 144, 202, 13)),
    "A1-M068": ((911, 2, 277, 416), (1053, 247, 282, 12)),
    "A1-M070": ((10, 509, 400, 322), (211, 690, 717, 7)),
    "A1-M071": ((430, 481, 400, 377), (633, 660, 688, 9)),
    "A1-P014": ((850, 536, 400, 267), (1139, 626, 658, 10)),
    "A1-U001": ((10, 7, 400, 406), (197, 209, 236, 6)),
    "A1-U012": ((484, 2, 291, 416), (713, 263, 293, 6)),
}

PRESERVE = " Keep the subject, framing, colors, light direction, and background unchanged."
INSTRUCTIONS = {
    "smooth": "Restore the natural fine texture on the unnaturally smooth surface." + PRESERVE,
    "repeat": "Remove artificial texture repetition while restoring natural local variation." + PRESERVE,
    "gloss": "Restore natural surface reflections and fine material texture." + PRESERVE,
    "eye": "Make the eye of the cooked whole fish look naturally cooked and less glassy." + PRESERVE,
    "flame": "Restore a small candle flame at the wick and a natural melted wax pool." + PRESERVE,
    "clean": "Make only necessary changes to naturalize the surface details. Preserve details that already look natural." + PRESERVE,
}


def check_dataset(root):
    rows = json.loads((root / "검증.json").read_text(encoding="utf-8"))["photos"]
    if Counter(row["split"] for row in rows) != {"train": 270, "verification": 30}:
        raise ValueError("Expected the revised 270/30 collection.")
    if len({r["ref"] for r in rows}) != 300 or len({r["sha256"] for r in rows}) != 300:
        raise ValueError("Duplicate source photograph or ID.")
    result = []
    groups = defaultdict(set)
    for row in rows:
        rel = PurePosixPath(row["relative_path"])
        expected = "학습용" if row["split"] == "train" else "검증용"
        ref = row["ref"]
        if not ref.isascii() or not ref.replace("-", "").isalnum():
            raise ValueError(f"Invalid photo ID: {ref}")
        if rel.parts[:1] != (expected,) or ".." in rel.parts:
            raise ValueError(f"Split path mismatch: {ref}")
        path = root.joinpath(*rel.parts).resolve()
        if not path.is_relative_to(root.resolve()) or sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Source hash mismatch: {ref}")
        groups[row["owner_id"]].add(row["split"])
        result.append((row, path))
    if any(len(splits) != 1 for splits in groups.values()):
        raise ValueError("A photo shoot spans both splits.")
    if {r["ref"] for r, _ in result if r.get("candidate_group")} != EYES.keys() | FLAMES.keys():
        raise ValueError("The annotated fish and candle photographs do not match this collection.")
    return sorted(result, key=lambda item: item[0]["ref"])


def work_pixels(path):
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image)
        if "A" in image.getbands() or "transparency" in image.info:
            rgba = image.convert("RGBA")
            image = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba)
        image = image.convert("RGB")
        scale = min(1, SIDE / sqrt(image.width * image.height))
        size = tuple(max(16, round(side * scale)) for side in image.size)
        if size != image.size:
            image = image.resize(size, Image.Resampling.LANCZOS)
        return np.asarray(image)


def ellipse(x, y, cx, cy, rx, ry):
    radius = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2
    return np.clip(1 - radius, 0, 1) ** 1.4


def coordinates(annotation, width, height, flame=False):
    (ox, oy, ow, oh), (x, y, a, b) = annotation
    if flame:
        return (x - ox) * width / ow, (y - oy) * height / oh, (a - oy) * height / oh, b * width / ow
    return (x - ox) * width / ow, (y - oy) * height / oh, a * width / ow, b * height / oh


def texture_edit(pixels, mode, rng):
    # Suppress fine residuals while protecting strong scene edges.
    h, w = pixels.shape[:2]
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    filtered = cv2.bilateralFilter(pixels, 13, 21.0, 5.5).astype(np.float32)
    original = pixels.astype(np.float32)
    residual = original - filtered
    edge = cv2.magnitude(cv2.Sobel(filtered.mean(2), cv2.CV_32F, 1, 0) / 8,
                         cv2.Sobel(filtered.mean(2), cv2.CV_32F, 0, 1) / 8)
    edge_gate = np.clip((21 - edge) / 16, 0, 1)
    mask = np.zeros((h, w), dtype=np.float32)
    # Prefer visible texture over a flat or out-of-focus patch.
    detail = cv2.blur(np.abs(residual).mean(axis=2), (39, 39))
    for _ in range(3):
        candidates_x = rng.integers(w // 6, w - w // 6, size=12)
        candidates_y = rng.integers(h // 6, h - h // 6, size=12)
        slot = np.argmax(detail[candidates_y, candidates_x] * rng.uniform(.8, 1.2, 12))
        mask = np.maximum(mask, ellipse(
            x, y, candidates_x[slot], candidates_y[slot],
            w * rng.uniform(.13, .25), h * rng.uniform(.10, .21),
        ))
    mask *= edge_gate
    strength = rng.uniform(.64, .94)
    edit = -strength * residual
    if mode == "repeat":
        # Emphasize a recurrent band from the scene's own texture, with a feathered boundary.
        period = int(rng.integers(9, 23))
        axis = int(rng.integers(0, 2))
        edit += np.clip(np.roll(residual, period, axis=axis), -15, 15) * rng.uniform(.55, .85)
    elif mode == "gloss":
        # Flatten the brightest mid-size reflections without moving the light source.
        lum = filtered.mean(axis=2)
        light = np.clip((lum - np.quantile(lum[mask > .15], .62, method="linear")) / 42, 0, 1)
        edit += light[:, :, None] * rng.uniform(9, 18)
    return original + mask[:, :, None] * edit, mask


def eye_edit(pixels, ref, rng, variant):
    h, w = pixels.shape[:2]
    cx, cy, rx, ry = coordinates(EYES[ref], w, h)
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    mask = ellipse(x, y, cx, cy, rx, ry)
    pupil = ellipse(x, y, cx, cy, rx * .67, ry * .66)
    glint = ellipse(x, y, cx + rng.uniform(-.32, .08) * rx, cy - .24 * ry, rx * .25, ry * .20)
    original = pixels.astype(np.float32)
    darkening = .42 + .18 * variant + rng.uniform(-.06, .06)
    edit = original * (1 - darkening * pupil[..., None]) + (85 + 38 * variant) * glint[..., None]
    return original + mask[..., None] * (edit - original), mask


def flame_edit(pixels, ref, rng, variant):
    h, w = pixels.shape[:2]
    cx, top, wick, radius = coordinates(FLAMES[ref], w, h, flame=True)
    length = wick - top
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    stretch = rng.uniform(1.45, 1.75) + variant * .23
    upper = wick - length * stretch
    old_rgb = pixels.astype(np.float32)
    source_y = wick - (wick - y) / stretch
    source_x = x - rng.uniform(-.17, .17) * radius * (wick - y) / max(length, 1)
    sampled = cv2.remap(pixels, source_x, source_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    mask = ellipse(x, y, cx, (upper + wick) / 2, radius * 1.15, (wick - upper) * .58)
    mask *= np.clip((wick + length * .09 - y) / (length * .20), 0, 1)
    warmed = np.clip((sampled[:, :, 0].astype(np.float32) - .48 * sampled[:, :, 2] - 76) / 60, 0, 1)
    mask *= warmed
    edit = old_rgb + mask[..., None] * (sampled.astype(np.float32) - old_rgb)
    if variant == 2:
        # A smaller tongue appears beside the wick, making the melt line appear to burn.
        side = int(rng.choice([-1, 1]))
        offset = side * radius * rng.uniform(1.25, 1.6)
        branch_y = wick - (wick - y) / .68
        branch_x = x - offset - side * radius * .35 * (wick - y) / length
        branch_pixels = cv2.remap(pixels, branch_x, branch_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        branch = ellipse(x, y, cx + offset, wick - length * .27, radius * .9, length * .47)
        hot = np.clip((branch_pixels[:, :, 0].astype(np.float32) - 185) / 63, 0, 1)
        branch *= .92 * hot * (y <= wick + length * .04)
        edit += branch[..., None] * (branch_pixels.astype(np.float32) - edit)
        mask = np.maximum(mask, branch)
    return edit, mask


def make_variant(pixels, ref, family, variant):
    token = sha256(f"{SEED}/{ref}/{family}/{variant}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(token[:8], "big"))
    if family == "clean":
        return pixels.copy(), np.zeros(pixels.shape[:2], dtype=bool)
    if family == "eye":
        distorted, mask = eye_edit(pixels, ref, rng, variant)
    elif family == "flame":
        distorted, mask = flame_edit(pixels, ref, rng, variant)
    else:
        distorted, mask = texture_edit(pixels, family, rng)
    support = mask > 0
    result = np.rint(np.clip(distorted, 0, 255)).astype(np.uint8)
    result[~support] = pixels[~support]
    changed = np.any(result != pixels, axis=2)
    if not changed.any() or changed.mean() > .32 or np.any(changed & ~support):
        raise ValueError(f"Unexpected pixel change: {ref}/{family}/{variant}.")
    return result, support


def selected_controls(items):
    targets = [r for r, _ in items if r["split"] == "train" and r.get("candidate_group")]
    others = [r for r, _ in items if r["split"] == "train" and not r.get("candidate_group")]
    rank = lambda r: sha256(f"{SEED}/control/{r['ref']}".encode()).digest()
    controls = [r for group in ("A1", "B1", "B2")
                for r in sorted((row for row in targets if row["candidate_group"] == group), key=rank)[:2]]
    for category in sorted({r["category"] for r in others}):
        controls.extend(sorted((r for r in others if r["category"] == category), key=rank)[:4])
    return {r["ref"] for r in controls}


def build_pairs(dataset, output):
    rows = check_dataset(dataset)
    controls = selected_controls(rows)
    assert len(controls) == 26
    if output.exists():
        raise FileExistsError(f"Use a new output folder: {output}")
    for split in ("train", "verification"):
        for folder in ("target", "reference", "mask"):
            (output / split / folder).mkdir(parents=True, exist_ok=True)
    manifest = []
    for row, path in rows:
        ref, split = row["ref"], row["split"]
        if ref in EYES or ref in FLAMES:
            family = "eye" if ref in EYES else "flame"
            schedule = [(family, 1)] if split == "verification" else [(family, 0), (family, 1), (family, 2)]
        else:
            choice = int.from_bytes(sha256(f"{SEED}/{ref}".encode()).digest()[:2], "big") % 20
            family = "smooth" if choice < 14 else "repeat" if choice < 19 else "gloss"
            schedule = [(family, 0)]
        if ref in controls:
            schedule.append(("clean", 0))
        pixels = work_pixels(path)
        for family, variant in schedule:
            sample = f"{ref}-{family}-{variant}"
            reference, support = make_variant(pixels, ref, family, variant)
            original = output / split / "target" / f"{sample}.png"
            condition = output / split / "reference" / f"{sample}.png"
            mask = output / split / "mask" / f"{sample}.png"
            Image.fromarray(pixels).save(original, compress_level=2)
            Image.fromarray(reference).save(condition, compress_level=2)
            Image.fromarray(support.astype(np.uint8) * 255).save(mask)
            original.with_suffix(".txt").write_text(INSTRUCTIONS[family], encoding="utf-8")
            manifest.append({
                "id": sample, "ref": ref, "split": split, "category": row["category"], "family": family,
                "level": variant, "sha256": row["sha256"], "width": pixels.shape[1], "height": pixels.shape[0],
                "mask_fraction": round(float(support.mean()), 6),
                "changed_fraction": round(float(np.any(reference != pixels, axis=2).mean()), 6),
            })
    assert Counter(r["split"] for r in manifest) == {"train": 330, "verification": 30}
    path = output / "pairs.json"
    document = {
        "seed": SEED, "area_side": SIDE, "pairs": manifest,
        "dependencies": {"opencv": cv2.__version__, "numpy": np.__version__, "pillow": pillow_version},
    }
    path.write_text(json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    records = build_pairs(args.dataset.resolve(), args.output.resolve())
    print(Counter((r["split"], r["family"]) for r in records))
