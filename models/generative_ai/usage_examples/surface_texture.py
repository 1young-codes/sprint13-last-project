"""Whole-frame surface editing and validation for texture pairs."""
from io import BytesIO
from math import ceil, sqrt

import cv2
import numpy as np
from PIL import Image, ImageOps


def blur(field, radius):
    return cv2.GaussianBlur(field, (0, 0), float(radius), borderType=cv2.BORDER_REFLECT_101)


def apply_full_texture(original, trait, strength):
    gray = cv2.cvtColor(original, cv2.COLOR_RGB2GRAY).astype(np.float32)
    # Work in source pixels so the cloth grain and thin edges stay in place.
    soft = blur(gray, 1.25)
    detail = gray - soft
    tone = blur(soft, 5)
    envelope = blur(np.abs(detail), 4)
    relative = envelope / (blur(envelope, 15) + 1.4)
    # Leave strong scene edges readable while regularizing the textures around them.
    edge = np.abs(soft - tone)
    weight = 1 / (1 + (edge / 10) ** 2)
    regularity = np.clip((1 - relative) * .45, -.36, .20).astype(np.float32)
    if trait == "grain":
        regularity -= .15
    elif trait in ("uniform", "pores"):
        regularity -= .22
    shift = weight * detail * regularity
    # A shallow tonal curve affects entire surfaces, including smooth backgrounds.
    shift += 2.5 * np.tanh((127 - tone) / 73)
    if trait == "gloss":
        bright = np.clip((tone - np.percentile(tone[::8, ::8], 67)) / 54, 0, 1)
        shift += weight * 4.0 * bright * (1 - bright)
    shift = shift * strength
    output = np.empty_like(original)
    for channel in range(3):
        output[..., channel] = np.clip(np.rint(original[..., channel] + shift), 0, 255)
    return output


def image_canvas(image):
    """Fit the entire source on an API-compatible canvas and record the content rectangle."""
    width, height = image.size
    scale = min(1, sqrt(1572864 / (width * height)), 3000 / max(width, height))
    width, height = max(1, round(width * scale)), max(1, round(height * scale))
    content = image.resize((width, height), Image.Resampling.LANCZOS)
    canvas_width, canvas_height = ceil(max(width, height / 3) / 16) * 16, ceil(max(height, width / 3) / 16) * 16
    if canvas_width * canvas_height < 655360:
        scale = sqrt(655360 / (canvas_width * canvas_height))
        canvas_width, canvas_height = ceil(canvas_width * scale / 16) * 16, ceil(canvas_height * scale / 16) * 16
        scale = min(canvas_width / width, canvas_height / height)
        width, height = round(width * scale), round(height * scale)
        content = image.resize((width, height), Image.Resampling.LANCZOS)
    left, top = (canvas_width - width) // 2, (canvas_height - height) // 2
    pad = ((top, canvas_height - height - top), (left, canvas_width - width - left), (0, 0))
    padded = np.pad(np.asarray(content), pad, mode="edge")
    return Image.fromarray(padded), (left, top, left + width, top + height)


def png_bytes(im):
    data = BytesIO()
    im.save(data, format="PNG", compress_level=1)
    return data.getvalue()


def full_frame_metrics(original, edited):
    if original.size != edited.size:
        raise ValueError("The edited frame must match the original size")
    size = (768, 768)
    a = np.asarray(ImageOps.contain(original, size)).astype(np.float32)
    b = np.asarray(ImageOps.contain(edited, size)).astype(np.float32)
    ga, gb = [np.stack(np.gradient(blur(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY), 3)), axis=-1) for frame in (a, b)]
    norm = float(np.linalg.norm(ga) * np.linalg.norm(gb))
    change = np.mean((b - a) ** 2, axis=2)
    changes = [float(np.sqrt(np.mean(cell)))
               for strip in np.array_split(change, 3, axis=0) for cell in np.array_split(strip, 3, axis=1)
               if cell.size]
    return {
        "rgb_rms": round(float(np.sqrt(np.mean(change))), 4),
        "structure_correlation": round(float(np.sum(ga * gb)) / norm if norm > .001 else 1., 4),
        "luma_mean_delta": round(float(np.mean(cv2.cvtColor(b - a, cv2.COLOR_RGB2GRAY))), 4),
        "changed_grid_cells": sum(cell >= .25 for cell in changes),
        "grid_rms": [round(cell, 4) for cell in changes],
    }
