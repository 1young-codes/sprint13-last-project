"""Texture edits on aligned photos at their native dimensions."""

from io import BytesIO
from math import ceil, sqrt

import cv2
import numpy as np
from PIL import Image

cv2.setNumThreads(1)
LUMA = np.array([.2126, .7152, .0722], dtype=np.float32)


def blur(field, radius):
    return cv2.GaussianBlur(field, (0, 0), radius)


def suggest_region(image):
    """Find a textured interior patch and keep room for contextual image editing."""
    thumb = image.copy()
    thumb.thumbnail((576, 576), Image.Resampling.LANCZOS)
    luminance = np.asarray(thumb, dtype=np.float32) @ LUMA
    h, w = luminance.shape
    side = min(640, round(min(image.size) * .28))
    sx, sy = max(6, round(side * w / image.width)), max(6, round(side * h / image.height))
    band = np.abs(luminance - blur(luminance, 2.4))
    edge = np.abs(luminance - blur(luminance, 7))
    useful = np.minimum(band, 7) * (luminance > 22) * (luminance < 238)
    score = cv2.blur(useful - np.maximum(edge - 16, 0) * .12, (sx, sy))
    yy, xx = np.ogrid[:h, :w]
    score *= np.exp(-1.6 * ((xx / w - .5)**2 + (yy / h - .51)**2))
    score[:h//5] = score[-h//5:] = -np.inf
    score[:, :w//5] = score[:, -w//5:] = -np.inf
    y, x = np.unravel_index(np.argmax(score), score.shape)
    left = min(image.width - side, max(0, round(x * image.width / w - side / 2)))
    top = min(image.height - side, max(0, round(y * image.height / h - side / 2)))
    return left, top, left + side, top + side


def region_mask(patch):
    """Feather inward and protect strong boundaries such as labels or silhouettes."""
    h, w = patch.shape[:2]
    yy, xx = np.ogrid[-1:1:complex(h), -1:1:complex(w)]
    core = np.clip((1 - xx*xx - yy*yy) / .52, 0, 1)
    guide = blur(patch.astype(np.float32) @ LUMA, max(.9, min(w, h) / 170))
    gx = cv2.Sobel(guide, cv2.CV_32F, 1, 0, scale=.125)
    gy = cv2.Sobel(guide, cv2.CV_32F, 0, 1, scale=.125)
    edge = cv2.dilate(cv2.magnitude(gx, gy), np.ones((3, 3), dtype=np.uint8))
    alpha = core * core * (3 - 2 * core) * np.clip((22 - edge) / 16, 0, 1)
    return np.rint(alpha * 255).astype(np.uint8)


def linear_rgb(patch):
    rgb = patch.astype(np.float32) / 255
    return np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055)**2.4)


def srgb(rgb):
    rgb = np.clip(rgb, 0, 1)
    rgb = np.where(rgb <= .0031308, 12.92 * rgb, 1.055 * rgb**(1/2.4) - .055)
    return np.rint(rgb * 255).astype(np.uint8)


def equalize_pores(rgb, luminance, visible, radius, strength):
    """Reduce variation in the size of existing, confidently isolated pores."""
    residual = luminance - blur(luminance, 4 * radius)
    threshold = np.quantile(residual[visible], .22)
    dark = (residual < min(-.012, threshold)) & visible
    count, _, stats, centers = cv2.connectedComponentsWithStats(dark.astype(np.uint8))
    valid = []
    for (x, y, w, h, area), (cx, cy) in zip(stats[1:count], centers[1:count]):
        if min(w, h) >= 3 and 8 <= area <= 450 * radius**2 and .5 < w/h < 2.0:
            valid.append((x, y, w, h, area, cx, cy))
    if len(valid) < 5:
        return None
    target = np.median([sqrt(row[4]) for row in valid])
    result = rgb.copy()
    for x, y, w, h, area, cx, cy in valid:
        margin = max(4, round(.35 * max(w, h)))
        x0, y0 = max(0, x-margin), max(0, y-margin)
        x1, y1 = min(rgb.shape[1], x+w+margin), min(rgb.shape[0], y+h+margin)
        scale = float(np.clip(1 + strength*(target / sqrt(area)-1), .76, 1.27))
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        edited = cv2.remap(rgb, (cx+(xx-cx)/scale).astype(np.float32),
                           (cy+(yy-cy)/scale).astype(np.float32), cv2.INTER_LINEAR)
        distance = np.hypot((xx-cx)/max(3, w*.72), (yy-cy)/max(3, h*.72))
        alpha = np.clip(1 - distance**2, 0, 1)
        result[y0:y1, x0:x1] += (edited-rgb[y0:y1, x0:x1]) * alpha[..., None]
    return result


def apply_texture(patch, mask, trait, strength, seed):
    rgb = linear_rgb(patch)
    luma = rgb @ LUMA
    visible = mask >= 80
    if np.count_nonzero(visible) < 64:
        raise ValueError("Texture mask has no usable interior")
    unit = max(1., min(patch.shape[:2]) / 280)
    mid = blur(rgb, 2.1 * unit)
    detail = rgb - mid
    if trait == "gloss":
        tone = blur(luma, 6 * unit)
        low, high = np.quantile(tone[visible], (.57, .96))
        if high - low < .007:
            raise ValueError("No existing highlight in the surface")
        shoulder = np.clip((tone-low)/(high-low), 0, 1)
        core = shoulder**.7
        # The existing bright pixels supply the hue of the expanded reflection.
        illuminant = np.median(rgb[visible & (tone >= high)], axis=0)
        illuminant /= max(float(illuminant.max()), .01)
        result = rgb + (illuminant-rgb) * (.28 * strength * core[..., None])
    elif trait == "grain":
        rng = np.random.default_rng(seed)
        step = int(rng.uniform(3.7, 7.2) * unit)
        h, w = luma.shape
        yy, xx = np.mgrid[:h, :w].astype(np.float32)
        dx, dy = (step, 1) if rng.integers(2) else (1, step)
        drift = np.sin(yy/(19*unit) + xx/(23*unit)) * unit * 1.4
        donor = cv2.remap(detail, xx + dx + drift, yy + dy - drift, cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT_101)
        result = rgb + strength * .58 * (donor - .45*detail)
    elif trait == "pores":
        result = equalize_pores(rgb, luma, visible, unit, strength)
        if result is None:
            raise ValueError("Too few isolated pores in the selected bread surface")
    else:
        # Level the contrast envelope of the existing relief while retaining its spatial phase.
        envelope = blur(np.abs(detail @ LUMA), 7 * unit)
        typical = np.median(envelope[visible])
        ratio = np.clip((typical+.003)/(envelope+.003), .55, 1.55)
        result = rgb + strength * (ratio[..., None]-1) * detail
        tone = blur(luma, 6 * unit)
        baseline = np.median(tone[visible])
        result -= (.16 * strength * np.clip(tone-baseline, -.22, .22))[..., None]
    return srgb(result)


def blend(original, edited, mask):
    alpha = mask.astype(np.float32)[..., None] / 255
    result = np.rint(original + (edited.astype(np.float32) - original) * alpha).astype(np.uint8)
    result[mask == 0] = original[mask == 0]
    return result


def transport_tile(image, box, mask):
    """Build an API canvas from native pixels. Padding is removed before assembly."""
    x0, y0, x1, y1 = box
    cx, cy = (x0+x1)//2, (y0+y1)//2
    w = min(image.width, max(864, x1-x0+256))
    h = min(image.height, max(864, y1-y0+256))
    x = min(max(0, cx-w//2), image.width-w)
    y = min(max(0, cy-h//2), image.height-h)
    crop = np.asarray(image.crop((x, y, x+w, y+h)))
    canvas_w, canvas_h = max(832, ceil(w/16)*16), max(832, ceil(h/16)*16)
    tile = np.pad(crop, ((0, canvas_h-h), (0, canvas_w-w), (0, 0)), mode="edge")
    alpha = np.full((canvas_h, canvas_w, 4), 255, dtype=np.uint8)
    roi = (slice(y0-y, y1-y), slice(x0-x, x1-x))
    alpha[roi + (3,)] = np.where(mask > 0, 0, 255)
    return Image.fromarray(tile), Image.fromarray(alpha), roi


def png_bytes(im):
    data = BytesIO()
    im.save(data, format="PNG", compress_level=1)
    return data.getvalue()


def structure_metrics(original, edited, mask):
    region = mask > 60
    if not region.any():
        raise ValueError("No visible texture mask")
    a, b = blur(original.astype(np.float32) @ LUMA, 5), blur(edited.astype(np.float32) @ LUMA, 5)
    ga = np.stack(np.gradient(a), axis=-1)[region]
    gb = np.stack(np.gradient(b), axis=-1)[region]
    norm = float(np.linalg.norm(ga) * np.linalg.norm(gb))
    direction = float(np.sum(ga * gb)) / norm if norm > .001 else 1.
    delta = edited.astype(np.float32) - original
    return {
        "rgb_rms": round(float(np.sqrt(np.mean(delta[region]**2))), 4),
        "structure_correlation": round(direction, 4),
        "luma_mean_delta": round(float(np.mean((b-a)[region])), 4),
        "changed_pixels": int(np.count_nonzero(np.any(edited != original, axis=2))),
    }
