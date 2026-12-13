"""맞게 생성된 줄을 살린 레터링과 전체 재조판을 실제 합성 크기로 비교합니다."""

import numpy as np
from PIL import Image, ImageOps

from ..photo_retouch.interpret import parse_json
from .layers import to_float
from .studio import phone_preview


def line_zones(alpha, rhythm):
    """두 행 사이에 빈 길이 없으면 글자를 가르지 않습니다."""
    mask = np.asarray(alpha) > 127
    if not mask.any():
        return []
    # 굽은 제목은 수평 절단선 대신 기준선을 따라 두 줄 사이의 빈 공간을 찾습니다.
    yy, xx = np.nonzero(np.asarray(alpha) > 8)
    x = (np.arange(alpha.width) - xx.min()) / max(1, np.ptp(xx))
    bend = 4 * (x - 0.5) ** 2 - 0.5 if rhythm in ("arch", "bowl") else x - 0.5
    sign = {"arch": 1, "fall": 1, "rise": -1, "bowl": -1}.get(rhythm, 0)
    for strength in (0, 0.19, 0.16, 0.22) if sign else (0,):
        offset = np.rint(bend * np.ptp(yy) * sign * strength).astype(int)
        heights = yy - offset[xx]
        mid = (heights.min() + heights.max()) / 2
        blank = np.setdiff1d(np.arange(heights.min(), heights.max()), heights)
        gaps = blank[abs(blank - mid) < np.ptp(heights) * 0.18]
        if gaps.size:
            line = gaps[np.argmin(abs(gaps - mid))]
            first = np.arange(alpha.height)[:, None] < line + offset
            if (first & mask).any() and (~first & mask).any():
                return [first, ~first]
    return []


def proof_lines(alpha):
    """밑그림과 실제로 인쇄된 글줄의 기울기가 달라도 획이 없는 행간을 찾습니다."""
    mask = alpha.getchannel("A")
    rows = np.flatnonzero(np.any(np.asarray(mask), axis=1))
    gaps = np.flatnonzero(np.diff(rows) > 1)
    if gaps.size:
        split = min(((int(rows[i]) + int(rows[i + 1])) // 2 for i in gaps),
                    key=lambda n: abs(2 * n - int(rows[0]) - int(rows[-1])))
        return [alpha.crop((0, y, mask.width, end)) for y, end in ((0, split), (split, mask.height))]
    for shape in ("rise", "fall", "arch", "bowl"):
        zones = line_zones(mask, shape)
        if zones:
            return [Image.fromarray(np.asarray(alpha) * zone[:, :, None]) for zone in zones]
    return []


def read_intact_line(ai, alpha, lines, seen, rule, *, read, strokes, normalize, disputed=()):
    """두 행 사이에 절단해도 되는 여백이 있고 한 줄만 맞을 때 그 줄을 별도로 검증합니다."""
    if len(lines) != 2 or not seen:
        return None
    # 문장 전체는 맞게 추론했지만 문맥을 가리자 틀린 받침이 드러나는 경우가 있습니다.
    # 실제로 잘못 그린 음절이 들어간 행은 제외하고 다른 행만 아래에서 다시 읽습니다.
    if disputed and normalize("".join(seen)) == normalize("".join(lines)):
        matches = [i for i, text in enumerate(lines) if not set(normalize(text)).intersection(disputed)]
    elif len(seen) == 2:
        matches = [i for i, (text, actual) in enumerate(zip(lines, seen))
                   if normalize(actual) == normalize(text) and not set(normalize(text)).intersection(disputed)]
    else:
        return None
    if len(matches) != 1:
        return None
    rows = proof_lines(alpha)
    if not rows:
        return None
    index = matches[0]
    row = rows[index]
    bounds = row.getbbox()
    if not bounds:
        return None
    crop = row.crop(bounds)
    proof = ImageOps.expand(ImageOps.invert(crop.getchannel("A")), border=16, fill=255).convert("RGB")
    expected = [lines[index]]
    wrong, _ = read(ai, proof, expected, rule)
    if wrong is not None or strokes(ai, crop, expected, rule) is not None:
        return None
    return index, crop.getchannel("A")


def replace_line(typeset, geometry, index, glyphs):
    """교체하는 행의 자리와 정렬을 지키고 원래 획의 가로세로 비를 보존합니다."""
    top, bottom = geometry["line_bounds"][index]
    area = (0, top, typeset.width, bottom)
    region = ImageOps.invert(typeset.crop(area).convert("L")).getbbox()
    if not region or not glyphs.getbbox():
        return None
    left, y1, right, y2 = region
    form = ImageOps.contain(glyphs, (right - left, y2 - y1), Image.Resampling.LANCZOS)
    align = geometry["aligns"][index]
    x = {"left": left, "right": right - form.width}.get(align, (left + right - form.width) // 2)
    y = top + (y1 + y2 - form.height) // 2
    result = typeset.copy()
    result.paste("white", area)
    result.paste("black", (x, y, x + form.width, y + form.height), form)
    return result


def compare_lettering(ai, guide, first, second, preview, rule, folder, seed, line=None):
    """판독 정답이나 서체 설명 없이 실제 원고와 두 가지 조판을 대조합니다."""
    if line is None:
        names = ("generated", "typeset")
        choices = {"first": names[0], "second": names[1], "tie": names[0]}
        prompt = rule["title_options_prompt"]
    else:
        names = ("typeset", "mixed")
        choices = {key: key for key in names}
        prompt = rule["lettering_options_prompt"]
    record = {"pick": names[0], "files": {}}
    if line is not None:
        record["verified_line"] = line + 1
    images = [guide]
    for name, raw in zip(names, (first, second)):
        sample = phone_preview([preview(raw)])
        for k, im in ((name, raw), (name + "_preview", sample)):
            path = folder / f"lettering_s{seed}_{k}.png"
            im.save(path)
            record["files"][k] = path.name
        images.extend([raw, sample])
    try:
        answer = parse_json(ai.ask("poster_lettering_options", [to_float(im) for im in images],
                                   prompt, model=rule["check_model"]))
    except ValueError:
        answer = None
    if (isinstance(answer, dict) and isinstance(answer.get("pick"), str) and answer["pick"] in choices
            and isinstance(answer.get("reason"), str) and answer["reason"].strip()):
        record["reason"] = answer["reason"].strip()
        if line is not None or answer.get("risk") == "":
            record["pick"] = choices[answer["pick"]]
        elif isinstance(answer.get("risk"), str):
            record["risk"] = answer["risk"]
    else:
        record["reason"] = "비교 응답이 불명확해 첫 시안부터 다시 검수"
    return record
