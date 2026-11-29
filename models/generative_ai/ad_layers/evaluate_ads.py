"""완성 광고 폴더를 목표 광고에서 뽑은 기준으로 잽니다.

목표 광고 8장(제목 폭 55~85%, 또는 은행 광고처럼 폭은 좁아도 글자가 아주 큼, 글자 뒤 균일한 면,
사진이 화면 전체)을 분해해 얻은 기준입니다.
    python -m models.generative_ai.ad_layers.evaluate_ads <광고 폴더>...
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from .layers import compose, load_layout
from .typeset import contrast, relative_luminance, subject_mask

HEADLINE_WIDTH = 0.45   # 광고 하나의 제목 폭 하한(목표 광고 최솟값 근처)
HEADLINE_SIZE = 0.11    # 폭이 좁아도 이만큼(캔버스 높이 대비) 큰 글자면 제목이 충분히 셉니다
MEDIAN_WIDTH = 0.55     # 여러 광고 제목 폭 중앙값의 하한
LINE_CONTRAST = 3.0     # 줄마다 글자색과 바로 밑 배경의 대비 중앙값 하한


def lines_of(layout):
    return [line for text in layout["texts"] for line in text.get("lines", (text,))]


def rgb_of(css):
    return np.array([float(v) for v in css[css.index("(") + 1:css.index(")")].split(",")[:3]], np.float32)


def evaluate(folder: Path) -> dict:
    layout = load_layout(folder)
    width, height = layout["size"]
    base = np.asarray(compose(layout | {"texts": []}, folder).convert("RGB"))
    subject = subject_mask(folder, layout)
    art = layout["artwork"]
    heads = [line for line in lines_of(layout) if line["role"].startswith("headline")]
    head_width = max(line["w"] - 2 * line.get("pad", 0) for line in heads) / width
    worst, covered = 99.0, 0
    for line in lines_of(layout):
        with Image.open(folder / line["file"]) as layer:
            ink = np.asarray(layer.getchannel("A")) > 128
        x, y = line["x"], line["y"]
        area = np.s_[max(0, y):y + line["h"], max(0, x):x + line["w"]]
        ink = ink[:base[area].shape[0], :base[area].shape[1]]
        covered += int((subject[area][:ink.shape[0], :ink.shape[1]] & ink).sum())
        if line["role"] != "price" and ink.any():  # 가격은 상품 색에서 고른 강조색
            pad = line.get("pad", 0)
            under = base[max(0, y + pad):y + line["h"] - pad, max(0, x + pad):x + line["w"] - pad]
            value = np.median(contrast(relative_luminance(rgb_of(line["color"])),
                                       relative_luminance(under.reshape(-1, 3).astype(np.float32))))
            worst = min(worst, float(value))
    full_bleed = art["x"] <= 0 and art["y"] <= 0 and art["x"] + art["w"] >= width and art["y"] + art["h"] >= height
    head_size = max(line.get("max_font_size", 0) for line in heads) / height
    checks = {"head_width": head_width >= HEADLINE_WIDTH or head_size >= HEADLINE_SIZE, "contrast": worst >= LINE_CONTRAST,
              "clear_of_product": covered == 0, "full_bleed": full_bleed and not layout.get("graphic")}
    return {"name": folder.name, "head_width": round(head_width, 2),
            "head_size": round(head_size, 3),
            "worst_contrast": round(worst, 2), "covered_px": covered, "passed": all(checks.values()),
            "failed": [key for key, ok in checks.items() if not ok]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    results = [evaluate(folder) for folder in parser.parse_args().folders if (folder / "layout.json").is_file()]
    for row in results:
        print(f"{row['name'][:34]:34} 제목폭 {row['head_width']:.2f} 글자 {row['head_size']:.3f} "
              f"최저대비 {row['worst_contrast']:5.2f} 겹침 {row['covered_px']:5d} "
              f"{'통과' if row['passed'] else '미달 ' + ','.join(row['failed'])}")
    if results:
        median = float(np.median([row["head_width"] for row in results]))
        print(f"제목 폭 중앙값 {median:.2f} ({'통과' if median >= MEDIAN_WIDTH else '미달'}, 기준 {MEDIAN_WIDTH})")


if __name__ == "__main__":
    main()
