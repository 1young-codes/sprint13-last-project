"""활용 예시 사진을 인스타그램 비율로 만듭니다 (그래픽 카드 필요).

1. 해석: 사진을 보고 장면 프롬프트를 만듭니다 (plan.py).
2. 생성: 고른 비율에 가장 가까운 SDXL 크기로 MOSS가 그립니다 (settings.toml [ratios]).
3. 비율 맞추기: 제품 마스크로 제품을 찾고, 위쪽에 문구 자리를 남기는 틀을 정합니다 ([framing]).
   해석 모델에게 처음부터 이 구도로 장면을 쓰게 해서, 대부분은 자르기만으로 끝납니다.
   틀이 사진 밖으로 나가면 나간 곳만 Qwen 편집 모델로 채웁니다 (각도 기능의 빈 곳 채우기).
4. 업스케일한 뒤 게시 크기로 맞춥니다.
5. --poster를 주면 이 사진과 크기 그대로 장면 포스터를 만듭니다. 포스터 단계는 비율을 바꾸지 않습니다.

    python -m models.generative_ai.usage_examples.insta_ratio 사진.jpg 4:5 결과폴더 [--usage "회, 구이"] [--seed 1]
           [--poster 상품정보.json]

결과 폴더: generated.png(첫 생성), framed/framed.png(자르기·늘리기), final.png(게시 크기), result.json, poster/.
result.json의 warnings가 있으면 사람이 보고 다시 만들지(--seed를 바꿔) 그대로 쓸지 고릅니다.
"""

import argparse
import gc
import json
import os
from math import ceil, sqrt
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .finish import MODULE, python_for, run_stage
from .settings import PROJECT_ROOT, RATIOS_FILE, condition_prompt, conditions, load_settings, project_path


def product_box(mask: np.ndarray, threshold: float) -> tuple[int, int, int, int] | None:
    """마스크에서 제품의 (왼쪽, 위, 오른쪽, 아래). 제품이 없으면 None."""
    rows, columns = np.nonzero(mask > threshold)
    if not len(rows):
        return None
    return int(columns.min()), int(rows.min()), int(columns.max()) + 1, int(rows.max()) + 1


def place(want: float, length: float, limit: float, lo: float, hi: float) -> float:
    """한 축에서 틀의 시작점. 사진과 가장 많이 겹치게 밀되, 제품 조건(lo~hi)은 지킵니다."""
    a, b = sorted((0, limit - length))
    return min(max(min(max(want, a), b), lo), hi)


def frame(size: tuple[int, int], box, ratio: float, rule: dict) -> tuple[float, float, float, float]:
    """생성 사진 size 안에서 가로/세로가 ratio인 틀 (x, y, 가로, 세로). 사진 밖으로 나간 만큼 늘려야 합니다.
    틀은 사진 안에 들어가는 가장 큰 크기에서 시작하고, 제품이 문구 자리 아래 들어가지 않으면 더 키웁니다."""
    width, height = size
    h = min(height, width / ratio)
    if box is None:
        return (width - h * ratio) / 2, (height - h) / 2, h * ratio, h
    left, top, right, bottom = box
    margin, copy = rule["edge_margin"], rule["copy_height"]
    h = max(h, (bottom - top) / (rule["bottom_y"] - copy), (right - left) / (rule["max_share"] * ratio))
    w = h * ratio
    x = place((left + right - w) / 2, w, width, right - (1 - margin) * w, left - margin * w)
    y = place(bottom - rule["bottom_y"] * h, h, height, bottom - (1 - margin) * h, top - copy * h)
    return x, y, w, h


def extends(size: tuple[int, int], box: tuple[float, float, float, float]) -> bool:
    x, y, w, h = box
    return x < -1 or y < -1 or x + w > size[0] + 1 or y + h > size[1] + 1


def fill_canvas(size: tuple[int, int], box, area: int) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int, int, int]]:
    """틀을 늘려 그릴 캔버스. 화소 수를 area 이하로 줄이고 16의 배수로 올립니다.
    (캔버스 크기, 사진을 줄인 크기, 사진을 놓을 자리와 틀을 잘라낼 상자)를 돌려줍니다."""
    x, y, w, h = box
    scale = min(1, sqrt(area / (w * h)))
    canvas = (ceil(w * scale / 16) * 16, ceil(h * scale / 16) * 16)
    photo = (round(size[0] * scale), round(size[1] * scale))
    return canvas, photo, (round(-x * scale), round(-y * scale), round(w * scale), round(h * scale))


def warnings(size: tuple[int, int], box, framed, rule: dict) -> list[str]:
    """사람이 보고 다시 만들지 고를 일. 비어 있으면 그대로 써도 됩니다."""
    if box is None:
        return ["제품을 찾지 못해 가운데를 기준으로 잘랐어요."]
    notes = []
    if min(box[:2]) <= 1 or box[2] >= size[0] - 1 or box[3] >= size[1] - 1:
        notes.append("생성 사진에서 제품이 가장자리에 잘려 있어, 늘린 부분에 제품 일부가 새로 그려졌어요.")
    x, y, w, h = framed
    inside = max(0, min(x + w, size[0]) - max(x, 0)) * max(0, min(y + h, size[1]) - max(y, 0))
    drawn = 1 - inside / (w * h)
    if drawn > rule["fill_warning_share"]:
        notes.append(f"새로 그린 부분이 사진의 {drawn:.0%}예요. 이음새와 모양을 확인해 주세요.")
    return notes


def framing_hint(post: list[int], rule: dict) -> dict:
    """해석 모델에게 줄 구도 값. 설정의 비율을 백분율로 바꿉니다."""
    width, height = post
    orientation = "square" if width == height else "landscape" if width > height else "portrait"
    return {"orientation": orientation, "share": round(rule["max_share"] * 100),
            "bottom": round(rule["bottom_y"] * 100), "copy": round(rule["copy_height"] * 100)}


def free_gpu() -> None:
    import torch

    gc.collect()
    torch.cuda.empty_cache()


def generate_framed(photo: Image.Image, ratio_name: str, folder: Path, usage: str, seed: int) -> dict:
    """해석, 생성, 비율 맞추기. folder에 generated.png와 framed/framed.png를 저장하고 기록을 돌려줍니다.
    MOSS(약 10GB)와 Qwen(약 16GB)은 L4(23GB)에 같이 올라가지 않아, MOSS를 내린 뒤에 Qwen으로 늘립니다."""
    import torch

    from ..camera_angle_presets.change_camera_angle import load_models
    from ..camera_angle_presets.fill_empty_area import fill_empty_area
    from ..camera_angle_presets.settings import load_settings as angle_settings
    from ..fast_image_generation.moss_image_model import MossImageModel, encode_prompts
    from ..photo_retouch.product_mask import load_mask_model, product_mask
    from .generate import lora_file
    from .plan import Planner

    settings = load_settings()
    gen, rule, ratio = settings["generation"], settings["framing"], settings["ratios"][ratio_name]
    post = ratio["post"]
    plan = Planner().plan(photo, usage, framing_hint(post, rule))
    condition = conditions([gen["default_condition"]])[0]
    prompt = condition_prompt(condition, plan["options"][0]["prompt"])
    embeddings = encode_prompts([gen["negative_prompt"], prompt], project_path("output_dir") / "embeddings")
    model = MossImageModel(lora_file(condition), condition.get("strength", 1.0), RATIOS_FILE)
    seed += gen["seed"]
    image = model.generate(torch.load(embeddings[prompt]), torch.load(embeddings[gen["negative_prompt"]]),
                           *ratio["sdxl"], seed, gen["steps"], gen["cfg"])
    image.save(folder / "generated.png")
    del model
    free_gpu()

    box = product_box(product_mask(load_mask_model(), np.asarray(image, np.float32) / 255), rule["mask_threshold"])
    free_gpu()
    framed = frame(image.size, box, post[0] / post[1], rule)
    x, y, w, h = framed
    if extends(image.size, framed):
        angle = angle_settings()
        canvas_size, photo_size, (left, top, width, height) = fill_canvas(image.size, framed, rule["fill_area"])
        canvas = Image.new("RGB", canvas_size, angle["rotate"]["empty_color"])
        canvas.paste(image.resize(photo_size, Image.LANCZOS), (left, top))
        empty = Image.new("L", canvas_size, 255)
        empty.paste(0, (left, top, left + photo_size[0], top + photo_size[1]))
        qwen = load_models(depth=False, generation=True)["generation"]
        filled = fill_empty_area(qwen, canvas, empty, plan["options"][0]["prompt"], seed, angle["generation"]["steps"])
        del qwen
        free_gpu()
        result = filled.crop((0, 0, width, height))
    else:
        result = image.crop((max(0, round(x)), max(0, round(y)), min(image.width, round(x + w)),
                             min(image.height, round(y + h))))
    (folder / "framed").mkdir()
    result.save(folder / "framed" / "framed.png")
    return {"ratio": ratio_name, "post": post, "sdxl": ratio["sdxl"], "seed": seed, "prompt": prompt,
            "product_box": box, "frame": [round(v, 1) for v in framed], "extended": extends(image.size, framed),
            "warnings": warnings(image.size, box, framed, rule)}


def make(photo: Image.Image, ratio_name: str, folder: Path, usage: str = "", seed: int = 0) -> dict:
    folder.mkdir(parents=True, exist_ok=False)
    info = generate_framed(photo, ratio_name, folder, usage, seed)
    finish = load_settings()["finish"]
    run_stage([python_for("upscale"), "-m", f"{MODULE}.upscales.run_model", finish["upscale_model"],
               "--input", str(folder / "framed"), "--scale", str(finish["upscale_scale"]),
               "--output", str(folder / "upscaled")])
    Image.open(folder / "upscaled" / "framed.png").convert("RGB").resize(info["post"], Image.LANCZOS).save(
        folder / "final.png")
    (folder / "result.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    return info


def poster_command(folder: Path, fields: Path, post: list[int]) -> list[str]:
    return [python_for("poster"), "-m", f"{MODULE}.ad_layers.studio", str(folder.resolve() / "final.png"),
            str(fields.resolve()), str(folder.resolve() / "poster"), "--canvas", f"{post[0]}x{post[1]}"]


def main():
    parser = argparse.ArgumentParser(description="활용 예시 사진을 인스타그램 비율로 만듭니다")
    parser.add_argument("photo", type=Path, help="상품 원본 사진")
    parser.add_argument("ratio", choices=load_settings()["ratios"], help="게시 비율")
    parser.add_argument("output", type=Path, help="새 결과 폴더")
    parser.add_argument("--usage", default="", help="활용 예시 (예: 회, 구이)")
    parser.add_argument("--seed", type=int, default=0, help="설정의 시드에 더할 값. 다시 만들 때 바꿉니다")
    parser.add_argument("--poster", type=Path, metavar="FIELDS_JSON", help="상품명과 가격 JSON. 주면 장면 포스터까지 만듭니다")
    args = parser.parse_args()
    with Image.open(args.photo) as source:
        photo = ImageOps.exif_transpose(source).convert("RGB")
    info = make(photo, args.ratio, args.output, args.usage, args.seed)
    print(json.dumps(info, ensure_ascii=False, indent=2))
    for note in info["warnings"]:
        print(f"[확인] {note} 다시 만들려면 --seed를 바꿔 실행하세요.")
    if args.poster is not None:
        # 자식 프로세스로 띄우면 이 프로세스가 쥔 시스템 메모리(생성 모델 두 개를 올렸던 몫)에 포스터 모델이 더해져
        # VM 15GB를 넘습니다 (12/6 강제 종료). 이 프로세스를 포스터로 바꿔 메모리를 모두 돌려준 뒤 시작합니다.
        command = poster_command(args.output, args.poster, info["post"])
        print("[실행]", " ".join(command), flush=True)
        os.chdir(PROJECT_ROOT)
        os.execv(command[0], command)


if __name__ == "__main__":
    main()
