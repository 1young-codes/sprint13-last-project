"""비교 보드, 정적 검수 페이지와 익명 모델 평가."""

import hashlib
from html import escape
import json
from pathlib import Path
from urllib.parse import quote

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from ..photo_retouch.interpret import parse_json
from .brief import case_id
from .cutout import render_checkerboard, render_profile_avatar
from .settings import load_settings, read_toml, save_json

PREVIEWS = (("raw.png", "Original"), ("checker.png", "Transparency"),
            ("on_dark.png", "Dark background"), ("avatar_64.png", "64px profile"))
HTML_PREVIEWS = (("raw.png", "Original", "logo"), ("checker.png", "Transparency", "logo"),
                 ("on_dark.png", "Dark background", "logo"),
                 ("avatar_64_light.png", "64px profile (light)", "avatar"),
                 ("avatar_64_dark.png", "64px profile (dark)", "avatar"))
SCORES = ("industry_fit", "simplicity", "clean_background", "text_accuracy", "no_extra_text", "cutout_quality")


def _load_avatar_pair(directory: Path) -> list[tuple[str, Image.Image]]:
    avatars = []
    light_path = directory / "avatar_64_light.png"
    dark_path = directory / "avatar_64_dark.png"
    fallback = directory / "avatar_64.png"
    source_rgba = directory / "normalized.png"
    if not source_rgba.is_file():
        source_rgba = directory / "transparent.png"
    if light_path.is_file():
        with Image.open(light_path) as image:
            avatars.append(("Light", image.convert("RGBA")))
    elif fallback.is_file():
        with Image.open(fallback) as image:
            avatars.append(("Light", image.convert("RGBA")))
    if dark_path.is_file():
        with Image.open(dark_path) as image:
            avatars.append(("Dark", image.convert("RGBA")))
    elif source_rgba.is_file():
        with Image.open(source_rgba) as image:
            avatars.append(("Dark", render_profile_avatar(image.convert("RGBA"), bg_color="#181818")))
    for _, image in avatars:
        image.thumbnail((64, 64))
    return avatars


def build_comparison_board(case_id: str, brief: dict, model_dirs: dict[str, Path], out_path: Path) -> Path:
    cell, header, row_height = 256, 42, 298
    board = Image.new("RGB", (cell * 4, header + row_height * len(model_dirs)), "#eeeeee")
    draw = ImageDraw.Draw(board)
    draw.text((12, 12), case_id, fill="black")
    for row, (name, directory) in enumerate(model_dirs.items()):
        y = header + row * row_height
        draw.text((12, y + 5), name, fill="black")
        for column, (filename, label) in enumerate(PREVIEWS):
            path = directory / filename
            x = column * cell
            draw.text((x + 12, y + 25), label, fill="black")
            if filename == "avatar_64.png":
                avatars = _load_avatar_pair(directory)
                if not avatars:
                    draw.text((x + 12, y + 80), "Missing", fill="#aa0000")
                    continue
                gap = 16
                total_width = sum(image.width for _, image in avatars) + gap * (len(avatars) - 1)
                cursor_x = x + (cell - total_width) // 2
                top_y = y + 48 + (cell - 16 - 64) // 2
                for variant, avatar in avatars:
                    board.paste(avatar, (cursor_x, top_y), avatar.getchannel("A"))
                    draw.text((cursor_x + 16, top_y + avatar.height + 6), variant, fill="#555555")
                    cursor_x += avatar.width + gap
                continue
            if path.is_file():
                with Image.open(path) as source:
                    picture = render_checkerboard(source) if source.mode == "RGBA" else source.convert("RGB")
                    picture = ImageOps.contain(picture, (cell - 16, cell - 16))
                board.paste(picture, (x + (cell - picture.width) // 2,
                                      y + 48 + (cell - 16 - picture.height) // 2))
            else:
                draw.text((x + 12, y + 80), "Missing", fill="#aa0000")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    board.save(out_path)
    return out_path


def build_html_report(briefs_data: dict, output_dir: Path, models: tuple[str, ...]) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sections, groups, cases = [], set(), []
    for job in briefs_data["jobs"]:
        identifier = case_id(job["id"])
        group = job.get("group", "single")
        groups.add(group)
        directories = {name: output_dir / identifier / name for name in models}
        board = build_comparison_board(identifier, job["brief"], directories, output_dir / "boards" / f"{identifier}.png")
        missing = [name for name, directory in directories.items() if not (directory / "transparent.png").is_file()]
        cases.append({"id": identifier, "group": group, "missing_models": missing})
        rows = []
        for name, directory in directories.items():
            cells = []
            for filename, label, css_class in HTML_PREVIEWS:
                target = directory / filename
                if filename == "avatar_64_light.png" and not target.exists():
                    target = directory / "avatar_64.png"
                source = quote(target.relative_to(output_dir).as_posix())
                if target.exists():
                    cells.append(f'<figure><img src="{source}" alt="{escape(label)}" loading="lazy" '
                                 f'class="{css_class}"><figcaption>{escape(label)}</figcaption></figure>')
                else:
                    cells.append(f'<p>{escape(label)}: 생성 전</p>')
            rows.append(f'<div class="model"><h3>{escape(name)}</h3><div class="images">{"".join(cells)}</div></div>')
        owner = job["owner_input"]
        sections.append(f'<section data-group="{escape(group, quote=True)}"><h2>{escape(identifier)} · '
                        f'{escape(owner["store_name"])}</h2><p>{escape(group)} · <span class="badge">'
                        f'{escape(owner["logo_type"])}</span> · {escape(owner["category"])}</p>'
                        f'<p>{escape(job["brief"]["concept_ko"])}</p>{"".join(rows)}'
                        f'<details><summary>프롬프트·네거티브 확인</summary><h3>긍정 지시</h3><pre>{escape(job["prompt"])}</pre>'
                        f'<h3>부정 지시</h3><pre>{escape(job["negative_prompt"])}</pre></details>'
                        f'<a href="{quote(board.relative_to(output_dir).as_posix())}">비교 보드 PNG</a></section>')
    options = '<option value="">모든 업종군</option>' + "".join(
        f'<option value="{escape(group, quote=True)}">{escape(group)}</option>' for group in sorted(groups))
    page = '''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>자영업자 로고 비교</title><style>body{font-family:system-ui,sans-serif;margin:24px;color:#222;background:#f5f5f5}
section{padding:20px;margin:20px 0;background:white;border:1px solid #ccc;border-radius:12px}section[hidden]{display:none}
.images{display:flex;gap:16px;flex-wrap:wrap}figure{margin:0}img.logo{width:210px;height:210px;object-fit:contain}
img.avatar{width:64px;height:64px}pre{white-space:pre-wrap;overflow-wrap:anywhere}.badge{background:#eee;padding:4px}
select{padding:10px;font:inherit}a{display:inline-block;padding:10px 0}</style><h1>자영업자 로고 비교</h1>
<label for="group">업종군 필터 </label><select id="group">''' + options + '</select>' + "".join(sections) + '''
<script>document.getElementById('group').addEventListener('change', e => {
document.querySelectorAll('section').forEach(s => {s.hidden=!!e.target.value && s.dataset.group!==e.target.value;});});</script></html>'''
    path = output_dir / "report.html"
    path.write_text(page, encoding="utf-8")
    save_json(output_dir / "summary.json", {"case_count": len(cases), "models": list(models), "cases": cases,
                                          "complete_cases": sum(not case["missing_models"] for case in cases)})
    return path


def evaluate_pairs(ai, briefs_data: dict, output_dir: Path, models: tuple[str, ...]) -> dict:
    if len(models) < 2 or len(set(models)) != len(models):
        raise ValueError("서로 다른 모델 두 개 이상이 필요합니다")
    settings = load_settings()
    path = output_dir / "eval_scores.json"
    results = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"cases": {}}
    prompt = read_toml("prompts.toml")["evaluate"]["system"]
    for job in briefs_data["jobs"]:
        identifier = case_id(job["id"])
        previous = results["cases"].get(identifier)
        if previous and set(previous["model_mapping"].values()) == set(models):
            continue
        # 고정 해시로 순서를 섞되 모델 이름은 평가 이미지와 요청에서 숨깁니다.
        order = sorted(models, key=lambda name: hashlib.sha256(f"{identifier}:{name}".encode()).digest())
        mapping = {chr(65 + index): name for index, name in enumerate(order)}
        images = []
        for label, name in mapping.items():
            directory = output_dir / identifier / name
            if any(not (directory / filename).is_file() for filename, _ in PREVIEWS):
                raise ValueError(f"{identifier}/{name}: 평가용 미리보기가 없습니다")
            board = build_comparison_board(identifier, job["brief"], {label: directory},
                                           output_dir / "eval_boards" / f"{identifier}-{label}.png")
            with Image.open(board) as image:
                images.append(np.asarray(image.convert("RGB")))
        request = prompt + "\n" + json.dumps({"owner_input": job["owner_input"], "brief": job["brief"],
                                              "candidate_order": list(mapping)}, ensure_ascii=False)
        answer = parse_json(ai.ask("logo_evaluate", images, request, model=settings["interpret"]["review_model"]))
        candidates = answer.get("candidates")
        if not isinstance(candidates, dict) or set(candidates) != set(mapping):
            raise ValueError("평가 후보가 응답과 다릅니다")
        for scores in candidates.values():
            if (not isinstance(scores, dict) or set(scores) != {*SCORES, "comment_ko"}
                    or any(type(scores.get(key)) is not int or not 1 <= scores[key] <= 5 for key in SCORES)
                    or not isinstance(scores.get("comment_ko"), str) or not scores["comment_ko"].strip()):
                raise ValueError("평가 점수는 1~5 정수와 한국어 평이어야 합니다")
        results["cases"][identifier] = {"model_mapping": mapping, "candidates": candidates}
        save_json(path, results)
    results["model_means"] = {}
    for name in models:
        scores = [entry["candidates"][label] for entry in results["cases"].values()
                  for label, mapped in entry["model_mapping"].items() if mapped == name]
        if scores:
            results["model_means"][name] = {key: float(np.mean([score[key] for score in scores])) for key in SCORES}
    save_json(path, results)
    return results
