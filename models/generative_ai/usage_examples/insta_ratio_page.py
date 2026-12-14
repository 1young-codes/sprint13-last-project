"""인스타그램 비율 결과를 사람이 판정하는 페이지를 만듭니다: index.html 하나와 이미지들. 파일을 바로 열어 씁니다.

    python -m models.generative_ai.usage_examples.insta_ratio_page 결과폴더 원본사진폴더 페이지폴더

결과폴더/<사진 이름>/<비율, 예: 4x5>/ 에 insta_ratio.py의 결과(generated.png, final.png, result.json, poster/)가 있어야 합니다.
"""

import argparse
import html
import json
import shutil
from pathlib import Path

from PIL import Image

from .settings import load_settings

CSV_FIELDS = ["평가자", "사진", "비율", "판정", "경고"]
VERDICTS = ["그대로 씀", "다시 생성", "못 씀"]

PAGE = """<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>인스타그램 비율 결과 판정</title>
<style>
:root {{ color-scheme: light dark; --line: #8884; --muted: #888; }}
body {{ font: 15px/1.5 system-ui, sans-serif; margin: 0 auto; max-width: 1600px; padding: 24px; }}
h1 {{ font-size: 22px; margin: 0 0 4px; }}
.bar {{ position: sticky; top: 0; display: flex; gap: 12px; align-items: center; flex-wrap: wrap;
       padding: 12px 0; background: Canvas; border-bottom: 1px solid var(--line); z-index: 1; }}
input, select, button {{ font: inherit; padding: 4px 8px; }}
.muted {{ color: var(--muted); }}
section {{ border-bottom: 1px solid var(--line); padding: 20px 0; }}
h2 {{ font-size: 17px; margin: 0 0 8px; }}
.source img {{ height: 160px; border-radius: 6px; cursor: zoom-in; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 20px; margin-top: 12px; }}
.card h3 {{ font-size: 16px; margin: 0 0 6px; }}
.pair {{ display: grid; grid-template-columns: 1fr 1fr; gap: 6px; align-items: start; }}
.pair img, .first img {{ width: 100%; border-radius: 6px; cursor: zoom-in; display: block; }}
.first {{ width: 45%; margin-bottom: 6px; }}
.label {{ font-size: 12px; color: var(--muted); }}
.warn {{ font-size: 13px; color: #c60; margin: 6px 0; }}
#zoom {{ position: fixed; inset: 0; background: #000e; display: none; align-items: center; justify-content: center;
        cursor: zoom-out; z-index: 2; }}
#zoom img {{ max-width: 96vw; max-height: 94vh; }}
#zoom.open {{ display: flex; }}
</style></head><body>
<h1>인스타그램 비율 결과 판정</h1>
<p class="muted">사진마다 비율 다섯 가지를 봅니다. 첫 생성(SDXL 크기) → 비율 맞춘 사진 → 포스터 순서입니다.
제품이 잘리거나, 늘려 그린 곳의 이음새가 보이거나, 문구 자리가 막혔는지 보고 판정을 고르세요. 사진을 누르면 크게 보입니다.</p>
<div class="bar"><label>평가자 이름 <input id="who" placeholder="이름"></label>
<span id="count" class="muted"></span><button id="save">CSV 저장</button><span id="saved" class="muted"></span></div>
{sections}
<div id="zoom"><img alt=""></div>
<script>
const DATA = {data};
const key = "insta-ratio:" + location.pathname;
const saved = JSON.parse(localStorage.getItem(key) || "{{}}");
const who = document.getElementById("who");
who.value = saved.who || "";
const selects = [...document.querySelectorAll("select")];
function store() {{
  const picks = {{}};
  selects.forEach(s => {{ if (s.value) picks[s.name] = s.value; }});
  localStorage.setItem(key, JSON.stringify({{who: who.value, picks}}));
  document.getElementById("count").textContent = `${{Object.keys(picks).length}} / ${{selects.length}} 판정`;
}}
selects.forEach(s => {{ s.value = (saved.picks || {{}})[s.name] || ""; s.addEventListener("change", store); }});
who.addEventListener("input", store);
store();
const zoom = document.getElementById("zoom");
document.querySelectorAll("img[data-zoom]").forEach(img => img.addEventListener("click", () => {{
  zoom.querySelector("img").src = img.dataset.zoom; zoom.classList.add("open"); }}));
zoom.addEventListener("click", () => zoom.classList.remove("open"));
document.addEventListener("keydown", e => {{ if (e.key === "Escape") zoom.classList.remove("open"); }});
document.getElementById("save").addEventListener("click", () => {{
  const note = document.getElementById("saved");
  if (!who.value.trim()) {{ who.focus(); note.textContent = "저장 안 됨: 평가자 이름을 먼저 적어 주세요"; return; }}
  const rows = [{fields}];
  DATA.forEach(r => rows.push([who.value.trim(), r.photo, r.ratio,
    document.querySelector(`select[name="${{r.photo}}|${{r.ratio}}"]`).value, r.warnings.join(" / ")]));
  const text = "\\ufeff" + rows.map(r => r.map(v => `"${{String(v).replaceAll('"', '""')}}"`).join(",")).join("\\n");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], {{type: "text/csv"}}));
  a.download = `비율판정_${{who.value.trim()}}.csv`;
  document.body.appendChild(a); a.click(); a.remove();
  note.textContent = `저장함: 다운로드 폴더의 ${{a.download}}`;
}});
</script></body></html>
"""


def poster_image(folder: Path) -> Path | None:
    """장면 포스터의 채택본, 없으면 마지막 시안."""
    final = folder / "poster" / "final" / "ad.png"
    if final.is_file():
        return final
    drafts = sorted((folder / "poster" / "versions").glob("*/ad.png"))
    return drafts[-1] if drafts else None


def copy_jpeg(source: Path, target: Path, long_side: int = 1600) -> str:
    with Image.open(source) as image:
        image = image.convert("RGB")
        image.thumbnail((long_side, long_side))
        image.save(target, quality=90)
    return target.name


def figure(src: str | None, label: str) -> str:
    if src is None:
        return f'<div><div class="label">{label}</div><div class="muted">없음</div></div>'
    return (f'<div><div class="label">{label}</div>'
            f'<img src="images/{src}" data-zoom="images/{src}" alt="{label}" loading="lazy"></div>')


def build(results: Path, photos: Path, out: Path) -> Path:
    images = out / "images"
    if out.exists():
        shutil.rmtree(out)
    images.mkdir(parents=True)
    data, sections = [], []
    for photo_dir in sorted(p for p in results.iterdir() if p.is_dir() and (photos / f"{p.name}.jpg").is_file()):
        name = photo_dir.name
        cards = []
        for ratio in load_settings()["ratios"]:
            folder = photo_dir / ratio.replace(":", "x")
            if not (folder / "result.json").is_file():
                continue
            info = json.loads((folder / "result.json").read_text(encoding="utf-8"))
            stem = f"{name}_{ratio.replace(':', 'x')}"
            first = copy_jpeg(folder / "generated.png", images / f"{stem}_generated.jpg")
            final = copy_jpeg(folder / "final.png", images / f"{stem}_final.jpg")
            poster = poster_image(folder)
            poster = copy_jpeg(poster, images / f"{stem}_poster.jpg") if poster else None
            how = "가장자리를 늘려 그림" if info["extended"] else "자르기만 함"
            warns = "".join(f'<div class="warn">⚠ {html.escape(w)}</div>' for w in info["warnings"])
            options = "".join(f'<option value="{v}">{v}</option>' for v in VERDICTS)
            cards.append(
                f'<div class="card"><h3>{ratio} <span class="muted">· {how} · 첫 생성 {info["sdxl"][0]}×{info["sdxl"][1]}'
                f' → {info["post"][0]}×{info["post"][1]}</span></h3>'
                f'<div class="first">{figure(first, "첫 생성")}</div>'
                f'<div class="pair">{figure(final, "비율 맞춘 사진")}{figure(poster, "포스터")}</div>{warns}'
                f'<select name="{name}|{ratio}" aria-label="{name} {ratio} 판정"><option value="">판정</option>{options}'
                f'</select></div>')
            data.append({"photo": name, "ratio": ratio, "warnings": info["warnings"]})
        source = copy_jpeg(photos / f"{name}.jpg", images / f"{name}_source.jpg")
        sections.append(f'<section><h2>{html.escape(name)}</h2><div class="source">'
                        f'<img src="images/{source}" data-zoom="images/{source}" alt="원본 사진"></div>'
                        f'<div class="grid">{"".join(cards)}</div></section>')
    page = PAGE.format(sections="\n".join(sections), data=json.dumps(data, ensure_ascii=False),
                       fields=json.dumps(CSV_FIELDS, ensure_ascii=False))
    (out / "index.html").write_text(page, encoding="utf-8")
    return out / "index.html"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="인스타그램 비율 결과 판정 페이지")
    parser.add_argument("results", type=Path)
    parser.add_argument("photos", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(build(args.results, args.photos, args.output))
