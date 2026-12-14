"""글자 레이어를 HTML로 그려 투명 PNG로 캡처합니다. 줄마다 파일 하나입니다.

브라우저(Chromium)가 한글을 폰트 그대로 그리므로 글자가 깨지지 않습니다.
처음 한 번 설치: pip install playwright && playwright install --with-deps chromium
"""

import html
import io
import re
import urllib.request
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

from .layers import PROJECT_ROOT, load_settings

FONT_HOST = "http://fonts.local/"  # 브라우저가 이 주소로 폰트를 요청하면 내려받아 둔 파일로 답합니다
LINE_HEIGHT = 1.15

FIT_SCRIPT = """() => {
  const failed = [];
  for (const el of document.querySelectorAll('.t')) {
    const w = el.clientWidth, h = el.clientHeight;
    const minSize = Number(el.dataset.minFontSize || 6);
    const text = document.createRange();
    text.selectNodeContents(el.firstElementChild);
    const fits = () => text.getBoundingClientRect().width <= w && el.scrollHeight <= h &&
      new Set(Array.from(text.getClientRects()).filter(rect => rect.width > 0).map(rect => rect.top)).size <=
      Number(el.dataset.maxLines);
    let size = Math.min(Math.floor(h * 0.9), Number(el.dataset.maxFontSize));
    el.style.fontSize = size + 'px';
    while (!fits() && size > minSize) {
      size -= 1;
      el.style.fontSize = size + 'px';
    }
    if (el.dataset.minFontSize && (size < minSize || !fits())) {
      // 가장 작은 글자 크기로 한 줄에 쓸 때 필요한 상자 크기를 함께 돌려줘, 배치를 다시 짤 때 숫자로 알려 줍니다
      el.style.fontSize = minSize + 'px';
      el.style.whiteSpace = 'nowrap';
      const need = [Math.ceil(text.getBoundingClientRect().width), Math.ceil(Math.max(el.scrollHeight, minSize / 0.9))];
      failed.push([el.id, ...need]);
    }
  }
  return failed;
}"""


def minimum_font_size(canvas_width: int) -> int:
    return max(6, round(canvas_width * 0.02))


def font_file(name: str) -> Path:
    """고정 폰트 파일. 없으면 settings.toml의 주소에서 한 번 내려받습니다."""
    settings = load_settings()
    font = settings["fonts"][name]
    path = PROJECT_ROOT / settings["paths"]["font_dir"] / font["file"]
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(font["url"], path)
    return path


@lru_cache(maxsize=64)
def font_bytes(name: str, chars: str) -> bytes:
    """chars만 담은 작은 폰트(굵기 축은 그대로). 24MB 본명조를 브라우저를 띄울 때마다 통째로 읽혀 글자 수정
    한 번이 18초 걸렸습니다(12/7 케이크, 9KB로 줄이면 0.6초에 만듭니다). 줄인 본명조는 그림이 한 점도 같았지만
    프리텐다드는 숫자 간격이 1화소 달라져, 10MB 넘는 큰 폰트만 줄입니다. fontTools가 없으면 원래 파일을 씁니다."""
    path = font_file(name)
    if path.stat().st_size < 10_000_000:
        return path.read_bytes()
    try:
        from fontTools import subset
        from fontTools.ttLib import TTFont
    except ImportError:
        return path.read_bytes()
    font = TTFont(path)
    options = subset.Options()
    options.layout_features = ["*"]
    options.notdef_outline = True
    subsetter = subset.Subsetter(options)
    subsetter.populate(text=chars)
    subsetter.subset(font)
    out = io.BytesIO()
    font.save(out)
    return out.getvalue()


def phrase_html(text, parts, emphasis):
    marked = emphasis.get("start", text.find(emphasis["phrase"])) if emphasis else -1
    if marked < 0:
        return "<br>".join(html.escape(text[start:end]) for start, end in parts)
    marked_end = marked + len(emphasis["phrase"])
    color = html.escape(emphasis["color"], quote=True)
    lines = []
    for start, end in parts:
        left, right = max(start, marked), min(end, marked_end)
        if left < right:
            lines.append(html.escape(text[start:left]) + f'<span style="color:{color}">'
                         + html.escape(text[left:right]) + "</span>" + html.escape(text[right:end]))
        else:
            lines.append(html.escape(text[start:end]))
    return "<br>".join(lines)


def page_html(texts: list[dict], size: tuple[int, int]) -> str:
    fonts = load_settings()["fonts"]
    faces = "".join(f"@font-face {{ font-family: '{font['file']}'; src: url('{FONT_HOST}{font['file']}'); "
                    f"font-weight: 100 900; }}" for font in {fonts[t['font']]['file']: fonts[t['font']]
                                                            for t in texts}.values())
    boxes = []
    for i, t in enumerate(texts):
        align = t.get("align", "center")
        justify = {"left": "flex-start", "center": "center", "right": "flex-end"}[align]
        max_lines = t.get("max_lines", 1)
        break_after = t.get("break_after")
        flow = "nowrap" if max_lines == 1 else "normal"
        text = t["text"]
        parts = [(0, len(text))]
        if max_lines == 2 and type(break_after) is int:
            words = list(re.finditer(r"\S+", text))
            if 0 < break_after < len(words):
                end, start = words[break_after - 1].end(), words[break_after].start()
                parts = [(0, end), (start, len(text))]
                flow = "nowrap"
        copy = phrase_html(text, parts, t.get("emphasis"))
        boxes.append(
            f"<div class='t' id='t{i}' data-max-font-size='{t.get('max_font_size', t['h'])}' "
            f"data-min-font-size='{t.get('min_font_size', '')}' data-max-lines='{max_lines}' "
            f"style='left:{t['x']}px; top:{t['y']}px; width:{t['w']}px; height:{t['h']}px; "
            f"font-family:\"{fonts[t['font']]['file']}\"; font-weight:{t.get('weight', fonts[t['font']]['weight'])}; "
            f"color:{t['color']}; letter-spacing:{t.get('tracking', 0)}em; line-height:{t.get('line_height', LINE_HEIGHT)}; "
            f"padding:{t.get('pad', 0)}px; box-sizing:border-box; text-shadow:{t.get('shadow', 'none')}; "
            f"justify-content:{justify}; text-align:{align}; white-space:{flow}'>"
            f"<span>{copy}</span></div>")
    return (f"<html><head><style>{faces} html, body {{ margin: 0; background: transparent; width: {size[0]}px; "
            f"height: {size[1]}px; }} .t {{ position: absolute; display: flex; align-items: center; "
            f"line-height: {LINE_HEIGHT}; overflow: hidden; }} .t > span {{ max-width: 100%; word-break: keep-all; }}"
            f".t[data-max-lines='2'] > span {{ text-wrap: balance; }}"
            f"</style></head><body>{''.join(boxes)}</body></html>")


@contextmanager
def typography_page(texts, size):
    from playwright.sync_api import sync_playwright

    used = {}
    for t in texts:
        used.setdefault(t["font"], set()).update(t["text"])
    # 같은 파일을 쓰는 폰트 이름이 여럿이어도 글자를 모두 담습니다
    files = {}
    for name, chars in used.items():
        files.setdefault(font_file(name).name, (name, set()))[1].update(chars)
    bodies = {file: font_bytes(name, "".join(sorted(chars | set(" 0123456789,.원")))) for file, (name, chars)
              in files.items()}
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(viewport={"width": size[0], "height": size[1]})
        page.route(FONT_HOST + "*", lambda route: route.fulfill(
            body=bodies[route.request.url.removeprefix(FONT_HOST)],
            headers={"Access-Control-Allow-Origin": "*", "Content-Type": "font/ttf"}))
        page.set_content(page_html(texts, size))
        page.evaluate("document.fonts.ready.then(() => true)")
        try:
            yield page
        finally:
            browser.close()


def measure_texts(texts, size):
    """지정한 글자 크기에서 상자에 맞춰 축소하기 전 필요한 폭과 높이를 잽니다."""
    with typography_page(texts, size) as page:
        dimensions = page.evaluate("""() => Array.from(document.querySelectorAll('.t'), el => {
          const size = Number(el.dataset.maxFontSize);
          el.style.fontSize = size + 'px';
          el.style.whiteSpace = 'nowrap';
          const span = el.firstElementChild;
          span.style.maxWidth = 'none';
          const range = document.createRange();
          range.selectNodeContents(span);
          return [Math.ceil(range.getBoundingClientRect().width), Math.max(span.scrollHeight, Math.ceil(size / 0.9))];
        })""")
    return {text["role"]: tuple(extent) for text, extent in zip(texts, dimensions, strict=True)}


def fitted_text_sizes(texts, size):
    with typography_page(texts, size) as page:
        failed = page.evaluate(FIT_SCRIPT)
        if failed:
            raise ValueError("기존 배치에서 글자 크기를 확인할 수 없습니다")
        sizes = page.evaluate("() => Array.from(document.querySelectorAll('.t'), el => parseInt(el.style.fontSize, 10))")
    return {text["role"]: pixels for text, pixels in zip(texts, sizes, strict=True)}


def too_small(texts, failed, size) -> str:
    """모자란 상자마다 지금 크기와, 가장 작은 글자로 한 줄에 쓸 때 필요한 크기를 캔버스 대비 %로 적습니다.
    가로로 긴 캔버스(1080×566)에서는 같은 %라도 상자가 낮아, 배치 모델이 정사각형 기준으로 잡으면 자주 모자랐습니다."""
    width, height = size
    parts = []
    for element, need_w, need_h in failed:
        text = texts[int(element[1:])]
        parts.append(f"{text['role']}: 상자 {text['w'] / width:.0%}×{text['h'] / height:.0%}, "
                     f"한 줄에 필요한 크기 {need_w / width:.0%}×{need_h / height:.0%}")
    return f"캔버스 {width}×{height}, 폭×높이 기준 " + "; ".join(parts)


def render_texts(texts: list[dict], size: tuple[int, int], folder: Path) -> None:
    """texts의 각 줄을 folder/<file>로 저장합니다. 줄마다 x, y, w, h, text, font, color, file이 있어야 합니다."""
    texts = [line for text in texts for line in text.get("lines", (text,))]
    if not texts:
        return
    with typography_page(texts, size) as page:
        failed = page.evaluate(FIT_SCRIPT)
        if failed:
            raise ValueError(f"글자 크기와 줄 수를 유지할 공간이 부족합니다 ({too_small(texts, failed, size)})")
        for i, text in enumerate(texts):
            (folder / text["file"]).write_bytes(page.locator(f"#t{i}").screenshot(omit_background=True))
