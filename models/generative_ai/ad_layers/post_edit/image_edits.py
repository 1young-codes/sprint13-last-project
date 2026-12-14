"""후수정 사진 분기. 글자 레이어는 건드리지 않고 사진(artwork)과 피사체 마스크(foreground.png)만 고칩니다.

제품을 바꾸지 않는 분기(배경, 소품, 그림자)는 생성 뒤 원래 제품 화소를 마스크로 다시 붙여 제품이 그대로 남습니다.
사진이 바뀐 뒤 글자가 제품을 가리게 되면 run.apply_plan이 글자를 서체 체계로 다시 앉힙니다.
그래픽 카드에는 큰 모델을 한 번에 하나만 올립니다(L4 24GB). 작은 모델(제품 찾기, LaMa)은 큰 모델과 함께 둡니다.
색감 분기만 그래픽 카드 없이 돕니다.
"""

import gc
from math import ceil, floor

import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import (binary_dilation, binary_erosion, binary_opening, binary_propagation, gaussian_filter,
                           gaussian_filter1d, label)

from ...photo_retouch.adjustments import apply as adjust, linear_to_srgb, luminance, srgb_to_linear, to_image
from ...photo_retouch.fidelity import structure_map, to_lab
from ...photo_retouch.settings import load_settings as retouch_settings
from ..creative_brief import ask_stage, required_text
from ..layers import load_settings, to_float

NO_TEXT = "Add no lettering, logo or watermark."

STRAY = """Image one is a product photo before an edit and image two is the same photo after the edit. Find every
letter, number, logo or piece of sign writing that appears in image two but not in image one, including blurred,
partial or made-up marks on signs, packaging, screens or props. Ignore lettering already visible in image one.
Return JSON {"marks": [[left, top, width, height], ...]} in whole percentages of image two, or {"marks": []}."""

TEXTURE = """Describe this cropped product photograph for a text-to-image model, the way a detailed photo caption
does: the subject, its materials and surface, the light, the background and the camera view, in 3-5 English
sentences. Describe the visible surface as {trait} in a concrete, realistic way. Do not mention text or logos.
Return JSON {{"caption": "..."}}."""


def load_qwen(tools):
    from ...fast_image_generation.qwen_image_model import QwenImageModel

    return QwenImageModel(low_vram=tools.low_vram)


def load_mask(tools):
    from ...photo_retouch.product_mask import load_mask_model

    return load_mask_model(low_vram=tools.low_vram)


def load_relighter(tools):
    from ...photo_retouch.studio_light import Relighter

    return Relighter()


def texture_lora():
    from ...fast_image_generation.model_files import sha256_of
    from ...usage_examples.settings import project_path

    rule = load_settings()["post_edit"]
    path = project_path("lora_dir") / rule["texture_lora"]
    if not path.is_file():
        raise FileNotFoundError(f"질감 로라가 없습니다: {path}")
    if sha256_of(path) != rule["texture_lora_sha256"]:
        raise ValueError(f"{path.name}의 해시가 settings.toml과 다릅니다. 팀이 정한 버전인지 확인하세요")
    return path


def load_lama(tools):
    from ...photo_retouch.cleanup import load_inpaint_model

    return load_inpaint_model()


def load_moss(tools):
    from ...fast_image_generation.moss_image_model import MossImageModel

    return MossImageModel(texture_lora(), load_settings()["post_edit"]["texture_lora_strength"])


LOADERS = {"qwen": load_qwen, "mask": load_mask, "relighter": load_relighter, "moss": load_moss, "lama": load_lama}
SMALL_MODELS = {"mask", "lama"}


class Tools:
    """실행기에 넘기는 도구: 언어모델과 그래픽 카드 모델."""

    def __init__(self, ai=None, low_vram=False, *, review=None):
        self.review = ai is not None if review is None else review
        self.ai, self.low_vram = ai, low_vram
        self.loaded = {}

    def model(self, name):
        if name not in self.loaded:
            # 작은 모델(제품 찾기 약 1GB, LaMa 약 0.5GB)은 Qwen(16GB)과 함께 L4(23GB)에 올라갑니다. 매번 내리면 배경
            # 교체 뒤 다음 편집이 Qwen을 다시 올리느라 80초 더 걸렸습니다(12/6).
            if self.low_vram or name not in SMALL_MODELS:
                self.free()
            self.loaded[name] = LOADERS[name](self)
        return self.loaded[name]

    def free(self):
        if not self.loaded:
            return
        self.loaded.clear()
        gc.collect()
        try:
            import torch
        except ImportError:
            return
        torch.cuda.empty_cache()


# ── 공통 ────────────────────────────────────────────────

def scene_path(stage, layout):
    return stage / layout["artwork"]["file"]


def read_scene(stage, layout) -> Image.Image:
    with Image.open(scene_path(stage, layout)) as image:
        return image.convert("RGB")


def read_subject(stage, size) -> np.ndarray:
    """피사체 마스크 0~1 (사진 크기)."""
    with Image.open(stage / "foreground.png") as mask:
        return np.asarray(mask.convert("L").resize(size, Image.Resampling.BILINEAR), np.float32) / 255


def save_subject(stage, subject: np.ndarray) -> None:
    Image.fromarray(((subject > 0.5) * 255).astype(np.uint8)).save(stage / "foreground.png")


def blend(top: np.ndarray, bottom: np.ndarray, weight: np.ndarray) -> np.ndarray:
    return top * weight[..., None] + bottom * (1 - weight[..., None])


def keep_product(new: Image.Image, old: Image.Image, subject: np.ndarray, feather: float = 1.5) -> Image.Image:
    """새 사진 위에 원래 제품 화소를 다시 붙입니다. 경계는 feather 화소만큼 부드럽게."""
    # 원본 제품 가장자리 화소에는 옛 배경색이 섞여 있어 새 배경 위에 갈색 테두리로 남았습니다(12/6 라테). 2화소 안쪽부터 붙입니다.
    weight = np.clip(gaussian_filter(binary_erosion(subject > 0.5, iterations=2).astype(np.float32), feather), 0, 1)
    return to_image(blend(to_float(old), to_float(new), weight))


def align(new: Image.Image, old: Image.Image, tools: Tools) -> Image.Image:
    """Qwen은 소품을 넣거나 배경을 바꾸며 장면 전체를 조금 줄이거나 옮깁니다(12/6 6회차: 그릇과 젓가락이 함께 왼쪽으로).
    윤곽이 가장 잘 겹치는 배율과 이동을 찾아 새 사진을 원본 자리에 맞춥니다. 못 찾으면 그대로 둡니다."""
    from scipy.signal import fftconvolve

    k = 256 / max(old.size)
    small = tuple(max(1, round(side * k)) for side in old.size)

    def edges(image, size):
        gray = np.asarray(image.convert("L").resize(size, Image.Resampling.BOX), np.float32) / 255
        gy, gx = np.gradient(gaussian_filter(gray, 1))
        return np.hypot(gx, gy)

    pad = round(0.06 * max(small))
    x0 = y0 = pad
    # 사진 전체(가장자리 띠 제외): 제품만 맞추면 Qwen이 그릇만 키운 경우 장면 전체를 잘못 줄입니다
    template = edges(old, small)[pad:-pad, pad:-pad]
    template = template - template.mean()
    template /= np.linalg.norm(template) + 1e-6
    ones = np.ones_like(template)
    best = (0.0, 1.0, x0, y0)
    for scale in np.arange(0.88, 1.121, 0.01):
        size = tuple(round(side * scale) for side in small)
        image = np.pad(edges(new, size), pad)  # 이동한 제품이 가장자리에 붙어도 찾도록
        if image.shape[0] < template.shape[0] or image.shape[1] < template.shape[1]:
            continue
        score = fftconvolve(image, template[::-1, ::-1], mode="valid")
        spread = fftconvolve(image ** 2, ones, mode="valid") - fftconvolve(image, ones, mode="valid") ** 2 / ones.size
        score /= np.sqrt(np.maximum(spread, 1e-6))
        y, x = np.unravel_index(np.argmax(score), score.shape)
        if score[y, x] > best[0]:
            best = (float(score[y, x]), float(scale), x - pad, y - pad)
    quality, scale, px, py = best
    if quality < 0.5 or (abs(scale - 1) < 0.005 and abs(px - x0) + abs(py - y0) == 0):
        return new
    # 원본 화소 (X, Y) 자리에 올 새 사진의 화소: ((X·k − x0 + px) / s / k, …)
    shift_x, shift_y = (px - x0) / (scale * k), (py - y0) / (scale * k)
    matrix = (1 / scale, 0, shift_x, 0, 1 / scale, shift_y)
    moved = new.convert("RGB").transform(old.size, Image.Transform.AFFINE, matrix, Image.Resampling.BICUBIC)
    inside = Image.new("L", new.size, 255).transform(old.size, Image.Transform.AFFINE, matrix, Image.Resampling.NEAREST)
    hole = np.asarray(inside) == 0
    if not hole.any():
        return moved

    from ...photo_retouch.cleanup import inpaint

    # 정렬 전 사진을 덧대면 상품이 두 번 보입니다. LaMa가 모서리에 남기는 얼룩은 여백과 함께 잘라냅니다.
    margin = 32
    padded = np.pad(to_float(moved), ((margin, margin), (margin, margin), (0, 0)), mode="reflect")
    mask = np.pad(hole, margin, mode="reflect")
    filled = inpaint(tools.model("lama"), padded, mask, max(mask.shape))
    return to_image(filled[margin:-margin, margin:-margin])


def qwen_edit(tools, scene: Image.Image, prompt: str, retry: int = 0) -> Image.Image:
    """작업 크기(긴 변 qwen_long_side)로 편집하고 원래 크기로 키웁니다. 완성 광고 사진(1024)을 그대로 넣으면
    배경 전체에 노이즈가 남았습니다(12/6 가상 머신 실험, 768은 깨끗). 제품은 실행기가 원본 화소로 다시 붙입니다."""
    model = tools.model("qwen")
    model.use_lora(None, 0)
    rule = load_settings()["generation"]
    scale = min(1, load_settings()["post_edit"]["qwen_long_side"] / max(scene.size))
    work = scene.resize(tuple(round(side * scale) for side in scene.size), Image.Resampling.LANCZOS)
    edited = model.edit(work, prompt, rule["seed"] + retry, rule["steps"], size=work.size)
    return ImageOps.fit(edited.convert("RGB"), scene.size, Image.Resampling.LANCZOS)


def bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    if not len(xs):
        raise ValueError("사진에서 제품을 찾지 못했어요")
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


# ── 분기별 실행기: (단계 폴더, layout, 인자, 도구) → 사장님께 알릴 말 목록 ─────────────

def background(stage, layout, arguments, tools):
    scene = read_scene(stage, layout)
    prompt = (f"Replace everything around the product with this setting: {arguments['scene']}. Keep the product "
              "exactly as it is, at the same position, size and angle, with a natural contact shadow on the new "
              f"surface. Light the new setting consistently with the product. {NO_TEXT}")
    subject = read_subject(stage, scene.size)
    aligned = align(qwen_edit(tools, scene, prompt), scene, tools)
    new = without_ghost(tools, aligned, subject)
    # 제품을 다른 자리에 다시 그렸으면 그 밝기 분포는 원래 자리와 맞지 않아 원본 그대로 붙입니다.
    product = scene if new is not aligned else shaded_like(scene, aligned, subject)
    new, notes = erase_new_writing(tools, scene, new, subject)
    keep_product(new, product, subject).save(scene_path(stage, layout))
    return notes


def erase_new_writing(tools, before: Image.Image, after: Image.Image, subject: np.ndarray):
    """새로 그린 사진에 생긴 가짜 글자를 찾아 지웁니다. 네온 간판에 'SAALE CEEVO'가 생겼습니다(12/7 햄버거 배경).
    제품 위는 건드리지 않습니다. 언어모델이 없으면(시험) 그대로 둡니다. (사진, 알릴 말 목록)을 돌려줍니다."""
    from ...photo_retouch.cleanup import inpaint

    if tools.ai is None:
        return after, []
    answer = ask_stage(tools.ai, "post_edit_stray_writing", STRAY, {}, [to_float(before), to_float(after)])
    marks = [mark for mark in answer.get("marks") or [] if isinstance(mark, list) and len(mark) == 4
             and all(type(value) in (int, float) for value in mark)]
    width, height = after.size
    hole = np.zeros((height, width), bool)
    for left, top, w, h in marks:  # 상자는 화면의 1%씩 넉넉하게 잡습니다
        x0, y0 = max(0, round((left - 1) * width / 100)), max(0, round((top - 1) * height / 100))
        hole[y0:round((top + h + 1) * height / 100), x0:round((left + w + 1) * width / 100)] = True
    hole &= ~binary_dilation(subject > 0.5, iterations=max(1, round(0.01 * max(after.size))))
    if not hole.any():
        return after, []
    filled = inpaint(tools.model("lama"), to_float(after), hole, max(after.size))
    edge = np.clip(gaussian_filter(hole.astype(np.float32), 3), 0, 1)  # 네모 구멍 둘레가 선으로 보이지 않게
    return to_image(blend(filled, to_float(after), np.maximum(edge, hole))), ["새 사진에 생긴 글자 모양 무늬를 지웠어요."]


def without_ghost(tools, new: Image.Image, subject: np.ndarray) -> Image.Image:
    """Qwen이 제품을 조금 다른 자리·자세로 다시 그리면 원본 제품을 붙여도 뒤에 한 벌이 더 비쳤습니다(12/6 세럼: 병과
    스포이드가 두 개). 새 사진에서 제품을 다시 찾아, 원본 제품에 붙어 밖으로 나온 부분만 지우고 채웁니다.
    원본 제품에서 떨어진 새 물건(배경 소품)은 그대로 둡니다."""
    from ...photo_retouch.cleanup import inpaint
    from ...photo_retouch.product_mask import product_mask

    size = max(new.size)
    product = subject > 0.5
    core = binary_dilation(product, iterations=max(1, round(0.012 * size)))
    seen = product_mask(tools.model("mask"), to_float(new)) > 0.5
    outside = binary_opening(seen & ~core, iterations=max(1, round(0.004 * size)))
    ghost = binary_propagation(outside & binary_dilation(core, iterations=2), mask=outside)
    # 제품 마스크가 그릇 테두리를 다 덮지 못하면 Qwen이 제대로 그린 테두리도 밖으로 나온 것처럼 보입니다. 밖으로
    # 나온 넓이만으로 판단하자 치킨 그릇 테두리가 지워졌습니다(12/6 12회차). 새 제품이 원래 제품과 크게 어긋날
    # 때(겹침 0.7 미만, 세럼 약 0.4·치킨 약 0.9)만 지웁니다.
    overlap = (seen & product).sum() / max(1, (seen | product).sum())
    if ghost.mean() < 0.003 or overlap >= 0.7:
        return new
    # 새로 그린 제품 전체와 원래 제품 자리를 함께 비웁니다. 밖으로 나온 부분만 비우면 남은 병 조각을 보고 LaMa가
    # 다시 호박색으로 채웠습니다(12/6 세럼: Qwen이 장면을 다시 짜 작은 병 하나를 새로 그림). 원본 제품은 뒤에 붙입니다.
    hole = binary_dilation(seen | product, iterations=max(1, round(0.01 * size)))
    filled = match_surroundings(inpaint(tools.model("lama"), to_float(new), hole, size), to_float(new), hole)
    # 큰 구멍에서 LaMa가 세로 줄무늬를 남겨(12/6 세럼 병 목 위) 채운 자리만 살짝 흐립니다.
    soft = np.stack([gaussian_filter(filled[..., c], 0.004 * size) for c in range(3)], axis=-1)
    return to_image(blend(soft, filled, np.clip(gaussian_filter(hole.astype(np.float32), 2), 0, 1)))


def match_surroundings(filled: np.ndarray, image: np.ndarray, hole: np.ndarray) -> np.ndarray:
    """채운 자리를 구멍 밖 둘레에 맞춥니다. 둘레가 매끈한 배경이면 둘레 색을 부드럽게 이어 채우고, 무늬가 있으면 채운
    무늬는 두고 큰 색 분포만 둘레에 맞춥니다. 분홍 배경에서 LaMa가 병 자리를 회녹색·노란 기둥으로 채워, 스포이트와
    병 사이 틈과 흰 꼭지 둘레에 안개처럼 남았습니다(12/7 세럼)."""
    size = max(hole.shape)
    known, inside = (~hole).astype(np.float32), hole.astype(np.float32)

    def low(values, weight, sigma):
        return np.stack([gaussian_filter(values[..., c] * weight, sigma) for c in range(3)], axis=-1),             gaussian_filter(weight, sigma)

    ring = binary_dilation(hole, iterations=max(1, round(0.03 * size))) & ~hole
    detail = image - np.stack([gaussian_filter(image[..., c], 3) for c in range(3)], axis=-1)
    if ring.any() and detail[ring].std() < 0.012:  # 매끈한 배경: 작은 번짐부터 큰 구멍까지 가까운 둘레 색으로
        smooth, done = np.zeros_like(filled), np.zeros(hole.shape, bool)
        for sigma in (0.01 * size, 0.03 * size, 0.08 * size, 0.2 * size):
            total, weight = low(image, known, sigma)
            ready = ~done & (weight > 0.1)
            smooth[ready] = total[ready] / weight[ready][:, None]
            done |= ready
        total, weight = low(image, known, 0.5 * size)
        smooth[~done] = total[~done] / np.maximum(weight[~done], 1e-6)[:, None]
        return np.where(hole[..., None], np.clip(smooth, 0, 1), filled)
    (around, a_weight), (mine, m_weight) = low(image, known, 0.1 * size), low(filled, inside, 0.1 * size)
    shift = around / np.maximum(a_weight, 1e-6)[..., None] - mine / np.maximum(m_weight, 1e-6)[..., None]
    return np.where(hole[..., None], np.clip(filled + shift, 0, 1), filled)


def shaded_like(old: Image.Image, new: Image.Image, subject: np.ndarray) -> Image.Image:
    """원래 제품에 Qwen이 새 배경에 맞춰 다시 그린 제품의 큰 밝기 분포만 옮깁니다(배율 0.75~1.35). 원본 제품을 그대로
    붙이면 어두운 카페 조명 그대로라 밝은 창가 배경 위에서 오려 붙인 것처럼 보였습니다(12/6 라테)."""
    inside = subject > 0.5
    keep = binary_erosion(inside, iterations=max(1, round(0.006 * max(old.size)))).astype(np.float32)
    before, after = srgb_to_linear(to_float(old)), srgb_to_linear(to_float(new))
    sigma = 0.03 * max(old.size)
    ratio = gaussian_filter(luminance(after) * keep, sigma) / np.maximum(gaussian_filter(luminance(before) * keep, sigma), 1e-4)
    return to_image(linear_to_srgb(np.clip(before * np.clip(ratio, 0.75, 1.35)[..., None], 0, 1)))


def changed_only(new: Image.Image, old: Image.Image, subject: np.ndarray) -> Image.Image | None:
    """편집 결과에서 굵게 바뀐 덩어리(새 소품, 지운 자리)만 받고 나머지는 원본을 둡니다.
    Qwen은 소품을 넣으면서 그릇을 조금 키우고 젓가락을 옮겨, 원본 제품을 다시 붙이자 그릇 테두리가 겹쳐 보였습니다
    (12/6 점검). 제품 둘레의 변화와 가는 변화(젓가락 이동)는 버립니다. 받을 덩어리가 없으면 None."""
    a, b = to_float(new), to_float(old)
    product = subject > 0.5
    diff = gaussian_filter(np.abs(a - b).mean(axis=2), 3) > 0.08
    near = binary_dilation(product, iterations=max(1, round(load_settings()["post_edit"]["product_margin"]
                                                             * max(old.size))))
    # 제품 둘레 밖의 굵은 변화에서 시작해, 바뀐 화소를 따라 제품 가장자리 바로 앞까지 넓힙니다. 둘레 전체를 버리면
    # 그릇 옆 젓가락이 둘레 경계에서 끊겨 두 겹으로 보였습니다(12/6 5회차). 장면이 밀린 것은 align이 먼저 맞춥니다.
    # 둘레 띠는 원본을 둡니다. 밝은 배경 앞 버거 뒤에 콜라를 넣으면 띠에 베이지가 옅은 테두리로 남지만(12/7), 띠를 먼
    # 새 화소로 채워 보니 제품 표시 밖 그릇 테두리·컵 가장자리·꽃병이 깨져(치킨·라테·향초) 되돌렸습니다.
    edge = binary_dilation(product, iterations=max(1, round(0.012 * max(old.size))))
    grown = binary_propagation(binary_opening(diff & ~near, iterations=8), mask=diff & ~edge)
    # 지운 물건의 흐린 부분(회색 탁자 위 회색 접시 테두리)은 0.08보다 덜 바뀌어 원본 테두리만 남았습니다(12/7 비빔밥
    # 반찬 그릇). 굵은 변화에 붙은 옅은 변화를 가까운 거리 안에서만 더 받습니다.
    loose = (gaussian_filter(np.abs(a - b).mean(axis=2), 3) > 0.03) & ~edge
    reach = binary_dilation(grown, iterations=max(1, round(0.06 * max(old.size))))
    grown = binary_propagation(grown, mask=(loose & reach) | grown)
    keep = binary_dilation(grown, iterations=10) & ~product
    if not keep.any():
        return None
    # 새 그림은 전체 색조가 원본과 조금 달라, 지운 젓가락 자리가 옅게 어두운 직사각형으로 남았습니다(12/7 치킨).
    # 받는 곳 바로 바깥 띠에서 원본과 새 그림의 차이를 재어 그만큼 맞춥니다.
    ring = binary_dilation(keep, iterations=12) & ~binary_dilation(keep, iterations=3) & ~edge & ~loose
    if ring.sum() > 500:
        a = np.clip(a + np.clip(np.median((b - a)[ring], axis=0), -0.05, 0.05), 0, 1)
    return to_image(blend(a, b, np.clip(gaussian_filter(keep.astype(np.float32), 4), 0, 1)))


def props(stage, layout, arguments, tools):
    scene = read_scene(stage, layout)
    where = f" {arguments['position']}" if arguments["position"] else ""
    if arguments["action"] == "add":
        # 기존 물건을 그대로 두라고 하지 않으면 Qwen이 젓가락을 옮겨, 원본과 섞일 때 겹쳐 보였습니다(12/6 3회차)
        prompt = (f"Add {arguments['object']}{where or ' near the product'} as a natural part of the scene, "
                  "matching its light and perspective. Keep every existing object at exactly the same position, "
                  f"size and angle; the new object may stand partly behind them. {NO_TEXT}")
    else:
        prompt = (f"Remove {arguments['object']}{where} and fill the area with the surrounding background. "
                  f"Keep everything else unchanged. {NO_TEXT}")
    subject = read_subject(stage, scene.size)
    edited = align(qwen_edit(tools, scene, prompt), scene, tools)
    notes = []
    if arguments["action"] != "add" and (left := without_erased_pieces(edited, scene, subject)) is not None:
        subject = left
        save_subject(stage, subject)
        notes.append("제품과 함께 잡혀 있던 물건이라 제품 표시에서도 뺐어요.")
    new = changed_only(edited, scene, subject)
    if new is None:
        changed = gaussian_filter(np.abs(to_float(edited) - to_float(scene)).mean(axis=2), 3) > 0.08
        if arguments["action"] != "add" and changed[subject > 0.5].mean() > 0.03:
            # 과일 그릇 앞 딸기 두 알이 그릇과 한 덩어리로 제품에 잡혀, 지운 자리를 제품으로 되돌렸습니다(12/7).
            # "더 자세히 알려 달라"는 말은 원인과 달랐습니다.
            raise ValueError("지우려는 물건이 제품과 한 덩어리로 잡혀 있어 제품을 지키느라 지우지 못했어요. "
                             "'제품 모양' 수정으로 요청해 주세요")
        raise ValueError("소품을 바꾸지 못했어요. 무엇을 어디에 둘지 조금 더 자세히 알려 주세요")
    new, erased = erase_new_writing(tools, scene, new, subject)
    keep_product(new, scene, subject).save(scene_path(stage, layout))
    return notes + erased


def without_erased_pieces(new: Image.Image, old: Image.Image, subject: np.ndarray) -> np.ndarray | None:
    """제품 마스크에서 가장 큰 덩어리가 아닌 조각을 Qwen이 거의 다 지웠으면 그 조각을 뺀 마스크를 돌려줍니다.
    케이크 옆 커피잔이 제품 마스크에 함께 잡혀, 잔을 지워도 원래 제품을 다시 붙이면서 잔이 되살아났습니다(12/7)."""
    pieces, count = label(subject > 0.5)
    if count < 2:
        return None
    sizes = np.bincount(pieces.ravel())[1:]
    changed = gaussian_filter(np.abs(to_float(new) - to_float(old)).mean(axis=2), 3) > 0.08
    gone = [index + 1 for index in range(count)
            if index != int(sizes.argmax()) and changed[pieces == index + 1].mean() > 0.5]
    if not gone:
        return None
    return np.where(np.isin(pieces, gone), 0, subject).astype(np.float32)


def changed_area(new: Image.Image, old: Image.Image, subject: np.ndarray) -> float:
    """제품 밖에서 눈에 띄게(15/255 넘게) 밝기가 바뀐 화소의 비율. 진해진 것만 세자 '부드럽게'도 진하게 다시
    그렸습니다(12/7 케이크)."""
    change = np.abs((to_float(new) - to_float(old)).mean(axis=2)) > 15 / 255
    return float(change[subject < 0.5].mean())


def side_of(subject: np.ndarray) -> str:
    """제품이 사진의 어느 쪽에 있는지. 그림자 모델이 제품 대신 옆 커피잔 그림자를 바꿨습니다(12/7 케이크)."""
    xs = np.nonzero(subject > 0.5)[1]
    middle = xs.mean() / subject.shape[1] if xs.size else 0.5
    return "on the left side" if middle < 0.4 else "on the right side" if middle > 0.6 else "in the center"


def shadow(stage, layout, arguments, tools):
    scene = read_scene(stage, layout)
    subject = read_subject(stage, scene.size)
    # "바닥은 그대로"라고 쓰면 Qwen이 그림자도 그대로 두었습니다. 그림자 자체를 주어로 쓴 문장이 잘 바뀝니다(12/6 실험).
    target = f"the main product {side_of(subject)} of the photo"
    prompt = (f"Change the shadow that {target} casts on the surface: {arguments['instruction']}. Make the change "
              f"clearly noticeable. Do not change anything else, including other objects and their shadows. {NO_TEXT}")
    new = align(qwen_edit(tools, scene, prompt), scene, tools)
    if changed_area(new, scene, subject) < 0.04:  # 바뀐 게 거의 안 보이면(12/6 라테 0.013) 같은 방향으로 더 세게
        stronger = (f"The shadow of {target}: {arguments['instruction']}. Make this change much stronger, obvious at "
                    f"a glance. Do not change anything else. {NO_TEXT}")
        again = align(qwen_edit(tools, scene, stronger, retry=1), scene, tools)
        new = max((new, again), key=lambda image: changed_area(image, scene, subject))
    # 제품 둘레 밖은 원본입니다. 다른 물건의 그림자까지 바뀌지 않게 합니다.
    near = binary_dilation(subject > 0.5, iterations=max(1, round(0.15 * max(scene.size))))
    weight = np.clip(gaussian_filter(near.astype(np.float32), 0.03 * max(scene.size)) * 2, 0, 1)
    new = to_image(blend(to_float(new), to_float(scene), weight))
    keep_product(new, scene, subject).save(scene_path(stage, layout))
    return []


def product_change(before: np.ndarray, after: np.ndarray, old: np.ndarray, new: np.ndarray) -> dict:
    """제품 영역의 겹침(iou), 무늬 구조, 평균 색 차이. evaluation/product_fidelity.py와 같은 지표입니다."""
    a, b = old > 0.5, new > 0.5
    sigma = retouch_settings()["fidelity"]["structure_sigma_px"]
    return {"iou": float((a & b).sum() / max(1, (a | b).sum())),
            "structure": float(structure_map(luminance(before), luminance(after), sigma)[a].mean()),
            "delta_e": float(np.linalg.norm(to_lab(after) - to_lab(before), axis=-1)[a].mean())}


def product(stage, layout, arguments, tools):
    """제품 모양을 생성으로 고칩니다. 제품 둘레 밖은 원본을 지키고, 원본과 많이 다르면 경고만 합니다."""
    scene = read_scene(stage, layout)
    subject = read_subject(stage, scene.size)
    prompt = (f"Change only the product itself: {arguments['instruction']}. Keep the background, the surface, the "
              f"camera angle and the lighting identical. {NO_TEXT}")
    new = to_float(qwen_edit(tools, scene, prompt))
    rule = load_settings()["post_edit"]
    from ...photo_retouch.product_mask import product_mask

    # 받는 범위는 원래 제품과 새 제품을 합친 둘레입니다. 원래 제품 둘레만 받자 커진 딸기가 그 경계에서
    # 각지게 잘렸습니다(12/7 과일). 둘레 안은 모두 새 그림이므로 새 그림의 제품 표시를 그대로 씁니다.
    found = product_mask(tools.model("mask"), new)
    near = binary_dilation((subject > 0.5) | (found > 0.5),
                           iterations=max(1, round(rule["product_margin"] * max(scene.size))))
    mixed = blend(new, to_float(scene), np.clip(gaussian_filter(near.astype(np.float32), 3), 0, 1))
    to_image(mixed).save(scene_path(stage, layout))
    save_subject(stage, found)
    change, warn = product_change(to_float(scene), mixed, subject, found), rule["product_warn"]
    if change["iou"] < warn["iou"] or change["structure"] < warn["structure"] or change["delta_e"] > warn["delta_e"]:
        return [f"제품이 실물과 달라 보일 수 있어요(모양 겹침 {change['iou']:.2f}, 무늬 {change['structure']:.2f}, "
                f"색 차이 {change['delta_e']:.1f}). 꼭 확인해 주세요."]
    return []


def lighting(stage, layout, arguments, tools):
    """조명 모델로 다시 비춘 사진에서 밝기 분포만 가져와 원본에 곱합니다. 배경은 큰 분포만, 제품은 작은 그늘까지
    가져오고 빛 색은 조금만 옮깁니다. 색 채널마다 따로 곱하면 배경에 무지개 얼룩이 생겼고(12/6 점검), 조명 모델
    결과를 제품에 그대로 쓰면 라테 거품이 주황으로 바뀌고 결이 뭉개졌습니다(12/6 라테)."""
    from ...photo_retouch.studio_light import relight

    scene = read_scene(stage, layout)
    image, subject = to_float(scene), read_subject(stage, scene.size)
    light = retouch_settings()["studio_light"] | {"light_direction": arguments["direction"]}
    lit = relight(tools.model("relighter"), image, subject, arguments["prompt"], light)
    rule = load_settings()["post_edit"]
    sigma = rule["light_sigma"] * max(scene.size)
    before, after = srgb_to_linear(image), srgb_to_linear(lit)
    inside = subject > 0.5
    # 배경 비율은 제품을 빼고 잽니다. 밝아진 제품이 섞이면 컵 테두리 바깥에 밝은 후광이 생겼습니다(12/6 라테).
    around = (~binary_dilation(inside, iterations=max(1, round(0.01 * max(scene.size))))).astype(np.float32)
    ratio = (gaussian_filter(luminance(after) * around, sigma)
             / np.maximum(gaussian_filter(luminance(before) * around, sigma), 1e-4))
    background = linear_to_srgb(np.clip(before * np.clip(ratio, *rule["light_ratio"])[..., None], 0, 1))
    fine = 0.004 * max(scene.size)
    # 조명 모델은 제품 가장자리를 어둡게 그려(라테 테두리 167→126, 12/6) 가장자리를 빼고 안쪽에서만 잽니다.
    keep = binary_erosion(inside, iterations=max(1, round(0.006 * max(scene.size)))).astype(np.float32)
    shade = (gaussian_filter(luminance(after) * keep, fine)
             / np.maximum(gaussian_filter(luminance(before) * keep, fine), 1e-4))
    cast = after[inside].mean(axis=0) / np.maximum(before[inside].mean(axis=0), 1e-4)
    tint = (cast / max(float(luminance(cast[None])[0]), 1e-4)) ** 0.25  # 빛 색은 4분의 1만: 절반도 거품이 주황(12/6)
    product = linear_to_srgb(np.clip(before * np.clip(shade, *rule["light_ratio"])[..., None] * tint, 0, 1))
    # 제품 가장자리 1~3화소는 테두리와 배경이 섞인 화소라 제품처럼 밝히면 어두워진 배경 옆에서 후광이 됩니다(12/6
    # 라테). 2화소 안쪽부터 제품으로 칩니다.
    edge = np.clip(gaussian_filter(binary_erosion(inside, iterations=2).astype(np.float32), 1.0), 0, 1)
    to_image(blend(product, background, edge)).save(scene_path(stage, layout))
    return []


def texture(stage, layout, arguments, tools):
    """제품 둘레를 잘라 팀의 MOSS 질감 로라로 제품 부분만 다시 그립니다."""
    import torch

    from ...fast_image_generation.moss_image_model import encode_prompts
    from ...usage_examples.settings import project_path

    strength = arguments["strength"]
    if type(strength) not in (int, float) or not 0.3 <= strength <= 1:
        raise ValueError("질감 강도를 알 수 없어요")
    rule = load_settings()["post_edit"]
    scene = read_scene(stage, layout)
    subject = read_subject(stage, scene.size)
    x0, y0, x1, y1 = bbox(subject > 0.5)
    pad = round(rule["texture_pad"] * max(x1 - x0, y1 - y0))
    box = (max(0, x0 - pad), max(0, y0 - pad), min(scene.width, x1 + pad), min(scene.height, y1 + pad))
    crop = scene.crop(box)
    scale = rule["texture_long_side"] / max(crop.size)
    work = tuple(max(16, round(side * scale / 16) * 16) for side in crop.size)
    caption = required_text(ask_stage(tools.ai, "post_edit_texture", TEXTURE.format(trait=arguments["trait"]), {},
                                      [to_float(crop)]), "caption", "질감")
    region = subject[box[1]:box[3], box[0]:box[2]]
    inside = Image.fromarray((binary_dilation(region > 0.5, iterations=3) * 255).astype(np.uint8))
    tools.free()  # 문장 인코더(약 17GB)를 올리기 전에 다른 모델을 내립니다
    files = encode_prompts([caption, ""], project_path("output_dir") / "embeddings")
    low, high = rule["texture_denoise"]
    original = to_float(crop)

    def repaint(denoise):
        out = tools.model("moss").repaint(
            crop.resize(work, Image.Resampling.LANCZOS), inside.resize(work), torch.load(files[caption]),
            torch.load(files[""]), load_settings()["generation"]["seed"], rule["texture_steps"], rule["texture_cfg"],
            denoise)
        return to_float(out.convert("RGB").resize(crop.size, Image.Resampling.LANCZOS))

    def change(patch):
        return float(np.abs(patch - original).mean(-1)[region > 0.5].mean()) if (region > 0.5).any() else 0.0

    # 낮은 노이즈에서는 버블티 물방울처럼 새 결을 거의 못 그렸습니다(12/7: 제품 안 평균 차이 0.02). 한 번 더 세게 그립니다.
    denoise = low + (high - low) * (strength - 0.3) / 0.7
    patch = repaint(denoise)
    notes = []
    if change(patch) < rule["texture_min_change"]:
        stronger = repaint(min(high, denoise + 0.15))
        patch = max(patch, stronger, key=change)
        if change(patch) < rule["texture_min_change"]:
            notes.append("질감이 거의 바뀌지 않았어요. 더 뚜렷하게 원하시면 강도를 올려 다시 요청해 주세요.")
    weight = np.clip(gaussian_filter(region, 1.5), 0, 1)
    pixels = to_float(scene)
    pixels[box[1]:box[3], box[0]:box[2]] = blend(patch, pixels[box[1]:box[3], box[0]:box[2]], weight)
    to_image(pixels).save(scene_path(stage, layout))
    return notes


def tone(stage, layout, arguments, tools):
    step = load_settings()["post_edit"]["tone_step"]
    params = {"exposure_ev": step["brightness"] * arguments["brightness"],
              "temperature": step["warmth"] * arguments["warmth"],
              "saturation": step["saturation"] * arguments["saturation"],
              "contrast": step["contrast"] * arguments["contrast"]}
    scene = read_scene(stage, layout)
    to_image(adjust(to_float(scene), params, retouch_settings()["ops"])).save(scene_path(stage, layout))
    return []


def composition(stage, layout, arguments, tools):
    """사진을 확대·이동해 제품 크기와 자리를 바꿉니다. 사진 밖으로 드러난 테두리만 다시 그립니다.
    Qwen은 회색 테두리를 그대로 두고, LaMa만 쓰면 번진 줄무늬가 남았습니다(12/6 점검). 그래서 LaMa로 먼저 채우고
    Qwen이 그 번진 테두리를 깨끗한 바닥으로 다시 그립니다. Qwen은 가운데 구도를 그대로 둡니다(12/6 실험)."""
    zoom = arguments["zoom"]
    if type(zoom) not in (int, float) or not 0.6 <= zoom <= 1.6:
        raise ValueError("확대 배율은 0.6~1.6 사이여야 해요")
    scene = read_scene(stage, layout)
    width, height = scene.size
    subject = read_subject(stage, scene.size)
    x0, y0, x1, y1 = bbox(subject > 0.5)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    tx, ty = {"keep": (cx, cy), "center": (width / 2, height / 2), "left": (width * 0.3, cy),
              "right": (width * 0.7, cy), "top": (cx, height * 0.35), "bottom": (cx, height * 0.65)}[arguments["position"]]
    left, top = round(tx - cx * zoom), round(ty - cy * zoom)
    size = (round(width * zoom), round(height * zoom))
    # 사진 끝에 걸쳐 잘린 제품은 그 끝을 화면 끝에 붙여 둡니다. 줄이면 잘린 끝이 드러나 병이 흐린 띠 위에 떠
    # 보였습니다(12/6 세럼). 그 방향으로는 자리를 옮기지 않습니다.
    touch = {"left": x0 <= 1, "right": x1 >= width - 1, "top": y0 <= 1, "bottom": y1 >= height - 1}
    if (touch["left"] and touch["right"]) or (touch["top"] and touch["bottom"]):
        if zoom < 1:
            raise ValueError("제품이 사진 양쪽 끝까지 차 있어 줄일 수 없어요")
    notes = []
    if touch["left"]:
        left = round(-x0 * zoom)
    elif touch["right"]:
        left = round(width - x1 * zoom)
    if touch["top"]:
        top = round(-y0 * zoom)
    elif touch["bottom"]:
        top = round(height - y1 * zoom)
    # 고른 쪽으로 옮기되 제품이 화면 안에 다 들어오는 데까지만 옮깁니다. 키 큰 제품을 "아래"로 두면 가운데를
    # 65% 높이에 두어 아래가 잘린다며 거절했습니다(12/7 비빔밥 탑뷰를 줄여 제목 자리를 만들 때).
    if not (touch["left"] or touch["right"]) and (x1 - x0) * zoom <= width:
        left = min(max(left, ceil(-x0 * zoom)), floor(width - x1 * zoom))
    if not (touch["top"] or touch["bottom"]) and (y1 - y0) * zoom <= height:
        top = min(max(top, ceil(-y0 * zoom)), floor(height - y1 * zoom))
    if any(touch.values()):
        sides = "·".join(name for key, name in (("top", "위"), ("bottom", "아래"), ("left", "왼쪽"), ("right", "오른쪽"))
                         if touch[key])
        notes.append(f"제품이 사진 {sides} 끝에 걸쳐 있어 그 끝은 화면 끝에 붙여 두었어요.")
    if not ((touch["left"] or 0 <= left + x0 * zoom) and (touch["right"] or left + x1 * zoom <= width)
            and (touch["top"] or 0 <= top + y0 * zoom) and (touch["bottom"] or top + y1 * zoom <= height)):
        most = floor(min(width / max(x1 - x0, 1), height / max(y1 - y0, 1)) * 20) / 20
        hint = f" 이 사진은 {most:.2f}배까지 키울 수 있어요." if 1 < most < zoom else ""
        raise ValueError(f"제품이 사진 밖으로 잘려요. 덜 키우거나 다른 위치를 골라 주세요.{hint}")

    def moved(image, fill):
        canvas = Image.new(image.mode, (width, height), fill)
        canvas.paste(image.resize(size, Image.Resampling.LANCZOS), (left, top))
        return canvas

    canvas = moved(scene, (128, 128, 128))
    covered = np.asarray(moved(Image.new("L", scene.size, 255), 0)) > 128
    moved_subject = np.asarray(moved(Image.fromarray((subject * 255).astype(np.uint8)), 0), np.float32) / 255
    if not covered.all():
        from ...photo_retouch.cleanup import inpaint

        # 리사이즈 경계의 번진 화소까지 다시 그립니다. 화면 밖은 사진이 이어진다고 봐야(border_value=1) 화면 끝에 붙인
        # 제품 윗줄이 구멍이 되지 않습니다(12/7 버블티: 컵 윗부분에 회색 띠).
        hole = ~binary_erosion(covered, iterations=4, border_value=1)
        filled = inpaint(tools.model("lama"), to_float(canvas), hole, max(scene.size))
        weight = np.clip(gaussian_filter((~hole).astype(np.float32), 2), 0, 1)
        canvas = to_image(blend(to_float(canvas), filled, weight))
        # 테두리를 "흐리고 번진 채움"이라고 알려 주면 Qwen이 얼음 위 고등어(12/7)의 테두리를 방사형으로 흐리게 그려
        # 가운데 얼음만 액자처럼 남았습니다. 흐림·비네트·테두리를 막고 가운데와 같은 바닥을 더 그리라고 합니다.
        redrawn = to_float(qwen_edit(tools, canvas, "Replace the smeared outer edge of this photo with more of the same "
                                     "surface as in the center, with the same sharp detail, pattern and lighting, so it "
                                     "looks like one wider photo. Keep the center unchanged. No blur, no vignette, no "
                                     f"frame, no border. {NO_TEXT}"))
        base = to_float(canvas)
        # 테두리의 큰 색은 원본이 남은 곳의 색을 이어 늘린 값으로 바꾸고, Qwen에서는 가는 결만 받습니다. Qwen과
        # LaMa 모두 끝으로 갈수록 푸른 그늘을 그렸고(12/6 세럼 0.85배), 한 크기로만 번지면 원본 그늘이 경계에서
        # 끊겨 액자처럼 보였습니다.
        inside = (binary_erosion(covered, iterations=8, border_value=1) & (moved_subject < 0.5)).astype(np.float32)
        fine = 0.008 * max(scene.size)
        detail = redrawn - np.stack([gaussian_filter(redrawn[..., c], fine) for c in range(3)], axis=-1)
        own = base - np.stack([gaussian_filter(base[..., c], fine) for c in range(3)], axis=-1)
        detail = calm_streaks(detail, own, hole, inside > 0, max(scene.size))
        redrawn = np.clip(extend(base, inside, max(scene.size)) + detail, 0, 1)
        weight = np.clip(gaussian_filter(binary_dilation(hole, iterations=8).astype(np.float32), 6), 0, 1)
        canvas = to_image(blend(redrawn, base, weight))
    canvas.save(scene_path(stage, layout))
    save_subject(stage, moved_subject)
    return notes


def calm_streaks(detail, own, hole, inside, size):
    """테두리 띠에서 세로나 가로로 길게 이어진 결(줄무늬)은 원본 바탕에 있는 만큼만 남깁니다. 매끈한 바탕에 Qwen이
    8~16화소 간격 세로 줄을 좌우 띠와 아래 띠 모두에 그렸습니다(12/7 버블티 0.85배: 열 평균 흔들림 2.3, 원본 0.4).
    알갱이 같은 짧은 결은 둡니다."""
    # 경계 바로 옆은 흐림이 구멍 속 줄무늬를 끌어와 원본 결로 잘못 잽니다. 조금 안쪽에서 잽니다.
    near = (binary_erosion(inside, iterations=max(1, round(0.025 * size)), border_value=1)
            & binary_dilation(hole, iterations=max(1, round(0.085 * size))))
    if not near.any() or not hole.any():
        return detail
    detail = detail.copy()
    for axis in (0, 1):
        long = gaussian_filter1d(detail, 0.05 * size, axis=axis)
        allowed = np.sqrt(np.mean(gaussian_filter1d(own, 0.05 * size, axis=axis)[near] ** 2))
        keep = min(1.0, allowed / max(float(np.sqrt(np.mean(long[hole] ** 2))), 1e-6))
        detail[hole] -= long[hole] * (1 - keep)
    return detail


def extend(image: np.ndarray, known: np.ndarray, size: int) -> np.ndarray:
    """known 화소의 색을 모르는 곳으로 이어 늘립니다. 가는 크기부터 굵은 크기까지 겹쳐 가까운 원본 색이 먼저 옵니다.
    큰 색만 쓰므로 4분의 1 크기에서 계산합니다(원래 크기로는 구도 한 번에 2분이 더 걸렸습니다)."""
    height, width = known.shape

    def resized(plane, shape):
        return np.asarray(Image.fromarray(plane.astype(np.float32), "F").resize(shape, Image.Resampling.BILINEAR))

    small = (max(1, width // 4), max(1, height // 4))
    known_s = resized(known, small)
    image_s = np.stack([resized(image[..., c], small) for c in range(3)], axis=-1)
    out = None
    for sigma in reversed([0.002 * size * 2 ** k for k in range(8)]):
        weight = gaussian_filter(known_s, sigma)
        guess = (np.stack([gaussian_filter(image_s[..., c] * known_s, sigma) for c in range(3)], axis=-1)
                 / np.maximum(weight, 1e-6)[..., None])
        sure = np.clip(weight * 3, 0, 1)[..., None]
        out = guess if out is None else sure * guess + (1 - sure) * out
    return np.stack([resized(out[..., c], (width, height)) for c in range(3)], axis=-1)


def angle(stage, layout, arguments, tools):
    """같은 장면을 다른 촬영 자리에서 다시 찍습니다. 제품도 새 시점으로 다시 그려지므로 원본 화소를 붙이지 않고
    제품 마스크를 새로 땁니다. 글자는 run.apply_plan이 새 사진에 다시 앉힙니다.
    깊이로 카메라를 옮기던 방식은 위에서 찍은 납작한 음식 사진에서 시점이 거의 바뀌지 않았습니다(12/6 3회차)."""
    views = load_settings()["post_edit"]["viewpoints"]
    if arguments["viewpoint"] not in views:
        raise ValueError(f"고를 수 있는 각도가 아니에요: {', '.join(view['label'] for view in views.values())}")
    view = views[arguments["viewpoint"]]
    scene = read_scene(stage, layout)
    # 크기를 말하지 않으면 탑뷰에서 돌솥이 화면을 다 채워 제목 자리가 없었습니다(12/7 비빔밥).
    new = qwen_edit(tools, scene, f"{view['prompt']} Keep the same product, the same props, the same surface and "
                                  "the same lighting. Keep the product about the same size in the frame as now, "
                                  f"with the same amount of empty space around it. {NO_TEXT}")
    from ...photo_retouch.product_mask import product_mask

    new.save(scene_path(stage, layout))
    save_subject(stage, product_mask(tools.model("mask"), to_float(new)))
    return [f"{view['label']} 시점으로 사진을 다시 찍었어요. 제품 모양이 실물과 같은지 확인해 주세요."]


EDITS = {"image_angle": angle, "image_background": background, "image_composition": composition,
         "image_product": product, "image_props": props, "image_shadow": shadow, "image_lighting": lighting,
         "image_texture": texture, "image_tone": tone}
