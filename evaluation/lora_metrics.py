"""LoRA 비교 및 epoch 추이 평가용 정량 지표 엔진.

- Style LoRA (T2I):
  - CMMD: CLIP 임베딩 기반 RBF MMD^2 (소표본 20~40장에서도 FID보다 안정적, 낮을수록 실사에 가까움)
  - DINOv2 실사 분포 거리(dino_mmd) 및 Base 대비 구도/피사체 보존도(dino_vs_base)
  - CLIPScore: 프롬프트-이미지 정합성 (과적합·프롬프트 무시 변곡점 감지)
  - PickScore: 사람 선호 예측 점수 (동일 프롬프트·시드 상대 비교)
- Restore LoRA (Paired Edit):
  - LPIPS: 정답 실사 대비 지각 거리 (낮을수록 가까움, 마스크 내/외 분리 지원)
  - structure / delta_e / psnr: 기존 photo_retouch/fidelity.py 기준을 재사용한 보존 지표
"""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
from PIL import Image, ImageOps

from models.generative_ai.photo_retouch.adjustments import luminance
from models.generative_ai.photo_retouch.fidelity import structure_map, to_lab
from models.generative_ai.photo_retouch.settings import load_settings as load_retouch_settings

DEFAULT_CLIP_MODEL = "openai/clip-vit-large-patch14-336"
DEFAULT_DINO_MODEL = "facebook/dinov2-base"
DEFAULT_PICKSCORE_PROCESSOR = "laion/CLIP-ViT-H-14-laion2B-s32B-b79K"
DEFAULT_PICKSCORE_MODEL = "yuvalkirstain/PickScore_v1"
DEFAULT_LPIPS_NET = "alex"


def load_rgb_image(path: Path, size: tuple[int, int] | None = None) -> Image.Image:
    """EXIF 회전을 반영해 RGB PIL 이미지를 읽습니다."""
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        if size is not None and image.size != size:
            image = image.resize(size, Image.Resampling.LANCZOS)
        return image.copy()


def load_rgb_array(path: Path, size: tuple[int, int] | None = None) -> np.ndarray:
    """0~1 float32 RGB 배열을 반환합니다."""
    return np.asarray(load_rgb_image(path, size=size), dtype=np.float32) / 255.0


def load_mask_array(path: Path, size: tuple[int, int]) -> np.ndarray:
    """0~1 float32 단일 채널 마스크를 읽습니다 (흰색=편집 영역, 검정=보존 영역)."""
    with Image.open(path) as source:
        mask = ImageOps.exif_transpose(source).convert("L")
        if mask.size != size:
            mask = mask.resize(size, Image.Resampling.NEAREST)
        return np.asarray(mask, dtype=np.float32) / 255.0


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float64)
    if arr.ndim == 1:
        norm = np.linalg.norm(arr)
        return arr / norm if norm > 0 else arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return np.where(norms > 0, arr / np.maximum(norms, 1e-12), arr)


def rbf_mmd2(x: np.ndarray, y: np.ndarray, *, sigma: float = 10.0, scale: float = 1000.0) -> float:
    """RBF 커널 기반 MMD^2 (CMMD 표준 공식, Jayasumana et al. CVPR 2024).

    표본 크기가 작아도(20~40장) 분산이 안정적이며, 두 분포가 같으면 0에 가깝습니다.
    """
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError("두 임베딩 행렬은 같은 차원의 2차원 배열이어야 합니다")
    if len(a) == 0 or len(b) == 0:
        raise ValueError("MMD 계산에는 최소 1개 이상의 임베딩이 필요합니다")

    gamma = 1.0 / (2.0 * (sigma ** 2))
    a_sq = np.sum(a * a, axis=1, keepdims=True)
    b_sq = np.sum(b * b, axis=1, keepdims=True)

    d_aa = np.maximum(a_sq + a_sq.T - 2.0 * (a @ a.T), 0.0)
    d_bb = np.maximum(b_sq + b_sq.T - 2.0 * (b @ b.T), 0.0)
    d_ab = np.maximum(a_sq + b_sq.T - 2.0 * (a @ b.T), 0.0)

    k_aa = np.exp(-gamma * d_aa)
    k_bb = np.exp(-gamma * d_bb)
    k_ab = np.exp(-gamma * d_ab)

    # CMMD 표준: 대각 원소를 제외한 unbiased 추정 (표본이 1장뿐이면 biased fallback)
    if len(a) > 1:
        term_aa = (np.sum(k_aa) - len(a)) / (len(a) * (len(a) - 1))
    else:
        term_aa = float(np.mean(k_aa))
    if len(b) > 1:
        term_bb = (np.sum(k_bb) - len(b)) / (len(b) * (len(b) - 1))
    else:
        term_bb = float(np.mean(k_bb))
    term_ab = float(np.mean(k_ab))

    return float(scale * max(0.0, term_aa + term_bb - 2.0 * term_ab))


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    va = l2_normalize(np.asarray(a, dtype=np.float64).reshape(-1))
    vb = l2_normalize(np.asarray(b, dtype=np.float64).reshape(-1))
    return float(np.dot(va, vb))


def psnr_score(target: np.ndarray, candidate: np.ndarray, region: np.ndarray | None = None) -> float:
    """0~1 RGB 배열 기준 PSNR (dB). 완전 일치 시 100.0으로 상한을 둡니다."""
    diff = (target - candidate) ** 2
    if region is not None and region.any():
        mse = float(diff[region].mean())
    else:
        mse = float(diff.mean())
    if mse <= 1e-10:
        return 100.0
    return float(10.0 * np.log10(1.0 / mse))


def paired_fidelity_metrics(
    target: np.ndarray,
    candidate: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    sigma: float | None = None,
) -> dict[str, float | None]:
    """복원 LoRA용 정답 실사 대비 픽셀/구조/색차 보존 지표.

    mask가 주어지면:
    - mask > 0.5: 편집 대상 영역 (*_in)
    - mask <= 0.5: 보존해야 할 배경/비편집 영역 (*_out)
    """
    if target.shape != candidate.shape:
        raise ValueError("정답 이미지와 결과 이미지의 크기가 달라 비교할 수 없습니다")
    if sigma is None:
        sigma = float(load_retouch_settings()["fidelity"]["structure_sigma_px"])

    struct_map = structure_map(luminance(target), luminance(candidate), sigma)
    delta_e_map = np.linalg.norm(to_lab(candidate) - to_lab(target), axis=-1)

    metrics: dict[str, float | None] = {
        "structure": float(struct_map.mean()),
        "delta_e": float(delta_e_map.mean()),
        "psnr": psnr_score(target, candidate),
    }

    if mask is not None:
        edit_region = mask > 0.5
        keep_region = ~edit_region
        metrics["mask_edit_ratio"] = float(edit_region.mean())
        metrics["structure_in"] = float(struct_map[edit_region].mean()) if edit_region.any() else None
        metrics["delta_e_in"] = float(delta_e_map[edit_region].mean()) if edit_region.any() else None
        metrics["psnr_in"] = psnr_score(target, candidate, edit_region) if edit_region.any() else None
        metrics["structure_out"] = float(struct_map[keep_region].mean()) if keep_region.any() else None
        metrics["delta_e_out"] = float(delta_e_map[keep_region].mean()) if keep_region.any() else None
        metrics["psnr_out"] = psnr_score(target, candidate, keep_region) if keep_region.any() else None
    else:
        metrics["mask_edit_ratio"] = None
        metrics["structure_in"] = None
        metrics["delta_e_in"] = None
        metrics["psnr_in"] = None
        metrics["structure_out"] = None
        metrics["delta_e_out"] = None
        metrics["psnr_out"] = None
    return metrics


def _resolve_device(device: str | None) -> str:
    if device:
        return device
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _clear_cuda(device: str) -> None:
    gc.collect()
    if device.startswith("cuda"):
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _extract_tensor(output) -> "torch.Tensor":
    """transformers 버전 차이(Tensor vs ModelOutput)를 안전하게 흡수합니다."""
    if hasattr(output, "image_embeds") and output.image_embeds is not None:
        return output.image_embeds
    if hasattr(output, "text_embeds") and output.text_embeds is not None:
        return output.text_embeds
    if hasattr(output, "pooler_output") and output.pooler_output is not None:
        return output.pooler_output
    if hasattr(output, "last_hidden_state") and output.last_hidden_state is not None:
        return output.last_hidden_state[:, 0]
    return output


class MetricBackends:
    """CLIP / DINOv2 / PickScore / LPIPS 모델 실행 백엔드.

    각 메서드는 한 모델만 올렸다가 작업을 마치면 즉시 해제해 L4(24GB) VRAM을 넘지 않게 합니다.
    단위 테스트에서는 각 메서드를 가짜 함수로 주입해 GPU 없이 검증할 수 있습니다.
    """

    def __init__(
        self,
        *,
        device: str | None = None,
        clip_model: str = DEFAULT_CLIP_MODEL,
        dino_model: str = DEFAULT_DINO_MODEL,
        pickscore_model: str = DEFAULT_PICKSCORE_MODEL,
        pickscore_processor: str = DEFAULT_PICKSCORE_PROCESSOR,
        lpips_net: str = DEFAULT_LPIPS_NET,
        batch_size: int = 8,
    ):
        self.device = device
        self.clip_model = clip_model
        self.dino_model = dino_model
        self.pickscore_model = pickscore_model
        self.pickscore_processor = pickscore_processor
        self.lpips_net = lpips_net
        self.batch_size = max(1, int(batch_size))

    def clip_embed_images_and_texts(
        self,
        image_paths: list[Path],
        texts: list[str],
    ) -> tuple[dict[Path, np.ndarray], dict[str, np.ndarray]]:
        """CLIP 이미지·텍스트 임베딩을 한 번의 모델 로드로 계산합니다 (CMMD + CLIPScore 겸용)."""
        import torch
        from transformers import CLIPModel, CLIPProcessor

        device = _resolve_device(self.device)
        processor = CLIPProcessor.from_pretrained(self.clip_model)
        model = CLIPModel.from_pretrained(self.clip_model).to(device).eval()
        image_embeds: dict[Path, np.ndarray] = {}
        text_embeds: dict[str, np.ndarray] = {}
        try:
            with torch.inference_mode():
                unique_paths = list(dict.fromkeys(image_paths))
                total_batches = (len(unique_paths) + self.batch_size - 1) // self.batch_size
                for b_idx, start in enumerate(range(0, len(unique_paths), self.batch_size), 1):
                    chunk = unique_paths[start:start + self.batch_size]
                    pil_images = [load_rgb_image(p) for p in chunk]
                    inputs = processor(images=pil_images, return_tensors="pt").to(device)
                    feats = _extract_tensor(model.get_image_features(**inputs)).float().cpu().numpy()
                    for path, vec in zip(chunk, feats, strict=True):
                        image_embeds[path] = vec
                    if b_idx == 1 or b_idx % 5 == 0 or b_idx == total_batches:
                        print(f"  [CLIP img] {min(start + self.batch_size, len(unique_paths))}/{len(unique_paths)}", flush=True)

                unique_texts = [t for t in dict.fromkeys(texts) if t]
                for start in range(0, len(unique_texts), self.batch_size):
                    chunk = unique_texts[start:start + self.batch_size]
                    inputs = processor(text=chunk, padding=True, truncation=True, return_tensors="pt").to(device)
                    feats = _extract_tensor(model.get_text_features(**inputs)).float().cpu().numpy()
                    for text, vec in zip(chunk, feats, strict=True):
                        text_embeds[text] = vec
        finally:
            del model, processor
            _clear_cuda(device)
        return image_embeds, text_embeds

    def dino_embed_images(self, image_paths: list[Path]) -> dict[Path, np.ndarray]:
        """DINOv2 CLS 임베딩을 계산합니다 (Base 대비 구도 보존도 + 실사 분포 거리)."""
        import torch
        from transformers import AutoImageProcessor, AutoModel

        device = _resolve_device(self.device)
        processor = AutoImageProcessor.from_pretrained(self.dino_model)
        model = AutoModel.from_pretrained(self.dino_model).to(device).eval()
        embeds: dict[Path, np.ndarray] = {}
        try:
            with torch.inference_mode():
                unique_paths = list(dict.fromkeys(image_paths))
                total_batches = (len(unique_paths) + self.batch_size - 1) // self.batch_size
                for b_idx, start in enumerate(range(0, len(unique_paths), self.batch_size), 1):
                    chunk = unique_paths[start:start + self.batch_size]
                    pil_images = [load_rgb_image(p) for p in chunk]
                    inputs = processor(images=pil_images, return_tensors="pt").to(device)
                    outputs = model(**inputs)
                    feats = outputs.last_hidden_state[:, 0].float().cpu().numpy()
                    for path, vec in zip(chunk, feats, strict=True):
                        embeds[path] = vec
                    if b_idx == 1 or b_idx % 5 == 0 or b_idx == total_batches:
                        print(f"  [DINOv2] {min(start + self.batch_size, len(unique_paths))}/{len(unique_paths)}", flush=True)
        finally:
            del model, processor
            _clear_cuda(device)
        return embeds

    def pickscore_pairs(self, pairs: list[tuple[Path, str]]) -> dict[tuple[Path, str], float]:
        """PickScore(사람 선호 예측 점수)를 계산합니다."""
        import torch
        from transformers import AutoModel, AutoProcessor

        device = _resolve_device(self.device)
        processor = AutoProcessor.from_pretrained(self.pickscore_processor)
        model = AutoModel.from_pretrained(self.pickscore_model).to(device).eval()
        scores: dict[tuple[Path, str], float] = {}
        try:
            with torch.inference_mode():
                unique_pairs = [(p, t) for p, t in dict.fromkeys(pairs) if t]
                total_batches = (len(unique_pairs) + self.batch_size - 1) // self.batch_size
                for b_idx, start in enumerate(range(0, len(unique_pairs), self.batch_size), 1):
                    chunk = unique_pairs[start:start + self.batch_size]
                    pil_images = [load_rgb_image(p) for p, _ in chunk]
                    texts = [t for _, t in chunk]
                    image_inputs = processor(images=pil_images, padding=True, truncation=True, max_length=77,
                                             return_tensors="pt").to(device)
                    text_inputs = processor(text=texts, padding=True, truncation=True, max_length=77,
                                            return_tensors="pt").to(device)
                    img_embs = _extract_tensor(model.get_image_features(**image_inputs)).float()
                    txt_embs = _extract_tensor(model.get_text_features(**text_inputs)).float()
                    img_embs = img_embs / img_embs.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                    txt_embs = txt_embs / txt_embs.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                    logit_scale = float(model.logit_scale.exp().item()) if hasattr(model, "logit_scale") else 100.0
                    batch_scores = (logit_scale * (img_embs * txt_embs).sum(dim=-1)).cpu().numpy()
                    for pair, value in zip(chunk, batch_scores, strict=True):
                        scores[pair] = float(value)
                    if b_idx == 1 or b_idx % 5 == 0 or b_idx == total_batches:
                        print(f"  [PickScore] {min(start + self.batch_size, len(unique_pairs))}/{len(unique_pairs)}", flush=True)
        finally:
            del model, processor
            _clear_cuda(device)
        return scores

    def lpips_pairs(
        self,
        items: list[tuple[Path, Path, Path | None]],
    ) -> dict[tuple[Path, Path, Path | None], dict[str, float | None]]:
        """LPIPS 지각 거리를 계산합니다. 마스크가 있으면 spatial map으로 내부/외부를 분리합니다."""
        try:
            import lpips
        except ImportError as exc:
            raise RuntimeError("LPIPS 계산을 위해 `pip install lpips`가 필요합니다 (또는 --skip-lpips 옵션 사용).") from exc
        import torch

        device = _resolve_device(self.device)
        loss_fn = lpips.LPIPS(net=self.lpips_net, spatial=True).to(device).eval()
        results: dict[tuple[Path, Path, Path | None], dict[str, float | None]] = {}
        try:
            with torch.inference_mode():
                for target_path, cand_path, mask_path in dict.fromkeys(items):
                    target = load_rgb_array(target_path)
                    h, w = target.shape[:2]
                    cand = load_rgb_array(cand_path, size=(w, h))
                    t_tensor = torch.from_numpy(target * 2.0 - 1.0).permute(2, 0, 1).unsqueeze(0).to(device)
                    c_tensor = torch.from_numpy(cand * 2.0 - 1.0).permute(2, 0, 1).unsqueeze(0).to(device)
                    dist_map = loss_fn(t_tensor, c_tensor).squeeze().float().cpu().numpy()
                    entry: dict[str, float | None] = {
                        "lpips": float(dist_map.mean()),
                        "lpips_in": None,
                        "lpips_out": None,
                    }
                    if mask_path is not None and mask_path.is_file():
                        mask = load_mask_array(mask_path, size=(w, h))
                        edit = mask > 0.5
                        keep = ~edit
                        if edit.any():
                            entry["lpips_in"] = float(dist_map[edit].mean())
                        if keep.any():
                            entry["lpips_out"] = float(dist_map[keep].mean())
                    results[(target_path, cand_path, mask_path)] = entry
        finally:
            del loss_fn
            _clear_cuda(device)
        return results
