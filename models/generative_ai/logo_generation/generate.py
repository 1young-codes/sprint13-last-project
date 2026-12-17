"""모델을 하나씩 올려 공통 작업을 생성합니다. GPU 의존성은 실제 실행 시에만 읽습니다."""

from contextlib import AbstractContextManager
import gc
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from .brief import case_id, compile_negative_prompt
from .cutout import process_logo_image, save_previews
from .settings import load_settings, project_path, save_json

MODEL_NAMES = ("qwen", "moss", "qwen_rgba")


class LogoSteps(AbstractContextManager):
    """이 작업의 진행 막대만 교체한다. Qwen은 update를, MOSS는 반복자를 쓴다."""

    def __init__(self, report):
        self.report = report

    def __call__(self, iterable=None, total=None):
        self.total = total if total is not None else len(iterable)
        self.step = 0
        self.report("drawing", 0, self.total)
        return self if iterable is None else self.iterate(iterable)

    def iterate(self, iterable):
        for item in iterable:
            yield item
            self.update()

    def update(self, n=1):
        self.step += n
        self.report("drawing", self.step, self.total)

    def __exit__(self, *args):
        return False


def mask_for_image(model, image: Image.Image):
    from ..photo_retouch.product_mask import product_mask

    return product_mask(model, np.asarray(image.convert("RGB"), dtype=np.float32) / 255)


def run_generation(briefs_data: dict, output_dir: Path, *, models: tuple[str, ...] = ("qwen", "moss"),
                   use_birefnet: bool = False, low_vram: bool = False, limit: int | None = None,
                   model_factories: dict | None = None, on_progress=None) -> dict:
    settings = load_settings()
    output_dir = Path(output_dir)
    if not models or len(set(models)) != len(models) or set(models) - set(MODEL_NAMES):
        raise ValueError("models는 qwen, moss, qwen_rgba 중 중복 없이 선택하세요")
    if limit is not None and limit < 0:
        raise ValueError("limit은 0 이상이어야 합니다")
    jobs = briefs_data["jobs"][:limit] if limit is not None else briefs_data["jobs"]
    identifiers = [case_id(job["id"]) for job in jobs]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("중복된 case id입니다")
    # 저장된 작업을 직접 고쳐도 기본 네거티브를 생략할 수 없습니다.
    for job in jobs:
        mandatory = compile_negative_prompt(job["brief"], job["owner_input"], settings)
        actual = {s.strip().casefold() for s in job["negative_prompt"].split(",")}
        if not {s.strip().casefold() for s in mandatory.split(",")} <= actual:
            raise ValueError(f"{job['id']}: 필수 네거티브가 빠졌습니다. plan을 다시 실행하세요")
    summary_path = output_dir / "run_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {"models": {}}
    factories = model_factories or {}
    for name in models:
        pending = [job for job in jobs if not all((output_dir / job["id"] / name / file).is_file()
                                                  for file in ("raw.png", "transparent.png"))]
        previous = summary["models"].get(name, {})
        stats = {"generated": 0, "skipped": len(jobs) - len(pending), "seconds": 0.0,
                 "peak_vram_bytes": None, "diagnostics": dict(previous.get("diagnostics", {})),
                 "parameters": dict(previous.get("parameters", {})), "error": None}
        summary["models"][name] = stats
        model, mask_model, torch_module, embeddings = None, None, None, None
        started = perf_counter()
        try:
            if not pending:
                continue
            if on_progress:
                on_progress("loading")
            custom = name in factories
            if not custom:
                import torch

                torch_module = torch
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
            if name == "moss":
                prompts = [text for job in pending for text in (job["prompt"], job["negative_prompt"])]
                if custom:
                    encoder = factories.get("encode_prompts", lambda texts, cache_dir: {text: text for text in texts})
                else:
                    from ..fast_image_generation.moss_image_model import encode_prompts

                    encoder = encode_prompts
                embeddings = encoder(prompts, project_path("embeddings_dir", settings))
            if custom:
                model = factories[name](**({"low_vram": low_vram} if name.startswith("qwen") else {}))
            elif name.startswith("qwen"):
                from ..fast_image_generation.qwen_image_model import QwenImageModel

                model = QwenImageModel(low_vram=low_vram)
            else:
                from ..fast_image_generation.moss_image_model import MossImageModel

                model = MossImageModel()
            if use_birefnet and name != "qwen_rgba":
                from ..photo_retouch.product_mask import load_mask_model

                mask_model = load_mask_model(low_vram=low_vram)
            if on_progress:
                model.pipe.progress_bar = LogoSteps(on_progress)
            for job in pending:
                directory = output_dir / job["id"] / name
                directory.mkdir(parents=True, exist_ok=True)
                parameters = dict(job["models"][name])
                parameters.pop("prompt", None)
                parameters.pop("negative_prompt", None)
                size, seed = job["size"], job["seed"]
                if name.startswith("qwen"):
                    parameters["true_cfg_scale"] = max(3.5, parameters["true_cfg_scale"])
                    parameters["preserve_alpha"] = name == "qwen_rgba"
                    raw = model.edit(Image.new("RGB", (size, size), job["canvas_color"]), job["prompt"], seed,
                                     parameters["steps"], negative_prompt=job["negative_prompt"],
                                     true_cfg_scale=parameters["true_cfg_scale"], preserve_alpha=parameters["preserve_alpha"])
                else:
                    positive, negative = embeddings[job["prompt"]], embeddings[job["negative_prompt"]]
                    if not custom:
                        positive = torch_module.load(positive, map_location="cpu", weights_only=True)
                        negative = torch_module.load(negative, map_location="cpu", weights_only=True)
                    raw = model.generate(positive, negative, size, size, seed, parameters["steps"], parameters["cfg"])
                if on_progress:
                    on_progress("cutout")
                raw.save(directory / "raw.png")
                if name == "qwen_rgba":
                    # 네이티브 알파는 색 기반 분리를 거치지 않으며 원본 해상도 그대로 보존합니다.
                    rgba = raw.convert("RGBA")
                    rgba.save(directory / "transparent.png")
                    alpha = np.asarray(rgba.getchannel("A"))
                    diagnostic = {"native_alpha": True, "transparent_ratio": float((alpha == 0).mean()),
                                  "foreground_ratio": float((alpha > 8).mean()), "used_mask_hint": False}
                    diagnostic.update(save_previews(rgba, directory, polarity=job["background_polarity"], settings=settings))
                    save_json(directory / "diagnostics.json", diagnostic)
                else:
                    hint = mask_for_image(mask_model, raw) if mask_model is not None else None
                    diagnostic = process_logo_image(raw, directory, polarity=job["background_polarity"],
                                                    mask_hint=hint, settings=settings)
                if on_progress:
                    on_progress("completed")
                stats["diagnostics"][job["id"]] = diagnostic
                stats["parameters"][job["id"]] = parameters | {"seed": seed, "size": size}
                stats["generated"] += 1
                stats["seconds"] = perf_counter() - started
                save_json(summary_path, summary)
        except Exception as error:
            stats["error"] = f"{type(error).__name__}: {error}"
            raise
        finally:
            stats["seconds"] = perf_counter() - started
            if torch_module is not None and torch_module.cuda.is_available():
                stats["peak_vram_bytes"] = torch_module.cuda.max_memory_allocated()
            del model, mask_model, embeddings
            gc.collect()
            if torch_module is not None:
                torch_module.cuda.empty_cache()
            stats["diagnostic_means"] = {
                key: float(np.mean([value[key] for value in stats["diagnostics"].values() if key in value]))
                for key in ("foreground_ratio", "transparent_ratio", "edge_touch_ratio", "bg_std")
                if any(key in value for value in stats["diagnostics"].values())}
            save_json(summary_path, summary)
    return summary
