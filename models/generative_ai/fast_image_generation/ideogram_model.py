"""Ideogram 4 FP8으로 구조화 캡션에서 포스터 초안을 그립니다.

모듈과 계산은 공식 코드(ideogram-oss/ideogram4, 커밋 990fe1c)를 그대로 쓰고 적재 순서만 바꿉니다. 공식 from_pretrained는
모델 넷을 한꺼번에 올리고(27GB) 변환기와 글자 인코더를 램에 float32로 먼저 만들어(각 30GB 이상), 그래픽 메모리 24GB·램
16GB에서 돌지 않습니다. 여기서는 빈 틀을 만들어 가중치를 디스크에서 그래픽 메모리로 바로 올리고, 글자 인코더를 먼저 쓰고
내린 뒤 변환기 한 쌍을 올립니다.

    pip install git+https://github.com/ideogram-oss/ideogram4@990fe1c
    python -m models.generative_ai.fast_image_generation.ideogram_model jobs.json 출력폴더

jobs.json은 [{"caption": 캡션 JSON 문자열, "preset": "V4_DEFAULT_20", "seed": 1}, ...]이고 출력폴더에 00.png, 01.png ...를
씁니다. "guidance"를 주면 그 값으로 지도 강도를 고정합니다(11월 구성 재현용). 가중치는 게이트되어 있어 허깅페이스에서
약관에 동의한 계정의 HF_TOKEN이 필요합니다. 끝나면 그래픽 메모리가 확실히 비도록 별도 프로세스로 부릅니다.
"""

import gc
import json
import os
import sys
from pathlib import Path

REPO = "ideogram-ai/ideogram-4-fp8"  # ponytail: 판을 고정하지 않았습니다. 첫 내려받기 뒤 revision을 고정합니다.
DEVICE = "cuda"


def weights(component: str, stem: str) -> dict:
    """구성 요소의 가중치를 램을 거치지 않고 그래픽 메모리로 읽습니다(조각난 파일과 단일 파일 모두)."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError
    from safetensors.torch import load_file

    try:
        with open(hf_hub_download(REPO, f"{component}/{stem}.safetensors.index.json")) as index:
            shards = sorted(set(json.load(index)["weight_map"].values()))
    except EntryNotFoundError:
        shards = [f"{stem}.safetensors"]
    tensors = {}
    for shard in shards:
        tensors.update(load_file(hf_hub_download(REPO, f"{component}/{shard}"), device=DEVICE))
    return tensors


def load_fp8(build, tensors: dict, dtype, *, cast: bool, strict: bool):
    """공식 _build_transformer·_load_fp8_text_encoder와 같은 순서이되, 매개변수를 자리만 잡아 램을 쓰지 않습니다."""
    from accelerate import init_empty_weights
    from ideogram4.quantized_loading import load_fp8_state_dict, swap_linears_to_fp8

    with init_empty_weights():  # 버퍼(회전 위치 표)는 실제로 계산해 둡니다
        model = build()
    if cast:
        model.to(dtype)
    with init_empty_weights(include_buffers=True):
        swap_linears_to_fp8(model, tensors, compute_dtype=dtype)
    load_fp8_state_dict(model, tensors, device=DEVICE, dtype=dtype, assign=True, strict=strict)
    return model.eval()


def load_text_encoder(dtype):
    from ideogram4.quantized_loading import FP8_TEXT_ENCODER_CONFIG_FLAG
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    config = AutoConfig.from_pretrained(REPO, subfolder="text_encoder", trust_remote_code=True)
    if not getattr(config, FP8_TEXT_ENCODER_CONFIG_FLAG, False):
        raise RuntimeError("글자 인코더가 FP8 형식이 아닙니다. 이 적재 순서는 FP8 저장소만 다룹니다")
    encoder = load_fp8(lambda: AutoModel.from_config(config, trust_remote_code=True), weights("text_encoder", "model"),
                       dtype, cast=False, strict=False)
    return AutoTokenizer.from_pretrained(REPO, subfolder="tokenizer"), encoder


def screen(check, subject, key_name: str) -> None:
    """Hive 키가 있으면 공식 안전 검사를 돌립니다. 걸리면 그 작업을 멈춥니다."""
    key = os.environ.get(key_name)
    if key and (flags := check(subject, key)):
        raise ValueError(f"안전 검사에 걸렸습니다: {flags}")


def draw(jobs: list[dict], size: tuple[int, int] = (1024, 1024)) -> list:
    """작업마다 초안 한 장(PIL)을 돌려줍니다. 안전 검사에 걸린 작업은 None입니다."""
    import torch
    from huggingface_hub import hf_hub_download
    from ideogram4 import PRESETS, Ideogram4Config, Ideogram4Pipeline, Ideogram4PipelineConfig, Ideogram4Transformer
    from ideogram4 import moderate_image, moderate_prompt
    from ideogram4.pipeline_ideogram4 import _load_autoencoder

    width, height = size
    dtype, device = torch.bfloat16, torch.device(DEVICE)
    pipe = Ideogram4Pipeline(None, None, None, None, None, Ideogram4PipelineConfig(weights_repo=REPO), device, dtype)
    captions = list(dict.fromkeys(job["caption"] for job in jobs))
    pipe._verify_prompts(captions)  # 9GB를 올리기 전에 형식 오류부터 잡습니다
    if not os.environ.get("HIVE_TEXT_MODERATION_KEY") or not os.environ.get("HIVE_VISUAL_MODERATION_KEY"):
        print("경고: Hive 키가 없어 공식 안전 검사 없이 그립니다", file=sys.stderr, flush=True)

    # 1. 글자 인코더: 캡션을 모두 변환해 글자 부분만 램에 둡니다(이미지 자리는 공식 코드에서도 0입니다)
    pipe.text_tokenizer, pipe.text_encoder = load_text_encoder(dtype)
    features = {}
    with torch.no_grad():
        for caption in captions:
            inputs = pipe._build_inputs([caption], height=height, width=width)
            encoded = pipe._encode_text(inputs["token_ids"], inputs["text_position_ids"], inputs["indicator"])
            features[caption] = encoded[:, :inputs["max_text_tokens"]].cpu()
    pipe.text_encoder = None
    del encoded, inputs
    gc.collect()
    torch.cuda.empty_cache()
    print(f"글자 인코더 최대 {torch.cuda.max_memory_allocated() / 2**30:.1f}GB", flush=True)
    torch.cuda.reset_peak_memory_stats()

    # 2. 변환기 한 쌍과 VAE
    for name, component in (("conditional_transformer", "transformer"),
                            ("unconditional_transformer", "unconditional_transformer")):
        setattr(pipe, name, load_fp8(lambda: Ideogram4Transformer(Ideogram4Config()),
                                     weights(component, "diffusion_pytorch_model"), dtype, cast=True, strict=True))
    pipe.autoencoder = _load_autoencoder(hf_hub_download(REPO, "vae/diffusion_pytorch_model.safetensors"), device, dtype)

    images = []
    for job in jobs:
        preset = PRESETS[job["preset"]]
        text = features[job["caption"]].to(device)
        # 공식 __call__을 그대로 돌리되, 글자 변환만 앞에서 저장한 값으로 바꿉니다
        pipe._encode_text = lambda ids, *_: torch.cat(
            [text, text.new_zeros(1, ids.shape[1] - text.shape[1], text.shape[2])], dim=1)
        guidance = (job["guidance"],) * preset.num_steps if "guidance" in job else preset.guidance_schedule
        try:
            screen(moderate_prompt, job["caption"], "HIVE_TEXT_MODERATION_KEY")
            image = pipe(job["caption"], height=height, width=width, num_steps=preset.num_steps,
                         guidance_schedule=guidance, mu=preset.mu, std=preset.std, seed=job["seed"])[0]
            screen(moderate_image, image, "HIVE_VISUAL_MODERATION_KEY")
        except ValueError as error:
            print(f"실패 {len(images):02d}: {error}", flush=True)
            image = None
        images.append(image)
    print(f"변환기 최대 {torch.cuda.max_memory_allocated() / 2**30:.1f}GB", flush=True)
    return images


def main() -> None:
    jobs = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    for index, image in enumerate(draw(jobs)):
        if image is not None:
            image.save(out / f"{index:02d}.png")


if __name__ == "__main__":
    main()
