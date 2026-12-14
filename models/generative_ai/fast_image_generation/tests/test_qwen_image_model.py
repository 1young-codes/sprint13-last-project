"""그래픽 카드 없이 QwenImageModel.edit()의 하위 호환성, 부정 지시 검증, 알파 보존 옵션을 검증합니다."""

from types import SimpleNamespace

from PIL import Image
import pytest

from models.generative_ai.fast_image_generation.qwen_image_model import QwenImageModel


def stub_qwen_model(calls: list[dict], output_rgba=(12, 34, 56, 78)) -> QwenImageModel:
    model = QwenImageModel.__new__(QwenImageModel)
    model.low_vram = False
    model.calibration = None
    model.ratios = {}
    model.current_lora = None

    def pipe(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(images=[Image.new("RGBA", (64, 64), output_rgba)])

    model.pipe = pipe
    model.run_steps = lambda generate, steps: generate()
    return model


def test_edit_preserves_default_call_and_rgb_output():
    calls = []
    model = stub_qwen_model(calls)
    result = model.edit(Image.new("RGBA", (64, 64), (255, 0, 0, 10)), "prompt", seed=7, steps=25)
    assert result.mode == "RGB"
    assert result.getpixel((0, 0)) == (12, 34, 56)
    assert "negative_prompt" not in calls[0]
    assert calls[0]["true_cfg_scale"] == 1.0
    assert calls[0]["image"].mode == "RGB"


@pytest.mark.parametrize("true_cfg_scale", [1.0, 0.5, 0.0, -1.0])
def test_edit_rejects_negative_prompt_when_true_cfg_scale_not_above_one(true_cfg_scale):
    calls = []
    model = stub_qwen_model(calls)
    with pytest.raises(ValueError, match="true_cfg_scale > 1"):
        model.edit(Image.new("RGB", (64, 64)), "prompt", seed=1, steps=4,
                   negative_prompt="watermark", true_cfg_scale=true_cfg_scale)
    assert calls == []


def test_edit_forwards_negative_prompt_and_preserves_model_alpha():
    calls = []
    model = stub_qwen_model(calls, output_rgba=(20, 40, 60, 123))
    result = model.edit(Image.new("RGB", (64, 64)), "logo", seed=3, steps=10,
                        negative_prompt="watermark", true_cfg_scale=3.5, preserve_alpha=True)
    assert result.mode == "RGBA"
    assert result.getpixel((0, 0)) == (20, 40, 60, 123)
    assert calls[0]["negative_prompt"] == "watermark"
    assert calls[0]["true_cfg_scale"] == 3.5
