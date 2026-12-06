"""그래픽 카드 없이, 가중치를 복사하지 않고 파일 매핑으로 읽는지 검증합니다 (VM 시스템 메모리 부족 대책, 12/6)."""

import ctypes

import torch
from safetensors.torch import save_file
from torch import nn

from models.generative_ai.fast_image_generation.int8_linear_layers import MappedSafetensors
from models.generative_ai.fast_image_generation.qwen_image_model import cpu_tensors, restore_tensors


def test_mapped_tensors_match_the_file_and_point_into_the_mapping(tmp_path):
    tensors = {"q": torch.randint(-128, 127, (6, 4), dtype=torch.int8), "b": torch.randn(3, 5).to(torch.bfloat16),
               "f": torch.randn(7), "empty": torch.empty(0, 3)}
    path = tmp_path / "w.safetensors"
    save_file(tensors, path)
    mapped = MappedSafetensors(path)
    assert set(mapped.keys()) == set(tensors)
    start = ctypes.addressof(ctypes.c_char.from_buffer(mapped.map))
    for key, expected in tensors.items():
        tensor = mapped.get_tensor(key)
        assert tensor.dtype == expected.dtype and tensor.shape == expected.shape
        assert torch.equal(tensor, expected)
        if tensor.numel():
            # 복사본이 아니라 파일 매핑 안을 가리킨다
            assert start <= tensor.untyped_storage().data_ptr() < start + len(mapped.map)
            assert tensor.to("cpu") is tensor  # 같은 장치로 옮겨도 복사하지 않는다


def test_restore_puts_back_the_same_cpu_tensors_after_moving():
    model = nn.Sequential(nn.Linear(4, 3), nn.BatchNorm1d(3))
    before = {name: tensor.data_ptr() for name, tensor in model.state_dict().items()}
    saved = cpu_tensors(model)
    model.to("meta")  # 그래픽 카드로 옮기는 것과 같은 방식으로 가중치를 바꿔 끼움
    assert all(tensor.is_meta for tensor in model.state_dict().values())
    restore_tensors(saved)
    after = {name: tensor.data_ptr() for name, tensor in model.state_dict().items()}
    assert after == before  # 새로 복사하지 않고 원래 텐서가 돌아왔다
