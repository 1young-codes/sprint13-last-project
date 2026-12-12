"""Colab 없이 스냅샷 학습 설정과 비교 목록을 검사합니다."""

from hashlib import sha256
import json
from pathlib import Path
import struct
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


NOTEBOOK = Path(__file__).parents[1] / "moss_snapshot_aitoolkit_colab.ipynb"


@pytest.fixture
def cells():
    doc = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return {
        cell["id"]: compile("".join(cell["source"]), cell["id"], "exec")
        for cell in doc["cells"] if cell["cell_type"] == "code"
    }


def test_snapshot_run(cells, tmp_path, monkeypatch):
    cuda = Mock()
    cuda.get_device_properties.return_value.total_memory = 40 * 2**30
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    monkeypatch.setitem(sys.modules, "google.colab", SimpleNamespace(drive=Mock()))
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=lambda *a, **kw: str(tmp_path)))
    monkeypatch.chdir(tmp_path)
    env = {"sha256": sha256, "DATASET_DIGEST": "example", "NUM_IMAGES": 402}
    with monkeypatch.context() as patch:
        # Colab의 절대 경로 두 개만 임시 디렉터리로 연결합니다.
        patch.setitem(sys.modules, "pathlib", SimpleNamespace(Path=lambda p: tmp_path / p.lstrip("/")))
        (tmp_path / "content/drive/MyDrive/moss-snapshot-lora/dataset/train").mkdir(parents=True)
        exec(cells["snap-02"], env)
    env.update(Path=Path, LOCAL_TRAIN=tmp_path / "train", env_python="python", run=Mock())

    def generate_config():
        exec(cells["snap-08"], env)
        job = json.loads(env["job_path"].read_text(encoding="utf-8"))["config"]
        assert job["name"] == env["RUN_NAME"]
        return job["process"][0]

    pilot = generate_config()
    assert pilot["train"]["steps"] == pilot["save"]["save_every"] == 16
    assert pilot["train"]["disable_sampling"]
    pilot_name = env["RUN_NAME"]
    env.update(PILOT=False, MODE="20ep")
    config = generate_config()
    assert pilot_name != env["RUN_NAME"]
    train = config["train"]
    assert train["steps"] == 4020 and config["save"]["save_every"] == 402
    assert train["noise_scheduler"] == "flowmatch"
    assert train["timestep_type"] == "shift" and train["content_or_style"] == "balanced"
    assert train["batch_size"] == 1 and train["gradient_accumulation"] == 2
    assert train["lr"] == 5e-5 and train["lr_scheduler"] == "cosine"
    assert train["lr_scheduler_params"] == {"T_max": 4020, "eta_min": 1e-5}
    assert not train["train_text_encoder"] and not train["ema_config"]["use_ema"]
    assert not train["disable_sampling"] and len(config["sample"]["samples"]) == 8
    assert config["network"]["type"] == "lokr" and config["network"]["lokr_factor"] == 4
    assert config["network"]["lokr_full_rank"]
    assert config["model"]["model_kwargs"]["sample_shift"] == 5.0
    assert config["datasets"][0]["caption_dropout_rate"] == 0.05

    run_dir = env["output_root"] / env["RUN_NAME"]
    for step in range(402, 4021, 402):
        header = json.dumps({
            "__metadata__": {"training_info": json.dumps({"step": step})},
            "proj.qkv.lokr_w1": {}, "proj.qkv.lokr_w2": {},
        }).encode()
        (run_dir / f"{step}.safetensors").write_bytes(struct.pack("<Q", len(header)) + header)
    exec(cells["snap-10"], env)
    plan = json.loads((run_dir / "evaluation-plan.json").read_text(encoding="utf-8"))
    assert len(plan["candidates"]) == 32
    assert {(c["epoch"], c["strength"]) for c in plan["candidates"]} == {
        (epoch, strength) for epoch in range(6, 21, 2) for strength in (0.6, 0.8, 1.0, 1.2)
    }
    env["DATASET_DIGEST"] = "other"
    generate_config()
    assert env["RUN_NAME"] != run_dir.name


def test_colab_install_recovers_and_checks_gpu_before_marking_ready(cells, tmp_path):
    import os
    import subprocess

    toolkit = tmp_path / "ai-toolkit"
    toolkit.mkdir()
    old_env = tmp_path / "venv" / "bin"
    old_env.mkdir(parents=True)
    (old_env / "python").touch()
    (tmp_path / "deps-test").touch()
    calls = []
    gpu_ready = False

    def execute(cmd, **kwargs):
        if cmd[0] == "git":
            return subprocess.CompletedProcess(cmd, 0, stdout="test\n")
        calls.append(cmd)
        if cmd[1] == "-c" and "import pip" in cmd[2] and not Path(cmd[0]).is_file():
            raise FileNotFoundError(cmd[0])
        if cmd[1:3] == ["-m", "virtualenv"]:
            assert cmd[cmd.index("--python") + 1] == sys.executable
            assert "--system-site-packages" in cmd
            binary = Path(cmd[-1]) / "bin" / "python"
            binary.parent.mkdir(parents=True)
            binary.touch()
        if cmd[1] == "-c" and "import sys, torch" in cmd[2] and not gpu_ready:
            return subprocess.CompletedProcess(cmd, 1, stdout="GPU check failed")
        return subprocess.CompletedProcess(cmd, 0, stdout="OK")

    env = dict(WORK=tmp_path, TOOLKIT=toolkit, TOOLKIT_REVISION="test", sys=sys,
               os=os, torch=SimpleNamespace(__version__="test"),
               subprocess=SimpleNamespace(run=execute, PIPE=subprocess.PIPE, STDOUT=subprocess.STDOUT))
    with pytest.raises(RuntimeError, match="GPU check failed"):
        exec(cells["snap-06"], env)
    assert env["env_python"].is_relative_to(tmp_path / f"aitk-{sys.implementation.cache_tag}")
    assert not env["deps_marker"].exists()
    gpu_ready = True
    exec(cells["snap-06"], env)
    assert env["deps_marker"].exists()
    assert any("requirements_base.txt" in cmd for cmd in calls)
    calls.clear()
    exec(cells["snap-06"], env)
    assert all("-m" not in cmd for cmd in calls)
    assert (old_env / "python").exists()
