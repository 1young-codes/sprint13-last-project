import json
from pathlib import Path
import sys
from time import monotonic, sleep, time

import pytest


@pytest.fixture
def app(tmp_path):
    notebook = Path(__file__).resolve().parents[1] / "moss_texture_colab.ipynb"
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    for cell in cells:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        if source.startswith("%%writefile "):
            filename = source.splitlines()[0].split("/")[-1]
            source = source.partition("\n")[2]
            (tmp_path / filename).write_text(source, encoding="utf-8")
        compile(source, cell["id"], "exec")
    path = tmp_path / "moss_style_app.py"
    namespace = {"__name__": "moss_style_app"}
    exec(compile(path.read_bytes(), str(path), "exec"), namespace)
    return path, namespace


def test_defaults_preserve_training_and_reject_unsafe_names(app):
    _, module = app
    settings = module["validate_settings"]({})
    ids = [f"A1-{n}" for n in range(17)] + [f"P1-{n}" for n in range(253)]
    assert module["run_name"](settings) == "style-1024-16ep"
    assert module["update_count"](ids, settings) == (287, 144)
    assert settings["epochs"] * 144 == 2304
    assert settings["save_every_epochs"] * 144 == 288
    for invalid in ({"run_name": "../outside"}, {"epochs": True}, {"resolution": 1030}):
        with pytest.raises(ValueError):
            module["validate_settings"](invalid)


def test_research_settings_change_repeats_schedule_and_model_shape(app):
    _, module = app
    settings = module["validate_settings"]({
        "general_repeats": 3, "priority_repeats": 5, "grad_accum": 2,
        "scheduler": "linear", "warmup_steps": 2, "resolution": 976,
        "bucket_steps": 32, "rank": 4, "alpha": 8.5, "ffn_up_rank": 16,
        "blocks_to_swap": 7, "text_encoder_blocks_to_swap": 0,
    })
    assert module["update_count"](["A1-1", "B2-1", "P1-1"], settings) == (13, 7)
    assert module["training_warmup"](settings, 14, 7) == 2
    with pytest.raises(ValueError, match="웜업 스텝"):
        module["training_warmup"](settings | {"warmup_steps": 14}, 14, 7)


def test_large_research_values_are_parsed_as_text_without_preset_caps(app):
    _, module = app
    settings = module["parse_settings_text"]({
        "epochs": "1111111111111", "general_repeats": "31", "priority_repeats": "452",
        "rank": "256", "resolution": "2096", "bucket_steps": "48", "learning_rate": "2e-2",
        "optimizer": "Prodigy", "scheduler": "cosine_with_restarts", "gradient_checkpointing": False,
    })
    _, per_epoch = module["update_count"](["A1-1", "P1-1"], settings)
    assert settings["epochs"] * per_epoch == 268888888888862
    assert settings["rank"] == 256 and settings["bucket_steps"] == 48
    assert settings["learning_rate"] == .02 and settings["optimizer"] == "Prodigy"
    assert settings["scheduler"] == "cosine_with_restarts" and settings["gradient_checkpointing"] is False
    with pytest.raises(ValueError, match="정수"):
        module["parse_settings_text"]({"epochs": "2.5"})
    with pytest.raises(ValueError, match="유한한 숫자"):
        module["parse_settings_text"]({"learning_rate": "nan"})


def test_streams_carriage_return_progress_and_logs_stderr(app, tmp_path, capsys):
    _, module = app
    child = (
        "import sys, time; "
        "sys.stderr.write('Caching latents\\n'); sys.stderr.flush(); "
        "sys.stderr.write('steps: 50%|█████| 2/4 [00:10<00:10, 5.00s/it]\\r'); "
        "sys.stderr.flush(); time.sleep(.15); "
        "print('steps: 100%|██████████| 4/4 [00:20<00:00, 5.00s/it]')"
    )
    module["train_with_progress"]([sys.executable, "-c", child], tmp_path, tmp_path, "resume", 8, 4)
    output = capsys.readouterr().out
    assert "Caching latents\nsteps: 50%" in output
    assert output == (tmp_path / "resume/training.log").read_text(encoding="utf-8")
    assert module["read_step"]("steps: 50%|█████| 2/4 [00:10<00:10, 5.00s/it]", 8, 4) == (6, 10)
    assert json.loads((tmp_path / "style-progress.json").read_text())["step"] == 8


def test_streamlit_saves_the_same_config_the_notebook_reads(app, tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    path, module = app
    monkeypatch.setenv("MOSS_STYLE_PROJECT", str(tmp_path))
    monkeypatch.setenv("MOSS_STYLE_EXPORT", str(tmp_path))
    monkeypatch.setenv("MOSS_STYLE_WORK", str(tmp_path / "work"))
    module["status"](tmp_path, "style-1024-16ep", "training", 2304, 288, eta_seconds=5020)
    dashboard = AppTest.from_file(str(path)).run()
    assert not dashboard.exception
    dashboard.text_input(key="run_name").set_value("comparison-8bit")
    dashboard.text_input(key="epochs").set_value("1111111111111")
    dashboard.text_input(key="optimizer").set_value("AdamW8bit")
    dashboard.checkbox(key="gradient_checkpointing").uncheck()
    dashboard.button(key="style_save").click().run()
    assert not dashboard.exception
    settings = module["read_settings"](tmp_path)
    assert settings["run_name"] == "comparison-8bit"
    assert settings["epochs"] == 1111111111111
    assert settings["optimizer"] == "AdamW8bit"
    assert settings["gradient_checkpointing"] is False


def test_streamlit_starts_and_stops_a_worker(app, tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    path, module = app
    work = tmp_path / "work"
    worker = path.with_name("moss_style_worker.py")
    worker.write_text(
        "import json, os, sys, time\n"
        "from pathlib import Path\n"
        "from moss_style_app import run_name, status\n"
        "if sys.argv[1] == '--bucket-report':\n"
        "    fields = json.load(sys.stdin)\n"
        "    plan = {'name': run_name(fields), 'resolution': fields['resolution'], 'bucket_steps': fields['bucket_steps'],\n"
        "            'images': [{'id': 'A1-0001', 'original': [770, 512], 'resized': [770, 512],\n"
        "                        'bucket': [768, 512], 'trim': [1, 0, 1, 0]}]}\n"
        "    Path(sys.argv[2]).write_text(json.dumps(plan), encoding='utf-8')\n"
        "    sys.exit(0)\n"
        "settings = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))\n"
        "project = Path(os.environ['MOSS_STYLE_PROJECT'])\n"
        "status(project, run_name(settings), 'training', 8, 3)\n"
        "time.sleep(30)\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("MOSS_STYLE_PROJECT", str(tmp_path))
    monkeypatch.setenv("MOSS_STYLE_EXPORT", str(tmp_path))
    monkeypatch.setenv("MOSS_STYLE_WORK", str(work))
    (tmp_path / "images.json").write_text(json.dumps({
        "profile": "moss-image-sft", "pilot": False,
        "images": [{"id": "A1-0001", "split": "train"}],
    }), encoding="utf-8")
    dashboard = AppTest.from_file(str(path)).run()
    dashboard.checkbox(key="pilot").check()
    dashboard.text_input(key="run_name").set_value("streamlit-pilot")
    dashboard.button(key="style_start").click().run()
    assert not dashboard.exception
    job = module["read_job"](work)
    assert job["run"] == "streamlit-pilot"
    plan = json.loads((tmp_path / job["run"] / "bucket-plan.json").read_text(encoding="utf-8"))
    assert plan["images"][0]["trim"] == [1, 0, 1, 0]
    try:
        deadline = monotonic() + 8
        while json.loads((tmp_path / "style-progress.json").read_text(encoding="utf-8"))["step"] != 3:
            assert monotonic() < deadline
            sleep(.05)
        with pytest.raises(ValueError, match="이미 학습 중"):
            module["start_job"](tmp_path, tmp_path, work, worker, {"pilot": True})
        dashboard.run()
        assert any(table.value.iloc[0]["비율"] == "3:2" for table in dashboard.dataframe if "비율" in table.value.columns)
        assert dashboard.button(key="style_start").disabled
        dashboard.button(key="style_stop").click().run()
        assert not dashboard.exception
        deadline = monotonic() + 8
        while module["active_job"](tmp_path, work, worker):
            assert monotonic() < deadline
            sleep(.05)
        progress = json.loads((tmp_path / "style-progress.json").read_text(encoding="utf-8"))
        assert progress["stage"] == "stopped" and progress["step"] == 3
        assert not dashboard.run().button(key="style_start").disabled
    finally:
        process = module["training_process"](job, worker)
        if process:
            process.kill()


def test_resume_uses_the_latest_complete_checkpoint(app, tmp_path):
    _, module = app
    for step in (288, 576):
        state = tmp_path / f"style-step{step:08d}-state"
        state.mkdir()
        (state / "train_state.json").write_text(json.dumps({"current_step": step}), encoding="utf-8")
        for name in ("model.safetensors", "optimizer.bin", "scheduler.bin", "random_states_0.pkl"):
            if step == 288 or name != "optimizer.bin":
                (state / name).write_bytes(b"saved")
    result = module["last_complete_state"](tmp_path, 2304, 144)
    assert result.name == "style-step00000288-state"


def test_manual_save_and_stop_are_sent_to_the_active_trainer(app, tmp_path, monkeypatch):
    path, module = app
    project = tmp_path / "drive"
    work = tmp_path / "work"
    worker = path.with_name("moss_style_worker.py")
    out = project / "research"
    job = {"run": "research", "id": "current", "started": time() - 10}
    module["save_json"](work / "style-job.json", job)
    module["save_json"](out / "style_run/status.json", {"state": "running", "updated_at": time()})
    monkeypatch.setitem(module, "training_process", lambda *_: object())
    module["save_during_training"](project, work, worker, "current")
    module["stop_job"](project, work, worker, "current")
    queue = out / "style_run/commands"
    assert [json.loads(file.read_text(encoding="utf-8")) for file in sorted(queue.glob("*.json"))] == [
        {"command": "save"}, {"command": "stop", "save": True, "save_state": False},
    ]


def test_finished_lora_is_available_in_the_streamlit_results(app, tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    path, _ = app
    monkeypatch.setenv("MOSS_STYLE_PROJECT", str(tmp_path))
    monkeypatch.setenv("MOSS_STYLE_EXPORT", str(tmp_path))
    monkeypatch.setenv("MOSS_STYLE_WORK", str(tmp_path / "work"))
    out = tmp_path / "style-1024-16ep"
    out.mkdir()
    (out / "style-project.safetensors").write_bytes(b"test checkpoint")
    dashboard = AppTest.from_file(str(path)).run()
    assert not dashboard.exception
    assert dashboard.get("download_button")[0].proto.label == "LoRA 다운로드"


def test_notebook_embeds_its_app_and_worker_and_opens_a_separate_tab_without_login():
    notebook = Path(__file__).resolve().parents[1] / "moss_texture_colab.ipynb"
    cells = {c["id"]: "".join(c["source"]) for c in json.loads(notebook.read_text(encoding="utf-8"))["cells"]}
    assert cells["style-ui-source"].startswith("%%writefile /content/moss_style_app.py")
    assert cells["style-worker-source"].startswith("%%writefile /content/moss_style_worker.py")
    launcher = cells["style-ui-launch"]
    assert 'target="_blank"' in launcher
    assert 'f"--server.baseUrlPath={app_path}"' in launcher
    assert 'link = f"{public_url}/{app_path}/"' in launcher
    assert "getpass" not in launcher and "--allowed-mail" not in launcher
    assert "NGROK_AUTHTOKEN" not in launcher


def test_bf16_reaches_both_launcher_and_training_script():
    import argparse
    import ast

    notebook = Path(__file__).resolve().parents[1] / "moss_texture_colab.ipynb"
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    source = "".join(next(c["source"] for c in cells if c["id"] == "style-worker-source"))
    tree = ast.parse(source.split("\n", 1)[1])
    assignment = next(node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == "args" for t in node.targets))
    # Read the actual command's precision arguments on each side of the script path.
    argv = [node.value if isinstance(node, ast.Constant) else "placeholder"
            for node in assignment.value.elts]
    script = argv.index("moss_image_train_network.py")
    parser = argparse.ArgumentParser()
    parser.add_argument("--mixed_precision", default="no")
    launch, _ = parser.parse_known_args(argv[:script])
    training, _ = parser.parse_known_args(argv[script + 1:])
    assert launch.mixed_precision == "bf16"
    assert training.mixed_precision == "bf16"


@pytest.mark.parametrize("previous_session", [False, True])
def test_service_cell_reports_saved_progress_and_leaves_training_running(tmp_path, monkeypatch, previous_session):
    import ast
    from datetime import datetime, timezone
    from types import SimpleNamespace

    notebook = Path(__file__).resolve().parents[1] / "moss_texture_colab.ipynb"
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    source = "".join(next(c["source"] for c in cells if c["id"] == "style-service-monitor"))
    tree = ast.parse(source)
    definitions = ast.Module(
        body=[node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef))],
        type_ignores=[],
    )
    namespace = {}
    exec(compile(definitions, "style-service-monitor", "exec"), namespace)
    monkeypatch.setenv("MOSS_STYLE_SESSION", "current")
    progress = tmp_path / "progress.json"
    progress.write_text(json.dumps({
        "session": "previous" if previous_session else "current",
        "run": "first", "stage": "training", "step": 12, "total": 2304,
        "updated": datetime.now(timezone.utc).isoformat(),
    }), encoding="utf-8")
    updates = []
    namespace["display"] = lambda *args, **kwargs: SimpleNamespace(
        update=lambda data, **kwargs: updates.append(data["text/plain"]),
    )
    live = SimpleNamespace(poll=lambda: None)
    service = ("https://example.test/", [live, live])

    def interrupt(seconds):
        assert seconds == 30
        raise KeyboardInterrupt

    namespace["sleep"] = interrupt
    namespace["watch_style_service"](service, progress)
    assert "12 / 2,304" in updates[-1]
    assert ("이전 런타임 기록" in updates[-1]) == previous_session
    assert progress.is_file()

    # A lost server ends the cell instead of leaving a misleading running indicator.
    namespace["watch_style_service"](
        (service[0], [SimpleNamespace(poll=lambda: 1), live]), progress,
    )
    assert "새 탭 연결 프로세스 종료" in updates[-1]
