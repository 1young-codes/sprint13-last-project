import json
from pathlib import Path
import sys

import pytest


@pytest.fixture
def app(tmp_path):
    notebook = Path(__file__).resolve().parents[1] / "moss_texture_colab.ipynb"
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    for cell in cells:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"]).removeprefix("%%writefile /content/moss_style_app.py\n")
        compile(source, cell["id"], "exec")
        if cell["id"] == "style-ui-source":
            path = tmp_path / "moss_style_app.py"
            path.write_text(source, encoding="utf-8")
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
    module["status"](tmp_path, "style-1024-16ep", "training", 2304, 288, eta_seconds=5020)
    dashboard = AppTest.from_file(str(path)).run()
    assert not dashboard.exception
    dashboard.text_input(key="run_name").set_value("comparison-8bit")
    dashboard.number_input(key="epochs").set_value(10)
    dashboard.selectbox(key="optimizer").select("AdamW8bit")
    dashboard.button[0].click().run()
    assert not dashboard.exception
    settings = module["read_settings"](tmp_path)
    assert settings["run_name"] == "comparison-8bit"
    assert settings["epochs"] == 10
    assert settings["optimizer"] == "AdamW8bit"
