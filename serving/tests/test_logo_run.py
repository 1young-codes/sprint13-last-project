import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

SERVING = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("env, dotenv, expected", [
    (None, None, "30"),  # 둘 다 없으면 기본값
    (None, "50", "50"),  # .env 값을 덮지 않는다 (민기님 리뷰)
    ("20", "50", "20"),  # 환경 변수가 .env보다 먼저
])
def test_moss_steps_default_only_when_unset(tmp_path, monkeypatch, env, dotenv, expected):
    from models.generative_ai.photo_retouch import settings as retouch_settings
    from serving import logo_run

    monkeypatch.setattr(retouch_settings, "PROJECT_ROOT", tmp_path)
    monkeypatch.delenv(logo_run.MOSS_STEPS_KEY, raising=False)
    if env is not None:
        monkeypatch.setenv(logo_run.MOSS_STEPS_KEY, env)
    if dotenv is not None:
        (tmp_path / ".env").write_text(f"{logo_run.MOSS_STEPS_KEY}={dotenv}\n", encoding="utf-8")
    logo_run.use_default_moss_steps()
    from models.generative_ai.logo_generation.settings import load_settings
    assert load_settings()["generation"]["moss"]["steps"] == int(expected)


@pytest.mark.skipif(sys.platform != "linux", reason="부모가 죽으면 같이 끝나기는 리눅스에서만 된다")
def test_logo_process_dies_with_server(tmp_path):
    # 서버(부모)를 강제로 끄면 로고 생성 프로세스(자식)도 끝나서 그래픽 메모리를 붙잡지 않는다 (민기님 리뷰)
    pid_file = tmp_path / "child.pid"
    child = (f"import sys, os, time; sys.path.insert(0, {str(SERVING)!r}); "
             "from logo_run import die_with_parent; die_with_parent(); "
             f"open({str(pid_file)!r}, 'w').write(str(os.getpid())); time.sleep(60)")
    parent = subprocess.Popen([sys.executable, "-c",
                               f"import subprocess, sys; subprocess.run([sys.executable, '-c', {child!r}])"])
    for _ in range(100):
        if pid_file.exists() and pid_file.read_text():
            break
        time.sleep(0.1)
    pid = int(pid_file.read_text())
    parent.kill()
    parent.wait()
    for _ in range(50):
        if not Path(f"/proc/{pid}").exists() or "Z" in Path(f"/proc/{pid}/stat").read_text().split()[2]:
            return
        time.sleep(0.1)
    os.kill(pid, 9)
    raise AssertionError("서버를 꺼도 로고 생성 프로세스가 남았습니다")
