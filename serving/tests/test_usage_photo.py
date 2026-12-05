import subprocess
import sys
import time
from pathlib import Path

import pytest

SERVING = Path(__file__).resolve().parents[1]


def test_usage_photo_passes_negative_prompt_to_generator(tmp_path, monkeypatch):
    from PIL import Image
    from serving import usage_photo
    import json

    Image.new("RGB", (8, 8)).save(tmp_path / "input.png")
    option = {"name_ko": "생선구이", "prompt": "One fillet", "negative_prompt": "heads, split panels"}

    class Planner:
        def plan(self, photo, usage):
            assert usage == "구이"
            return {"options": [option]}

    def generate(jobs, folder, conditions):
        assert jobs[0]["negative_prompt"] == option["negative_prompt"]
        result = folder / conditions[0]
        result.mkdir(parents=True)
        Image.new("RGB", (8, 8)).save(result / "usage.png")

    monkeypatch.setattr(usage_photo, "Planner", Planner)
    monkeypatch.setattr(usage_photo, "generate", generate)
    assert usage_photo.main(tmp_path, "구이").is_file()
    saved = json.loads((tmp_path / "usage_plan.json").read_text(encoding="utf-8"))
    assert saved["options"][0] == option


@pytest.mark.skipif(sys.platform != "linux", reason="부모가 죽으면 같이 끝나기는 리눅스에서만 된다")
def test_child_dies_with_server(tmp_path):
    # 서버(부모)를 강제로 끄면 생성 프로세스(자식)도 끝나서 그래픽 메모리를 붙잡지 않는다 (민기님 리뷰)
    pid_file = tmp_path / "child.pid"
    child = (f"import sys, os, time; sys.path.insert(0, {str(SERVING)!r}); "
             "from usage_photo import die_with_parent; die_with_parent(); "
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
    raise AssertionError("서버를 꺼도 생성 프로세스가 남았습니다")
