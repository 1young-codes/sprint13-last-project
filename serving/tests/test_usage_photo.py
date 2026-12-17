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
        def see(self, photo):
            return {}

        def scene(self, seen, usage):
            assert usage == "구이"
            return {"options": [option]}

        def check(self, photo, selected):
            assert selected == option
            return {"matches": True, "defects": []}

    def generate(jobs, folder, conditions):
        from models.generative_ai.usage_examples import settings

        [adapter] = settings.conditions(conditions)
        assert adapter["file"] == "moss-snapshot-lokr-10ep.safetensors"
        assert adapter["strength"] == 0.6
        assert jobs[0]["negative_prompt"] == option["negative_prompt"]
        result = folder / conditions[0]
        result.mkdir(parents=True)
        Image.new("RGB", (8, 8)).save(result / f"{jobs[0]['id']}.png")

    monkeypatch.setattr(usage_photo, "Planner", Planner)
    monkeypatch.setattr(usage_photo, "generate", generate)
    [out] = usage_photo.main(tmp_path, ["구이"])
    assert out.is_file()
    saved = json.loads((tmp_path / "usage_plan.json").read_text(encoding="utf-8"))
    assert saved["구이"]["options"][0] == option
    checks = json.loads((tmp_path / "usage_checks.json").read_text(encoding="utf-8"))["구이"]
    assert len(checks) == 1 and checks[0]["matches"] and checks[0]["file"] == usage_photo.raw_name(0)


@pytest.mark.parametrize("verdicts", [[False, True], [False, False, True], [False, False, False]])
def test_usage_photo_retries_clear_mismatches_and_never_returns_rejected_image(tmp_path, monkeypatch, verdicts):
    import json
    from PIL import Image
    from serving import usage_photo

    Image.new("RGB", (8, 8)).save(tmp_path / "input.png")
    answers = iter(verdicts)
    generated = []
    option = {"prompt": "One boneless ribeye", "negative_prompt": "bones"}

    class Planner:
        def see(self, photo):
            return {}

        def scene(self, seen, usage):
            return {"options": [option]}

        def check(self, photo, selected):
            assert not (tmp_path / usage_photo.raw_name(0)).exists()
            assert selected == option  # 지시문 수정으로 원래 요청의 검사 기준까지 바뀌지 않습니다.
            matches = next(answers)
            return {"matches": matches, "defects": [] if matches else ["갈비뼈가 보임"]}

        def revise(self, selected, defects):
            assert defects == ["갈비뼈가 보임"]
            return {**selected, "prompt": selected["prompt"] + " revised"}

    def generate(jobs, folder, conditions):
        job = jobs[0]
        assert job["negative_prompt"] == "bones"
        generated.append(job)
        target = folder / conditions[0]
        target.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (8, 8), (len(generated), 0, 0)).save(target / f"{job['id']}.png")

    monkeypatch.setattr(usage_photo, "Planner", Planner)
    monkeypatch.setattr(usage_photo, "generate", generate)
    [result] = usage_photo.main(tmp_path, ["스테이크"])
    if any(verdicts):
        assert Image.open(result).getpixel((0, 0)) == (len(verdicts), 0, 0)
    else:  # 세 번 다 떨어지면 사진을 내지 않는다
        assert result is None and not (tmp_path / usage_photo.raw_name(0)).exists()
    assert len(generated) == len(verdicts)
    assert len({job["id"] for job in generated}) == len(verdicts)
    assert len({job["seed"] for job in generated}) == len(verdicts)
    assert [job["prompt"] for job in generated] == [option["prompt"] + " revised" * i for i in range(len(verdicts))]
    checks = json.loads((tmp_path / "usage_checks.json").read_text(encoding="utf-8"))["스테이크"]
    assert [entry["matches"] for entry in checks] == verdicts


@pytest.mark.parametrize("failed_attempt", [1, 2, 3])
@pytest.mark.parametrize("error_type", [TimeoutError, ConnectionError, ValueError])
def test_check_error_returns_latest_candidate_without_marking_it_passed(tmp_path, monkeypatch, failed_attempt, error_type):
    import json
    from PIL import Image
    from serving import usage_photo

    Image.new("RGB", (8, 8)).save(tmp_path / "input.png")
    generated = []

    class Planner:
        def see(self, photo):
            return {}

        def scene(self, seen, usage):
            return {"options": [{"prompt": "One boneless ribeye"}]}

        def check(self, photo, option):
            if len(generated) == failed_attempt:
                raise error_type("검사 호출 실패")
            return {"matches": False, "defects": ["갈비뼈가 보임"]}

        def revise(self, option, defects):
            return {**option, "prompt": option["prompt"] + " revised"}

    def generate(jobs, folder, conditions):
        generated.append(jobs[0])
        target = folder / conditions[0]
        target.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (8, 8), (len(generated), 0, 0)).save(target / f"{jobs[0]['id']}.png")

    monkeypatch.setattr(usage_photo, "Planner", Planner)
    monkeypatch.setattr(usage_photo, "generate", generate)
    [result] = usage_photo.main(tmp_path, ["스테이크"])
    assert len(generated) == failed_attempt
    assert Image.open(result).getpixel((0, 0)) == (failed_attempt, 0, 0)
    checks = json.loads((tmp_path / "usage_checks.json").read_text(encoding="utf-8"))["스테이크"]
    assert [entry["matches"] for entry in checks] == [False] * (failed_attempt - 1) + [None]
    assert checks[-1]["error"] == f"{error_type.__name__}: 검사 호출 실패"
    assert checks[-1]["file"] == usage_photo.raw_name(0)


def test_generation_error_is_not_treated_as_check_error(tmp_path, monkeypatch):
    from PIL import Image
    from serving import usage_photo

    Image.new("RGB", (8, 8)).save(tmp_path / "input.png")

    class Planner:
        def see(self, photo):
            return {}

        def scene(self, seen, usage):
            return {"options": [{"prompt": "One grilled fillet"}]}

    def generate(*args):
        raise RuntimeError("생성 실패")

    monkeypatch.setattr(usage_photo, "Planner", Planner)
    monkeypatch.setattr(usage_photo, "generate", generate)
    with pytest.raises(RuntimeError, match="생성 실패"):
        usage_photo.main(tmp_path, ["구이"])
    assert not (tmp_path / usage_photo.raw_name(0)).exists()


def test_several_usages_redraw_only_failed_ones_and_load_moss_once_per_round(tmp_path, monkeypatch):
    # 회는 첫 회차에 합격, 구이는 두 번째에 합격, 탕은 세 번 다 불합격: 회차마다 생성 모델을 한 번 부르고 남은 것만 그린다
    import json
    from PIL import Image
    from serving import usage_photo

    Image.new("RGB", (8, 8)).save(tmp_path / "input.png")
    verdicts = {"회": [True], "구이": [False, True], "탕": [False, False, False]}
    rounds, seen_calls = [], []

    class Planner:
        def see(self, photo):
            seen_calls.append(photo)
            return {"description": "도미"}

        def scene(self, seen, usage):
            return {"options": [{"prompt": usage}]}

        def check(self, photo, option):
            matches = verdicts[option["prompt"]].pop(0)
            return {"matches": matches, "defects": [] if matches else ["모양이 다름"]}

        def revise(self, option, defects):
            return {**option, "prompt": option["prompt"] + "+"}

    def generate(jobs, folder, conditions):
        rounds.append([job["prompt"] for job in jobs])
        target = folder / conditions[0]
        target.mkdir(parents=True, exist_ok=True)
        for job in jobs:
            Image.new("RGB", (8, 8)).save(target / f"{job['id']}.png")

    monkeypatch.setattr(usage_photo, "Planner", Planner)
    monkeypatch.setattr(usage_photo, "generate", generate)
    outs = usage_photo.main(tmp_path, ["회", "구이", "탕"])
    assert len(seen_calls) == 1
    assert rounds == [["회", "구이", "탕"], ["구이+", "탕+"], ["탕++"]]
    assert outs[0] == tmp_path / usage_photo.raw_name(0) and outs[1] == tmp_path / usage_photo.raw_name(1)
    assert outs[2] is None and not (tmp_path / usage_photo.raw_name(2)).exists()
    checks = json.loads((tmp_path / "usage_checks.json").read_text(encoding="utf-8"))
    assert {usage: len(entries) for usage, entries in checks.items()} == {"회": 1, "구이": 2, "탕": 3}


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
