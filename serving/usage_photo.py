"""활용 예시 사진: 해석(인식 한 번 + 활용 예시마다 장면 한 번) → MOSS 생성 → 손질·사용 형태 검사.

API 서버가 작업마다 별도 프로세스로 실행한다. 끝나면 프로세스와 함께 그래픽 메모리가 돌아간다.
각도와 업스케일은 빼고, 보정은 서버에 올려 둔 보정 모델로 한다(AD-61).

    python serving/usage_photo.py <작업 폴더> <시드에 더할 값> <활용 예시> [<활용 예시> ...]

<작업 폴더>/input.png를 읽어 활용 예시마다 <작업 폴더>/usage_raw_<순서>.png를 만든다(0부터).
검사에서 세 번 다 떨어진 활용 예시는 파일을 만들지 않는다.
MOSS는 회차마다 한 번 불러와서 그 회차에 그릴 사진을 모두 그린다(최대 세 번).
"""
import sys
import json
import uuid
from pathlib import Path


def die_with_parent() -> None:
    """서버가 어떻게 꺼지든(pkill, 오류) 이 프로세스도 같이 끝나게 한다. 남으면 그래픽 메모리를 계속 잡는다(민기님 리뷰).
    무거운 모듈을 불러오기 전에 부른다. 리눅스에서만 된다."""
    if sys.platform != "linux":
        return
    import ctypes
    import os
    import signal

    ctypes.CDLL(None).prctl(1, signal.SIGKILL)  # 1 = PR_SET_PDEATHSIG
    if os.getppid() == 1:  # 등록하기 전에 서버가 이미 꺼졌으면 바로 끝낸다
        sys.exit(1)


if __name__ == "__main__":
    die_with_parent()

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from PIL import Image  # noqa: E402

from models.generative_ai.usage_examples.generate import generate  # noqa: E402
from models.generative_ai.usage_examples.plan import Planner  # noqa: E402
from models.generative_ai.usage_examples.settings import load_settings  # noqa: E402

MAX_ATTEMPTS = 3


def raw_name(i: int) -> str:
    return f"usage_raw_{i}.png"


def main(folder: Path, usages: list[str], seed: int = 0) -> list[Path | None]:
    planner = Planner()
    seen = planner.see(Image.open(folder / "input.png").convert("RGB"))
    plans = [planner.scene(seen, usage) for usage in usages]
    (folder / "usage_plan.json").write_text(
        json.dumps(dict(zip(usages, plans)), ensure_ascii=False, indent=2), encoding="utf-8")
    settings = load_settings()["generation"]
    condition = settings["default_condition"]
    pending = {i: plan["options"][0] for i, plan in enumerate(plans)}  # 아직 합격하지 못한 활용 예시와 지금 장면
    outs: list[Path | None] = [None] * len(usages)
    checks = {usage: [] for usage in usages}
    for attempt in range(MAX_ATTEMPTS):
        # 가로(1216×832, 약 1.46:1)만 쓴다. 세로(832×1216)는 인스타그램 API 비율(4:5~1.91:1)을 벗어난다.
        # 다시 만들 때 남아 있는 후보를 기존 결과로 재사용하지 않게 이름을 분리합니다.
        jobs = {i: {"id": f"usage_{i}-{uuid.uuid4().hex[:12]}", "prompt": option["prompt"],
                    "negative_prompt": option.get("negative_prompt", settings["negative_prompt"]),
                    "orientation": "landscape", "seed": settings["seed"] + seed + attempt}
                for i, option in pending.items()}
        generate(list(jobs.values()), folder / "moss", [condition])
        for i, job in jobs.items():
            candidate = folder / "moss" / condition / f"{job['id']}.png"
            try:  # 검사 기준은 처음 장면이다. 수정한 장면으로 기준까지 바뀌지 않게 한다
                check = planner.check(Image.open(candidate).convert("RGB"), plans[i]["options"][0])
            except Exception as error:
                check = {"matches": None, "defects": [], "error": f"{type(error).__name__}: {error}"}
            use_candidate = check["matches"] is not False
            checks[usages[i]].append({"attempt": attempt + 1, "seed": job["seed"], **check, "option": pending[i],
                                      "file": raw_name(i) if use_candidate else str(candidate.relative_to(folder))})
            if use_candidate:
                outs[i] = candidate.replace(folder / raw_name(i))
                del pending[i]
            elif attempt + 1 < MAX_ATTEMPTS:
                pending[i] = planner.revise(pending[i], check["defects"])
        (folder / "usage_checks.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8")
        if not pending:
            break
    return outs


if __name__ == "__main__":
    print(main(Path(sys.argv[1]), sys.argv[3:], int(sys.argv[2])))
