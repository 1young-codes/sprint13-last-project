"""활용 예시 사진 한 장: 해석(GPT 두 번) → MOSS 생성. 민기님 PR #17 함수를 그대로 부른다.

API 서버가 작업마다 별도 프로세스로 실행한다. 끝나면 프로세스와 함께 그래픽 메모리가 돌아간다.
각도와 업스케일은 빼고, 보정은 서버에 올려 둔 보정 모델로 한다(AD-61).

    python serving/usage_photo.py <작업 폴더> <활용 예시> [시드에 더할 값]

<작업 폴더>/input.png를 읽어 <작업 폴더>/usage_raw.png를 만든다.
"""
import sys
import json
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

RAW = "usage_raw.png"


def main(folder: Path, usage: str, seed: int = 0) -> Path:
    plan = Planner().plan(Image.open(folder / "input.png").convert("RGB"), usage)
    (folder / "usage_plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    settings = load_settings()["generation"]
    condition = settings["default_condition"]
    # 가로(1216×832, 약 1.46:1)만 쓴다. 세로(832×1216)는 인스타그램 API 비율(4:5~1.91:1)을 벗어난다
    option = plan["options"][0]
    job = {"id": "usage", "prompt": option["prompt"],
           "negative_prompt": option.get("negative_prompt", settings["negative_prompt"]),
           "orientation": "landscape", "seed": settings["seed"] + seed}
    generate([job], folder / "moss", [condition])
    out = folder / RAW
    (folder / "moss" / condition / "usage.png").replace(out)
    return out


if __name__ == "__main__":
    print(main(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 0))
