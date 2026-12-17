"""가게 정보로 로고 후보를 만든다. API 서버가 모델을 내린 동안 별도 프로세스로 부른다.

    python serving/logo_run.py <가게 정보 json> <결과 폴더>

기획안(GPT)은 한 번만 만들고, 시드만 바꾼 작업 SEEDS개를 Qwen, MOSS 순서로 만든다(민기님 logo_generation).
끝나면 결과 폴더에 candidates.json(모델, 시드, 투명 로고 경로)을 쓴다. 서버는 이 파일이 있어야 다 만든 것으로 본다.
"""
import json
import os
import sys
from pathlib import Path


def die_with_parent() -> None:
    """서버가 어떻게 꺼지든(pkill, 오류) 이 프로세스도 같이 끝나게 한다. 남으면 그래픽 메모리를 계속 잡는다(민기님 리뷰).
    무거운 모듈을 불러오기 전에 부른다. 리눅스에서만 된다. serving/usage_photo.py와 같은 방식."""
    if sys.platform != "linux":
        return
    import ctypes
    import signal

    ctypes.CDLL(None).prctl(1, signal.SIGKILL)  # 1 = PR_SET_PDEATHSIG
    if os.getppid() == 1:  # 등록하기 전에 서버가 이미 꺼졌으면 바로 끝낸다
        sys.exit(1)


if __name__ == "__main__":
    die_with_parent()

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.generative_ai.logo_generation.brief import compile_job, interpret_brief, normalize_owner_input  # noqa: E402
from models.generative_ai.logo_generation.generate import run_generation  # noqa: E402
from models.generative_ai.logo_generation.settings import create_interpreter, load_settings, save_json  # noqa: E402
from models.generative_ai.photo_retouch.settings import env_value  # noqa: E402

SEEDS = 2  # 모델마다 2장, 모두 4장
MODELS = ("qwen", "moss")
MOSS_STEPS_KEY = "LOGO_GEN_GENERATION_MOSS_STEPS"
DEFAULT_MOSS_STEPS = "30"


def use_default_moss_steps() -> None:
    """환경 변수와 .env 어디에도 MOSS 단계 수가 없을 때만 30을 쓴다. 있으면 그 값을 그대로 둔다(민기님 리뷰)."""
    if env_value(MOSS_STEPS_KEY, prefixed=False) is None:
        os.environ[MOSS_STEPS_KEY] = DEFAULT_MOSS_STEPS


def main(fields_path: Path, output: Path) -> None:
    use_default_moss_steps()
    settings = load_settings()
    owner = normalize_owner_input(json.loads(fields_path.read_text(encoding="utf-8")))
    brief = interpret_brief(create_interpreter(settings), owner, settings=settings)
    base = settings["generation"]["seed"]
    jobs = [compile_job({"id": f"seed{i}", **owner}, brief, settings, seed=base + i) for i in range(SEEDS)]
    save_json(output / "briefs.json", {"jobs": jobs})
    total = len(jobs) * len(MODELS)

    def candidates():
        return [{"model": model, "seed": job["seed"], "file": f"{job['id']}/{model}/normalized.png"}
                for model in MODELS for job in jobs if (output / job["id"] / model / "normalized.png").is_file()]

    def report(stage, step=0, steps=0):
        items = candidates()
        if stage == "completed":
            stage = "finishing" if len(items) == total else "loading"
        save_json(output / "progress.json", {
            "stage": stage, "step": step, "steps": steps, "total": total, "candidates": items,
        })

    run_generation({"jobs": jobs}, output, models=MODELS, on_progress=report)
    save_json(output / "candidates.json", {"brief": brief, "candidates": candidates()})


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
