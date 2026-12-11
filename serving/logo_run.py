"""가게 정보로 로고 후보를 만든다. API 서버가 모델을 내린 동안 별도 프로세스로 부른다.

    python serving/logo_run.py <가게 정보 json> <결과 폴더>

기획안(GPT)은 한 번만 만들고, 시드만 바꾼 작업 SEEDS개를 Qwen, MOSS 순서로 만든다(민기님 logo_generation).
끝나면 결과 폴더에 candidates.json(모델, 시드, 투명 로고 경로)을 쓴다. 서버는 이 파일이 있어야 다 만든 것으로 본다.
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.generative_ai.logo_generation.brief import compile_job, interpret_brief, normalize_owner_input  # noqa: E402
from models.generative_ai.logo_generation.generate import run_generation  # noqa: E402
from models.generative_ai.logo_generation.settings import create_interpreter, load_settings, save_json  # noqa: E402

SEEDS = 2  # 모델마다 2장, 모두 4장
MODELS = ("qwen", "moss")
DEFAULT_MOSS_STEPS = "30"


def main(fields_path: Path, output: Path) -> None:
    os.environ.setdefault("LOGO_GEN_GENERATION_MOSS_STEPS", DEFAULT_MOSS_STEPS)
    settings = load_settings()
    owner = normalize_owner_input(json.loads(fields_path.read_text(encoding="utf-8")))
    brief = interpret_brief(create_interpreter(settings), owner, settings=settings)
    base = settings["generation"]["seed"]
    jobs = [compile_job({"id": f"seed{i}", **owner}, brief, settings, seed=base + i) for i in range(SEEDS)]
    save_json(output / "briefs.json", {"jobs": jobs})
    run_generation({"jobs": jobs}, output, models=MODELS)
    candidates = [{"model": model, "seed": job["seed"], "file": f"{job['id']}/{model}/normalized.png"}
                  for model in MODELS for job in jobs if (output / job["id"] / model / "normalized.png").is_file()]
    save_json(output / "candidates.json", {"brief": brief, "candidates": candidates})


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
