"""python -m models.generative_ai.logo_generation"""

import argparse
import json
from pathlib import Path

from PIL import Image

from .brief import plan_benchmark
from .compare import build_html_report, evaluate_pairs
from .cutout import process_logo_image
from .generate import MODEL_NAMES, mask_for_image, run_generation
from .settings import PACKAGE_DIR, create_interpreter, load_settings, project_path


def main(argv=None):
    parser = argparse.ArgumentParser(description="자영업자 로고 기획·생성·투명 분리·비교")
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan", help="실제 언어 모델로 브리프 생성")
    plan.add_argument("--cases", type=Path, default=PACKAGE_DIR / "benchmark_30.json")
    plan.add_argument("--output", type=Path)
    for name in ("generate", "compare", "evaluate"):
        command = commands.add_parser(name)
        command.add_argument("--briefs", type=Path, required=True)
        command.add_argument("--output-dir", type=Path)
        command.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=["qwen", "moss"])
        if name == "generate":
            command.add_argument("--use-birefnet", action="store_true")
            command.add_argument("--low-vram", action="store_true")
            command.add_argument("--limit", type=int)
    cutout = commands.add_parser("cutout")
    cutout.add_argument("--input-dir", type=Path, required=True)
    cutout.add_argument("--use-birefnet", action="store_true")
    cutout.add_argument("--polarity", choices=["white", "black"])
    single = commands.add_parser("single")
    for field in ("store-name", "category", "mood", "note", "logo-type", "colors", "avoid"):
        single.add_argument("--" + field, required=field in {"store-name", "category"}, default="")
    single.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=["qwen", "moss"])
    single.add_argument("--output-dir", type=Path)
    single.add_argument("--use-birefnet", action="store_true")
    single.add_argument("--low-vram", action="store_true")
    args = parser.parse_args(argv)
    settings = load_settings()
    output = getattr(args, "output_dir", None) or project_path("output_dir", settings)
    if args.command == "plan":
        cases = json.loads(args.cases.read_text(encoding="utf-8"))
        path = args.output or output / "briefs.json"
        plan_benchmark(create_interpreter(settings), cases, path, settings=settings)
        print(path)
    elif args.command == "cutout":
        paths = sorted(args.input_dir.rglob("raw.png"))
        if not paths:
            paths = sorted(path for path in args.input_dir.iterdir() if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
                           and path.name not in {"transparent.png", "normalized.png", "checker.png", "on_light.png", "on_dark.png", "avatar_64.png"})
        if not paths:
            parser.error("분리할 이미지가 없습니다")
        model = None
        if args.use_birefnet:
            from ..photo_retouch.product_mask import load_mask_model

            model = load_mask_model()
        for path in paths:
            # 네이티브 알파 트랙은 색 분리로 덮어쓰지 않습니다.
            if path.parent.name == "qwen_rgba":
                continue
            with Image.open(path) as image:
                raw = image.convert("RGB")
            directory = path.parent if path.name == "raw.png" else args.input_dir / path.stem
            hint = mask_for_image(model, raw) if model is not None else None
            process_logo_image(raw, directory, polarity=args.polarity, mask_hint=hint, settings=settings)
        print(args.input_dir)
    elif args.command == "single":
        owner = {key: getattr(args, key) for key in ("store_name", "category", "mood", "note", "logo_type", "colors", "avoid")}
        # 상호가 달라도 이전 single 결과를 건너뛰지 않게 입력별로 폴더를 분리합니다.
        import hashlib

        identifier = "single-" + hashlib.sha256(json.dumps(owner, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:12]
        path = output / identifier / "briefs.json"
        data = plan_benchmark(create_interpreter(settings), [{"id": identifier, **owner}], path, settings=settings)
        run_generation(data, output, models=tuple(args.models), use_birefnet=args.use_birefnet, low_vram=args.low_vram)
        print(build_html_report(data, output, tuple(args.models)))
    else:
        data = json.loads(args.briefs.read_text(encoding="utf-8"))
        models = tuple(args.models)
        if args.command == "generate":
            run_generation(data, output, models=models, use_birefnet=args.use_birefnet,
                           low_vram=args.low_vram, limit=args.limit)
            print(output / "run_summary.json")
        elif args.command == "compare":
            print(build_html_report(data, output, models))
        else:
            evaluate_pairs(create_interpreter(settings), data, output, models)
            print(output / "eval_scores.json")


if __name__ == "__main__":
    main()
