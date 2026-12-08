"""TOML 기본값과 LOGO_GEN_ 환경 변수/.env 설정."""

from copy import deepcopy
import json
from pathlib import Path
import tomllib

from ..photo_retouch.settings import env_value

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parents[2]


def read_toml(name: str) -> dict:
    with (PACKAGE_DIR / name).open("rb") as source:
        return tomllib.load(source)


def load_settings() -> dict:
    settings = deepcopy(read_toml("settings.toml"))

    def override(table, prefix=()):
        for key, value in table.items():
            path = (*prefix, key)
            if isinstance(value, dict):
                override(value, path)
                continue
            name = "_".join(path).upper()
            raw = env_value("LOGO_GEN_" + name, prefixed=False)
            if prefix == ("paths",):
                raw = env_value("LOGO_GEN_" + key.upper(), prefixed=False) or raw
            if raw is not None:
                table[key] = raw if isinstance(value, str) else json.loads(raw)
                if type(table[key]) is not type(value):
                    raise ValueError(f"LOGO_GEN_{name}의 자료형이 잘못되었습니다")

    override(settings)
    return settings


def project_path(name: str, settings: dict | None = None) -> Path:
    return PROJECT_ROOT / (settings or load_settings())["paths"][name]


def create_interpreter(settings: dict | None = None):
    from ..photo_retouch.interpret import Interpreter

    ai = Interpreter()
    ai.settings = ai.settings | (settings or load_settings())["interpret"]
    ai.client = ai.client.with_options(timeout=ai.settings["timeout_seconds"])
    return ai


def save_json(path: Path, value: dict) -> None:
    """진행 중에도 이전 완료 결과를 잃지 않게 같은 폴더에서 교체합니다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)
