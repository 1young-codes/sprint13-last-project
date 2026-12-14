"""같은 상품도 입력이나 검수 방식이 달라지면 별도의 출력 경로에서 다시 생성합니다."""

import hashlib
import json
from pathlib import Path


def renderer_digest():
    root = Path(__file__).parent
    digest = hashlib.sha256()
    sources = {*root.glob("poster_*.py"), root / "creative_brief.py", root / "text_render.py", root / "studio.py"}
    for path in sorted(sources):
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_text(encoding="utf-8").encode("utf-8"))
    return digest.hexdigest()


def request_digest(item, photo, settings, seed, renderer):
    args = {"item": item, "size": photo.size, "seed": seed, "renderer": renderer,
            "settings": {k: settings.get(k) for k in ("canvas", "generation", "fonts", "poster")}}
    digest = hashlib.sha256(json.dumps(args, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    digest.update(photo.convert("RGB").tobytes())
    return digest.hexdigest()


def _read_plan(path, key):
    try:
        plan = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if (not isinstance(plan, dict) or plan.get("request_sha256") != key
            or not isinstance(plan.get("brief"), dict) or not plan["brief"].get("headline")
            or not isinstance(plan.get("concepts"), list) or not plan["concepts"]
            or not all(isinstance(c, dict) for c in plan["concepts"])):
        return None
    return plan


def write_record(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def select_run(root, key):
    """기존 결과는 남겨 두고 현재 요청의 경로를 latest.json에 기록합니다."""
    folder = root
    revision = 0
    while True:
        plan = _read_plan(folder / "plan.json", key)
        if plan or not folder.exists() or not any(folder.iterdir()):
            break
        # 새 요청 또는 손상된 기획은 별도 경로에 저장합니다. 축약 키가 같아도 전체 해시를 확인합니다.
        revision += 1
        name = key[:16] if revision == 1 else f"{key[:16]}-{revision}"
        folder = root / "revisions" / name
    folder.mkdir(parents=True, exist_ok=True)
    write_record(root / "latest.json", {"path": folder.relative_to(root).as_posix(), "request_sha256": key})
    return folder, plan
