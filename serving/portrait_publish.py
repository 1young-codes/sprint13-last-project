"""단일 운영 계정용 인물 포스터 게시. 개인 사진은 확정 후에만 받는다."""
import hashlib
import os
from pathlib import Path
import secrets
import tempfile
import threading

from fastapi import APIRouter, File, Form, Header, HTTPException, UploadFile
from PIL import Image

import instagram_publish as ig
from instagram_photo import upload_for_instagram, delete_from_instagram_bucket

router = APIRouter()
_lock = threading.Lock()
_posts = {}


def account(key):
    expected = os.getenv("PORTRAIT_PUBLISH_KEY")
    if not expected or not os.getenv("INSTAGRAM_USER_ID") or not os.getenv("INSTAGRAM_ACCESS_TOKEN"):
        raise HTTPException(503, "서버에 게시할 인스타그램 계정과 게시 키를 설정해 주세요.")
    if not secrets.compare_digest(key.encode(), expected.encode()):
        raise HTTPException(403, "게시 키를 확인해 주세요.")
    try:
        user = ig._call("GET", ig._account(), fields="id,username")
        if str(user["id"]) == ig._account() and user.get("username"):
            return {"id": str(user["id"]), "username": user["username"]}
    except (ig.InstagramError, KeyError):
        pass
    raise HTTPException(502, "인스타그램 계정과 게시 권한을 확인해 주세요.")


@router.get("/portrait/account")
def current_account(x_publish_key: str = Header("")):
    return account(x_publish_key)


@router.post("/portrait/publish")
def publish(photo: UploadFile = File(...), caption: str = Form(...), username: str = Form(...),
            x_publish_key: str = Header("")):
    owner = account(x_publish_key)
    if username != owner["username"]:
        raise HTTPException(409, "게시 계정이 바뀌었습니다. 다시 확인해 주세요.")
    data = photo.file.read(10 * 1024 * 1024 + 1)
    if not caption.strip() or len(caption) > 2200 or len(data) > 10 * 1024 * 1024:
        raise HTTPException(422, "게시글은 1~2200자, 포스터는 10MB 이하여야 합니다.")
    digest = (owner["id"], hashlib.sha256(data).digest(), caption)
    with _lock:
        if digest in _posts:
            if _posts[digest] is None:
                raise HTTPException(409, "이미 게시 중입니다.")
            return _posts[digest]
        _posts[digest] = None
    url = None
    try:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "poster.jpg"
            path.write_bytes(data)
            with Image.open(path) as im:
                if im.format != "JPEG" or im.size != (1080, 1350):
                    raise HTTPException(422, "1080 × 1350 포스터를 확인해 주세요.")
                im.load()
            url = upload_for_instagram(path)
        result = ig.publish_photo(url, caption)
        with _lock:
            _posts[digest] = result
        return result
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(502, "게시 결과를 확인하지 못했어요. 재시도 전에 계정을 확인해 주세요.") from exc
    finally:
        with _lock:
            if _posts.get(digest) is None:
                _posts.pop(digest, None)
        if url:
            try:
                delete_from_instagram_bucket(url)
            except Exception:
                import logging
                logging.getLogger(__name__).warning("인물 포스터 임시 파일 삭제 실패")
