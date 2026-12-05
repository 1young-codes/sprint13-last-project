"""인스타그램 시연 계정에 사진을 게시한다. 한 장, 또는 옆으로 넘겨 보는 여러 장. 주소와 값은 docs/api-spec.md의 게시 부분을 따른다.

토큰(INSTAGRAM_ACCESS_TOKEN)과 계정 번호(INSTAGRAM_USER_ID)는 환경 변수에서 읽는다.
토큰은 요청 머리말에만 넣고, 로그와 오류 문장에는 넣지 않는다.
"""
import json
import logging
import os
import time
import urllib.error
import urllib.parse
import urllib.request

GRAPH = "https://graph.facebook.com/v27.0"
WAIT_SECONDS = 2  # 컨테이너가 준비됐는지 다시 묻는 간격
WAIT_TRIES = 15
MAX_PHOTOS = 10  # 인스타그램이 게시글 하나에 받는 사진 수
NOT_SET = "서버에 인스타그램 연결 정보가 없습니다."
NO_ANSWER = "인스타그램에 연결하지 못했습니다. 잠시 뒤 다시 시도해 주세요."
REJECTED = "인스타그램이 게시를 받지 않았습니다."
BLOCKED = "인스타그램 개발자 계정 확인이 필요해서 게시할 수 없습니다."
BLOCKED_SUBCODE = 5258005  # "API access blocked". 11/26~11/30에 겪은 개발자 계정 잠금

log = logging.getLogger("instagram")


class InstagramError(Exception):
    """화면에 그대로 보여 줄 한국어 이유를 담는다."""


def _call(method: str, path: str, **params: str) -> dict:
    """Graph API를 한 번 부르고 응답(JSON)을 돌려준다."""
    token = os.environ.get("INSTAGRAM_ACCESS_TOKEN")
    if not token:
        raise InstagramError(NOT_SET)
    url, data = f"{GRAPH}/{path}", urllib.parse.urlencode(params).encode()
    if method == "GET":
        url, data = f"{url}?{data.decode()}", None
    request = urllib.request.Request(url, data=data, method=method, headers={"Authorization": f"Bearer {token}"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.load(response)
    except urllib.error.HTTPError as e:
        try:
            error = json.load(e).get("error", {})
        except ValueError:
            error = {}
        # Meta가 돌려준 이유는 영어라서 로그에만 남기고, 화면에는 번호만 보여 준다
        log.warning("인스타그램 오류 %s/%s: %s", error.get("code"), error.get("error_subcode"), error.get("message"))
        if error.get("error_subcode") == BLOCKED_SUBCODE:
            raise InstagramError(BLOCKED) from None
        raise InstagramError(f"{REJECTED} (오류 번호 {error.get('code', e.code)})") from None
    except (urllib.error.URLError, TimeoutError):
        raise InstagramError(NO_ANSWER) from None


def _account() -> str:
    account = os.environ.get("INSTAGRAM_USER_ID")
    if not account:
        raise InstagramError(NOT_SET)
    return account


def _wait_ready(container: str) -> None:
    """Meta가 사진을 다 가져갈 때까지 기다린다. 그 뒤에야 게시하거나 묶을 수 있다."""
    for _ in range(WAIT_TRIES):
        status = _call("GET", container, fields="status_code")["status_code"]
        if status == "FINISHED":
            return
        if status != "IN_PROGRESS":
            raise InstagramError(f"{REJECTED} (사진 상태 {status})")
        time.sleep(WAIT_SECONDS)
    raise InstagramError(NO_ANSWER)


def _publish(account: str, container: str) -> dict:
    """준비된 컨테이너를 게시하고, 게시물 번호와 주소를 돌려준다.

    게시가 된 뒤에는 예외를 내지 않는다. 게시물 주소만 못 받으면 permalink를 None으로 돌려준다.
    """
    media_id = _call("POST", f"{account}/media_publish", creation_id=container)["id"]
    try:
        permalink = _call("GET", media_id, fields="permalink")["permalink"]
    except (InstagramError, KeyError):
        # 게시는 이미 됐다. 여기서 실패로 돌리면 다시 눌렀을 때 같은 글이 두 번 올라간다(상훈님 리뷰)
        log.warning("게시물 %s 의 주소를 받지 못했습니다", media_id)
        permalink = None
    return {"media_id": media_id, "permalink": permalink}


def publish_photo(image_url: str, caption: str) -> dict:
    """사진 한 장과 글을 게시하고, 게시물 번호와 주소를 돌려준다. 사진 주소는 Meta 서버가 열 수 있어야 한다."""
    account = _account()
    container = _call("POST", f"{account}/media", image_url=image_url, caption=caption)["id"]
    _wait_ready(container)
    return _publish(account, container)


def publish_carousel(image_urls: list[str], caption: str) -> dict:
    """사진 여러 장을 옆으로 넘겨 보는 게시글 하나로 게시한다. 첫 주소가 첫 장이 된다.

    순서: 사진마다 낱장 컨테이너 → 낱장을 묶은 컨테이너(글은 여기에 붙인다) → 게시.
    인스타그램은 모든 사진을 첫 장의 비율에 맞춰 자른다.
    """
    if not 2 <= len(image_urls) <= MAX_PHOTOS:
        raise InstagramError(f"여러 장 게시글은 사진 2장에서 {MAX_PHOTOS}장까지 올릴 수 있습니다.")
    account = _account()
    children = [_call("POST", f"{account}/media", image_url=url, is_carousel_item="true")["id"] for url in image_urls]
    for child in children:
        _wait_ready(child)
    container = _call("POST", f"{account}/media", media_type="CAROUSEL", children=",".join(children),
                      caption=caption)["id"]
    _wait_ready(container)
    return _publish(account, container)
