import io
import json
import sys
import urllib.error
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import instagram_publish as ig  # noqa: E402


@pytest.fixture(autouse=True)
def env(monkeypatch):
    monkeypatch.setenv("INSTAGRAM_ACCESS_TOKEN", "test-token")
    monkeypatch.setenv("INSTAGRAM_USER_ID", "111")
    monkeypatch.setattr(ig.time, "sleep", lambda s: None)


def fake_graph(monkeypatch, answers):
    """_call을 가짜로 바꾼다. 부른 순서를 모으고, answers를 차례로 돌려준다."""
    calls = []

    def fake(method, path, **params):
        calls.append((method, path, params))
        return answers.pop(0)

    monkeypatch.setattr(ig, "_call", fake)
    return calls


def test_publish_goes_container_wait_publish_permalink(monkeypatch):
    calls = fake_graph(monkeypatch, [
        {"id": "c1"}, {"status_code": "IN_PROGRESS"}, {"status_code": "FINISHED"},
        {"id": "m1"}, {"permalink": "https://www.instagram.com/p/abc/"}])
    result = ig.publish_photo("https://h.example/x.jpg", "문구\n\n#태그")
    assert result == {"media_id": "m1", "permalink": "https://www.instagram.com/p/abc/"}
    assert calls[0] == ("POST", "111/media", {"image_url": "https://h.example/x.jpg", "caption": "문구\n\n#태그"})
    assert calls[3] == ("POST", "111/media_publish", {"creation_id": "c1"})
    assert [c[1] for c in calls] == ["111/media", "c1", "c1", "111/media_publish", "m1"]


def test_permalink_failure_after_publishing_is_still_success(monkeypatch):
    # 게시가 된 뒤 주소 조회만 실패하면 성공으로 돌려준다. 실패로 돌리면 다시 눌렀을 때 두 번 올라간다
    answers = [{"id": "c1"}, {"status_code": "FINISHED"}, {"id": "m1"}]
    calls = []

    def fake(method, path, **params):
        calls.append(path)
        if not answers:
            raise ig.InstagramError(ig.NO_ANSWER)
        return answers.pop(0)

    monkeypatch.setattr(ig, "_call", fake)
    assert ig.publish_photo("https://h.example/x.jpg", "문구") == {"media_id": "m1", "permalink": None}
    assert calls.count("111/media_publish") == 1


def test_container_error_stops_before_publishing(monkeypatch):
    calls = fake_graph(monkeypatch, [{"id": "c1"}, {"status_code": "ERROR"}])
    with pytest.raises(ig.InstagramError, match="ERROR"):
        ig.publish_photo("https://h.example/x.jpg", "문구")
    assert all("media_publish" not in c[1] for c in calls)


def test_never_finished_stops_before_publishing(monkeypatch):
    calls = fake_graph(monkeypatch, [{"id": "c1"}] + [{"status_code": "IN_PROGRESS"}] * ig.WAIT_TRIES)
    with pytest.raises(ig.InstagramError):
        ig.publish_photo("https://h.example/x.jpg", "문구")
    assert all("media_publish" not in c[1] for c in calls)


def test_carousel_makes_children_then_bundle_then_publishes(monkeypatch):
    calls = fake_graph(monkeypatch, [
        {"id": "a"}, {"id": "b"}, {"status_code": "FINISHED"}, {"status_code": "IN_PROGRESS"}, {"status_code": "FINISHED"},
        {"id": "box"}, {"status_code": "FINISHED"}, {"id": "m1"}, {"permalink": "https://www.instagram.com/p/abc/"}])
    result = ig.publish_carousel(["https://h.example/1.jpg", "https://h.example/2.jpg"], "문구\n\n#태그")
    assert result == {"media_id": "m1", "permalink": "https://www.instagram.com/p/abc/"}
    # 낱장에는 글을 붙이지 않고, 묶음에만 붙인다
    assert calls[0] == ("POST", "111/media", {"image_url": "https://h.example/1.jpg", "is_carousel_item": "true"})
    assert calls[1] == ("POST", "111/media", {"image_url": "https://h.example/2.jpg", "is_carousel_item": "true"})
    assert calls[5] == ("POST", "111/media", {"media_type": "CAROUSEL", "children": "a,b", "caption": "문구\n\n#태그"})
    assert [c[1] for c in calls] == ["111/media", "111/media", "a", "b", "b", "111/media", "box", "111/media_publish", "m1"]
    assert calls[7] == ("POST", "111/media_publish", {"creation_id": "box"})


def test_carousel_child_error_stops_before_bundle_and_publishing(monkeypatch):
    calls = fake_graph(monkeypatch, [{"id": "a"}, {"id": "b"}, {"status_code": "FINISHED"}, {"status_code": "ERROR"}])
    with pytest.raises(ig.InstagramError, match="ERROR"):
        ig.publish_carousel(["https://h.example/1.jpg", "https://h.example/2.jpg"], "문구")
    assert all("media_publish" not in c[1] and c[2].get("media_type") != "CAROUSEL" for c in calls)


@pytest.mark.parametrize("count", [1, ig.MAX_PHOTOS + 1])
def test_carousel_needs_two_to_ten_photos(monkeypatch, count):
    calls = fake_graph(monkeypatch, [])
    with pytest.raises(ig.InstagramError, match="2장에서 10장"):
        ig.publish_carousel([f"https://h.example/{i}.jpg" for i in range(count)], "문구")
    assert calls == []


@pytest.mark.parametrize("missing", ["INSTAGRAM_ACCESS_TOKEN", "INSTAGRAM_USER_ID"])
def test_missing_setting_does_not_call_instagram(monkeypatch, missing):
    monkeypatch.delenv(missing)
    monkeypatch.setattr(ig.urllib.request, "urlopen", lambda *a, **k: pytest.fail("부르면 안 됩니다"))
    with pytest.raises(ig.InstagramError, match="연결 정보"):
        ig.publish_photo("https://h.example/x.jpg", "문구")


def graph_error(body):
    def raise_it(request, timeout):
        raise urllib.error.HTTPError(request.full_url, 400, "Bad Request", {}, io.BytesIO(json.dumps(body).encode()))
    return raise_it


def test_token_goes_in_header_not_in_address(monkeypatch):
    seen = {}

    def fake_open(request, timeout):
        seen["url"], seen["auth"] = request.full_url, request.get_header("Authorization")
        return io.BytesIO(b'{"status_code": "FINISHED"}')

    monkeypatch.setattr(ig.urllib.request, "urlopen", fake_open)
    assert ig._call("GET", "c1", fields="status_code") == {"status_code": "FINISHED"}
    assert seen == {"url": f"{ig.GRAPH}/c1?fields=status_code", "auth": "Bearer test-token"}


def test_blocked_account_gets_its_own_message(monkeypatch):
    body = {"error": {"message": "API access blocked.", "code": 200, "error_subcode": 5258005}}
    monkeypatch.setattr(ig.urllib.request, "urlopen", graph_error(body))
    with pytest.raises(ig.InstagramError, match="계정 확인"):
        ig._call("POST", "111/media", image_url="u", caption="c")


def test_other_error_shows_number_without_token(monkeypatch):
    body = {"error": {"message": "The aspect ratio is not supported.", "code": 36003, "error_subcode": 2207009}}
    monkeypatch.setattr(ig.urllib.request, "urlopen", graph_error(body))
    with pytest.raises(ig.InstagramError) as e:
        ig._call("POST", "111/media", image_url="u", caption="c")
    assert "36003" in str(e.value) and "test-token" not in str(e.value)
