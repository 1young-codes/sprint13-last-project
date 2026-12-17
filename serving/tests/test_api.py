import contextlib
import io
import json
import sys
import threading
import time
import unicodedata
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import api  # noqa: E402
from models.generative_ai.llm import product_captions  # noqa: E402

FIELDS = {"product_name": "참도미", "unit": "1마리", "price_krw": "25000", "usage_example": "회, 구이"}


def png(w=1600, h=900, fmt="PNG"):
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (200, 80, 60)).save(buf, fmt)
    return buf.getvalue()


def fake_angle(photo, angle, seed=0):
    if angle == "wide_angle":
        raise RuntimeError("가짜 실패")
    return photo.rotate(10)


def fake_captions(**fields):
    return {"product_caption": f"{fields['product_name']} 소개", "usage_caption": f"{fields['usage_example']} 활용"}


def fake_hashtags(product_name, usage_example, product_caption="", usage_caption=""):
    return {"product_photo": ["#참도미"], "usage_example": ["#도미회"]}


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    # 실제 OpenAI·Gemini를 부르지 않게 가짜로 바꾼다
    api.OUTPUT_DIR = tmp_path_factory.mktemp("jobs")
    api.AD_DIR = tmp_path_factory.mktemp("ads")  # 켤 때 AD_DIR/.tmp를 비우므로 실제 폴더를 건드리지 않게 한다
    api.make_angle = fake_angle
    api.generate_product_captions, api.generate_hashtags = fake_captions, fake_hashtags
    with TestClient(api.create_app()) as c:
        yield c


def post(client, data=FIELDS, photo=None, angles=()):
    files = {"photo": ("p.png", photo or png(), "image/png")}
    return client.post("/jobs", data={**data, "angles": list(angles)}, files=files)


def wait_done(client, job_id):
    for _ in range(100):
        body = client.get(f"/jobs/{job_id}").json()
        if body["status"] in ("ready", "failed"):
            return body
        time.sleep(0.05)
    raise AssertionError("작업이 끝나지 않았습니다")


def test_presets_skip_original(client):
    ids = [p["id"] for p in client.get("/presets").json()]
    assert len(ids) == 13 and "original" not in ids


def test_job_keeps_order_and_one_angle_failure(client):
    r = post(client, angles=["low_angle", "wide_angle", "tilt_up"])
    assert r.status_code == 202
    body = wait_done(client, r.json()["job_id"])
    assert body["status"] == "ready" and body["queue_position"] is None
    shots = body["product_photo"]["angle_images"]
    assert [s["angle"] for s in shots] == ["low_angle", "wide_angle", "tilt_up"]
    assert shots[1] == {"angle": "wide_angle", "image_url": None, "error": api.ANGLE_FAILED}
    assert shots[0]["error"] is None and body["usage_example"]["caption"]

    main = client.get(body["product_photo"]["image_url"])
    assert main.status_code == 200
    assert max(Image.open(io.BytesIO(main.content)).size) == 1024  # 1600x900 -> 긴 변 1024
    assert client.get(shots[0]["image_url"]).status_code == 200


def test_no_angles_gives_empty_list(client):
    body = wait_done(client, post(client).json()["job_id"])
    assert body["product_photo"]["angle_images"] == []


def test_captions_and_hashtags_go_to_each_post(client, monkeypatch):
    calls = []
    monkeypatch.setattr(api, "generate_hashtags", lambda *a: calls.append(a) or fake_hashtags(*a))
    body = wait_done(client, post(client).json()["job_id"])
    photo, usage = body["product_photo"], body["usage_example"]
    assert (photo["caption"], photo["hashtags"], photo["error"]) == ("참도미 소개", ["#참도미"], None)
    assert (usage["caption"], usage["hashtags"], usage["error"]) == ("회, 구이 활용", ["#도미회"], None)
    assert calls == [("참도미", "회, 구이", "참도미 소개", "회, 구이 활용")]  # 한 번만 부른다


def test_caption_failure_keeps_photos(client, monkeypatch):
    def broken(**fields):
        raise ValueError("가짜 실패")

    monkeypatch.setattr(api, "generate_product_captions", broken)
    monkeypatch.setattr(api, "generate_hashtags", lambda *a: pytest.fail("문구가 없으면 해시태그를 부르지 않는다"))
    body = wait_done(client, post(client, angles=["low_angle"]).json()["job_id"])
    photo, usage = body["product_photo"], body["usage_example"]
    assert body["status"] == "ready" and photo["image_url"] and photo["angle_images"][0]["image_url"]
    assert (photo["caption"], photo["hashtags"], photo["error"]) == ("", [], api.CAPTION_FAILED)
    assert (usage["caption"], usage["hashtags"], usage["error"]) == ("", [], api.CAPTION_FAILED)


@pytest.mark.parametrize("retry_succeeds", [True, False], ids=["retry-recovers", "retry-fails"])
def test_initial_caption_retries_once_after_missing_selection(client, monkeypatch, retry_succeeds):
    missing = "늦은 아침 식사로 즐겨 보세요."
    corrected = "브런치로 즐겨 보세요."
    replies = iter([missing, corrected if retry_succeeds else missing])
    selections = []
    hashtag_calls = []

    def respond(data, instructions, properties):
        selections.append(data["usage_selections"])
        return {"product_caption": "깜빠뉴입니다.", "usage_caption": next(replies)}

    def hashtags(*args):
        hashtag_calls.append(args)
        return fake_hashtags(*args)

    monkeypatch.setattr(api, "generate_product_captions", product_captions.generate_product_captions)
    monkeypatch.setattr(product_captions, "_request_captions", respond)
    monkeypatch.setattr(api, "generate_hashtags", hashtags)
    response = post(client, {**FIELDS, "product_name": "깜빠뉴", "usage_selections": ["브런치"]})
    assert response.status_code == 202
    body = wait_done(client, response.json()["job_id"])
    assert body["status"] == "ready"
    assert selections == [["브런치"], ["브런치"]]
    photo, usage = body["product_photo"], body["usage_example"]
    assert photo["image_url"]
    if retry_succeeds:
        assert (photo["caption"], photo["error"]) == ("깜빠뉴입니다.\n1마리당 25,000원", None)
        assert (usage["caption"], usage["error"]) == (corrected, None)
        assert hashtag_calls == [("깜빠뉴", "브런치", photo["caption"], corrected)]
    else:
        for result in (photo, usage):
            assert (result["caption"], result["hashtags"], result["error"]) == ("", [], api.CAPTION_FAILED)
        assert hashtag_calls == []


def test_empty_hashtags_is_not_an_error(client, monkeypatch):
    monkeypatch.setattr(api, "generate_hashtags", lambda *a: {"product_photo": [], "usage_example": []})
    body = wait_done(client, post(client).json()["job_id"])
    assert body["product_photo"]["hashtags"] == [] and body["product_photo"]["error"] is None
    assert body["usage_example"]["caption"] == "회, 구이 활용"


@pytest.mark.parametrize("data, photo, angles, detail", [
    ({**FIELDS, "price_krw": "0"}, None, (), "가격은 0보다 큰 숫자로 입력해 주세요."),
    ({**FIELDS, "price_krw": "abc"}, None, (), "가격은 0보다 큰 숫자로 입력해 주세요."),
    ({**FIELDS, "unit": " "}, None, (), "단위를 입력해 주세요."),
    ({**FIELDS, "product_name": ""}, None, (), "품목 이름을 입력해 주세요."),
    ({**FIELDS, "usage_example": " "}, None, (), "활용 예시를 입력해 주세요."),
    (FIELDS, None, ("no_such",), "없는 각도입니다: no_such"),
    (FIELDS, b"not an image", (), "사진 파일을 읽을 수 없습니다."),
    (FIELDS, png(fmt="GIF"), (), "사진은 jpg, png, webp 파일이어야 합니다."),
    (FIELDS, b"0" * (api.MAX_BYTES + 1), (), "사진은 10MB 이하여야 합니다."),
], ids=["price-zero", "price-text", "unit-blank", "name-blank", "usage-blank", "angle-unknown", "not-image", "gif", "too-big"])
def test_bad_input_is_one_korean_sentence(client, data, photo, angles, detail):
    r = post(client, data=data, photo=photo, angles=angles)
    assert r.status_code == 422 and r.json() == {"detail": detail}


def test_missing_photo(client):
    r = client.post("/jobs", data=FIELDS)
    assert r.status_code == 422 and r.json() == {"detail": "제품 사진을 올려 주세요."}


def test_unknown_job_and_file(client):
    assert client.get("/jobs/nope").status_code == 404
    job_id = wait_done(client, post(client).json()["job_id"])["job_id"]
    assert client.get(f"/jobs/{job_id}/files/input.txt").status_code == 404
    assert client.get(f"/jobs/{job_id}/files/..%2F..%2Fsecret.png").status_code == 404


def test_cors_for_screen_dev_server(client):
    r = client.options("/presets", headers={"Origin": "http://localhost:8504", "Access-Control-Request-Method": "GET"})
    assert r.headers["access-control-allow-origin"] == "http://localhost:8504"


def main_photo_color(client, body):
    main = client.get(body["product_photo"]["image_url"])
    return Image.open(io.BytesIO(main.content)).convert("RGB").getpixel((0, 0))


def test_retouched_photo_replaces_main_image(client, monkeypatch):
    # 보정 함수가 돌려준 사진이 대표 사진이 된다 (파란색으로 표시)
    monkeypatch.setattr(api, "retouch_photo", lambda photo: Image.new("RGB", (800, 600), (0, 0, 255)))
    body = wait_done(client, post(client).json()["job_id"])
    assert body["status"] == "ready" and main_photo_color(client, body) == (0, 0, 255)


def test_retouch_failure_keeps_original_photo(client, monkeypatch):
    def broken(photo):
        raise RuntimeError("가짜 보정 실패")

    monkeypatch.setattr(api, "retouch_photo", broken)
    body = wait_done(client, post(client).json()["job_id"])
    assert body["status"] == "ready" and main_photo_color(client, body) == (200, 80, 60)  # 원본 색


def test_usage_suggestions_returns_names_and_reasons(client, monkeypatch):
    seen = []
    items = [{"name": "회", "reason": "손님상에 내기 좋습니다."}, {"name": "구이", "reason": ""}]

    def fake(product_name):
        seen.append(product_name)
        return items

    monkeypatch.setattr(api, "generate_usage_suggestions_with_reasons", fake)
    res = client.get("/usage-suggestions", params={"product_name": " 참도미 "})
    # suggestions는 이름만 담아 예전 화면도 그대로 읽고, items에 이유가 함께 있다
    assert res.status_code == 200 and res.json() == {"suggestions": ["회", "구이"], "items": items}
    assert seen == [" 참도미 "]  # 공백 정리는 추천 함수가 하고, 모델은 한 번만 부른다


def test_usage_suggestions_empty_name_is_422(client, monkeypatch):
    monkeypatch.setattr(api, "generate_usage_suggestions_with_reasons", lambda name: pytest.fail("모델을 부르면 안 됩니다"))
    for params in ({"product_name": ""}, {"product_name": "  "}, {}):
        res = client.get("/usage-suggestions", params=params)
        assert res.status_code == 422 and res.json() == {"detail": "품목 이름을 입력해 주세요."}


def test_usage_suggestions_failure_is_empty_list(client, monkeypatch):
    monkeypatch.setattr(api, "generate_usage_suggestions_with_reasons", lambda name: [])
    res = client.get("/usage-suggestions", params={"product_name": "참도미"})
    assert res.status_code == 200 and res.json() == {"suggestions": [], "items": []}


def test_store_bio_suggestions_passes_fields_and_returns_bios(client, monkeypatch):
    seen = []

    def fake(store_name, category="", mood="", note=""):
        seen.append((store_name, category, mood, note))
        return ["매일 새벽 들여오는 동네 수산입니다."]

    monkeypatch.setattr(api, "generate_store_bios", fake)
    res = client.get("/store/bio-suggestions", params={"store_name": " 바다수산 ", "category": "수산물 가게", "note": "영업 9시~20시"})
    assert res.status_code == 200 and res.json() == {"bios": ["매일 새벽 들여오는 동네 수산입니다."]}
    assert seen == [(" 바다수산 ", "수산물 가게", "", "영업 9시~20시")]  # 공백 정리는 소개글 함수가 한다


def test_store_bio_suggestions_bad_input_is_422(client, monkeypatch):
    monkeypatch.setattr(api, "generate_store_bios", lambda *a, **k: pytest.fail("모델을 부르면 안 됩니다"))
    for params in ({"store_name": ""}, {"store_name": "  "}, {"category": "빵집"}):
        res = client.get("/store/bio-suggestions", params=params)
        assert res.status_code == 422 and res.json() == {"detail": "가게 이름을 입력해 주세요."}
    too_long = "가게 이름은 30자, 나머지 칸은 150자 이하로 적어 주세요."
    for params in ({"store_name": "가" * 31}, {"store_name": "바다수산", "mood": "가" * 151}):
        res = client.get("/store/bio-suggestions", params=params)
        assert res.status_code == 422 and res.json() == {"detail": too_long}


def test_store_bio_suggestions_failure_is_empty_list(client, monkeypatch):
    monkeypatch.setattr(api, "generate_store_bios", lambda *a, **k: [])
    res = client.get("/store/bio-suggestions", params={"store_name": "바다수산"})
    assert res.status_code == 200 and res.json() == {"bios": []}


def fake_usage(folder, usages, seed=0):
    # 활용 예시마다 한 장. 순서를 초록색 값으로 표시한다
    return [Image.new("RGB", (1216, 832), (0, 255, i)) for i in range(len(usages))]


def test_usage_photo_is_made_for_every_chosen_example(client, monkeypatch):
    # 고른 활용 예시가 모두 생성 함수로 한 번에 가고, 고른 순서대로 한 장씩 나온다
    seen = []

    def fake(folder, usages, seed=0):
        seen.append(usages)
        return fake_usage(folder, usages, seed)

    monkeypatch.setattr(api, "make_usage_photo", fake)
    data = {**FIELDS, "usage_example": "회, 구이, 회"}  # 겹친 항목은 한 번만 만든다
    usage = wait_done(client, post(client, data).json()["job_id"])["usage_example"]
    assert seen == [["회", "구이"]] and usage["error"] is None
    assert [shot["usage"] for shot in usage["usage_images"]] == ["회", "구이"]
    assert usage["image_url"] == usage["usage_images"][0]["image_url"]
    colors = [Image.open(io.BytesIO(client.get(shot["image_url"]).content)).getpixel((0, 0))
              for shot in usage["usage_images"]]
    assert colors == [(0, 255, 0), (0, 255, 1)]


def test_usage_items_deduplicates_spacing_unicode_and_case_keeping_first(client, monkeypatch):
    nfd_spaced = unicodedata.normalize("NFD", "새우 튀김")
    nfd_compact = unicodedata.normalize("NFD", "새우튀김")
    assert api.usage_items("새우 튀김, 새우튀김") == ["새우 튀김"]
    assert api.usage_items("새우튀김, 새우 튀김") == ["새우튀김"]
    assert api.usage_items("새우  튀김, 새우튀김") == ["새우 튀김"]
    assert api.usage_items(f"새우 튀김, {nfd_compact}") == ["새우 튀김"]
    assert api.usage_items(f"{nfd_spaced}, 새우튀김") == [nfd_spaced]
    assert api.usage_items("BBQ, bbq, Bbq") == ["BBQ"]

    seen = []

    def fake(folder, usages, seed=0):
        seen.append(usages)
        return fake_usage(folder, usages, seed)

    monkeypatch.setattr(api, "make_usage_photo", fake)
    raw_input = f"새우  튀김, 새우튀김, {nfd_compact}, BBQ, bbq"
    body = wait_done(client, post(client, {**FIELDS, "usage_example": raw_input}).json()["job_id"])
    usage = body["usage_example"]
    assert seen == [["새우 튀김", "BBQ"]]
    assert [shot["usage"] for shot in usage["usage_images"]] == ["새우 튀김", "BBQ"]
    assert usage["caption"] == f"{raw_input} 활용"


def test_usage_details_deduplicates_note_and_selections_keeping_first(client, monkeypatch):
    nfd_compact = unicodedata.normalize("NFD", "새우튀김")
    calls = []

    def fake(folder, usages, seed=0):
        calls.append((usages, seed))
        return fake_usage(folder, usages, seed)

    monkeypatch.setattr(api, "make_usage_photo", fake)
    base = {key: value for key, value in FIELDS.items() if key != "usage_example"}

    # 메모와 추천이 공백만 다르면 첫 항목(메모) 1장만 만들고 redo/photo도 정상 동작한다
    r1 = post(client, {**base, "usage_note": "새우튀김", "usage_selections": ["새우 튀김"]})
    assert r1.status_code == 202
    job1_id = r1.json()["job_id"]
    body1 = wait_done(client, job1_id)
    assert [shot["usage"] for shot in body1["usage_example"]["usage_images"]] == ["새우튀김"]
    assert redo(client, job1_id, post="usage_example", usage="새우튀김").status_code == 202
    redone = wait_done(client, job1_id)["usage_example"]
    assert len(redone["usage_images"]) == 1 and redone["usage_images"][0]["image_url"].endswith("usage_example_0_2.png")

    # 추천 목록 안의 공백·NFD·대소문자 중복도 첫 표기만 남긴다
    r2 = post(client, {**base, "usage_note": "", "usage_selections": ["새우 튀김", "새우튀김", nfd_compact, "BBQ", "bbq"]})
    assert r2.status_code == 202
    body2 = wait_done(client, r2.json()["job_id"])
    assert [shot["usage"] for shot in body2["usage_example"]["usage_images"]] == ["새우 튀김", "BBQ"]
    assert calls == [(["새우튀김"], 0), (["새우튀김"], 1), (["새우 튀김", "BBQ"], 0)]


def test_too_many_usage_examples_is_422(client):
    data = {**FIELDS, "usage_example": ", ".join(f"요리{i}" for i in range(api.MAX_PHOTOS + 1))}
    r = post(client, data)
    assert r.status_code == 422 and r.json() == {"detail": f"활용 예시는 {api.MAX_PHOTOS}개까지 고를 수 있습니다."}

    # 예전 방식: 공백만 다른 중복 항목은 1개로 집계되어 10개 한도를 넘지 않는다
    ten_with_spaced_dups = [*(f"요리 {i}" for i in range(api.MAX_PHOTOS)), "요리0", "요리  1"]
    ok_legacy = post(client, {**FIELDS, "usage_example": ", ".join(ten_with_spaced_dups)})
    assert ok_legacy.status_code == 202
    assert wait_done(client, ok_legacy.json()["job_id"])["status"] == "ready"

    # 새 방식(메모 + 추천 9개 + 공백만 다른 중복 추천): 중복을 1개로 집계해 202로 통과한다
    base = {key: value for key, value in FIELDS.items() if key != "usage_example"}
    nine_selections = [f"추천 {i}" for i in range(1, api.MAX_PHOTOS)]
    ok_details = post(client, {**base, "usage_note": "새우 튀김", "usage_selections": [*nine_selections, "새우튀김", "추천1"]})
    assert ok_details.status_code == 202
    assert wait_done(client, ok_details.json()["job_id"])["status"] == "ready"


def test_usage_photo_failure_keeps_post(client, monkeypatch):
    def broken(folder, usages, seed=0):
        raise RuntimeError("가짜 생성 실패")

    monkeypatch.setattr(api, "make_usage_photo", broken)
    body = wait_done(client, post(client).json()["job_id"])
    usage = body["usage_example"]
    assert body["status"] == "ready" and body["product_photo"]["image_url"]
    assert usage["image_url"] is None and usage["error"] == api.USAGE_FAILED and usage["caption"]
    assert [shot["error"] for shot in usage["usage_images"]] == [api.USAGE_FAILED] * 2


def test_usage_photo_rejected_by_check_fails_only_that_example(client, monkeypatch):
    # 검사에서 세 번 다 떨어진 사진(None)만 실패로 두고, 나머지 사진과 대표 사진 주소는 그대로 나온다
    def fake(folder, usages, seed=0):
        return [None, *fake_usage(folder, usages, seed)[1:]]

    monkeypatch.setattr(api, "make_usage_photo", fake)
    usage = wait_done(client, post(client).json()["job_id"])["usage_example"]
    shots = usage["usage_images"]
    assert shots[0]["image_url"] is None and shots[0]["error"] == api.USAGE_FAILED
    assert shots[1]["image_url"] and shots[1]["error"] is None
    assert usage["image_url"] == shots[1]["image_url"] and usage["error"] is None


def test_usage_photo_off_by_default_is_null(client):
    body = wait_done(client, post(client).json()["job_id"])
    assert body["usage_example"]["image_url"] is None and body["usage_example"]["error"] is None


def test_usage_photo_process_frees_and_reloads_models(tmp_path, monkeypatch):
    # MOSS를 돌리는 동안에는 서버 모델이 내려가 있고, 끝나면(실패해도) 다시 올라온다
    during = []

    class FakePopen:
        only_first = False  # True면 첫 활용 예시 사진만 만든다(나머지는 검사에서 떨어진 것)

        def __init__(self, command, **kwargs):
            during.append((api.make_angle, api.retouch_photo))
            self.args, self.failed = command, "실패" in command
            if self.failed:
                return
            if FakePopen.only_first:
                Image.new("RGB", (8, 8)).save(tmp_path / "usage_raw_0.png")
                return
            for i in range(len(command) - 4):  # python, 스크립트, 폴더, 시드 뒤가 활용 예시
                Image.new("RGB", (1216, 832)).save(tmp_path / f"usage_raw_{i}.png")

        def wait(self, timeout=None):
            assert api.usage_process is self  # 기다리는 동안 취소 요청이 끝낼 수 있게 잡혀 있다
            return 1 if self.failed else 0

    monkeypatch.setattr(api.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(api, "load_angle_model", lambda: fake_angle)
    monkeypatch.setattr(api, "load_retouch_model", lambda: (lambda photo: photo))
    monkeypatch.setattr(api, "make_angle", fake_angle)
    monkeypatch.setattr(api, "retouch_photo", None)  # 테스트가 끝나면 되돌리게
    assert [p.size for p in api.usage_photo_process(tmp_path, ["회", "구이"])] == [(1216, 832)] * 2
    assert during[0] == (api.no_angle_model, None)
    # 지난번 usage_raw_1.png가 남아 있어도 이번에 못 만든(검사에서 떨어진) 사진은 None이다
    FakePopen.only_first = True
    assert [p and p.size for p in api.usage_photo_process(tmp_path, ["회", "구이"])] == [(8, 8), None]
    FakePopen.only_first = False
    assert api.make_angle is fake_angle and api.retouch_photo is not None
    with pytest.raises(api.subprocess.CalledProcessError):
        api.usage_photo_process(tmp_path, ["실패"])
    assert api.make_angle is fake_angle and api.usage_process is None


def ready_job(client):
    return wait_done(client, post(client).json()["job_id"])["job_id"]


@pytest.fixture
def instagram(monkeypatch):
    """버킷과 인스타그램을 실제로 부르지 않게 가짜로 바꾸고, 부른 내용을 모은다. error를 넣으면 게시가 그 이유로 실패한다."""
    calls = {"upload": [], "publish": [], "carousel": [], "delete": [], "error": None}

    def upload(path):
        calls["upload"].append(Path(path))
        # 각도 사진만 파일 이름으로 구별되는 주소를 주고, 나머지는 예전 테스트와 같은 주소를 준다
        name = Path(path).stem if Path(path).stem.startswith("angle_") else "x"
        return f"https://h.example/{name}.jpg"

    def publish(url, caption):
        if calls["error"]:
            raise calls["error"]
        calls["publish"].append((url, caption))
        return {"media_id": "m1", "permalink": "https://www.instagram.com/p/abc/"}

    def carousel(urls, caption):
        if calls["error"]:
            raise calls["error"]
        calls["carousel"].append((list(urls), caption))
        return {"media_id": "m2", "permalink": "https://www.instagram.com/p/many/"}

    monkeypatch.setattr(api, "upload_for_instagram", upload)
    monkeypatch.setattr(api, "publish_photo", publish)
    monkeypatch.setattr(api, "publish_carousel", carousel)
    monkeypatch.setattr(api, "delete_from_instagram_bucket", lambda url: calls["delete"].append(url))
    return calls


def test_publish_uploads_main_photo_with_caption_and_hashtags(client, instagram):
    job_id = ready_job(client)
    r = client.post(f"/jobs/{job_id}/publish", json={"post": "product_photo"})
    assert r.status_code == 200
    assert r.json() == {"post": "product_photo", "media_id": "m1", "permalink": "https://www.instagram.com/p/abc/"}
    assert instagram["upload"] == [api.OUTPUT_DIR / job_id / "product_photo.png"]
    assert instagram["publish"] == [("https://h.example/x.jpg", "참도미 소개\n\n#참도미")]
    assert instagram["delete"] == ["https://h.example/x.jpg"]  # 게시 뒤 버킷에서 지운다


def angles_job(client, angles=("low_angle", "wide_angle", "tilt_up")):
    """각도 사진이 있는 작업. 가짜 각도 모델은 wide_angle만 실패한다."""
    return wait_done(client, post(client, angles=list(angles)).json()["job_id"])["job_id"]


def test_publish_with_angles_posts_main_photo_first_then_angles_in_made_order(client, instagram):
    job_id = angles_job(client)
    # 화면이 보낸 순서와 달라도, 만든 순서(화면에 보이는 순서)대로 올린다
    r = client.post(f"/jobs/{job_id}/publish", json={"post": "product_photo", "angles": ["tilt_up", "low_angle"]})
    assert r.status_code == 200
    assert r.json() == {"post": "product_photo", "media_id": "m2", "permalink": "https://www.instagram.com/p/many/"}
    folder = api.OUTPUT_DIR / job_id
    assert instagram["upload"] == [folder / "product_photo.png", folder / "angle_low_angle.png", folder / "angle_tilt_up.png"]
    urls = ["https://h.example/x.jpg", "https://h.example/angle_low_angle.jpg", "https://h.example/angle_tilt_up.jpg"]
    assert instagram["carousel"] == [(urls, "참도미 소개\n\n#참도미")] and instagram["publish"] == []
    assert instagram["delete"] == urls  # 올린 사진을 모두 버킷에서 지운다
    # 여러 장으로 올린 뒤에도 같은 게시글을 다시 올릴 수 없다
    assert client.post(f"/jobs/{job_id}/publish", json={"post": "product_photo"}).status_code == 409


@pytest.mark.parametrize("angles", [None, []])
def test_publish_without_angles_still_posts_one_photo(client, instagram, angles):
    job_id = angles_job(client)
    body = {"post": "product_photo"} if angles is None else {"post": "product_photo", "angles": angles}
    assert client.post(f"/jobs/{job_id}/publish", json=body).status_code == 200
    assert instagram["upload"] == [api.OUTPUT_DIR / job_id / "product_photo.png"]
    assert len(instagram["publish"]) == 1 and instagram["carousel"] == []


@pytest.mark.parametrize("body, status, detail", [
    ({"post": "product_photo", "angles": ["dutch_angle"]}, 422, "이 게시글에 없는 각도입니다."),  # 이 작업에서 안 고른 각도
    ({"post": "product_photo", "angles": ["low_angle", "low_angle"]}, 422, "같은 각도를 두 번 고를 수 없습니다."),
    ({"post": "usage_example", "angles": ["low_angle"]}, 422, "각도 사진은 제품 소개 게시글에만 있습니다."),
    ({"post": "product_photo", "angles": ["wide_angle"]}, 409, "만들지 못한 각도 사진은 올릴 수 없습니다."),
])
def test_publish_with_bad_angles_is_refused_before_uploading(client, instagram, body, status, detail):
    job_id = angles_job(client)
    r = client.post(f"/jobs/{job_id}/publish", json=body)
    assert r.status_code == status and r.json() == {"detail": detail}
    assert instagram["upload"] == []
    # 거절된 뒤에는 "올리는 중" 표시가 남지 않아서 바로 다시 올릴 수 있다
    assert client.post(f"/jobs/{job_id}/publish", json={"post": "product_photo"}).status_code == 200


def test_publish_carousel_failure_cleans_every_photo_and_allows_retry(client, instagram):
    job_id = angles_job(client)
    instagram["error"] = api.InstagramError("인스타그램이 게시를 받지 않았습니다. (오류 번호 36003)")
    body = {"post": "product_photo", "angles": ["low_angle"]}
    r = client.post(f"/jobs/{job_id}/publish", json=body)
    assert r.status_code == 502 and r.json() == {"detail": "인스타그램이 게시를 받지 않았습니다. (오류 번호 36003)"}
    assert instagram["delete"] == ["https://h.example/x.jpg", "https://h.example/angle_low_angle.jpg"]
    instagram["error"] = None
    assert client.post(f"/jobs/{job_id}/publish", json=body).status_code == 200


def test_publish_upload_failure_midway_cleans_what_was_uploaded(client, instagram, monkeypatch):
    job_id = angles_job(client)

    def upload(path):
        if Path(path).stem != "product_photo":
            raise RuntimeError("gcloud 내부 오류")
        return "https://h.example/x.jpg"

    monkeypatch.setattr(api, "upload_for_instagram", upload)
    r = client.post(f"/jobs/{job_id}/publish", json={"post": "product_photo", "angles": ["low_angle"]})
    assert r.status_code == 502 and r.json() == {"detail": api.PUBLISH_FAILED}
    assert instagram["delete"] == ["https://h.example/x.jpg"] and instagram["carousel"] == []


def test_publish_twice_is_refused(client, instagram):
    job_id = ready_job(client)
    assert client.post(f"/jobs/{job_id}/publish", json={"post": "product_photo"}).status_code == 200
    r = client.post(f"/jobs/{job_id}/publish", json={"post": "product_photo"})
    assert r.status_code == 409 and len(instagram["publish"]) == 1


def test_publish_without_permalink_still_blocks_second_publish(client, instagram, monkeypatch):
    # 게시는 됐는데 주소를 못 받은 경우에도 "올렸음"으로 기억해서 다시 올리지 않는다
    monkeypatch.setattr(api, "publish_photo", lambda url, caption: {"media_id": "m1", "permalink": None})
    job_id = ready_job(client)
    r = client.post(f"/jobs/{job_id}/publish", json={"post": "product_photo"})
    assert r.status_code == 200 and r.json() == {"post": "product_photo", "media_id": "m1", "permalink": None}
    assert client.post(f"/jobs/{job_id}/publish", json={"post": "product_photo"}).status_code == 409


def test_publish_post_without_photo_is_refused(client, instagram):
    # 활용 예시 사진은 아직 서버에 연결되어 있지 않다
    r = client.post(f"/jobs/{ready_job(client)}/publish", json={"post": "usage_example"})
    assert r.status_code == 409 and r.json() == {"detail": "사진이나 문구가 없는 게시글은 올릴 수 없습니다."}
    assert instagram["upload"] == []


@pytest.mark.parametrize("body", [{"post": "other"}, {}])
def test_publish_unknown_post_is_422(client, instagram, body):
    r = client.post(f"/jobs/{ready_job(client)}/publish", json=body)
    assert r.status_code == 422 and instagram["upload"] == []


def test_publish_unknown_job_is_404(client, instagram):
    assert client.post("/jobs/nope/publish", json={"post": "product_photo"}).status_code == 404


def test_publish_failure_shows_reason_cleans_bucket_and_allows_retry(client, instagram):
    job_id = ready_job(client)
    instagram["error"] = api.InstagramError("인스타그램이 게시를 받지 않았습니다. (오류 번호 36003)")
    r = client.post(f"/jobs/{job_id}/publish", json={"post": "product_photo"})
    assert r.status_code == 502 and r.json() == {"detail": "인스타그램이 게시를 받지 않았습니다. (오류 번호 36003)"}
    assert instagram["delete"] == ["https://h.example/x.jpg"]  # 실패해도 버킷 사진은 지운다
    instagram["error"] = None
    assert client.post(f"/jobs/{job_id}/publish", json={"post": "product_photo"}).status_code == 200


def test_publish_other_failure_hides_details(client, instagram, monkeypatch):
    def broken(path):
        raise RuntimeError("gcloud 내부 오류")

    monkeypatch.setattr(api, "upload_for_instagram", broken)
    r = client.post(f"/jobs/{ready_job(client)}/publish", json={"post": "product_photo"})
    assert r.status_code == 502 and r.json() == {"detail": api.PUBLISH_FAILED}
    assert instagram["delete"] == []  # 올라간 사진이 없으면 지우지 않는다


def test_publish_usage_example_after_photo_is_made(client, instagram, monkeypatch):
    # 활용 예시 사진(AD-61)이 있으면 활용 예시 게시글도 올라간다. 사진이 없으면 409다
    job_id = ready_job(client)
    assert client.post(f"/jobs/{job_id}/publish", json={"post": "usage_example"}).status_code == 409
    monkeypatch.setattr(api, "make_usage_photo", fake_usage)
    job_id = wait_done(client, post(client, {**FIELDS, "usage_example": "회"}).json()["job_id"])["job_id"]
    r = client.post(f"/jobs/{job_id}/publish", json={"post": "usage_example"})
    assert r.status_code == 200
    assert instagram["upload"] == [api.OUTPUT_DIR / job_id / "usage_example_0.png"]
    assert instagram["publish"] == [("https://h.example/x.jpg", "회 활용\n\n#도미회")]


def test_publish_many_usage_examples_as_one_carousel(client, instagram, monkeypatch):
    monkeypatch.setattr(api, "make_usage_photo", fake_usage)
    job_id = ready_job(client)
    r = client.post(f"/jobs/{job_id}/publish", json={"post": "usage_example"})
    assert r.status_code == 200
    assert instagram["upload"] == [api.OUTPUT_DIR / job_id / f"usage_example_{i}.png" for i in (0, 1)]


def test_stage_shows_usage_photo_step(client, monkeypatch):
    # 화면이 "활용 예시 사진을 만드는 중"을 보여 줄 수 있게, 만드는 동안 stage가 usage_photo다
    seen = []

    def fake(folder, usages, seed=0):
        seen.append(api.jobs[folder.name]["stage"])
        return fake_usage(folder, usages)

    monkeypatch.setattr(api, "make_usage_photo", fake)
    job_id = post(client).json()["job_id"]
    assert client.get(f"/jobs/{job_id}").json()["usage_photo"] is True
    body = wait_done(client, job_id)
    assert seen == ["usage_photo"] and body["stage"] is None


def test_usage_photo_flag_is_false_when_off(client):
    body = wait_done(client, post(client).json()["job_id"])
    assert body["usage_photo"] is False


def redo(client, job_id, **body):
    return client.post(f"/jobs/{job_id}/redo/photo", json=body)


def test_redo_failed_angle_replaces_only_that_angle(client, monkeypatch):
    first = wait_done(client, post(client, angles=["low_angle", "wide_angle"]).json()["job_id"])
    job_id = first["job_id"]
    assert first["product_photo"]["angle_images"][1]["error"] == api.ANGLE_FAILED
    seeds = []

    def fake(photo, angle, seed=0):
        seeds.append(seed)
        return photo

    monkeypatch.setattr(api, "make_angle", fake)
    assert redo(client, job_id, post="product_photo", angle="wide_angle").status_code == 202
    shots = wait_done(client, job_id)["product_photo"]["angle_images"]
    assert seeds == [1]  # 두 번째로 만드니 시드를 1 더한다. 같은 사진이 나오지 않게
    assert shots[0] == first["product_photo"]["angle_images"][0]
    assert shots[1]["angle"] == "wide_angle" and shots[1]["error"] is None
    assert shots[1]["image_url"].endswith("angle_wide_angle_2.png")
    assert client.get(shots[1]["image_url"]).status_code == 200


def test_redo_failure_keeps_old_result_and_next_redo_clears_reason(client, monkeypatch):
    first = wait_done(client, post(client, angles=["low_angle"]).json()["job_id"])
    job_id = first["job_id"]

    def broken(photo, angle, seed=0):
        raise RuntimeError("가짜 실패")

    monkeypatch.setattr(api, "make_angle", broken)
    redo(client, job_id, post="product_photo", angle="low_angle")
    body = wait_done(client, job_id)
    assert body["status"] == "ready" and body["redo_error"] == api.REDO_PHOTO_FAILED
    assert body["product_photo"]["angle_images"] == first["product_photo"]["angle_images"]
    assert body["product_photo"]["error"] is None  # 이전 결과는 그대로 게시할 수 있다
    monkeypatch.setattr(api, "make_angle", fake_angle)
    redo(client, job_id, post="product_photo", angle="low_angle")
    body = wait_done(client, job_id)
    assert body["redo_error"] is None
    assert body["product_photo"]["angle_images"][0]["image_url"].endswith("angle_low_angle_3.png")


def test_redo_usage_photo_draws_only_that_example_with_new_seed(client, monkeypatch):
    calls = []

    def fake(folder, usages, seed=0):
        calls.append((usages, seed))
        return [Image.new("RGB", (1216, 832), (0, 255, seed)) for _ in usages]

    monkeypatch.setattr(api, "make_usage_photo", fake)
    first = wait_done(client, post(client).json()["job_id"])
    job_id = first["job_id"]
    assert redo(client, job_id, post="usage_example", usage="구이").status_code == 202
    usage = wait_done(client, job_id)["usage_example"]
    assert calls == [(["회", "구이"], 0), (["구이"], 1)]
    assert usage["usage_images"][0] == first["usage_example"]["usage_images"][0]
    shot = usage["usage_images"][1]
    assert shot["usage"] == "구이" and shot["image_url"].endswith("usage_example_1_2.png")
    assert usage["caption"] == first["usage_example"]["caption"] and usage["error"] is None
    assert Image.open(io.BytesIO(client.get(shot["image_url"]).content)).getpixel((0, 0)) == (0, 255, 1)
    # 고르지 않으면 첫 활용 예시를 다시 만든다(예전 화면)
    assert redo(client, job_id, post="usage_example").status_code == 202
    usage = wait_done(client, job_id)["usage_example"]
    assert calls[-1] == (["회"], 2) and usage["image_url"].endswith("usage_example_0_3.png")


def test_redo_unknown_usage_example_is_422(client, monkeypatch):
    monkeypatch.setattr(api, "make_usage_photo", fake_usage)
    r = redo(client, ready_job(client), post="usage_example", usage="찜")
    assert r.status_code == 422 and r.json() == {"detail": "어느 사진을 다시 만들지 알 수 없습니다."}


def test_redo_usage_photo_when_server_does_not_make_it_is_409(client):
    job_id = ready_job(client)
    r = redo(client, job_id, post="usage_example")
    assert r.status_code == 409 and r.json() == {"detail": "지금 서버는 활용 예시 사진을 만들지 않습니다."}


def test_redo_while_job_is_not_ready_is_409(client, monkeypatch):
    gate = threading.Event()

    def slow(photo, angle, seed=0):
        gate.wait(5)
        return photo

    monkeypatch.setattr(api, "make_angle", slow)
    job_id = post(client, angles=["low_angle"]).json()["job_id"]
    r = redo(client, job_id, post="product_photo", angle="low_angle")
    gate.set()
    assert r.status_code == 409 and r.json() == {"detail": "지금 만드는 중이라 끝난 뒤에 다시 만들 수 있습니다."}
    wait_done(client, job_id)


@pytest.mark.parametrize("body", [{}, {"post": "other"}, {"post": "product_photo", "angle": "tilt_up"},
                                  {"post": "product_photo"}, {"post": "product_photo", "angle": None}])
def test_redo_photo_bad_request_is_422(client, body):
    r = redo(client, ready_job(client), **body)
    assert r.status_code == 422 and r.json() == {"detail": "어느 사진을 다시 만들지 알 수 없습니다."}


def test_redo_unknown_job_is_404(client):
    assert redo(client, "nope", post="product_photo").status_code == 404


def rewrite(client, job_id, **body):
    return client.post(f"/jobs/{job_id}/redo/caption", json=body)


@pytest.mark.parametrize("sent_usage, extra, combined, details, photo_usages", [
    ("회, 구이", {}, "회, 구이", {}, ["회", "구이"]),
    ("도미구이", {"usage_selections": ["도미찜"]}, "도미찜",
     {"usage_selections": ["도미찜"], "usage_note": ""}, ["도미찜"]),
    (None, {"usage_selections": [" 회 ", "구이"]}, "회, 구이",
     {"usage_selections": ["회", "구이"], "usage_note": ""}, ["회", "구이"]),
    (None, {"usage_note": "버터를 바르거나, 에어프라이어에 5분 돌려도 됨"},
     "버터를 바르거나, 에어프라이어에 5분 돌려도 됨",
     {"usage_selections": [], "usage_note": "버터를 바르거나, 에어프라이어에 5분 돌려도 됨"},
     ["버터를 바르거나, 에어프라이어에 5분 돌려도 됨"]),
    ("샌드위치", {"usage_selections": [" 버터 토스트 "], "usage_note": " 그대로, 에어후라이기에 5분 돌려도 됨 "},
     "그대로, 에어후라이기에 5분 돌려도 됨, 버터 토스트",
     {"usage_selections": ["버터 토스트"], "usage_note": "그대로, 에어후라이기에 5분 돌려도 됨"},
     ["그대로, 에어후라이기에 5분 돌려도 됨", "버터 토스트"]),
], ids=["legacy", "single-selection", "multiple-selections", "note-only", "note-and-selection"])
def test_job_passes_the_same_usage_to_images_and_captions(
    client, monkeypatch, sent_usage, extra, combined, details, photo_usages
):
    generated, rewritten, image_inputs = [], [], []

    def generate(**fields):
        generated.append(fields)
        return fake_captions(**fields)

    def regenerate(**fields):
        rewritten.append(fields)
        return {"usage_caption": "새 활용 예시"}

    def make_images(folder, usages, seed):
        image_inputs.append((usages, seed))
        return [Image.new("RGB", (32, 32)) for _ in usages]

    monkeypatch.setattr(api, "generate_product_captions", generate)
    monkeypatch.setattr(api, "rewrite_product_captions", regenerate)
    monkeypatch.setattr(api, "make_usage_photo", make_images)
    payload = {key: value for key, value in FIELDS.items() if key != "usage_example"}
    if sent_usage is not None:
        payload["usage_example"] = sent_usage
    response = post(client, {**payload, **extra})
    assert response.status_code == 202
    job_id = response.json()["job_id"]
    initial = wait_done(client, job_id)
    assert initial["status"] == "ready"
    shots = initial["usage_example"]["usage_images"]
    assert shots == [
        {"usage": usage, "image_url": f"/jobs/{job_id}/files/usage_example_{i}.png", "error": None}
        for i, usage in enumerate(photo_usages)
    ]
    assert initial["usage_example"]["image_url"] == shots[0]["image_url"]
    assert rewrite(client, job_id, post="usage_example").status_code == 202
    assert wait_done(client, job_id)["usage_example"]["caption"] == "새 활용 예시"
    photo_response = redo(client, job_id, post="usage_example", usage=photo_usages[0])
    assert photo_response.status_code == 202
    updated = wait_done(client, job_id)["usage_example"]
    assert updated["image_url"] == f"/jobs/{job_id}/files/usage_example_0_2.png"
    assert updated["usage_images"] == [{**shots[0], "image_url": updated["image_url"]}, *shots[1:]]

    assert image_inputs == [(photo_usages, 0), (photo_usages[:1], 1)]
    expected = {"usage_example": combined, **details}
    assert len(generated) == len(rewritten) == 1
    for fields in (generated[0], rewritten[0]):
        assert {k: v for k, v in fields.items() if k.startswith("usage_")} == expected


def test_empty_explicit_usage_does_not_fall_back_to_conflicting_legacy_value(client):
    response = post(client, {**FIELDS, "usage_note": ""})
    assert response.status_code == 422
    assert response.json()["detail"] == "활용 예시를 입력해 주세요."


@pytest.fixture
def rewriter(monkeypatch):
    calls = []

    def fake(product_name, unit, price_krw, usage_example, notes="", *, target, revision_request="",
             current_captions=None):
        calls.append({"target": target, "request": revision_request, "current": current_captions})
        fields = {"product_photo": ["product_caption"], "usage_example": ["usage_caption"]}.get(
            target, ["product_caption", "usage_caption"])
        return {field: f"새 {field}" for field in fields}

    monkeypatch.setattr(api, "rewrite_product_captions", fake)
    monkeypatch.setattr(api, "generate_hashtags", lambda *a: {"product_photo": ["#새"], "usage_example": ["#새활용"]})
    return calls


def test_rewrite_one_post_changes_only_its_caption_and_hashtags(client, rewriter):
    first = wait_done(client, post(client).json()["job_id"])
    job_id = first["job_id"]
    assert rewrite(client, job_id, post="usage_example", request="  짧게  ").status_code == 202
    body = wait_done(client, job_id)
    assert rewriter == [{"target": "usage_example", "request": "짧게",
                         "current": {"product_caption": "참도미 소개", "usage_caption": "회, 구이 활용"}}]
    assert body["usage_example"]["caption"] == "새 usage_caption" and body["usage_example"]["hashtags"] == ["#새활용"]
    assert body["product_photo"] == first["product_photo"]
    assert body["redo_error"] is None


def test_rewrite_both_changes_both_posts(client, rewriter):
    job_id = ready_job(client)
    rewrite(client, job_id, post="both")
    body = wait_done(client, job_id)
    assert rewriter[0]["target"] == "both" and rewriter[0]["request"] == ""
    assert body["product_photo"]["caption"] == "새 product_caption" and body["product_photo"]["hashtags"] == ["#새"]
    assert body["usage_example"]["caption"] == "새 usage_caption" and body["usage_example"]["hashtags"] == ["#새활용"]


def test_rewrite_after_first_caption_failure_writes_fresh_and_clears_reason(client, rewriter, monkeypatch):
    def broken(**fields):
        raise RuntimeError("가짜 실패")

    monkeypatch.setattr(api, "generate_product_captions", broken)
    job_id = wait_done(client, post(client).json()["job_id"])["job_id"]
    rewrite(client, job_id, post="both")
    body = wait_done(client, job_id)
    assert rewriter[0]["current"] == {}  # 빈 문구는 넘기지 않아 새로 쓴다
    assert body["product_photo"]["error"] is None and body["usage_example"]["error"] is None


def test_rewrite_failure_keeps_old_captions(client, monkeypatch):
    def broken(*a, **k):
        raise ValueError("가짜 실패")

    monkeypatch.setattr(api, "rewrite_product_captions", broken)
    first = wait_done(client, post(client).json()["job_id"])
    rewrite(client, first["job_id"], post="product_photo")
    body = wait_done(client, first["job_id"])
    assert body["status"] == "ready" and body["redo_error"] == api.REDO_CAPTION_FAILED
    assert body["product_photo"] == first["product_photo"] and body["usage_example"] == first["usage_example"]


def test_rewrite_retries_once_after_a_failure(client, rewriter, monkeypatch):
    job_id = ready_job(client)
    good = api.rewrite_product_captions
    tries = []

    def flaky(*a, **k):
        tries.append(1)
        if len(tries) == 1:
            raise ValueError("가짜 일시 실패")
        return good(*a, **k)

    monkeypatch.setattr(api, "rewrite_product_captions", flaky)
    rewrite(client, job_id, post="both")
    body = wait_done(client, job_id)
    assert len(tries) == 2 and body["redo_error"] is None
    assert body["product_photo"]["caption"] == "새 product_caption"


def test_rewrite_gives_up_after_two_failures(client, monkeypatch):
    tries = []

    def broken(*a, **k):
        tries.append(1)
        raise ValueError("가짜 실패")

    monkeypatch.setattr(api, "rewrite_product_captions", broken)
    job_id = ready_job(client)
    rewrite(client, job_id, post="both")
    body = wait_done(client, job_id)
    assert len(tries) == 2 and body["redo_error"] == api.REDO_CAPTION_FAILED


@pytest.mark.parametrize("body, detail", [
    ({}, "어느 문구를 다시 쓸지 알 수 없습니다."),
    ({"post": "other"}, "어느 문구를 다시 쓸지 알 수 없습니다."),
    ({"post": "both", "request": "가" * 201}, "요청은 200자 이하로 적어 주세요."),
])
def test_rewrite_bad_request_is_422(client, body, detail):
    r = rewrite(client, ready_job(client), **body)
    assert r.status_code == 422 and r.json() == {"detail": detail}


def test_rewrite_unknown_job_is_404(client):
    assert rewrite(client, "nope", post="both").status_code == 404


# ---- 취소 (AD-95) ----

def wait_status(client, job_id, *statuses):
    for _ in range(100):
        body = client.get(f"/jobs/{job_id}").json()
        if body["status"] in statuses:
            return body
        time.sleep(0.05)
    raise AssertionError(f"{statuses}가 되지 않았습니다")


@pytest.fixture
def blocker(monkeypatch):
    """각도 한 장을 만들다 멈춰 서는 가짜 모델. release()로 풀고, 테스트가 끝나면 반드시 푼다."""
    gate, calls = threading.Event(), []

    def slow_angle(photo, angle, seed=0):
        calls.append(angle)
        gate.wait(5)
        return photo

    monkeypatch.setattr(api, "make_angle", slow_angle)
    yield gate, calls
    gate.set()


def cancel(client, job_id):
    return client.post(f"/jobs/{job_id}/cancel")


def test_cancel_queued_job_leaves_the_line(client, blocker):
    gate, calls = blocker
    first = post(client, angles=["low_angle"]).json()["job_id"]
    wait_status(client, first, "running")
    second = post(client, angles=["tilt_up"]).json()["job_id"]
    assert client.get(f"/jobs/{second}").json()["queue_position"] == 1
    r = cancel(client, second)
    assert r.status_code == 200 and r.json() == {"job_id": second, "status": "cancelled"}
    body = client.get(f"/jobs/{second}").json()
    assert body["message"] == api.CANCELLED and body["queue_position"] is None
    gate.set()
    assert wait_done(client, first)["status"] == "ready"
    third = wait_done(client, post(client).json()["job_id"])  # 건너뛴 차례 뒤의 작업도 정상으로 돈다
    assert third["status"] == "ready" and calls == ["low_angle"]
    assert client.get(f"/jobs/{second}").json()["status"] == "cancelled"


def test_cancel_running_job_stops_after_current_angle(client, blocker):
    gate, calls = blocker
    job_id = post(client, angles=["low_angle", "tilt_up", "high_angle"]).json()["job_id"]
    wait_status(client, job_id, "running")
    while not calls:
        time.sleep(0.01)
    assert cancel(client, job_id).json()["status"] == "running"  # 지금 각도가 끝나야 멈춘다
    gate.set()
    body = wait_status(client, job_id, "cancelled")
    assert calls == ["low_angle"] and body["message"] == api.CANCELLED and body["stage"] is None
    assert cancel(client, job_id).status_code == 409


def test_cancel_queued_redo_keeps_previous_result(client, blocker, rewriter):
    gate, _ = blocker
    gate.set()
    done = wait_done(client, post(client).json()["job_id"])
    gate.clear()
    busy = post(client, angles=["low_angle"]).json()["job_id"]
    wait_status(client, busy, "running")
    rewrite(client, done["job_id"], post="both")
    assert cancel(client, done["job_id"]).json()["status"] == "ready"
    gate.set()
    wait_done(client, busy)
    body = client.get(f"/jobs/{done['job_id']}").json()
    assert rewriter == [] and body["product_photo"] == done["product_photo"] and body["redo_error"] is None
    rewrite(client, done["job_id"], post="both")  # 취소한 뒤에도 다시 만들 수 있다
    assert wait_done(client, done["job_id"])["product_photo"]["caption"] == "새 product_caption"


def test_cancel_running_usage_photo_ends_its_process(client, monkeypatch):
    ended = threading.Event()

    class FakeProcess:
        def terminate(self):
            ended.set()

    def usage(folder, usages, seed=0):
        api.usage_process = FakeProcess()
        try:
            assert ended.wait(5), "취소가 프로세스를 끝내지 않았습니다"
        finally:
            api.usage_process = None
        raise RuntimeError("끝난 프로세스")

    monkeypatch.setattr(api, "make_usage_photo", usage)
    job_id = post(client).json()["job_id"]
    for _ in range(100):
        if client.get(f"/jobs/{job_id}").json()["stage"] == "usage_photo":
            break
        time.sleep(0.02)
    cancel(client, job_id)
    body = wait_status(client, job_id, "cancelled")
    assert ended.is_set() and body["usage_example"] is None


def test_cancel_finished_or_unknown_job(client):
    assert cancel(client, ready_job(client)).status_code == 409
    assert cancel(client, "nope").status_code == 404


def test_cancel_while_writing_texts_ends_cancelled(client, monkeypatch):
    gate, started = threading.Event(), threading.Event()

    def slow_captions(**fields):
        started.set()
        gate.wait(5)
        return fake_captions(**fields)

    monkeypatch.setattr(api, "generate_product_captions", slow_captions)
    job_id = post(client).json()["job_id"]
    try:
        assert started.wait(5)
        cancel(client, job_id)
    finally:
        gate.set()
    assert wait_status(client, job_id, "cancelled")["message"] == api.CANCELLED


def test_usage_process_started_after_cancel_is_ended_at_once(tmp_path, monkeypatch):
    # 서버 모델을 내리는 사이(usage_process가 비어 있을 때) 취소가 들어와도, 프로세스를 띄우자마자 끝낸다
    ended = []

    class FakePopen:
        def __init__(self, command, **kwargs):
            self.args = command

        def terminate(self):
            ended.append(True)

        def wait(self, timeout=None):
            return -15 if ended else 0

    monkeypatch.setattr(api.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(api, "load_gpu_models", lambda: None)
    monkeypatch.setitem(api.jobs, "cancelling", {"cancel": True})
    with pytest.raises(api.subprocess.CalledProcessError):
        api.usage_photo_process(tmp_path, ["회"])
    assert ended == [True]


# ── 후수정 (해석과 생성은 가짜) ─────────────────────────────

STEP = {"part": "제목 빨갛게", "branch": "text_color", "label": "글자 색", "layer": "text",
        "arguments": {"role": "headline", "color": "#FF0000"}, "summary": "제목을 빨간색으로"}


def fake_apply(folder, steps, tools=None, request=""):
    history = api.post_edit.load_history(folder)
    version = f"v{len(history['versions']) + 1}"
    (folder / "edits" / version).mkdir(parents=True)
    Image.new("RGB", (40, 50), (255, 0, 0)).save(folder / "edits" / version / "ad.png")
    (folder / "edits" / version / "layout.json").write_text("{}", encoding="utf-8")  # 실제 실행기도 버전마다 layout을 둔다
    history["versions"].append({"id": version, "parent": history["current"], "request": request, "steps": steps,
                                "notes": ["알림"], "created": "2026-12-06T10:00:00"})
    history["current"] = version
    api.post_edit.save_history(folder, history)
    return {"version": version, "notes": ["알림"]}


@pytest.fixture
def ad(client, tmp_path, monkeypatch):
    monkeypatch.setattr(api, "AD_DIR", tmp_path)
    (tmp_path / "ad1").mkdir()
    (tmp_path / "ad1" / "layout.json").write_text("{}", encoding="utf-8")
    Image.new("RGB", (40, 50)).save(tmp_path / "ad1" / "ad.png")
    monkeypatch.setattr(api, "editor", lambda: (None, None))
    monkeypatch.setattr(api.post_edit, "apply_plan", fake_apply)
    monkeypatch.setattr(api, "plan_edit", lambda folder, request: {"steps": [dict(STEP)], "clarify": []})
    return "ad1"


def wait_edit(client, ad, plan_id):
    for _ in range(100):
        body = client.get(f"/ads/{ad}/edit/{plan_id}").json()
        if body["status"] in ("done", "failed"):
            return body
        time.sleep(0.05)
    raise AssertionError("수정이 끝나지 않았습니다")


def test_edit_plans_then_applies_then_reverts(client, ad):
    plan = client.post(f"/ads/{ad}/edit", json={"request": "제목 빨갛게"}).json()
    assert plan["status"] == "planned" and plan["steps"][0]["summary"] == "제목을 빨간색으로" and plan["base"] == "original"

    assert client.post(f"/ads/{ad}/edit/{plan['plan_id']}/apply").status_code == 202
    done = wait_edit(client, ad, plan["plan_id"])
    assert done["version"] == "v1" and done["notes"] == ["알림"] and done["image_url"] == f"/ads/{ad}/versions/v1/ad.png"
    assert client.get(done["image_url"]).status_code == 200
    assert client.post(f"/ads/{ad}/edit/{plan['plan_id']}/apply").status_code == 409  # 같은 계획은 한 번만

    versions = client.get(f"/ads/{ad}/versions").json()
    assert versions["current"] == "v1" and [v["id"] for v in versions["versions"]] == ["original", "v1"]
    assert client.post(f"/ads/{ad}/revert", json={"version": "original"}).json()["current"] == "original"
    assert client.post(f"/ads/{ad}/revert", json={"version": "v9"}).status_code == 422


def test_plan_made_before_another_edit_is_refused(client, ad):
    old = client.post(f"/ads/{ad}/edit", json={"request": "제목 빨갛게"}).json()["plan_id"]
    new = client.post(f"/ads/{ad}/edit", json={"request": "제목 빨갛게"}).json()["plan_id"]
    client.post(f"/ads/{ad}/edit/{new}/apply")
    wait_edit(client, ad, new)
    assert client.post(f"/ads/{ad}/edit/{old}/apply").status_code == 409


def test_style_request_still_offers_fonts_when_retrieval_only_found_size(tmp_path, monkeypatch):
    from models.generative_ai.ad_layers.post_edit import router

    monkeypatch.setattr(api, "editor", lambda: (None, None))
    text = "글자를 좀 더 세련되게"
    question = {"part": text, "question": "크기를 바꿀까요?", "choices": [{"branch": "text_size", "label": "크기"}]}
    monkeypatch.setattr(router, "plan", lambda *args: {"steps": [], "clarify": [question]})
    plan = api.plan_edit(tmp_path, text)
    choices = [c["branch"] for c in plan["clarify"][0]["choices"]]
    assert "text_font:elegant" in choices and choices.count("text_lettering") == 1
    reply = api.answer_clarify(tmp_path, text, "text_lettering")
    assert reply["steps"][0]["branch"] == "text_lettering" and not reply["clarify"]


def test_font_followup_keeps_pending_question_and_completed_steps(client, ad, monkeypatch):
    from models.generative_ai.ad_layers.post_edit import router

    text = "글자를 좀 더 세련되게"
    question = {"part": text, "question": "무엇을 바꿀까요?", "choices": [{"branch": "text_font", "label": "폰트"}]}
    monkeypatch.setattr(api, "plan_edit", lambda *args: {"steps": [dict(STEP)], "clarify": [question]})
    monkeypatch.setattr(router, "plan_parts", lambda *args: {"steps": [], "clarify": [question]})
    plan = client.post(f"/ads/{ad}/edit", json={"request": text}).json()
    url = f"/ads/{ad}/edit/{plan['plan_id']}"
    second = client.post(url + "/answer", json={"answers": ["text_font"]}).json()
    assert second["steps"] == plan["steps"]
    assert any(c["branch"] == "text_font:modern" for c in second["clarify"][0]["choices"])
    assert client.post(url + "/apply").status_code == 409
    assert client.post(url + "/answer", json={"answers": ["text_font:unknown"]}).status_code == 422
    final = client.post(url + "/answer", json={"answers": ["text_font:modern"]}).json()
    assert not final["clarify"] and len(final["steps"]) == 2
    assert {"tone": "modern"} in [step["arguments"] for step in final["steps"]]


def test_clarify_must_be_answered_before_apply(client, ad, monkeypatch):
    choices = [{"branch": "text_size", "label": "글자 크기"}, {"branch": "text_font", "label": "폰트"}]
    monkeypatch.setattr(api, "plan_edit", lambda folder, request: {
        "steps": [], "clarify": [{"part": "제목 좀 세게", "question": "어떻게 바꿀까요?", "choices": choices}]})
    monkeypatch.setattr(api, "answer_clarify", lambda folder, part, branch: {"steps": [dict(STEP, branch=branch, part=part)], "clarify": []})
    plan = client.post(f"/ads/{ad}/edit", json={"request": "제목 좀 세게"}).json()
    url = f"/ads/{ad}/edit/{plan['plan_id']}"
    assert plan["clarify"][0]["choices"] == choices and "part" not in plan["clarify"][0]

    assert client.post(f"{url}/apply").status_code == 409
    assert client.post(f"{url}/answer", json={"answers": ["image_angle"]}).status_code == 422
    answered = client.post(f"{url}/answer", json={"answers": ["text_font"]}).json()
    assert answered["clarify"] == [] and answered["steps"][0]["branch"] == "text_font"
    assert client.post(f"{url}/apply").status_code == 202


def test_photo_edit_runs_apart_and_reports_reason(client, ad, monkeypatch):
    calls = []

    def broken(folder, steps, request):
        calls.append(steps)
        raise ValueError("제품이 사진 밖으로 잘려요")

    monkeypatch.setattr(api, "plan_edit", lambda folder, request: {
        "steps": [dict(STEP, branch="image_composition", layer="image")], "clarify": []})
    monkeypatch.setattr(api, "edit_process", broken)
    plan_id = client.post(f"/ads/{ad}/edit", json={"request": "확 키워"}).json()["plan_id"]
    client.post(f"/ads/{ad}/edit/{plan_id}/apply")
    body = wait_edit(client, ad, plan_id)
    assert calls and body["status"] == "failed" and body["error"] == "제품이 사진 밖으로 잘려요"
    assert client.get(f"/ads/{ad}/versions").json()["current"] == "original"


def test_edit_bad_input(client, ad):
    assert client.post("/ads/nope/edit", json={"request": "제목 크게"}).status_code == 404
    assert client.post(f"/ads/{ad}/edit", json={"request": "  "}).json()["detail"] == "어떻게 고칠지 적어 주세요."
    assert client.get(f"/ads/{ad}/edit/unknown").status_code == 404
    assert client.get(f"/ads/{ad}/versions/v3/ad.png").status_code == 404


def test_edit_process_reads_reason_and_skips_reload_without_models(tmp_path, monkeypatch):
    class Done:
        returncode, stdout = 2, "불러오는 중\n실패: 각도를 바꾸려면 처음 올린 제품 사진이 필요해요\n"

    monkeypatch.setattr(api.subprocess, "run", lambda command, **kwargs: Done())
    monkeypatch.setattr(api, "make_angle", api.no_angle_model)
    monkeypatch.setattr(api, "load_gpu_models", lambda: pytest.fail("모델 없이 켠 서버는 다시 올리지 않는다"))
    with pytest.raises(ValueError, match="제품 사진이 필요해요"):
        api.edit_process(tmp_path, [STEP], "위에서 본 각도로")


# ── 광고 최초 생성 (생성 명령은 계약 문서 3-1대로 흉내 낸 가짜) ─────────────

FAKE_GENERATE = r'''
import json, sys, time
from pathlib import Path
from PIL import Image

sys.stdout.reconfigure(encoding="utf-8")
photo, fields_path, output = sys.argv[1:4]
fields = json.loads(Path(fields_path).read_text(encoding="utf-8"))
idea = sys.argv[5] if sys.argv[4:5] == ["--idea"] else ""
print("Loading pipeline components...", flush=True)  # 라이브러리가 섞어 찍는 줄
print(json.dumps({"stage": "brief"}), flush=True)
print(json.dumps({"stage": "nope"}), flush=True)
staging = Path(output).parent / ".tmp" / (Path(output).name + ".staging")
if "--draft" in sys.argv:
    draft = Path(sys.argv[sys.argv.index("--draft")+1])
    state = json.loads((draft/"state.json").read_text(encoding="utf-8"))
    if state["phase"] != "poster":
        if state["phase"] == "slogan":
            result = {"slogans":["참도미 한 점","입안 가득"]}
        elif state["phase"] in ("background", "reference"):
            Image.new("RGB", (40, 50)).save(draft/f"scene_{state['revision']}.png")
            result = {state["phase"]:state["revision"]}
        else:
            if state["style"] == "실패" and not state.get("revision_plan"):
                sys.exit(1)
            Image.open(photo).save(draft/"master.png")
            result = {"headline":state["headline"],"proofs":[-6,-7,-8]}
            if state.get("revision_plan"):
                result["proofs"] = [-12]
            for number in result["proofs"]:
                (draft/f"{number}.json").write_text(json.dumps({"info":{"master":"master.png"}}))
            print(json.dumps({"stage":"typeset","candidate":3,"total":3}), flush=True)
        (draft/f"{state['revision']}.json").write_text(json.dumps(result), encoding="utf-8")
        sys.exit(0)
staging.mkdir(parents=True)
name = fields["product_name"]
if name == "느림":
    time.sleep(30)
if name == "실패":
    print("실패: 사진에서 제품을 찾지 못했어요", flush=True)
    sys.exit(2)
if name == "고장":
    sys.exit(1)
Image.open(photo).save(staging / "input.png")
Image.new("RGB", (40, 50)).save(staging / "ad.png")
count = int(sys.argv[sys.argv.index("--count") + 1]) if "--count" in sys.argv else 3
layout = {"fields": fields, "created": "2026-12-09T15:00:00", "idea": idea, "count": count,
          "ratio": sys.argv[sys.argv.index("--ratio") + 1] if "--ratio" in sys.argv else "1:1"}
(staging / "layout.json").write_text(json.dumps(layout, ensure_ascii=False), encoding="utf-8")
print(json.dumps({"stage": "compose"}), flush=True)
staging.rename(output)
print(json.dumps({"status": "ready"}), flush=True)
'''

AD_FIELDS = {"product_name": "참도미", "unit": "1마리", "price_krw": "25000", "usage_example": "회", "notes": ""}


@pytest.fixture
def ad_dir(client, tmp_path, monkeypatch):
    script = tmp_path / "fake_generate.py"
    script.write_text(FAKE_GENERATE, encoding="utf-8")
    folder = tmp_path / "ads"
    folder.mkdir()
    monkeypatch.setattr(api, "AD_DIR", folder)
    monkeypatch.setattr(api, "ad_command", [sys.executable, str(script)])
    monkeypatch.setattr(api, "gpu_released", contextlib.nullcontext)  # 모델 내리고 올리기는 edit_process 테스트에서 본다
    return folder


def post_ad(client, **fields):
    return client.post("/ads", data={**AD_FIELDS, **fields}, files={"photo": ("p.png", png(), "image/png")})


def wait_ad(client, ad_id, until=("ready", "failed", "cancelled")):
    for _ in range(400):
        body = client.get(f"/ads/{ad_id}").json()
        if body["status"] in until:
            return body
        time.sleep(0.05)
    raise AssertionError(f"광고가 {until}이 되지 않았습니다")


@pytest.mark.parametrize("count", [1, 2, 3])
def test_ad_design_count(client, ad_dir, count):
    ad_id = post_ad(client, designs=count, idea="식탁").json()["ad_id"]
    assert wait_ad(client, ad_id)["status"] == "ready"
    layout = json.loads((ad_dir / ad_id / "layout.json").read_text(encoding="utf-8"))
    assert (layout["count"], layout["idea"]) == (count, "식탁")


@pytest.mark.parametrize("count", [0, 4])
def test_invalid_design_count_never_enqueues(client, ad_dir, count):
    assert post_ad(client, designs=count).status_code == 422


@pytest.mark.parametrize("ratio", ["1:1", "4:5", "9:16"])
def test_poster_ratio(client, ad_dir, ratio):
    ad_id = post_ad(client, designs=1, ratio=ratio).json()["ad_id"]
    assert wait_ad(client, ad_id)["status"] == "ready"
    folder = ad_dir / ad_id
    assert json.loads((folder / "layout.json").read_text(encoding="utf-8"))["ratio"] == ratio
    Image.new("RGB", (80, 100)).save(folder / "print.png")
    assert client.get(f"/ads/{ad_id}/versions/original/ad.png").content == (folder / "print.png").read_bytes()


def test_invalid_ratio_rejected(client, ad_dir):
    assert post_ad(client, ratio="16:9").status_code == 422


def test_designs_do_not_count_as_edits_in_list(client, ad):
    folder = api.AD_DIR / ad
    versions = []
    for vid in ("v1", "v2"):
        saved = api.post_edit.version_folder(folder, vid)
        saved.mkdir(parents=True)
        (saved / "layout.json").write_text("{}", encoding="utf-8")
        versions.append(dict(id=vid, parent="original", request="", notes=[], created=None))
    versions[0]["candidate"] = 3
    api.post_edit.save_history(folder, dict(first_candidate=1, current="v2", versions=versions))
    assert client.get("/ads").json()["ads"][0]["edit_number"] == 1
    api.post_edit.revert(folder, "v1")
    assert client.get("/ads").json()["ads"][0]["candidate"] == 3


def test_ad_is_made_listed_and_read_from_disk_after_restart(client, ad_dir):
    ad_id = post_ad(client, idea="햇살 드는 나무 식탁").json()["ad_id"]
    body = wait_ad(client, ad_id)
    assert body["status"] == "ready" and body["current"] == "original" and body["editing_plan_id"] is None
    assert body["image_url"] == f"/ads/{ad_id}/versions/original/ad.png" and client.get(body["image_url"]).status_code == 200
    assert body["fields"]["price_krw"] == 25000 and body["created"] == "2026-12-09T15:00:00"
    layout = json.loads((ad_dir / ad_id / "layout.json").read_text(encoding="utf-8"))
    assert layout["idea"] == "햇살 드는 나무 식탁" and (ad_dir / ad_id / "input.png").is_file()
    assert list((ad_dir / ".tmp").iterdir()) == []  # 임시 사진·입력값은 지운다
    assert "Loading pipeline" in (ad_dir / ".logs" / f"{ad_id}.log").read_text(encoding="utf-8")

    listed = client.get("/ads").json()["ads"]
    assert [(a["ad_id"], a["product_name"], a["current"], a["version_count"]) for a in listed] == [(ad_id, "참도미", "original", 1)]

    del api.ads[ad_id]  # 서버를 다시 켠 것처럼 메모리 기록을 지운다
    assert client.get(f"/ads/{ad_id}").json()["status"] == "ready"
    assert client.post(f"/ads/{ad_id}/cancel").status_code == 409


@pytest.mark.parametrize("line, stage", [('{"stage": "scene"}', "scene"), ('{"stage": "nope"}', None),
                                         ('{"status": "ready"}', None), ("Loading 50%", None), ("[1, 2]", None)])
def test_only_known_stage_lines_count(line, stage):
    assert api.ad_stage(line) == stage


@pytest.mark.parametrize("name, message", [("실패", "사진에서 제품을 찾지 못했어요"), ("고장", api.AD_FAILED)])
def test_ad_failure_shows_reason_and_cleans_up(client, ad_dir, name, message):
    ad_id = post_ad(client, product_name=name).json()["ad_id"]
    body = wait_ad(client, ad_id)
    assert body["status"] == "failed" and body["message"] == message and body["image_url"] is None
    assert list((ad_dir / ".tmp").iterdir()) == [] and not (ad_dir / ad_id).exists()
    assert client.get("/ads").json()["ads"] == []


def test_ad_cancel_while_queued_and_while_running(client, ad_dir):
    slow = post_ad(client, product_name="느림").json()["ad_id"]
    assert wait_ad(client, slow, until=("running",))["status"] == "running"
    queued = post_ad(client).json()["ad_id"]
    assert client.get(f"/ads/{queued}").json()["queue_position"] == 1

    assert client.post(f"/ads/{queued}/cancel").json() == {"ad_id": queued, "status": "cancelled"}
    assert client.get(f"/ads/{queued}").json()["message"] == api.AD_CANCELLED
    assert client.post(f"/ads/{slow}/cancel").json()["status"] == "running"  # 프로세스를 끝내고 모델을 올린 뒤 cancelled
    body = wait_ad(client, slow)
    assert body["status"] == "cancelled" and body["message"] == api.AD_CANCELLED
    assert list((ad_dir / ".tmp").iterdir()) == []  # 강제로 끝난 생성 명령의 스테이징 폴더도 지운다
    assert client.post(f"/ads/{slow}/cancel").status_code == 409
    assert client.post("/ads/nope/cancel").status_code == 404


def test_ad_that_takes_too_long_is_ended(client, ad_dir, monkeypatch):
    monkeypatch.setattr(api, "AD_CREATE_TIMEOUT", 1)
    body = wait_ad(client, post_ad(client, product_name="느림").json()["ad_id"])
    assert body["status"] == "failed" and body["message"] == api.AD_FAILED


@pytest.mark.parametrize("fields, detail", [
    ({"product_name": " "}, "품목 이름을 입력해 주세요."),
    ({"product_name": "도" * 51}, "품목 이름은 50자 이하로 적어 주세요."),
    ({"price_krw": "0"}, "가격은 0보다 큰 숫자로 입력해 주세요."),
    ({"idea": "가" * 201}, "원하는 분위기 요청은 200자 이하로 적어 주세요."),
])
def test_ad_bad_input_is_422(client, ad_dir, fields, detail):
    response = post_ad(client, **fields)
    assert response.status_code == 422 and response.json()["detail"] == detail


def test_ad_without_photo_or_models(client, ad_dir, monkeypatch):
    assert client.post("/ads", data=AD_FIELDS).json()["detail"] == "제품 사진을 올려 주세요."
    monkeypatch.setattr(api, "ad_command", None)
    assert post_ad(client).status_code == 409
    assert client.get("/ads/nope").status_code == 404


def test_ad_status_shows_editing_plan_and_second_apply_waits(client, ad, monkeypatch):
    release = threading.Event()

    def slow_apply(folder, steps, tools=None, request=""):
        release.wait(5)
        return fake_apply(folder, steps, tools, request)

    monkeypatch.setattr(api.post_edit, "apply_plan", slow_apply)
    first = client.post(f"/ads/{ad}/edit", json={"request": "제목 빨갛게"}).json()["plan_id"]
    second = client.post(f"/ads/{ad}/edit", json={"request": "제목 빨갛게"}).json()["plan_id"]
    client.post(f"/ads/{ad}/edit/{first}/apply")
    assert client.get(f"/ads/{ad}").json()["editing_plan_id"] == first
    refused = client.post(f"/ads/{ad}/edit/{second}/apply")
    assert refused.status_code == 409 and refused.json()["detail"] == "광고를 고치는 중이라 끝난 뒤에 다시 고칠 수 있습니다."
    release.set()
    wait_edit(client, ad, first)
    assert client.get(f"/ads/{ad}").json()["editing_plan_id"] is None


def test_interpret_failure_is_502_and_answer_can_be_retried(client, ad, monkeypatch):
    def broken(*args):
        raise RuntimeError("OpenAI 연결 끊김")

    monkeypatch.setattr(api, "plan_edit", broken)
    response = client.post(f"/ads/{ad}/edit", json={"request": "제목 크게"})
    assert response.status_code == 502 and response.json()["detail"] == api.INTERPRET_FAILED

    choices = [{"branch": "text_size", "label": "글자 크기"}]
    monkeypatch.setattr(api, "plan_edit", lambda folder, request: {
        "steps": [], "clarify": [{"part": "제목 좀 세게", "question": "어떻게 바꿀까요?", "choices": choices}]})
    monkeypatch.setattr(api, "answer_clarify", broken)
    url = f"/ads/{ad}/edit/" + client.post(f"/ads/{ad}/edit", json={"request": "제목 좀 세게"}).json()["plan_id"]
    assert client.post(f"{url}/answer", json={"answers": ["text_size"]}).status_code == 502
    monkeypatch.setattr(api, "answer_clarify", lambda folder, part, branch: {"steps": [dict(STEP, branch=branch)], "clarify": []})
    assert client.post(f"{url}/answer", json={"answers": ["text_size"]}).json()["clarify"] == []


FAKE_LOGO = '''
import json, sys, time
from pathlib import Path
from PIL import Image

fields_path, output = Path(sys.argv[1]), Path(sys.argv[2])
fields = json.loads(fields_path.read_text(encoding="utf-8"))
name = fields["store_name"]
if name == "느림":
    time.sleep(30)
if name == "고장":
    sys.exit(1)
items = []
for model in ("qwen", "moss"):
    for seed in (1, 2):
        folder = output / f"seed{seed}" / model
        folder.mkdir(parents=True)
        Image.new("RGBA", (8, 8)).save(folder / "normalized.png")
        items.append({"model": model, "seed": seed, "file": f"seed{seed}/{model}/normalized.png"})
(output / "candidates.json").write_text(json.dumps({"brief": {}, "candidates": items}), encoding="utf-8")
'''

LOGO_FIELDS = {"store_name": "달빛문고", "category": "독립서점", "mood": "warm_craft"}


@pytest.fixture
def logo_dir(client, tmp_path, monkeypatch):
    script = tmp_path / "fake_logo.py"
    script.write_text(FAKE_LOGO, encoding="utf-8")
    folder = tmp_path / "logos"
    monkeypatch.setattr(api, "LOGO_DIR", folder)
    monkeypatch.setattr(api, "logo_command", [sys.executable, str(script)])
    monkeypatch.setattr(api, "gpu_released", contextlib.nullcontext)
    return folder


def wait_logo(client, logo_id, until=("ready", "failed", "cancelled")):
    for _ in range(400):
        body = client.get(f"/logos/{logo_id}").json()
        if body["status"] in until:
            return body
        time.sleep(0.05)
    raise AssertionError(f"로고가 {until}이 되지 않았습니다")


def test_logo_makes_four_candidates_and_reads_from_disk_after_restart(client, logo_dir):
    logo_id = client.post("/logos", data=LOGO_FIELDS).json()["logo_id"]
    body = wait_logo(client, logo_id)
    assert body["status"] == "ready" and body["fields"]["store_name"] == "달빛문고" and body["fields"]["logo_type"] == ""
    assert [(c["model"], c["seed"]) for c in body["candidates"]] == [("qwen", 1), ("qwen", 2),
                                                                     ("moss", 1), ("moss", 2)]
    assert client.get(body["candidates"][3]["image_url"]).status_code == 200
    assert client.get(f"/logos/{logo_id}/candidates/4.png").status_code == 404
    del api.logos[logo_id]  # 서버를 다시 켠 것처럼
    assert len(client.get(f"/logos/{logo_id}").json()["candidates"]) == 4
    assert client.post(f"/logos/{logo_id}/cancel").status_code == 409


def test_logo_failure_and_timeout_leave_no_folder(client, logo_dir, monkeypatch):
    body = wait_logo(client, client.post("/logos", data={**LOGO_FIELDS, "store_name": "고장"}).json()["logo_id"])
    assert body["status"] == "failed" and body["message"] == api.LOGO_FAILED and body["candidates"] == []
    monkeypatch.setattr(api, "LOGO_TIMEOUT", 1)
    logo_id = client.post("/logos", data={**LOGO_FIELDS, "store_name": "느림"}).json()["logo_id"]
    assert wait_logo(client, logo_id)["status"] == "failed" and not (logo_dir / logo_id).exists()


def test_logo_cancel_while_queued_and_while_running(client, logo_dir):
    slow = client.post("/logos", data={**LOGO_FIELDS, "store_name": "느림"}).json()["logo_id"]
    wait_logo(client, slow, until=("running",))
    queued = client.post("/logos", data=LOGO_FIELDS).json()["logo_id"]
    assert client.get(f"/logos/{queued}").json()["queue_position"] == 1
    assert client.post(f"/logos/{queued}/cancel").json() == {"logo_id": queued, "status": "cancelled"}
    assert client.post(f"/logos/{slow}/cancel").json()["status"] == "running"
    assert wait_logo(client, slow)["message"] == api.LOGO_CANCELLED
    assert client.post("/logos/nope/cancel").status_code == 404 and client.get("/logos/nope").status_code == 404


@pytest.mark.parametrize("fields, detail", [
    ({"store_name": " "}, "가게 이름을 입력해 주세요."),
    ({"category": ""}, "업종을 입력해 주세요."),
    ({"logo_type": "big"}, "로고 모양은 symbol_only, symbol_with_text, wordmark 중 하나여야 합니다."),
    ({"store_name": "가" * 31}, "가게 이름은 30자, 나머지 칸은 150자 이하로 적어 주세요."),
])
def test_logo_bad_input_is_422(client, logo_dir, fields, detail):
    response = client.post("/logos", data={**LOGO_FIELDS, **fields})
    assert response.status_code == 422 and response.json()["detail"] == detail


def test_logo_without_models_is_409(client, logo_dir, monkeypatch):
    monkeypatch.setattr(api, "logo_command", None)
    assert client.post("/logos", data=LOGO_FIELDS).status_code == 409


def test_guided_ad_two_approvals_resume_retry_and_cancel(client, ad_dir, monkeypatch):
    def create():
        res = client.post("/ads/guided", data=AD_FIELDS, files={"photo": ("p.png", png(), "image/png")})
        return res.json()["ad_id"]

    ad = create()
    url = f"/ads/{ad}"

    def submit(action, revision, **data):
        return client.post(url + "/advance", json=dict(action=action, revision=revision, **data))

    first = wait_ad(client, ad, ("awaiting",))
    assert first["phase"] == "slogan" and first["slogans"][0] == "참도미 한 점"
    assert not (ad_dir/ad).exists() and ad not in api.waiting
    api.ads.pop(ad)
    assert client.get(url).json()["slogans"] == first["slogans"]
    assert submit("poster", 1, selected=1).status_code == 422
    assert submit("lettering", 1, headline=" ").status_code == 422
    assert submit("lettering", 1, headline="내가 쓴 제목").status_code == 202
    assert submit("lettering", 1, headline="또").status_code == 409
    second = wait_ad(client, ad, ("awaiting",))
    assert second["proofs"] == [-6, -7, -8] and second["headline"] == "내가 쓴 제목"
    assert second["progress"]["total"] == 3
    for number in second["proofs"]:
        assert client.get(url + f"/proofs/{number}").status_code == 200
    assert not (ad_dir/ad).exists()
    assert submit("lettering", 2, headline="새 문구", style="실패").status_code == 202
    retry = wait_ad(client, ad, ("awaiting",))
    assert retry["message"] and retry["proofs"] == [-6, -7, -8] and retry["headline"] == second["headline"]
    assert submit("poster", 3, selected=3).status_code == 422
    from models.generative_ai.ad_layers import proof_edit
    monkeypatch.setattr(proof_edit, "propose", lambda *args: {"color_target": "", "hex": "#112233"})
    plan = client.post(url + "/proofs/-7/plan", json={"revision": 3, "request": "색만"}).json()
    assert submit("revise", 3, selected=-8, plan_id=plan["plan_id"], scopes=["color"]).status_code == 409
    assert submit("revise", 3, selected=-7, plan_id=plan["plan_id"], scopes=["bad"]).status_code == 422
    assert submit("revise", 3, selected=-7, plan_id=plan["plan_id"], scopes=["color"]).status_code == 202
    revised = wait_ad(client, ad, ("awaiting",))
    assert revised["proofs"] == [-6, -7, -8, -12] and not revised["message"]
    assert submit("poster", 4, selected=-12).status_code == 202
    assert wait_ad(client, ad)["status"] == "ready"
    assert not api.draft_dir(ad).exists()
    other = create()
    wait_ad(client, other, ("awaiting",))
    assert client.post(f"/ads/{other}/cancel").json()["status"] == "cancelled"
    assert not api.draft_dir(other).exists()


def test_portrait_background(client, ad_dir):
    response = client.post("/ads/portrait", data={"product_name":"자막", "usage_example":"영상 번역"})
    assert response.status_code == 202
    key = response.json()["ad_id"]
    draft = wait_ad(client, key, ("awaiting",))
    assert draft["portrait"] and draft["fields"]["price_krw"] is None
    url = f"/ads/{key}"
    assert client.post(url+"/advance", json={"revision":1,"action":"poster"}).status_code == 422
    assert client.post(url+"/advance", json={"revision":1,"action":"background","style":"스튜디오"}).status_code == 202
    scene = wait_ad(client, key, ("awaiting",))
    assert scene["background"] == 2 and scene["slogans"] == draft["slogans"]
    assert client.get(url+"/background/2").headers["content-type"] == "image/png"
    assert client.get(url+"/background/1").status_code == 404
    assert client.post(url+"/advance", json={"revision":2,"action":"reference","style":"정장"}).status_code == 202
    person = wait_ad(client, key, ("awaiting",))
    assert person["reference"] == 3 and person["background"] == 2
    assert client.get(url+"/reference/3").status_code == 200
    assert client.get(url+"/background/3").status_code == 404
    assert client.get(url+"/background/2").status_code == 200


def test_portrait_publish(client, monkeypatch):
    import io
    import portrait_publish as pub

    monkeypatch.setenv("PORTRAIT_PUBLISH_KEY", "test-key")
    monkeypatch.setenv("INSTAGRAM_USER_ID", "42")
    monkeypatch.setenv("INSTAGRAM_ACCESS_TOKEN", "fake")
    monkeypatch.setattr(pub.ig, "_call", lambda *a, **kw: {"id":"42","username":"owner"})
    monkeypatch.setattr(pub, "_posts", {})
    events = []
    monkeypatch.setattr(pub, "upload_for_instagram", lambda path: events.append("upload") or "temp")
    monkeypatch.setattr(pub.ig, "publish_photo", lambda url, caption: events.append("post") or {"id":"99"})
    monkeypatch.setattr(pub, "delete_from_instagram_bucket", events.append)
    assert client.get("/portrait/account").status_code == 403
    headers = {"X-Publish-Key":"test-key"}
    assert client.get("/portrait/account", headers=headers).json()["username"] == "owner"
    buf = io.BytesIO()
    Image.new("RGB", (1080,1350)).save(buf, format="JPEG")
    def post(username):
        return client.post("/portrait/publish", headers=headers, files={"photo":("ad.jpg",buf.getvalue())},
                           data={"username":username,"caption":"앱 소개"})
    assert post("another").status_code == 409
    assert post("owner").json() == post("owner").json() == {"id":"99"}
    assert events == ["upload","post","temp"]


def test_portrait_head(client, monkeypatch):
    import base64

    class Editor:
        def use_lora(self, file, strength):
            assert file is None and strength == 0

        def edit_with_reference(self, face, body, prompt, seed, steps, on_step):
            assert face.size == (640, 640) and body.size == (400, 500)
            assert "entire head" in prompt and "hairstyle" in prompt
            on_step(steps, steps)
            return body

    monkeypatch.setattr(api.make_angle, "editor", Editor(), raising=False)
    files = {"selfie": ("s.png", png(220, 220)), "reference": ("r.png", png(400, 500))}
    response = client.post("/portrait/head", files=files)
    assert response.headers["cache-control"] == "no-store"
    events = [json.loads(line) for line in response.text.splitlines() if line]
    assert [e["step"] for e in events if "step" in e] == [0, 25]
    assert Image.open(io.BytesIO(base64.b64decode(events[-1]["image"]))).size == (400, 500)
    files["selfie"] = ("bad.jpg", b"bad")
    assert client.post("/portrait/head", files=files).status_code == 422


def test_finish_portrait_preserves_layout(client, monkeypatch):
    import base64
    class Editor:
        def use_lora(self, file, strength):
            assert file is None
        def edit(self, scene, prompt, seed, steps, on_step):
            on_step(steps, steps)
            return Image.new("RGB", scene.size, "black")
    monkeypatch.setattr(api.make_angle, "editor", Editor(), raising=False)
    assert client.post("/portrait/finish", files={"scene":("a.png",png())}).status_code == 422
    r = client.post("/portrait/finish", files={"scene":("a.png",png(400,500))})
    result = Image.open(io.BytesIO(base64.b64decode(json.loads(r.text.splitlines()[-1])["image"])))
    assert result.size == (400,500) and result.getpixel((10,10))[0] > 170
