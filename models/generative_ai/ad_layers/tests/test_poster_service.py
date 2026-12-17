"""실제 모델을 호출하지 않고 승인된 포스터와 서비스의 버전·수정 계약을 검사한다."""
import json

from PIL import Image, ImageDraw
import pytest

from models.generative_ai.ad_layers import poster_service as service
from models.generative_ai.ad_layers.layers import compose, load_layout
from models.generative_ai.ad_layers.post_edit.run import load_history, revert
from models.generative_ai.photo_retouch import interpret

REAL_APPROVED_SCENE = service.approved_scene


@pytest.fixture
def poster(tmp_path, monkeypatch):
    photo, fields, output = tmp_path / "input.png", tmp_path / "fields.json", tmp_path / "out"
    Image.new("RGB", (96, 96), "white").save(photo)
    fields.write_text(json.dumps({"product_name": "떡볶이", "price_krw": 10000}), encoding="utf-8")
    monkeypatch.setattr(interpret, "Interpreter", object)
    monkeypatch.setattr(service.poster_ad, "plan_poster_copy", lambda *args: {"headline": "길쭉한 떡"})
    monkeypatch.setattr(service.poster_ad, "plan_concepts", lambda *args, **kw: [dict(i=i, campaign="editorial", creative_axes={"macro_layout": "top"}) for i in range(3)])
    monkeypatch.setattr(service.campaign, "finish", lambda *a, **kw: {"finding": "ready"})
    monkeypatch.setattr(service.poster_ad, "_load_renderers", lambda: (None, None))
    monkeypatch.setattr(service.poster_ad, "_review_phone", lambda *args: {"finding": "ready"})

    def fake_title(model, ai, source, text, direction, idea, folder, steps=20):
        folder.mkdir(parents=True, exist_ok=True)
        tile = Image.new("RGBA", (60, 20), "orange")
        tile.save(folder / "master.png")
        tile.convert("RGB").save(folder / "raw.png")
        info = dict(master="master.png", raw="raw.png")
        files = {k: (folder / k).read_bytes() for k in ("raw.png", "master.png")}
        return tile, dict(locked=True, text=text, art=dict(material="gloss"), info=info, style=idea, files=files)

    def fake_scene(model, mask, ai, source, concept, texts, size, settings, folder, title):
        if concept["i"] == 1:
            return None, "reframe"
        folder.mkdir(parents=True)
        image = Image.new("RGBA", source.size, "white")
        image.save(folder / "plate.png")
        Image.new("L", source.size, 255).save(folder / "subject_mask.png")
        for i, role in enumerate(("headline", "product_name", "price")):
            layer = Image.new("RGBA", source.size)
            y = i * 20 + concept["i"]
            ImageDraw.Draw(layer).rectangle((5, y, 40, y + 15), fill="black")
            layer.save(folder / f"layer_{role}.png")
            image.alpha_composite(layer)
        image.convert("RGB").save(folder / "ad.png")
        return dict(concept=concept, texts=texts, plate_attempts=[], product_verified=True), None

    monkeypatch.setattr(service, "make_title", fake_title)
    monkeypatch.setattr(service, "approved_scene", fake_scene)
    return photo, fields, output


def test_only_approved_versions_are_selectable_and_identical(poster):
    service.run(*poster, count=3)
    folder = poster[-1]
    history = load_history(folder)
    assert history["first_candidate"] == 1
    assert [v["candidate"] for v in history["versions"]] == [3]
    for version in ("v1", "original"):
        revert(folder, version)
        current = service.version_folder(folder, load_history(folder)["current"])
        layout = load_layout(current)
        assert [t["text"] for t in layout["texts"]] == ["길쭉한 떡", "떡볶이", "10,000원"]
        assert compose(layout, current).tobytes() == Image.open(current / "ad.png").tobytes()


def test_failed_second_model_call_retains_first_design(poster, monkeypatch):
    from openai import OpenAIError

    scene = service.approved_scene

    def fail_second(model, mask, ai, *args, **kwargs):
        if ai.index == 2:
            raise OpenAIError("unavailable")
        return scene(model, mask, ai, *args, **kwargs)

    monkeypatch.setattr(service, "approved_scene", fail_second)
    service.run(*poster, count=2)
    history = load_history(poster[-1])
    assert history["requested"] == 2 and history["first_candidate"] == 1
    assert history["versions"] == []


def test_soft_critique_fallback_preserves_verified_product_poster(poster, monkeypatch):
    monkeypatch.setattr(service.campaign, "finish", lambda *a, **kw: {"finding": "redesign", "product_preserved": True})
    service.run(*poster, count=1, ratio="4:5")
    assert load_history(poster[-1])["ratio"] == "4:5"
    assert load_history(poster[-1])["first_candidate"] == 1


def test_broken_product_is_rejected_without_fallback(poster, monkeypatch):
    monkeypatch.setattr(service.campaign, "finish", lambda *a, **kw: {"finding": "redesign", "product_preserved": False})
    with pytest.raises(service.UserFacingError, match="통과"):
        service.run(*poster, count=1)
    assert not poster[-1].exists()


def test_progress_never_reverses_on_repairs(capsys):
    report = service.Progress(None, 2)
    report.report("brief")
    for i in (1, 2):
        report.index = i
        for stage in ("scene", "typeset", "review", "mobile", "review", "scene"):
            report.report(stage)
    report.report("compose")
    values = [json.loads(line)["percent"] for line in capsys.readouterr().out.splitlines()]
    assert values == sorted(values) and values[-1] == 99


def test_single_title_master_reused_across_designs_in_fast_mode(poster, monkeypatch):
    titles = []
    orig_title = service.make_title

    def record_title(*args, **kwargs):
        titles.append(args[3])
        return orig_title(*args, **kwargs)

    fast_flags = []

    def check_finish(*args, **kwargs):
        fast_flags.append(kwargs.get("fast"))
        return {"finding": "ready"}

    monkeypatch.setattr(service, "make_title", record_title)
    monkeypatch.setattr(service.campaign, "finish", check_finish)
    service.run(*poster, count=3)
    assert titles == ["길쭉한 떡"]
    assert fast_flags == [True, True]


def test_guided_poster_uses_chosen_master_without_redrawing(poster, tmp_path, monkeypatch):
    import numpy as np

    draft = tmp_path / "draft"
    draft.mkdir()
    state = dict(phase="slogan", revision=1, idea="")
    (draft / "state.json").write_text(json.dumps(state), encoding="utf8")
    service.run(*poster, draft=draft)
    assert json.loads((draft / "1.json").read_text(encoding="utf8"))["slogans"] == ["길쭉한 떡"]
    assert not poster[-1].exists()
    state.update(phase="poster", headline="내 제목", style="유광", proofs=[2], selected=2)
    (draft / "state.json").write_text(json.dumps(state), encoding="utf8")
    info = dict(master="master.png", raw="raw.png")
    for name in info.values():
        Image.new("RGBA", (300, 120), "orange").save(draft / name)
    proof = dict(headline="내 제목", info=info, art=dict(material="gloss"))
    (draft / "2.json").write_text(json.dumps(proof), encoding="utf8")
    monkeypatch.setattr(service, "approved_scene", REAL_APPROVED_SCENE)
    monkeypatch.setattr(service.poster_ad, "make_plate", lambda *a, **k: (
        Image.new("RGB", a[4], "white"), [dict(lettering=[], review=dict(finding="ready"))]))
    monkeypatch.setattr(service.poster_ad, "_compute_subject_mask", lambda model, im: np.ones((im.height, im.width), bool))
    monkeypatch.setattr(service.poster_ad, "make_poster", lambda *a, **k: pytest.fail("title redraw"))
    monkeypatch.setattr(service.poster_ad, "plan_poster_copy", lambda *a: pytest.fail("copy rewrite"))
    def check(folder, layout, *args, protected, **kwargs):
        assert protected["locked"] and protected["files"]["master.png"] == (draft / "master.png").read_bytes()
        assert layout["texts"][0]["text"] == "내 제목"
        return {"finding": "ready"}
    monkeypatch.setattr(service.campaign, "finish", check)
    service.run(*poster, count=2, draft=draft)
    assert len(load_history(poster[-1])["versions"]) == 1


def test_lettering_check_excludes_scene_instructions(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    model = SimpleNamespace(use_lora=lambda *args: None)
    monkeypatch.setitem(sys.modules, "models.generative_ai.fast_image_generation.qwen_image_model",
                        SimpleNamespace(QwenImageModel=lambda: model))
    monkeypatch.setattr(service.campaign, "design", lambda *args: {"material": "orange"})
    requests = []
    def draw(model, guide, text, material, seed, **kw):
        requests.append((kw["request"], guide.size, material))
        kw["info"]["master"] = f"{seed}.png"

    monkeypatch.setattr(service.campaign, "letter", draw)
    state = dict(phase="lettering", revision=2, idea="팬과 손잡이 전체", style="소스 질감", headline="송금 내역과 잔액을 한곳에")
    service.prepare_step(tmp_path, state, Image.new("RGB", (96, 96)), {}, service.Progress(None, 1), {})
    assert [r[0] for r in requests] == ["소스 질감"] * 3
    assert len({r[1] for r in requests}) == len({r[2] for r in requests}) == 3
    assert json.loads((tmp_path / "2.json").read_text(encoding="utf-8"))["proofs"] == [-6, -7, -8]


def test_color_revision_preserves_mask_and_input(monkeypatch):
    from models.generative_ai.ad_layers import proof_edit

    master = Image.new("RGBA", (5, 1))
    master.putdata([(0, 0, 0, 0), (10, 10, 10, 125), (20, 20, 20, 255),
                    (70, 70, 70, 255), (240, 240, 240, 255)])
    original = master.tobytes()
    edited = proof_edit.recolor(master, "#cc4422")
    assert edited.getchannel("A").tobytes() == master.getchannel("A").tobytes()
    assert master.tobytes() == original and edited.getpixel((3, 0))[:3] == (204, 68, 34)
    assert edited.getpixel((2, 0))[0] < 204 < edited.getpixel((4, 0))[0]
    monkeypatch.setattr(interpret, "Interpreter", lambda: None)
    answer = dict(analysis="유광", color="주황", shape="둥글게", effect="무광", size="확대",
                  hex="#cc4422", recommended=["color"])
    monkeypatch.setattr(proof_edit, "ask_stage", lambda *args: answer)
    assert proof_edit.propose(master, "한곳에", "색만")["recommended"] == ["color"]
    answer.update(target="없는말", recommended=["size"])
    with pytest.raises(ValueError):
        proof_edit.propose(master, "한곳에", "없는말만 확대")


def test_word_edit_only_cuts_separated_words():
    from models.generative_ai.ad_layers.proof_edit import enlarge, word_box

    tile = Image.new("RGBA", (110, 70))
    pen = ImageDraw.Draw(tile)
    pen.rectangle((0, 0, 109, 19), fill="green")
    pen.rectangle((0, 40, 49, 69), fill="red")
    pen.rectangle((60, 40, 109, 69), fill="blue")
    box = word_box(tile, "위쪽 잔액을 한곳에", "한곳에")
    assert box == (60, 40, 110, 70)
    result = enlarge(tile, box)
    assert result.width > tile.width and result.height > tile.height
    assert result.crop((0, 0, 110, 20)).tobytes() == tile.crop((0, 0, 110, 20)).tobytes()
    assert result.getpixel((120, 55)) == (0, 0, 255, 255)
    assert word_box(tile, "위쪽 잔액을 한곳에", "곳") is None
    assert word_box(tile, "위쪽 한곳에 한곳에", "한곳에") is None
    assert word_box(tile, "위쪽 한곳에", "한곳에") is None
