"""실제 모델을 호출하지 않고 승인된 포스터와 서비스의 버전·수정 계약을 검사한다."""
import json

from PIL import Image, ImageDraw
import pytest

from models.generative_ai.ad_layers import poster_service as service
from models.generative_ai.ad_layers.layers import compose, load_layout
from models.generative_ai.ad_layers.post_edit.run import load_history, revert
from models.generative_ai.photo_retouch import interpret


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

    def render(model, ai, source, concept, texts, size, settings, folder, **kwargs):
        if concept["i"] == 1:
            return False
        folder.mkdir()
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
        meta = dict(ok=True, product_verified=True, text_ok=True, style_verified=True, texts=texts, attempts=[{}])
        (folder / "poster.json").write_text(json.dumps(meta), encoding="utf-8")
        return True

    monkeypatch.setattr(service.poster_ad, "make_poster", render)
    return photo, fields, output


def test_only_approved_versions_are_selectable_and_identical(poster):
    service.run(*poster)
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

    render = service.poster_ad.make_poster

    def fail_second(model, ai, *args, **kwargs):
        if ai.index == 2:
            raise OpenAIError("unavailable")
        return render(model, ai, *args, **kwargs)

    monkeypatch.setattr(service.poster_ad, "make_poster", fail_second)
    service.run(*poster, count=2)
    history = load_history(poster[-1])
    assert history["requested"] == 2 and history["first_candidate"] == 1
    assert history["versions"] == []


def test_phone_rejection_blocks_publication(poster, monkeypatch):
    monkeypatch.setattr(service.poster_ad, "_review_phone", lambda *args: {"finding": "price"})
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


def test_replan_only_after_independent_review(poster, monkeypatch):
    findings = iter(["redesign", "ready"])
    monkeypatch.setattr(service.campaign, "finish", lambda *a, **kw: {"finding": next(findings), "fix": "reframe"})
    service.run(*poster, count=1, ratio="4:5")
    assert load_history(poster[-1])["ratio"] == "4:5"
    assert (poster[-1].parent / ".tmp" / "out.staging" / "redesign-1").is_dir()


def test_no_unapproved_fallback(poster, monkeypatch):
    monkeypatch.setattr(service.campaign, "finish", lambda *a, **kw: {"finding": "redesign"})
    with pytest.raises(service.UserFacingError):
        service.run(*poster, count=1)
    assert not poster[-1].exists()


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
