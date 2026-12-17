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


@pytest.mark.parametrize("phase", ["reference", "background"])
def test_portrait_conditions_and_drawing_steps(tmp_path, monkeypatch, capsys, phase):
    import torch
    from models.generative_ai.ad_layers import portrait
    from models.generative_ai.fast_image_generation import moss_image_model as moss
    from models.generative_ai.usage_examples import generate

    class Model:
        merged_layers = 5
        name = "snapshot"

        def __init__(self, weights, strength):
            if phase == "reference":
                assert weights == "moss-snapshot-lokr-10ep.safetensors"
                assert strength == .6
            else:
                assert weights is None

        def generate(self, *args, on_step):
            on_step(15, 30)
            on_step(30, 30)
            return Image.new("RGB", (4, 5))

    def translate(ai, step, instruction, data):
        assert "English" in instruction
        if phase == "background":
            return {"prompt": "Empty studio"}
        return {"prompt": "One adult wearing a suit"}

    def encode(prompts, folder):
        assert prompts[1].startswith(portrait.NEGATIVE_PROMPT)
        if phase == "reference":
            assert prompts[0].startswith("One adult")
            assert portrait.PERSON_NEGATIVE in prompts[1] and "fused fingers" in prompts[1]
            assert "fingers covering the display" in prompts[1]
        else:
            assert "people" in prompts[1] and "misaligned eyes" not in prompts[1]
            assert "fused fingers" not in prompts[1]
        return {p: p for p in prompts}

    monkeypatch.setattr(generate, "lora_file", lambda condition: condition.get("file"))
    monkeypatch.setattr(portrait, "ask_stage", translate)
    monkeypatch.setattr(moss, "encode_prompts", encode)
    monkeypatch.setattr(moss, "MossImageModel", Model)
    monkeypatch.setattr(torch, "load", lambda p, **kw: p)
    state = {"phase": phase, "scene": "정장" if phase == "reference" else "사람 없는 스튜디오",
             "fields": {"product_name": "자막"}, "revision": 2, "ad_id": "123abc"}
    assert portrait.generate_image(service.Progress(None, 1), tmp_path, state) == {phase: 2}
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert events[0]["generates_person"] == (phase == "reference")
    assert [e["iteration"] for e in events if e["step"] == "portrait_draw"] == [0, 15, 30]
    assert [e["percent"] for e in events] == [10, 24, 40, 68, 95, 97, 99]


def test_white_rounded_proof_preserves_original(tmp_path):
    from types import SimpleNamespace
    from models.generative_ai.ad_layers import proof_edit

    original = Image.new("RGBA", (400, 400))
    draw = ImageDraw.Draw(original)
    draw.rectangle((10, 10, 190, 190), fill="#004ccc")
    draw.rectangle((70, 70, 130, 130), fill=(0, 0, 0, 0))
    draw.line((300, 20, 300, 180), fill="#004ccc")
    original.save(tmp_path / "base.png")
    source = dict(headline="강의", info={"master": "base.png"}, art={"material": "ink"})
    (tmp_path / "-26.json").write_text(json.dumps(source), encoding="utf-8")
    plan = dict(selected=-26, scopes=["shape", "color"], shape="글자의 각진 모서리를 둥글게 다듬는다.",
                color="흰색", hex="#FFFFFF", color_target="")
    state = dict(revision_plan=plan, headline="강의", proofs=[-26], revision=10)
    result = proof_edit.revise(tmp_path, state, SimpleNamespace(report=lambda *a, **kw: None))
    assert result["proofs"] == [-30]
    record = json.loads((tmp_path / "-30.json").read_text(encoding="utf-8"))
    tile = Image.open(tmp_path / record["info"]["master"])
    assert tile.getpixel((10, 10))[3] < 128
    assert tile.getpixel((40, 40)) == (255, 255, 255, 255)
    assert tile.getpixel((100, 100))[3] == 0
    assert tile.getpixel((300, 50))[3] == 255
    assert Image.open(tmp_path / "base.png").tobytes() == original.tobytes()
    assert proof_edit.review_image(tile)[40, 40].mean() > proof_edit.review_image(tile)[0, 0].mean()
