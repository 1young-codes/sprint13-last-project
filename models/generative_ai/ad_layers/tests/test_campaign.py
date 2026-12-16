import pytest
from PIL import Image

from models.generative_ai.ad_layers import campaign
from models.generative_ai.ad_layers.layers import load_settings


@pytest.mark.parametrize("ratio", campaign.SIZES)
def test_ratio_plan_and_export(ratio, tmp_path):
    rule = campaign.configure(load_settings(), ratio, 3)["poster"]
    assert len(set(rule["directions"])) == 3
    assert rule["campaign"] in rule["plate_prompt"]
    w, h = campaign.SIZES[ratio]
    x, y = map(int, ratio.split(":"))
    assert w * y == h * x
    large = campaign.export(Image.new("RGB", (w, h)), tmp_path)
    assert large.size == (2*w, 2*h)


@pytest.mark.parametrize("change", [{}, {"distinct": False}, {"read": ["떡", "떡볶이", "100원"]},
                                    {"concept": 7}, {"mobile": False}, {"craft": True}])
def test_critic_rejects_wrong_copy_repeat_and_weak_art(change, monkeypatch):
    image = Image.new("RGB", (72, 128))
    copy = ["떡", "떡볶이", "10,000원"]
    verdict = dict(read=copy, distinct=True, mobile=True, craft=8, concept=8,
                   hierarchy=8, comparison="구도가 다름", product_preserved=True)
    monkeypatch.setattr(campaign, "references", lambda: [])
    monkeypatch.setattr(campaign, "ask_stage", lambda *a: verdict | change)
    result = campaign.critique(None, image, image, copy, [], "")
    assert result["finding"] == ("redesign" if change else "ready")


def test_lettering_removes_single_edge_line_but_rejects_cut_glyphs():
    from PIL import ImageDraw

    class Model:
        def edit(self, *args, **kw):
            assert "10,000" not in args[1] and "orange" in args[1]
            return raw

    tile = Image.new("RGBA", (200, 50), "black")
    raw = Image.new("RGB", (400, 100), "white")
    draw = ImageDraw.Draw(raw)
    draw.line((0, 0, 399, 0), fill="grey")
    draw.rectangle((50, 20, 350, 80), fill="orange")
    result = campaign.letter(Model(), tile, "떡", "orange. Add 떡볶이 and 10,000원.", 0)
    assert result.getpixel((100, 25)) == (255, 165, 0, 255)
    draw.rectangle((0, 20, 30, 60), fill="orange")
    with pytest.raises(ValueError, match="잘렸"):
        campaign.letter(Model(), tile, "떡", "orange", 0)


def test_layout_revision_keeps_subject_and_rebuilds_sales_copy(monkeypatch, tmp_path):
    from PIL import ImageDraw
    from models.generative_ai.ad_layers.layers import compose

    size = (512, 640)
    base = Image.new("RGB", size, "white")
    base.save(tmp_path / "plate.png")
    mask = Image.new("L", size)
    ImageDraw.Draw(mask).rectangle((120, 350, 430, 620), fill=255)
    mask.save(tmp_path / "foreground.png")
    Image.new("RGBA", (200, 60), "black").save(tmp_path / "word.png")
    layout = dict(artwork=dict(file="plate.png", x=0, y=0), background=dict(file="plate.png"),
                  texts=[dict(role=k, text=v, file="word.png", x=0, y=0)
                         for k, v in zip(("headline", "product_name", "price"), ("떡", "떡볶이", "10,000원"))])
    plan = dict(headline={"box": [40, 50, 920, 200]}, product_name={"box": [60, 240, 300, 340]},
                price={"box": [350, 240, 800, 340]}, palette={"red": "#ee2000"},
                layers=[{"start": [0, 0], "segments": [[0, 0, 0, 1000, 0, 1000], [0, 1000, 1000, 1000, 1000, 1000]],
                         "from": "red", "to": "red", "axis": [0, 0, 1, 1], "opacity": [1, 1]}])
    monkeypatch.setattr(campaign, "references", lambda: [])
    valid = plan["layers"][0]
    plan["layers"] = [valid | {"segments": valid["segments"] * 5}]
    responses = iter([plan, valid])
    monkeypatch.setattr(campaign, "ask_stage", lambda *a: next(responses))
    result = campaign.recompose(None, tmp_path, layout, base, {}, "")
    assert result["path_repair"] and result["layers"] == [valid]
    im = compose(layout, tmp_path)
    assert im.getpixel((210, 530)) == (255, 255, 255)
    assert im.getpixel((40, 500)) == (238, 32, 0)
    assert all(t["file"].startswith("designed_") for t in layout["texts"])


def test_font_edited_rows_are_merged_without_changing_position(tmp_path):
    from models.generative_ai.ad_layers.layers import compose

    Image.new("RGB", (256, 128), "white").save(tmp_path / "base.png")
    Image.new("RGBA", (16, 8), "black").save(tmp_path / "type.png")
    rows = [dict(text=t, file="type.png", x=30, y=y) for t, y in [("떡", 10), ("하나", 30)]]
    layout = dict(size=[256, 128], background=dict(file="base.png"), texts=[dict(role="headline", lines=rows)])
    before = compose(layout, tmp_path)
    campaign.flatten_headline(tmp_path, layout)
    assert compose(layout, tmp_path).tobytes() == before.tobytes()
    assert layout["texts"][0]["text"] == "떡\n하나"


def test_lettering_edit_requires_gpu_and_retries_rejected_title(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from models.generative_ai.ad_layers.post_edit import run

    calls = []

    def trial(stage, layout, model, ai, direction, request, **kwargs):
        calls.append((direction, request, kwargs["redesign"]))
        (stage / "campaign.json").write_text("{}", encoding="utf8")
        return {"finding": "ready" if len(calls) == 2 else "redesign", "fix": "price"}

    monkeypatch.setattr(campaign, "finish", trial)
    tools = SimpleNamespace(ai=None, model=lambda name: SimpleNamespace(use_lora=lambda *a: None))
    assert "text_lettering" not in run.NO_GPU
    run.regenerate_lettering(tmp_path, {}, {"request": "광고처럼"}, tools)
    assert len(calls) == 2 and "price" in calls[1][0] and calls[1][2]
    assert (tmp_path / "lettering_review_0.json").is_file()


@pytest.mark.parametrize("release", [True, False])
def test_borderline_requires_independent_approval(monkeypatch, release):
    image = Image.new("RGB", (72, 128))
    texts = ["떡", "떡볶이", "10,000원"]
    calls = []

    def ask(ai, step, task, inputs, images):
        calls.append(step)
        if step == "poster_commercial":
            return dict(read=texts, distinct=True, mobile=True, craft=8, concept=7,
                        hierarchy=8, comparison="구도가 다름", product_preserved=True)
        assert len(images) == 3
        return {"ads": [{"ready": release, "reason": "비교 판정"}] * len(images)}

    monkeypatch.setattr(campaign, "references", lambda: [campaign.to_float(image)] * 2)
    monkeypatch.setattr(campaign, "ask_stage", ask)
    result = campaign.critique(None, image, image, texts, [], "")
    assert calls == ["poster_commercial", "poster_blind_review"]
    assert result["finding"] == ("ready" if release else "redesign")


def test_only_lettering_retries_with_larger_margin(tmp_path, monkeypatch):
    from models.generative_ai.ad_layers import poster_ad

    for file in ("input.png", "base.png"):
        Image.new("RGB", (100, 120), "white").save(tmp_path / file)
    Image.new("RGBA", (60, 20), "black").save(tmp_path / "tile.png")
    layout = dict(background=dict(file="base.png"), texts=[
        dict(role=role, file="tile.png", text="글", x=5, y=25*i)
        for i, role in enumerate(("headline", "product_name", "price"))])
    calls = []

    def lettering(model, tile, text, material, seed, *, inset=48):
        calls.append(inset)
        if len(calls) == 1:
            raise ValueError("잘림")
        return tile.copy()

    monkeypatch.setattr(campaign, "letter", lettering)
    monkeypatch.setattr(campaign, "design", lambda *a: {"material": "red"})
    monkeypatch.setattr(campaign, "critique", lambda *a: {"finding": "ready"})
    monkeypatch.setattr(poster_ad, "_review_phone", lambda *a: {"finding": "ready"})
    assert campaign.finish(tmp_path, layout, None, None, "test")["finding"] == "ready"
    assert calls == [48, 96]
    assert (tmp_path / "print.png").exists()
