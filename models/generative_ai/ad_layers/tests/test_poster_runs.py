from argparse import Namespace
import json

from PIL import Image

from models.generative_ai.ad_layers import poster_ad
from models.generative_ai.ad_layers.layers import load_settings

FIELDS = {"product_name": "자몽 샐러드", "price_krw": 5400}
BRIEF = {"headline": "자몽 한 조각"}
CONCEPT = {"name": "point of colour"}


def test_batch_reuse_requires_same_photo_facts_seed_renderer_and_review(tmp_path):
    from models.generative_ai.ad_layers import poster_runs as runs

    settings = load_settings()
    item = {"file": "same.jpg", "fields": FIELDS}
    photo = Image.new("RGB", (8, 8))
    version = runs.renderer_digest()
    key = runs.request_digest(item, photo, settings, 0, version)
    assert runs.request_digest(dict(reversed(list(item.items()))), photo.copy(), settings, 0, version) == key
    alt = {"poster": {**settings["poster"], "phone_prompt": "수정한 검수 지침"}}
    assert all(changed != key for changed in (
        runs.request_digest(item | {"fields": FIELDS | {"price_krw": 4200}}, photo, settings, 0, version),
        runs.request_digest(item | {"idea": "새로운 아이디어"}, photo, settings, 0, version),
        runs.request_digest(item, Image.new("RGB", (8, 8), "red"), settings, 0, version),
        runs.request_digest(item, Image.new("RGB", (16, 4)), settings, 0, version),
        runs.request_digest(item, photo, settings | alt, 0, version),
        runs.request_digest(item, photo, settings, 1, version),
        runs.request_digest(item, photo, settings, 0, version + "2"),
    ))
    root = tmp_path / "product"
    assert runs.select_run(root, key) == (root, None)
    plan = {"request_sha256": key, "brief": BRIEF, "concepts": [CONCEPT]}
    runs.write_record(root / "plan.json", plan)
    assert runs.select_run(root, key) == (root, plan)
    newer = key[:16] + "xx"
    other, prior = runs.select_run(root, newer)
    assert prior is None and other != root
    runs.write_record(other / "plan.json", dict(plan, request_sha256=newer))
    assert runs.select_run(root, newer)[0] == other
    other2, prior = runs.select_run(root, newer + "z")
    assert other2 != other and prior is None
    runs.write_record(other2 / "plan.json", dict(plan, request_sha256=newer + "z"))
    assert runs.select_run(root, key) == (root, plan)
    assert json.loads((root / "latest.json").read_text(encoding="utf8"))["path"] == "."
    (root / "plan.json").write_text("not a plan", encoding="utf-8")
    assert runs.select_run(root, key)[0] not in (root, other, other2)


def test_batch_corrected_source_does_not_keep_old_hold_or_load_gpu_when_unneeded(tmp_path, monkeypatch):
    from models.generative_ai.ad_layers.poster_runs import write_record

    ai = Namespace()
    photo = Image.new("RGB", (12, 12))
    photo.save(tmp_path / "test.png")
    product = {"file": "test.png", "fields": FIELDS}
    owner = dict(product, fields=dict(FIELDS, product_name="새 상품", price_krw=2700))
    args = Namespace(photos=tmp_path, output=tmp_path / "out", diversity_seed=0)
    root = args.output / "02_test"
    missing = dict(product, file="missing.png")
    settings = load_settings()
    conflict = {"product_name": FIELDS["product_name"], "photo": poster_ad._photo_digest(photo),
                "finding": "conflict", "evidence": "다른 구성", "action": "확인해 주세요."}
    monkeypatch.setattr(poster_ad, "plan_poster_copy", lambda *args: BRIEF)
    monkeypatch.setattr(poster_ad, "plan_concepts", lambda ai, photo, fields, *args, **kw: [
        dict(CONCEPT, input_conflict=conflict) if fields == FIELDS else CONCEPT])
    loaded = []
    monkeypatch.setattr(poster_ad, "_load_renderers", lambda: (loaded.append(True), None))
    poster_ad._generate_items(args, [missing, product], settings, ai)
    held = root / "c1" / "poster.json"
    assert not loaded and json.loads(held.read_text(encoding="utf8"))["status"] == "needs_input"
    calls = []

    def make(model, ai, photo, concept, texts, size, settings, folder, mask_model):
        calls.append(texts)
        folder.mkdir(parents=True)
        photo.save(folder / "ad.png")
        write_record(folder / "poster.json", {"ok": True, "text_ok": True, "style_verified": True,
                                              "product_verified": True})
        return True

    monkeypatch.setattr(poster_ad, "make_poster", make)
    for _ in range(2):
        poster_ad._generate_items(args, [missing, owner], settings, ai)
    assert calls == [[BRIEF["headline"], "새 상품", "2,700원"]] and loaded == [True]
    latest = json.loads((root / "latest.json").read_text(encoding="utf8"))
    assert (root / latest["path"] / "c1" / "ad.png").exists() and held.exists()
