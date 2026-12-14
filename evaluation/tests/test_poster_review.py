import json

from PIL import Image
import pytest

from evaluation.poster_review import compare_review, record_review, shuffled_pairs


def test_deck_is_random_without_reuse_and_without_a_stranded_category():
    themes = {str(i): "a" if i < 8 else str(i % 3) for i in range(16)}
    for seed in range(15):
        pairs = shuffled_pairs(themes, seed, previous={"0", "8"})
        assert sorted(key for pair in pairs for key in pair) == sorted(themes)
        assert all(themes[a] != themes[b] for a, b in pairs)
        assert {"0", "8"}.isdisjoint(pairs[0])
        assert pairs == shuffled_pairs(themes, seed, previous={"0", "8"})
    assert shuffled_pairs(themes, 1) != shuffled_pairs(themes, 2)
    with pytest.raises(ValueError):
        shuffled_pairs({"a": "1", "b": "1"})
    with pytest.raises(ValueError):
        shuffled_pairs({"a": "1", "b": "2", "c": "3"})


def _pair(tmp_path):
    poster = tmp_path / "poster"
    held = tmp_path / "held"
    for folder in (poster, held):
        folder.mkdir()
        Image.new("RGB", (20, 20), "gray").save(folder / "blind.png")
    return poster, held


def test_direct_review_precedes_auto_decision_and_checks_only_artifact_integrity(tmp_path):
    poster, held = _pair(tmp_path)
    decisions = {"poster": "publish", "held": "needs_input"}
    record_review(tmp_path, decisions, "제목이 보인다. 다른 묶음은 수량을 확인해야 한다.")
    with pytest.raises(FileExistsError):
        record_review(tmp_path, decisions, "다른 의견")
    (poster / "poster.json").write_text(json.dumps({
        "ok": True, "product_verified": True, "style_verified": True, "text_ok": True,
    }), encoding="utf-8")
    (held / "poster.json").write_text(json.dumps({
        "ok": False, "status": "needs_input", "input_conflict": {"evidence": "수량 차이", "action": "입력 확인"},
    }), encoding="utf-8")
    (poster / "ad.png").write_bytes((poster / "blind.png").read_bytes())
    (poster / "plate.png").write_bytes((poster / "blind.png").read_bytes())
    Image.new("RGBA", (20, 20)).save(poster / "text_layer.png")
    evidence = compare_review(tmp_path)
    assert evidence["poster"]["publishable"] and evidence["held"]["agree"]
    assert not evidence["held"]["publishable"] and not evidence["held"]["errors"]
    Image.new("RGB", (20, 20), "red").save(poster / "plate.png")
    assert not compare_review(tmp_path)["poster"]["publishable"]
    Image.new("RGB", (20, 20), "blue").save(held / "blind.png")
    with pytest.raises(ValueError, match="검수 뒤"):
        compare_review(tmp_path)


def test_approval_cannot_cancel_a_direct_veto_or_count_as_a_success_when_files_are_missing(tmp_path):
    poster, held = _pair(tmp_path)
    with pytest.raises(ValueError):
        record_review(tmp_path, {"poster": "publish"}, "관찰")
    with pytest.raises(ValueError):
        record_review(tmp_path, {"poster": "revise", "held": "revise"}, "")
    record_review(tmp_path, {"poster": "revise", "held": "revise"}, "상품명과 가격표가 겹친다.")
    (poster / "poster.json").write_text('{"ok":true}', encoding="utf-8")
    (held / "poster.json").write_text('{"ok":false}', encoding="utf-8")
    compared = compare_review(tmp_path)
    assert not compared["poster"]["agree"] and compared["poster"]["errors"]
    assert compared["held"]["agree"] and not compared["held"]["publishable"]


def test_unseen_themes_go_first_without_blocking_the_last_pair():
    themes = {str(i): str(i % 7) for i in range(28)}
    for seed in range(12):
        pairs = shuffled_pairs(themes, seed)
        assert len({themes[k] for pair in pairs[:4] for k in pair}) == 7


def test_matching_holds_need_a_cause_and_action_and_never_count_as_publications(tmp_path):
    from evaluation.poster_review import recent_evidence, record_diagnosis

    a, b = _pair(tmp_path)
    for folder in (a, b):
        (folder / "poster.json").write_text(json.dumps({"input_photo_rgb_sha256": folder.name}), encoding="utf-8")
    record_review(tmp_path, {"poster": "revise", "held": "revise"}, "판매 정보가 눌림")
    assert len(recent_evidence([tmp_path])["unconfirmed_repairs"]) == 2
    result = {"cause": True, "action": True, "observation": "둘 다 좁은 판매 정보 여백을 넓히도록 요청"}
    with pytest.raises(ValueError):
        record_diagnosis(tmp_path, {"poster": result})
    record_diagnosis(tmp_path, {"poster": result, "held": dict(result, action=False)})
    evidence = recent_evidence([tmp_path])
    assert len(evidence["unconfirmed_repairs"]) == 1 and not evidence["ten_reviewed_publications"]
    with pytest.raises(FileExistsError):
        record_diagnosis(tmp_path, {"poster": result, "held": result})


def test_last_five_rounds_must_use_ten_unique_sources_and_review_the_exact_outputs(tmp_path):
    from evaluation.poster_review import recent_evidence

    folders = []
    for i in range(6):
        root = tmp_path / str(i)
        root.mkdir()
        folders.append(root)
        a, b = _pair(root)
        for item in (a, b):
            (item / "poster.json").write_text(json.dumps({
                "input_photo_rgb_sha256": str(max(i, 1)) + item.name, "ok": True,
                "product_verified": True, "text_ok": True, "style_verified": True,
            }), encoding="utf-8")
            for name in ("ad.png", "plate.png"):
                (item / name).write_bytes((item / "blind.png").read_bytes())
            Image.new("RGBA", (20, 20)).save(item / "text_layer.png")
        record_review(root, {"poster": "publish", "held": "publish"}, "두 상품 모두 가격과 제목이 선명함")
    assert not recent_evidence(folders[:4])["ten_reviewed_publications"]
    assert not recent_evidence(folders[:5])["ten_reviewed_publications"]
    assert recent_evidence(folders)["ten_reviewed_publications"]

def test_bind_request_photo_and_reading_before_seeing_any_automatic_approval(tmp_path):
    from hashlib import sha256

    poster, held = _pair(tmp_path)
    sources = {}
    fields = {"product_name": "다크 초콜릿", "price_krw": 8500}
    for i, folder in enumerate((poster, held)):
        sources[folder.name] = folder / "photo.png"
        Image.new("RGB", (20, 20), ("red", "blue")[i]).save(sources[folder.name])
        (folder / "plan.json").write_text(json.dumps({"fields": fields}), encoding="utf-8")
    decisions = {"poster": "publish", "held": "revise"}
    with pytest.raises(ValueError, match="직접 읽은"):
        record_review(tmp_path, decisions, "두 가지 판단", sources=sources, transcribed={})
    with pytest.raises(ValueError, match="중복"):
        record_review(tmp_path, decisions, "두 가지 판단", sources=dict.fromkeys(sources, sources["poster"]))
    record_review(tmp_path, decisions, "상품과 가격을 읽었다", sources=sources,
                  transcribed={"poster": ["두 입에\n쏙", "다크초콜릿", "8,500원"]})
    for folder in (poster, held):
        with Image.open(sources[folder.name]) as source:
            approval = {"input_photo_rgb_sha256": sha256(source.tobytes()).hexdigest(),
                        "texts": ["두 입에 쏙", "다크 초콜릿", "8,500원"], "ok": folder == poster,
                        "product_verified": True, "text_ok": True, "style_verified": True}
        (folder / "poster.json").write_text(json.dumps(approval), encoding="utf-8")
    for name in ("ad.png", "plate.png"):
        (poster / name).write_bytes((poster / "blind.png").read_bytes())
    Image.new("RGBA", (20, 20)).save(poster / "text_layer.png")
    assert compare_review(tmp_path)["poster"]["publishable"]
    approval = json.loads((poster / "poster.json").read_text(encoding="utf-8"))
    approval.update(input_photo_rgb_sha256="not-the-same-photo",
                    texts=["두 입에 쑥", "다크 초콜릿", "8,900원"])
    (poster / "poster.json").write_text(json.dumps(approval), encoding="utf-8")
    report = compare_review(tmp_path)["poster"]
    assert report["agree"] and not report["publishable"]
    assert len(report["errors"]) == 4
