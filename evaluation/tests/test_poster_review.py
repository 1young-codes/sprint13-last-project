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
