from PIL import Image

from models.generative_ai.ad_layers import evaluate_ads
from models.generative_ai.ad_layers.layers import save_layout


def test_evaluation_flags_a_narrow_headline_and_type_over_the_product(tmp_path):
    size = (200, 200)
    Image.new("RGB", size, "black").save(tmp_path / "background.png")
    Image.new("RGB", size, (20, 20, 20)).save(tmp_path / "scene.png")
    foreground = Image.new("L", size)
    foreground.paste(255, (60, 120, 140, 200))  # 아래쪽 상품
    foreground.save(tmp_path / "foreground.png")
    for name, box in (("text_headline_1.png", (60, 20)), ("text_product_name.png", (60, 20))):
        Image.new("RGBA", box, "white").save(tmp_path / name)
    line = {"role": "headline_1", "file": "text_headline_1.png", "x": 20, "y": 20, "w": 60, "h": 20, "pad": 0,
            "color": "rgba(250,250,250,1)", "max_font_size": 16}
    info = {"role": "product_name", "file": "text_product_name.png", "x": 70, "y": 150, "w": 60, "h": 20, "pad": 0,
            "color": "rgba(250,250,250,1)"}
    save_layout({"size": list(size), "background": {"file": "background.png"},
                 "artwork": {"file": "scene.png", "x": 0, "y": 0, "w": 200, "h": 200},
                 "texts": [{"role": "headline", "lines": [line]}, info]}, tmp_path)
    result = evaluate_ads.evaluate(tmp_path)
    assert result["head_width"] == 0.3 and result["worst_contrast"] > 3
    assert result["covered_px"] > 0 and set(result["failed"]) == {"head_width", "clear_of_product"}


def test_a_narrow_but_very_large_headline_still_passes(tmp_path):
    test_evaluation_flags_a_narrow_headline_and_type_over_the_product(tmp_path)
    layout = evaluate_ads.load_layout(tmp_path)
    layout["texts"][0]["lines"][0]["max_font_size"] = 30  # 높이 200의 15%
    save_layout(layout, tmp_path)
    assert evaluate_ads.evaluate(tmp_path)["failed"] == ["clear_of_product"]
