import base64
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from moss_texture_pairs import artifact_path, caption_assets, digest, render_one, write_bytes
from surface_texture import apply_full_texture, full_frame_metrics, image_canvas, png_bytes
from surface_texture_export import compare


class SurfaceTextureTest(unittest.TestCase):
    def test_the_canvas_preserves_the_entire_field_of_view(self):
        for size in ((1765, 253), (819, 1523), (3900, 3120)):
            image = Image.new("RGB", size, (87, 120, 160))
            image.paste((21, 40, 65), (0, 0, 50, 50))
            canvas, content = image_canvas(image)
            recovered = canvas.crop(content)
            self.assertTrue(all(n % 16 == 0 for n in canvas.size))
            self.assertGreaterEqual(canvas.width * canvas.height, 655360)
            self.assertLessEqual(max(canvas.size) / min(canvas.size), 3)
            self.assertEqual(recovered.getpixel((0, 0)), (21, 40, 65))
            self.assertEqual(recovered.getpixel((recovered.width - 1, recovered.height - 1)), (87, 120, 160))
            self.assertAlmostEqual(recovered.width / recovered.height, size[0] / size[1], delta=.03)

    def test_the_deterministic_local_edit_reaches_the_frame_edges(self):
        rng = np.random.default_rng(7)
        yy, xx = np.mgrid[:219, :267]
        base = np.clip(75 + xx * .36 + np.sin(yy / 17) * 19 + rng.normal(0, 4, xx.shape), 0, 240)
        full = np.stack((base + 6, base, base - 9), axis=-1).astype(np.uint8)
        for trait in ("uniform", "gloss", "grain", "pores"):
            edited = apply_full_texture(full, trait, .72)
            self.assertEqual(edited.shape, full.shape)
            self.assertTrue(np.any(edited[0] != full[0]))
            self.assertTrue(np.any(edited[-1] != full[-1]))
            self.assertTrue(np.array_equal(edited, apply_full_texture(full, trait, .72)))
            self.assertEqual(full_frame_metrics(Image.fromarray(full), Image.fromarray(edited))["changed_grid_cells"], 9)

    def test_gpt_sends_no_mask_and_uses_the_response_at_every_corner(self):
        class Images:
            def edit(self, **kwargs):
                self_request.update(kwargs)
                size = tuple(map(int, kwargs["size"].split("x")))
                raw = png_bytes(Image.new("RGB", size, (110, 130, 160)))
                return SimpleNamespace(data=[SimpleNamespace(b64_json=base64.b64encode(raw))],
                                       _request_id="test", usage=None)

        self_request = {}
        ref = "pair"
        row = {"id": ref, "material": "denim", "family": "grain", "mask_sha256": "unused"}
        original = png_bytes(Image.new("RGB", (823, 1011), (85, 100, 125)))
        row["target_sha256"] = digest(original)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            write_bytes(artifact_path(root, "target", ref), original)
            result = render_one(root, {"config": {"image_model": "unused", "image_quality": "high"}},
                                row, "gpt-image-2", SimpleNamespace(images=Images()))
            self.assertNotIn("mask", self_request)
            self.assertFalse(result["mask_sent"])
            self.assertEqual(result["changed_grid_cells"], 9)
            with Image.open(artifact_path(root, "gpt-image-2", ref)) as output:
                self.assertEqual(output.size, (823, 1011))
                self.assertEqual({output.getpixel(xy) for xy in ((0, 0), (822, 0), (0, 1010), (822, 1010))},
                                 {(110, 130, 160)})

    def test_prompt_examples_resolve_to_distinct_model_sections(self):
        rules, examples = caption_assets()
        self.assertIn("same facts", rules)
        self.assertEqual(examples.count("PROFILE "), 3)
        self.assertIn("Short:", examples)
        self.assertIn("three-quarter product photograph", examples)
        self.assertNotIn("~~~", examples)

    def test_review_keeps_the_same_labels_for_each_photo(self):
        rows = [{"id": "one", "material": "wax"}, {"id": "two", "material": "steel"}]
        with TemporaryDirectory() as folder, patch("surface_texture_export.review_thumbnail", return_value=""):
            root = Path(folder)
            compare(root, {"pairs": rows})
            key = json.loads((root / "review/comparison-key.json").read_text(encoding="utf-8"))
            html = (root / "review/index.html").read_text(encoding="utf-8")
        expected = {"A": "target", "B": "local", "C": "gpt-image-2"}
        self.assertEqual([row["options"] for row in key], [expected, expected])
        self.assertEqual(html.count("<h3>A · 실사 원본</h3>"), 2)
        self.assertEqual(html.count("<h3>B · 로컬 열화본</h3>"), 2)
        self.assertEqual(html.count("<h3>C · GPT-Image 열화본</h3>"), 2)


if __name__ == "__main__":
    unittest.main()
