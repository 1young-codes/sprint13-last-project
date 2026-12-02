import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from moss_texture_pairs import caption_assets, mask_for
from surface_texture import apply_texture, blend, region_mask, transport_tile
from surface_texture_export import compare


class SurfaceTextureTest(unittest.TestCase):
    def test_protected_landmark_stays_outside_the_edit_inside_a_region(self):
        image = Image.new("RGB", (800, 400), "grey")
        mask = mask_for(image, (300, 100, 500, 300), [[.47, .41, .53, .62]])
        self.assertFalse(mask[64:148, 76:124].any())
        self.assertGreater(np.count_nonzero(mask), 0)

    def test_transport_copies_native_pixels_for_wide_and_portrait_images(self):
        for width, height in ((1765, 253), (819, 1523)):
            yy, xx = np.mgrid[:height, :width]
            rgb = np.stack((xx % 256, yy % 256, (xx + yy) % 256), axis=-1).astype(np.uint8)
            box = (width - 152, height - 137, width - 22, height - 18)
            x0, y0, x1, y1 = box
            alpha = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
            alpha[10:-10, 10:-10] = 128
            tile, mask, roi = transport_tile(Image.fromarray(rgb), box, alpha)
            self.assertTrue(all(n % 16 == 0 for n in tile.size))
            self.assertGreaterEqual(tile.width * tile.height, 655360)
            self.assertTrue(np.array_equal(np.asarray(tile)[roi], rgb[y0:y1, x0:x1]))
            self.assertTrue(np.array_equal(np.asarray(mask)[roi + (3,)] == 0, alpha > 0))

    def test_local_edits_preserve_pixels_outside_the_same_mask(self):
        rng = np.random.default_rng(7)
        yy, xx = np.mgrid[:219, :267]
        base = np.clip(75 + xx * .36 + np.sin(yy / 17) * 19 + rng.normal(0, 4, xx.shape), 0, 240)
        patch = np.stack((base + 6, base, base - 9), axis=-1).astype(np.uint8)
        mask = region_mask(patch)
        for trait in ("uniform", "gloss", "grain"):
            candidate = apply_texture(patch, mask, trait, .72, 14)
            edited = blend(patch, candidate, mask)
            self.assertEqual(edited.shape, patch.shape)
            self.assertTrue(np.array_equal(edited[mask == 0], patch[mask == 0]))
            self.assertTrue(np.any(edited != patch))
            self.assertTrue(np.array_equal(candidate, apply_texture(patch, mask, trait, .72, 14)))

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
