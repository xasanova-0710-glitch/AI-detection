"""Запуск из корня проекта через python -m unittest image.test_details."""
import io
import json
import unittest

import numpy as np
from PIL import Image

from .image import analyze_image, model, predict


class DetailTests(unittest.TestCase):
    def test_select_by_short_side(self):
        image = Image.linear_gradient("L").convert("RGB")
        for size, name in [((32, 32), "cifake"), ((300, 127), "cifake"),
                           ((128, 128), "details"), ((200, 320), "details")]:
            with self.subTest(size=size):
                result = predict(image.resize(size))
                params = model()["details"] if name == "details" else model()
                self.assertEqual(result["model"], name)
                self.assertEqual(result["threshold"], params["threshold"])
                self.assertEqual(list(result["features"]), params["features"])
                self.assertTrue(0 <= result["probability"] <= 1)
                json.dumps(result, allow_nan=False)

    def test_graphics_are_still_excluded(self):
        data = io.BytesIO()
        Image.new("RGB", (256, 256), "blue").save(data, format="PNG")
        result = analyze_image(data.getvalue())
        self.assertIsNone(result["probability"])
        self.assertFalse(result["included_in_index"])

    def test_score_uses_pixels_only(self):
        rng = np.random.default_rng(42)
        img = Image.fromarray(rng.integers(0, 256, (256, 256, 3), dtype=np.uint8))
        before = predict(img)
        img.info["Software"] = "Stable Diffusion"
        img.filename = "generated.jpg"
        self.assertEqual(before, predict(img))
