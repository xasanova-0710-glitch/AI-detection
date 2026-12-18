import base64
import json
import re
import unittest
from email.message import EmailMessage
from io import BytesIO
from pathlib import Path

import qrcode
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image, PngImagePlugin

from app import app
from dwmail.pipeline import analyze_email
from image.train import choose_threshold


class MailTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.examples = Path(__file__).resolve().parents[1] / "examples"

    def test_api_matches_download(self):
        data = (self.examples / "01-exhibition.eml").read_bytes()
        files = {"file": ("sample.eml", data)}
        page = self.client.post("/analyze", files=files)
        self.assertEqual(page.status_code, 200)
        encoded = re.search('application/json;base64,([^"]+)', page.text)[1]
        report = self.client.post("/api/analyze", files=files).json()
        self.assertEqual(report, json.loads(base64.b64decode(encoded)))
        self.assertEqual(len(report["images"]), 3)
        self.assertEqual(report["qr_count"], 1)
        self.assertEqual(report["html"]["links"][0]["href"], "https://example.org/event")
        self.assertEqual(report["images"][0]["qr"][0]["domain"], "192.0.2.10")
        self.assertIsNone(report["images"][0]["probability"])
        self.assertAlmostEqual(report["index"], 0.7 * report["text"]["probability"]
                               + 0.15 * sum(i["probability"] for i in report["images"][1:]))
        self.assertEqual(self.client.get("/demo").status_code, 200)

    def test_qr_without_text(self):
        result = analyze_email((self.examples / "02-qr-only.eml").read_bytes())
        self.assertEqual(result["qr_count"], 1)
        self.assertIsNone(result["index"])
        self.assertEqual(result["images"][0]["qr"][0]["domain"], "example.org")

    def test_data_uri_and_broken_attachment(self):
        qr = BytesIO()
        qrcode.make("<script>alert(1)</script>").save(qr, format="PNG")
        src = base64.b64encode(qr.getvalue()).decode()
        msg = EmailMessage()
        msg.set_content(f'<img src="data:image/png;base64,{src}"><img src="https://example.org/pixel">', subtype="html")
        msg.add_attachment(b"invalid", maintype="image", subtype="jpeg", filename="broken.jpg")
        response = self.client.post("/analyze", files={"file": ("test.eml", msg.as_bytes())})
        self.assertEqual(response.status_code, 200)
        self.assertIn("&lt;script&gt;", response.text)
        self.assertNotIn("<script>", response.text)
        self.assertIn("Файл повреждён", response.text)

    def test_invalid_eml(self):
        for name in ("broken.eml", "mail.txt"):
            response = self.client.post("/api/analyze", files={"file": (name, b"broken")})
            self.assertEqual(response.status_code, 400)

    def test_graphics_are_described_without_overriding_the_text(self):
        msg = EmailMessage()
        msg.set_content("Давайте встретимся завтра после обеда.")
        banner = Image.linear_gradient("L").resize((300, 60))
        icon = Image.new("RGB", (16, 16), "blue")
        for picture in (banner, icon):
            buf = BytesIO()
            metadata = PngImagePlugin.PngInfo()
            metadata.add_text("Software", "ComfyUI")
            picture.save(buf, format="PNG", pnginfo=metadata)
            msg.add_attachment(buf.getvalue(), maintype="image", subtype="png")
        report = analyze_email(msg.as_bytes())
        first, second = report["images"]
        self.assertIn("review", first)
        self.assertIsNotNone(first["probability"])
        self.assertEqual(second["generator_markers"], ["ComfyUI"])
        self.assertEqual(second["palette_size"], 1)
        self.assertIsNone(second["probability"])
        self.assertEqual(report["index"], report["text"]["probability"])

    def test_validation_fpr_constraint_with_tied_scores(self):
        labels = np.array([0] * 10 + [1] * 4)
        scores = np.array([0.1] * 8 + [0.6, 0.6, 0.6, 0.6, 0.7, 0.8])
        self.assertEqual(choose_threshold(labels, scores), 0.7)


if __name__ == "__main__":
    unittest.main()
