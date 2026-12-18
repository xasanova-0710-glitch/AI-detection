import base64
import json
import re
import unittest
from email.message import EmailMessage
from io import BytesIO
from pathlib import Path

import qrcode
from fastapi.testclient import TestClient

from app import app
from dwmail.pipeline import analyze_email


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


if __name__ == "__main__":
    unittest.main()
