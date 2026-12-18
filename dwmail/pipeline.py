import os
import sys
from email import policy
from email.parser import BytesParser
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np

from analyze_email import MODEL_PATH, THRESHOLD, decode_header_value, get_sentence_spans
from headless_browser import preprocessing as prep
from headless_browser.model import HTMLClassifier
from image.image import analyze_images

ROOT = Path(__file__).resolve().parents[1]
MAX_BYTES = 20 * 1024 * 1024


@lru_cache(maxsize=1)
def text_model():
    path = ROOT / MODEL_PATH
    if not path.is_file():
        path = Path(sys.prefix) / "share" / "dwmail" / MODEL_PATH
    return joblib.load(path)


@lru_cache(maxsize=1)
def html_model(path):
    return HTMLClassifier.load(path, device="cpu")


def parse_eml_bytes(raw_bytes: bytes) -> dict:
    if not raw_bytes or len(raw_bytes) > MAX_BYTES:
        raise ValueError("Нужен непустой EML размером до 20 МБ.")
    msg = BytesParser(policy=policy.default).parsebytes(raw_bytes)
    if not msg.keys():
        raise ValueError("Заголовки письма не найдены.")
    plain = msg.get_body(preferencelist=("plain",))
    body = prep._text_content(plain) if plain is not None else ""
    images = list(prep._mime_images(msg))
    markup = {"present": False, "probability": None, "links": [], "ctas": [], "remote_images": 0}
    try:
        record = prep._html_record_from_eml(msg, "email")
    except prep.SkippedSource:
        record = None
    if record:
        parsed = prep.SourceParser(record.html)
        images.extend(prep._html_images(parsed))
        remote = sum(node.tag == "img" and (node.attrs.get("src") or "").strip().lower().startswith(
            ("https:", "http:", "//")) for node in parsed.nodes)
        body = body if body and body.strip() else parsed.text
        markup.update(present=True, remote_images=remote)
        if len(parsed.nodes) <= 2000 and len(parsed.text) <= 50000:
            data = prep.extract_text_data(record, parsed)
            markup.update(links=data["links"], ctas=data["ctas"])
        else:
            markup["warning"] = "Разметка слишком велика для извлечения ссылок и CTA."
        model_path = Path(os.getenv("DW_HTML_MODEL", ROOT / "headless_browser" / "model"))
        if (model_path / "metadata.json").is_file():
            try:
                classifier = html_model(model_path)
                pred = classifier.predict(record)
                markup.update(probability=pred["html_ai_probability"], threshold=classifier.artifact["threshold"])
            except (OSError, ValueError, RuntimeError, KeyError, ImportError):
                markup["warning"] = "Не удалось применить HTML-модель. Проверьте веса и зависимости."
    return {"subject": decode_header_value(msg.get("Subject", "")),
            "sender": decode_header_value(msg.get("From", "")), "body": (body or "").strip(),
            "html": markup, "images": images}


def score_text(body, threshold):
    spans = get_sentence_spans(body)
    targets = [span for span in spans if span["analyzable"]]
    result = {"probability": None, "sentences": spans}
    if not targets:
        return result
    texts = [span["text"] for span in targets]
    probs = text_model().predict_proba(texts)[:, 1]
    for span, prob in zip(targets, probs):
        span["prob"] = float(prob)
    result.update(probability=float(np.average(probs, weights=list(map(len, texts)))),
                  mean=float(np.mean(probs)), fraction=float(np.mean(probs >= threshold)))
    return result


def analyze_email(raw: bytes, filename="mail.eml", previews=None, threshold=THRESHOLD):
    if not 0 <= threshold <= 1:
        raise ValueError("Порог должен быть от 0 до 1.")
    mail = parse_eml_bytes(raw)
    pictures = analyze_images(mail.pop("images"), previews)
    text = score_text(mail["body"], threshold)
    markup = mail["html"]
    # Repeated logos should not increase the weight of the image channel.
    scores = {img["sha256"]: img["probability"] for img in pictures["images"] if img["probability"] is not None}
    channels = {"text": text["probability"], "images": float(np.mean(list(scores.values()))) if scores else None,
                "html": markup["probability"]}
    base = {"text": 0.7, "images": 0.3, "html": 0.2}
    total = sum(base[key] for key, value in channels.items() if value is not None)
    weights = {key: base[key] / total for key, value in channels.items() if value is not None}
    index = sum(weight * channels[key] for key, weight in weights.items()) if weights else None
    verdict = "Недостаточно данных"
    explanation = "Нет подходящих фрагментов для оценки происхождения."
    if index is not None:
        verdict = "AI-Generated" if index >= threshold else "Human-Written"
        names = {"text": "текст", "images": "изображения", "html": "HTML"}
        terms = [f"{names[k]} {channels[k]:.1%} × {w:.1%}" for k, w in weights.items()]
        explanation = " + ".join(terms) + f". Индекс {index:.1%} при пороге {threshold:.0%}."
    flagged = [f"Предложение {n}" for n, s in enumerate(text["sentences"], 1)
               if s.get("prob") is not None and s["prob"] >= threshold]
    flagged.extend(img["filename"] for img in pictures["images"]
                   if img["probability"] is not None and img["probability"] >= img["threshold"])
    if markup["probability"] is not None and markup["probability"] >= markup["threshold"]:
        flagged.append("HTML")
    return {"filename": filename, **mail, **pictures, "text": text, "channels": channels,
            "weights": weights, "index": index, "threshold": threshold, "verdict": verdict,
            "flagged_zones": flagged, "explanation": explanation,
            "method": "TF-IDF + LogReg / CIFAKE LogReg / optional HTML DistilBERT",
            "qr_count": sum(len(img["qr"]) for img in pictures["images"])}
