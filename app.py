import html
import joblib
import numpy as np
from email import policy
from email.parser import BytesParser
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import HTMLResponse
from pathlib import Path

from analyze_email import (
    MODEL_PATH,
    THRESHOLD,
    MIN_WORDS,
    decode_header_value,
    html_to_text,
    get_sentence_spans,
    prob_to_color,
)

app = FastAPI()
model = joblib.load(MODEL_PATH)


def parse_eml_bytes(raw_bytes: bytes) -> dict:
    msg = BytesParser(policy=policy.default).parsebytes(raw_bytes)
    subject = decode_header_value(msg.get("Subject", ""))
    sender = decode_header_value(msg.get("From", ""))

    plain_parts, html_parts = [], []
    parts = msg.walk() if msg.is_multipart() else [msg]
    for part in parts:
        if part.get_content_disposition() == "attachment":
            continue
        ctype = part.get_content_type()
        try:
            content = part.get_content()
        except Exception:
            continue
        if ctype == "text/plain":
            plain_parts.append(content)
        elif ctype == "text/html":
            html_parts.append(content)

    body = "\n".join(plain_parts) if plain_parts else "\n".join(html_to_text(p) for p in html_parts)
    return {"subject": subject, "sender": sender, "body": body.strip()}


def render_page(report_html: str = "") -> str:
    return f"""<!DOCTYPE html>
<html lang="ru">
<head><meta charset="utf-8"><title>Проверка EML</title></head>
<body>
  <form action="/analyze" method="post" enctype="multipart/form-data">
    <input type="file" name="file" accept=".eml" required>
    <button type="submit">Проверить</button>
  </form>
  <hr>
  {report_html}
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
def index():
    return render_page()


@app.post("/analyze", response_class=HTMLResponse)
async def analyze(file: UploadFile = File(...)):
    raw_bytes = await file.read()
    eml = parse_eml_bytes(raw_bytes)
    body = eml["body"]
    if not file.filename or Path(file.filename).suffix.lower() != ".eml":
        return render_page("<p>Ожидается файл в формате .eml</p>")

    if not body:
        return render_page("<p>Письмо пустое или не удалось извлечь текст.</p>")

    spans = get_sentence_spans(body)
    target_spans = [s for s in spans if s["analyzable"]]
    if not target_spans:
        return render_page(f"<p>Нет предложений от {MIN_WORDS} слов.</p>")

    texts = [s["text"] for s in target_spans]
    probs = model.predict_proba(texts)[:, 1]
    lengths = np.array([len(t) for t in texts], dtype=float)

    for s, p in zip(target_spans, probs):
        s["prob"] = float(p)

    weighted = float(np.average(probs, weights=lengths))
    mean_p = float(np.mean(probs))
    ratio = float(np.mean(probs >= THRESHOLD))
    verdict = "AI" if weighted >= THRESHOLD else "Human"

    chunks = []
    pos = 0
    for s in spans:
        if s["start"] > pos:
            chunks.append(html.escape(body[pos:s["start"]]))
        txt = html.escape(body[s["start"]:s["end"]])
        if s.get("analyzable") and "prob" in s:
            pct = s["prob"] * 100
            color = prob_to_color(s["prob"])
            chunks.append(f'<mark style="background:{color}">{txt} <b>[{pct:.0f}%]</b></mark>')
        else:
            chunks.append(txt)
        pos = s["end"]
    if pos < len(body):
        chunks.append(html.escape(body[pos:]))

    report = f"""
    <div>
      <h3>{html.escape(eml['subject'] or '(Без темы)')}</h3>
      <p><b>Файл:</b> {html.escape(file.filename or '')} | <b>Отправитель:</b> {html.escape(eml['sender'])}</p>
      <p><b>Итог:</b> {verdict} (порог {THRESHOLD*100:.0f}%)</p>
      <p><b>Взвешенная AI:</b> {weighted*100:.2f}% | <b>Средняя AI:</b> {mean_p*100:.2f}% | <b>Доля AI-предложений:</b> {ratio*100:.1f}%</p>
      <pre style="white-space: pre-wrap;">{''.join(chunks)}</pre>
    </div>
    """
    return render_page(report)