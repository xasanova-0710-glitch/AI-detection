import os #начать писать pipeline
import csv
import re
import html
import joblib
import numpy as np

from email import policy
from email.parser import BytesParser
from email.header import decode_header, make_header
from html.parser import HTMLParser
from razdel import sentenize


MODEL_PATH = "logreg_sentence_detector.joblib"
INPUT_PATH = "emails"
REPORTS_DIR = "reports"
OUTPUT_CSV = "email_analysis.csv"
SENTENCES_CSV = "sentence_analysis.csv"
THRESHOLD = 0.5
MIN_WORDS = 3


class HTMLTextExtractor(HTMLParser):
    BLOCK_TAGS = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "blockquote"}

    def __init__(self):
        super().__init__()
        self.parts = []
        self.skip = False

    def handle_starttag(self, tag, attrs):
        t = tag.lower()
        if t in ("script", "style"):
            self.skip = True
        elif t == "br":
            self.parts.append("\n")

    def handle_endtag(self, tag):
        t = tag.lower()
        if t in ("script", "style"):
            self.skip = False
        elif t in self.BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)

    def get_text(self):
        lines = [re.sub(r"[ \t]+", " ", line).strip() for line in "".join(self.parts).splitlines()]
        return "\n".join(line for line in lines if line)


def html_to_text(raw_html):
    parser = HTMLTextExtractor()
    parser.feed(raw_html)
    return parser.get_text()


def decode_header_value(value):
    if not value:
        return ""
    try:
        return str(make_header(decode_header(value)))
    except Exception:
        return str(value)


def read_eml(file_path):
    with open(file_path, "rb") as f:
        msg = BytesParser(policy=policy.default).parse(f)

    subject = decode_header_value(msg.get("Subject", ""))
    sender = decode_header_value(msg.get("From", ""))

    plain_parts = []
    html_parts = []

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


def count_words(text):
    return len(re.findall(r"[А-Яа-яЁёA-Za-z]+(?:-[А-Яа-яЁёA-Za-z]+)*", text))


def is_signature_block(text):
    low = text.lower()
    has_signoff = any(w in low for w in ("с уважением", "best regards", "kind regards", "sincerely"))
    has_contacts = any(
        re.search(p, low)
        for p in (r"тел\.", r"\+7\s*\(?\d{3}\)?", r"@", r"ооо\s+«", r"руководитель\s+отдела")
    )
    return has_signoff and has_contacts


def get_sentence_spans(text):
    spans = []
    for item in sentenize(text):
        start = item.start
        stop = getattr(item, "stop", getattr(item, "end", start + len(item.text)))
        seg = text[start:stop]
        stripped = seg.strip()
        if not stripped:
            continue
        lead = len(seg) - len(seg.lstrip())
        trail = len(seg) - len(seg.rstrip())

        is_marker_only = bool(re.fullmatch(r"\d+[.)]", stripped))
        analyzable = (
            not is_marker_only
            and count_words(stripped) >= MIN_WORDS
            and not is_signature_block(stripped)
        )
        spans.append({
            "text": stripped,
            "start": start + lead,
            "end": stop - trail,
            "analyzable": analyzable,
        })
    return spans


def prob_to_color(prob):
    p = float(np.clip(prob, 0.0, 1.0))
    if p <= 0.5:
        hue = 130.0 - (p / 0.5) * (130.0 - 48.0)
    else:
        hue = 48.0 - ((p - 0.5) / 0.5) * 48.0
    return f"hsla({hue:.0f}, 85%, 55%, 0.35)"


def build_html_report(item, threshold, out_path):
    body = item["body"]
    spans = item["spans"]

    chunks = []
    pos = 0
    for s in spans:
        if s["start"] > pos:
            chunks.append(html.escape(body[pos:s["start"]]))
        txt = html.escape(body[s["start"]:s["end"]])
        if s.get("analyzable") and "prob" in s:
            pct = s["prob"] * 100
            color = prob_to_color(s["prob"])
            chunks.append(
                f'<mark style="background:{color}; padding:1px 4px; border-radius:4px;" '
                f'title="{pct:.1f}% AI">{txt} <b>[{pct:.0f}%]</b></mark>'
            )
        else:
            chunks.append(txt)
        pos = s["end"]
    if pos < len(body):
        chunks.append(html.escape(body[pos:]))

    highlighted_text = "".join(chunks)

    page = f"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<title>{html.escape(item['file'])}</title>
<style>
  body {{ font-family: Arial, sans-serif; max-width: 900px; margin: 24px auto; padding: 0 16px; line-height: 1.6; }}
  .box {{ border: 1px solid #ddd; border-radius: 8px; padding: 16px; margin-bottom: 16px; }}
  .formula {{ color: #555; font-size: 13px; }}
  .text-box {{ white-space: pre-wrap; background: #fafafa; padding: 16px; border-radius: 8px; border: 1px solid #eee; }}
</style>
</head>
<body>
  <div class="box">
    <h2>{html.escape(item['subject'] or '(Без темы)')}</h2>
    <p><b>Файл:</b> {html.escape(item['file'])} | <b>Отправитель:</b> {html.escape(item['sender'])}</p>
    <p><b>Итог:</b> {item['prediction']} (порог {threshold*100:.0f}%, от &ge; {MIN_WORDS} слов)</p>
    <p>
      <b>Взвешенная AI:</b> {item['ai_probability']*100:.2f}%
      <span class="formula">— сумма (вероятность предложения × длина в символах) / общая длина предложений</span>
    </p>
    <p>
      <b>Средняя AI:</b> {item['mean_ai_probability']*100:.2f}%
      <span class="formula">— сумма вероятностей всех предложений / количество предложений</span>
    </p>
    <p>
      <b>Доля AI-предложений:</b> {item['ai_sentence_ratio']*100:.1f}%
      <span class="formula">— предложения с вероятностью ≥ {threshold*100:.0f}% / всего предложений</span>
    </p>
  </div>

  <div class="text-box">{highlighted_text}</div>
</body>
</html>
"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(page)


def main():
    model = joblib.load(MODEL_PATH)

    if os.path.isfile(INPUT_PATH):
        files = [INPUT_PATH]
    elif os.path.isdir(INPUT_PATH):
        files = sorted(
            os.path.join(INPUT_PATH, name)
            for name in os.listdir(INPUT_PATH)
            if name.lower().endswith(".eml") and os.path.isfile(os.path.join(INPUT_PATH, name))
        )
    else:
        raise FileNotFoundError(f"Не найдено: {INPUT_PATH}")

    os.makedirs(REPORTS_DIR, exist_ok=True)

    email_rows = []
    sentence_rows = []

    for path in files:
        eml = read_eml(path)
        if not eml["body"]:
            print(f"[SKIP] Пустое письмо: {path}")
            continue

        spans = get_sentence_spans(eml["body"])
        target_spans = [s for s in spans if s["analyzable"]]
        if not target_spans:
            print(f"[SKIP] Нет предложений >= {MIN_WORDS} слов: {path}")
            continue

        texts = [s["text"] for s in target_spans]
        probs = model.predict_proba(texts)[:, 1]
        lengths = np.array([len(t) for t in texts], dtype=float)

        for s, p in zip(target_spans, probs):
            p_val = float(p)
            pred = "AI" if p_val >= THRESHOLD else "Human"
            s["prob"] = p_val
            sentence_rows.append({
                "file": os.path.basename(path),
                "subject": eml["subject"],
                "sentence": s["text"],
                "ai_probability": round(p_val, 4),
                "prediction": pred,
            })

        weighted = float(np.average(probs, weights=lengths))
        mean_p = float(np.mean(probs))
        median_p = float(np.median(probs))
        ratio = float(np.mean(probs >= THRESHOLD))
        overall_pred = "AI" if weighted >= THRESHOLD else "Human"

        fname = os.path.basename(path)
        stem = re.sub(r"[^\w\-]+", "_", os.path.splitext(fname)[0], flags=re.UNICODE).strip("_") or "email"
        report_file = os.path.join(REPORTS_DIR, f"{stem}_report.html")

        item = {
            "file": fname,
            "subject": eml["subject"],
            "sender": eml["sender"],
            "body": eml["body"],
            "spans": spans,
            "ai_probability": round(weighted, 4),
            "mean_ai_probability": round(mean_p, 4),
            "median_ai_probability": round(median_p, 4),
            "ai_sentence_ratio": round(ratio, 4),
            "sentence_count": len(texts),
            "char_count": len(eml["body"]),
            "prediction": overall_pred,
        }
        build_html_report(item, THRESHOLD, report_file)

        email_rows.append({
            "file": fname,
            "report_file": report_file,
            "sender": eml["sender"],
            "subject": eml["subject"],
            "ai_probability": item["ai_probability"],
            "mean_ai_probability": item["mean_ai_probability"],
            "median_ai_probability": item["median_ai_probability"],
            "ai_sentence_ratio": item["ai_sentence_ratio"],
            "sentence_count": item["sentence_count"],
            "char_count": item["char_count"],
            "prediction": overall_pred,
            "body": eml["body"],
        })
        print(f"{fname}: {overall_pred} ({weighted:.1%}) -> {report_file}")

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "file", "report_file", "sender", "subject",
                "ai_probability", "mean_ai_probability", "median_ai_probability",
                "ai_sentence_ratio", "sentence_count", "char_count", "prediction", "body",
            ],
        )
        writer.writeheader()
        writer.writerows(email_rows)

    with open(SENTENCES_CSV, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["file", "subject", "sentence", "ai_probability", "prediction"],
        )
        writer.writeheader()
        writer.writerows(sentence_rows)


if __name__ == "__main__":
    main()