import base64
import json
import os
import sys
from email.errors import MessageError
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from jinja2 import Environment, PackageLoader

from analyze_email import THRESHOLD, prob_to_color
from dwmail.pipeline import MAX_BYTES, analyze_email, parse_eml_bytes

app = FastAPI(title="DW-1 · Анализ EML")
template = Environment(loader=PackageLoader("dwmail"), autoescape=True).get_template("report.html")
examples = Path(__file__).parent / "examples"
if not (examples / "01-exhibition.eml").is_file():
    examples = Path(sys.prefix) / "share" / "dwmail" / "examples"


def render_page(report=None, previews=None, error=None):
    download = ""
    if report:
        raw = json.dumps(report, ensure_ascii=False, indent=2).encode("utf-8")
        download = base64.b64encode(raw).decode("ascii")
    return template.render(r=report, previews=previews, error=error, download=download, color=prob_to_color)


def process(file, previews=None):
    if not file.filename or not file.filename.lower().endswith(".eml"):
        raise HTTPException(400, "Выберите файл с расширением .eml.")
    raw = file.file.read(MAX_BYTES + 1)
    try:
        return analyze_email(raw, file.filename, previews, float(os.getenv("DW_THRESHOLD", THRESHOLD)))
    except (ValueError, MessageError, RecursionError, UnicodeError, IndexError) as exc:
        raise HTTPException(400, "Не удалось разобрать EML. Проверьте формат и размер файла.") from exc


@app.get("/", response_class=HTMLResponse)
def index():
    return render_page()


@app.get("/demo", response_class=HTMLResponse)
def demo():
    path = examples / "01-exhibition.eml"
    previews = {}
    report = analyze_email(path.read_bytes(), path.name, previews, float(os.getenv("DW_THRESHOLD", THRESHOLD)))
    return render_page(report, previews)


@app.post("/analyze", response_class=HTMLResponse)
def analyze(file: UploadFile = File(...)):
    previews = {}
    try:
        report = process(file, previews)
    except HTTPException as error:
        return HTMLResponse(render_page(error=error.detail), status_code=error.status_code)
    return render_page(report, previews)


@app.post("/api/analyze")
def analyze_json(file: UploadFile = File(...)):
    return process(file)
