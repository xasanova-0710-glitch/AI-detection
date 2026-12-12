"""Export email text, images and a separate HTML AI assessment."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__:
    from .model import HTMLClassifier
    from .preprocessing import configure_console, is_url, load_document
else:
    from model import HTMLClassifier
    from preprocessing import configure_console, is_url, load_document


IMAGE_EXTENSIONS = {
    "image/avif": ".avif",
    "image/bmp": ".bmp",
    "image/gif": ".gif",
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/svg+xml": ".svg",
    "image/tiff": ".tiff",
    "image/vnd.microsoft.icon": ".ico",
    "image/webp": ".webp",
    "image/x-icon": ".ico",
}


def export_images(document, directory):
    """Write image files and publish the current manifest once all are ready."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    images = []
    with TemporaryDirectory(dir=directory) as temporary:
        staging = Path(temporary)
        for image in document.images:
            extension = IMAGE_EXTENSIONS.get(image.mime_type, ".bin")
            name = hashlib.sha256(image.data).hexdigest() + extension
            staged_image = staging / name
            staged_image.write_bytes(image.data)
            staged_image.replace(directory / name)
            images.append({
                "file": name,
                "mime_type": image.mime_type,
                "disposition": image.disposition,
                "original_filename": image.filename,
                "content_id": image.content_id,
            })
        manifest = {"document_id": document.id, "images": images}
        index = staging / "manifest.json"
        index.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        index.replace(directory / "manifest.json")
    return manifest


def analyze_document(document, classifier=None):
    if document.record is None:
        return document.text, {
            "id": document.id, "status": "no_html",
            "is_ai": None, "ai_probability": None, "threshold": None,
        }
    if classifier is None:
        raise ValueError("HTML assessment requires a trained model")
    prediction = classifier.predict(document.record)
    return document.text, {
        "id": document.id, "status": "ok",
        "is_ai": bool(prediction["html_ai_label"]),
        "ai_probability": prediction["html_ai_probability"],
        "threshold": classifier.artifact["threshold"],
    }


def run(source, output, *, model="model", text_output=None, device="auto", timeout=30):
    source, output, model = str(source), Path(output), Path(model)
    text_output = Path(text_output) if text_output else output.with_suffix(".txt")
    images_dir = output.with_suffix(".images")
    if output.suffix.lower() != ".json" or text_output.suffix.lower() != ".txt":
        raise ValueError("Assessment output must be .json and text output must be .txt")
    if not isinstance(timeout, (int, float)) or timeout <= 0:
        raise ValueError("timeout must be positive")
    paths = {output.resolve(), text_output.resolve()}
    model_root = model.resolve() if model.suffix.lower() != ".json" else model.resolve().parent
    if len(paths) != 2 or any(path.is_relative_to(model_root) for path in paths):
        raise ValueError("Outputs must differ and must not overwrite model files")
    input_path = None if is_url(source) else Path(source).resolve()
    if input_path in paths:
        raise ValueError("Output must differ from the input")
    document = load_document(source, timeout)
    has_image_export = bool(document.images) or (images_dir / "manifest.json").is_file()
    if has_image_export:
        directory = images_dir.resolve()
        if (directory.is_relative_to(model_root) or model_root.is_relative_to(directory)
                or any(path.is_relative_to(directory) for path in paths)
                or input_path is not None and input_path.is_relative_to(directory)):
            raise ValueError("Image export directory must differ from the input, model and other outputs")
    classifier = HTMLClassifier.load(model, device) if document.record is not None else None
    text, assessment = analyze_document(document, classifier)
    if has_image_export:
        export_images(document, images_dir)
    output.parent.mkdir(parents=True, exist_ok=True)
    text_output.parent.mkdir(parents=True, exist_ok=True)
    text_output.write_text(text, encoding="utf-8")
    output.write_text(json.dumps(assessment, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Текст: {text_output}")
    if has_image_export:
        print(f"Изображения: {images_dir / 'manifest.json'} ({len(document.images)})")
    print(f"Оценка HTML: {output}")
    if assessment["status"] == "ok":
        print(f"P(AI)={assessment['ai_probability']:.3f}; is_ai={assessment['is_ai']}")
    else:
        print("HTML отсутствует: текст сохранён, оценка не выполнялась")
    return assessment


def main(argv=None):
    configure_console()
    parser = argparse.ArgumentParser(description="Извлечение текста и изображений и оценка AI-происхождения HTML")
    parser.add_argument("source", help="EML, HTML или URL")
    parser.add_argument("output", type=Path, help="JSON с оценкой; текст сохраняется рядом в .txt")
    parser.add_argument("--model", type=Path, default=Path("model"), help="Каталог обученной модели")
    parser.add_argument("--text-output", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--timeout", type=int, default=30)
    args = parser.parse_args(argv)
    try:
        run(args.source, args.output, model=args.model, text_output=args.text_output,
            device=args.device, timeout=args.timeout)
        return 0
    except (OSError, ValueError, TypeError, KeyError, LookupError, RuntimeError) as error:
        parser.exit(1, f"Ошибка: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
