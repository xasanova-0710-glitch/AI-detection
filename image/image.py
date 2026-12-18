"""Извлечение и оценка изображений письма без записи вложений на диск."""
import base64
import hashlib
import io
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .features import NAMES, extract_image_features
from .qr import decode_qr

MAX_IMAGES = 24
MAX_PIXELS = 12_000_000


@lru_cache(maxsize=1)
def model():
    data = json.loads(Path(__file__).with_name("model.json").read_text(encoding="utf-8"))
    if data["features"] != list(NAMES):
        raise ValueError("Версия признаков и модели различается")
    return data


def predict(image):
    params = model()
    values = extract_image_features(image)
    contributions = (values - params["mean"]) / params["scale"] * params["weights"]
    logit = float(contributions.sum() + params["intercept"])
    probability = 1 / (1 + math.exp(-max(-700, min(700, logit))))
    strongest = np.argsort(-np.abs(contributions))[:3]
    reasons = []
    for index in strongest:
        name = list(NAMES.values())[index]
        direction = "повышает" if contributions[index] > 0 else "снижает"
        reasons.append(f"{name[0].upper()}{name[1:]} ({values[index]:.3f}) {direction} оценку ИИ")
    return {
        "probability": probability, "threshold": params["threshold"],
        "features": dict(zip(NAMES, values.tolist())),
        "explanation": ". ".join(reasons) + ".",
    }


def is_graphic(image, has_qr):
    if image.getcolors(16) is not None:
        return True
    if has_qr:
        gray = np.asarray(image.convert("L"))
        return np.mean((gray < 11) | (gray > 244)) > 0.9
    return False


def analyze_image(payload: bytes, previews=None) -> dict:
    with Image.open(io.BytesIO(payload), formats=("JPEG", "PNG", "GIF", "WEBP", "BMP", "TIFF")) as source:
        if source.width * source.height > MAX_PIXELS:
            raise ValueError("Слишком большое изображение")
        image = ImageOps.exif_transpose(source)
        if image.has_transparency_data:
            rgba = image.convert("RGBA")
            image = Image.new("RGB", rgba.size, "white")
            image.paste(rgba, mask=rgba.getchannel("A"))
        else:
            image = image.convert("RGB")
        result = {"format": source.format, "width": image.width, "height": image.height,
                  "sha256": hashlib.sha256(payload).hexdigest(), "qr": decode_qr(image)}
    if previews is not None:
        thumb = image.copy()
        thumb.thumbnail((240, 160))
        buffer = io.BytesIO()
        thumb.save(buffer, format="PNG")
        previews[result["sha256"]] = base64.b64encode(buffer.getvalue()).decode("ascii")

    if min(image.size) < 32:
        result.update(probability=None, explanation="Меньше 32 пикселей по одной стороне. Оценка пропущена.")
    elif is_graphic(image, result["qr"]):
        result.update(probability=None, explanation="Графика с малым числом оттенков вне области обучения модели.")
    else:
        result.update(predict(image))
    return result


def analyze_images(images, previews=None) -> dict:
    """Принимает последовательность DocumentImage из HTML-модуля."""
    results = []
    for index, source in enumerate(images[:MAX_IMAGES], 1):
        item = {"filename": source.filename or f"image-{index}",
                "source": source.disposition, "content_id": source.content_id}
        try:
            item.update(analyze_image(source.data, previews))
        except (ValueError, OSError, SyntaxError, RuntimeError, Image.DecompressionBombError):
            item.update(probability=None, qr=[], error="Файл повреждён, слишком велик или формат не поддерживается.")
        results.append(item)
    return {"images": results, "skipped_images": len(images) - len(results)}
