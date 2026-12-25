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

from .details import GROUPS, PATCH, details, score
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
    if min(image.size) >= PATCH and "details" in params:
        params = params["details"]
        features = details(image)
        probability, groups = score(features, params)
        contributions = np.array(list(groups.values()))
        names = list(GROUPS.values())
        method = "details"
        intro = ("Модель NTIRE и Defactify проверила всю картинку и четыре фрагмента "
                 "в исходном разрешении.")
    else:
        values = extract_image_features(image)
        features = dict(zip(NAMES, values.tolist()))
        contributions = (values - params["mean"]) / params["scale"] * params["weights"]
        logit = float(contributions.sum() + params["intercept"])
        probability = 1 / (1 + math.exp(-max(-700, min(700, logit))))
        names = list(NAMES.values())
        method = "cifake"
        intro = "Модель CIFAKE проверила уменьшенную копию 32 × 32."
    strongest = np.argsort(-np.abs(contributions))[:3]
    above = probability >= params["threshold"]
    decision = ("Порог достигнут. Модель нашла признаки генерации ИИ." if above else
                "Оценка ниже порога. Признаков генерации ИИ недостаточно.")
    reasons = [f"{decision} {intro} По одной оценке нельзя установить происхождение картинки."]
    for sign, effect in [(1, "В пользу генерации ИИ"), (-1, "В пользу обычного фото")]:
        group = [names[i] for i in strongest if sign * contributions[i] > 0]
        if group:
            reasons.append(f"{effect} — {', '.join(group)}.")
    return {
        "probability": probability, "threshold": params["threshold"],
        "features": features, "model": method,
        "explanation": " ".join(reasons),
    }


def generator_markers(source):
    """Метки программ редактируемы. Содержимое промптов в отчёт не копируем."""
    fields = [str(source.info.get(key, ""))[:2048] for key in ("Software", "Comment", "Description")]
    try:
        fields.append(str(source.getexif().get(305, ""))[:2048])
    except (OSError, ValueError, SyntaxError):
        pass
    names = ("Stable Diffusion", "Midjourney", "DALL-E", "ComfyUI", "InvokeAI", "Adobe Firefly")
    values = " ".join(fields).casefold()
    return [name for name in names if name.casefold() in values]


def describe_image(image, result):
    """Отдельная проверка применимости фотомодели к графике из писем."""
    short, long = sorted(image.size)
    colors = image.getcolors(256)
    result["palette_size"] = len(colors) if colors else None
    if long == 1:
        return "Пиксель 1 × 1. Может использоваться для разметки или учёта открытий."
    if short < 32:
        return "Мелкая графика. Короткая сторона меньше 32 пикселей."
    if colors and len(colors) <= 16:
        return "QR-код на однотонном фоне." if result["qr"] else "Графика с ограниченной палитрой."
    histogram = image.convert("L").histogram()
    pixels = image.width * image.height
    dark, light = sum(histogram[:16]), sum(histogram[240:])
    if result["qr"] and (dark + light) / pixels > 0.9:
        return "Контрастная графика с QR-кодом."

    # These are review rules for email graphics, separate from the CIFAKE threshold.
    if long >= 3 * short:
        result["review"] = "Вытянутая форма, характерная для баннера."
    elif colors:
        result["review"] = "Ограниченная палитра, возможен логотип или значок."
    elif long > 64 and max(dark, light) / pixels >= 0.25:
        result["review"] = "После уменьшения картинки с большой светлой или тёмной областью оценка ненадёжна."
    return None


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
                  "sha256": hashlib.sha256(payload).hexdigest(), "qr": decode_qr(image),
                  "generator_markers": generator_markers(source)}
    if previews is not None:
        thumb = image.copy()
        thumb.thumbnail((240, 160))
        buffer = io.BytesIO()
        thumb.save(buffer, format="PNG")
        previews[result["sha256"]] = base64.b64encode(buffer.getvalue()).decode("ascii")

    reason = describe_image(image, result)
    if reason:
        result.update(probability=None, explanation=reason + " Для такой графики оценка ненадёжна. "
                      "Приложение не учитывает её в индексе письма.")
    else:
        result.update(predict(image))
    if result["qr"]:
        result["explanation"] += (" QR-код прочитан на этом компьютере. Приложение не открывает "
                                  "ссылки и не проверяет безопасность сайта.")
    result["included_in_index"] = result["probability"] is not None and "review" not in result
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
            item.update(probability=None, qr=[], included_in_index=False,
                        error="Файл повреждён, слишком велик или формат не поддерживается.")
        results.append(item)
    return {"images": results, "skipped_images": len(images) - len(results)}
