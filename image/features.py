"""Общие признаки для обучения и анализа. Масштаб соответствует CIFAKE."""
import numpy as np
from PIL import Image

NAMES = {
    "contrast": "контраст",
    "color": "разнообразие оттенков",
    "saturation": "насыщенность цветов",
    "gradient": "средний перепад яркости",
    "flat": "доля гладких участков",
    "edges": "доля резких границ",
    "residual": "отклонение от соседних пикселей",
    "texture": "доля точек, которые ярче или темнее всех соседних",
    "frequency": "доля мелких деталей",
    "diagonal": "доля мелких деталей по диагонали",
    "chroma": "перепады цветности",
    "quiet_detail": "уровень детализации гладких участков",
    "busy_detail": "уровень детализации границ",
    "diagonal_change": "перепад яркости по диагоналям",
    "fine_color": "изменение цвета между соседними рядами пикселей",
    "clipped": "доля очень светлых и тёмных пикселей",
}

freq = np.fft.fftfreq(32)
HIGH = np.hypot(freq[:, None], freq) >= 0.3
DIAGONAL = (abs(freq[:, None]) >= 0.2) & (abs(freq) >= 0.2)


def extract_image_features(image: Image.Image) -> np.ndarray:
    small = image.resize((32, 32), Image.Resampling.LANCZOS)
    rgb = np.asarray(small, dtype=float)
    gray = np.asarray(small.convert("L"), dtype=float)
    center = gray[1:-1, 1:-1]
    neighbors = np.stack([gray[1:-1, :-2], gray[1:-1, 2:], gray[:-2, 1:-1], gray[2:, 1:-1]])
    gradient = np.abs(neighbors - center)
    extrema = (center > neighbors.max(axis=0)) | (center < neighbors.min(axis=0))
    power = np.abs(np.fft.fft2(gray - gray.mean())) ** 2
    total = max(power.sum(), 1e-10)
    chroma = rgb - gray[:, :, None]
    residual = np.abs(center - neighbors.mean(axis=0))
    smooth = gradient.mean(axis=0) < 10
    cross = np.diff(np.diff(gray, axis=0), axis=1)
    return np.array([
        gray.std(), chroma.std(), np.ptp(rgb, axis=2).mean(),
        gradient.mean(), (gradient < 3).mean(), (gradient > 40).mean(),
        residual.mean(), extrema.mean(),
        power[HIGH].sum() / total, power[DIAGONAL].sum() / total,
        np.abs(np.diff(chroma, axis=1)).mean(),
        residual[smooth].sum() / max(1, smooth.sum()),
        residual[~smooth].sum() / max(1, (~smooth).sum()),
        np.abs(cross).mean(), np.abs(np.diff(chroma, axis=0)).mean(),
        ((gray <= 5) | (gray >= 250)).mean(),
    ])
