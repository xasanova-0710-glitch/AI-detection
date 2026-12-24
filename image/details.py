"""Признаки крупных фотографий. Используются только пиксели RGB."""
import math

import numpy as np
from PIL import Image

from .features import NAMES, extract_image_features

PATCH = 128
GROUPS = {
    "edges": "резкость границ",
    "noise": "мелкие перепады яркости",
    "pattern": "повторяющиеся детали",
    "color": "изменения цвета соседних пикселей",
    "light": "распределение света и тени",
    "texture": "текстура на разных масштабах",
}


def _texture(rgb, prefix, out):
    # Первый индекс — номер фрагмента, следующие два — строки и столбцы.
    r, g, b = np.moveaxis(rgb, -1, 0)
    y = np.round(.299 * r + .587 * g + .114 * b)
    dx, dy = np.diff(y, axis=2), np.diff(y, axis=1)
    grad = np.abs(dx[:, :-1]) + np.abs(dy[:, :, :-1])
    center = y[:, 1:-1, 1:-1]
    h = np.diff(dx, axis=2)[:, 1:-1]
    v = np.diff(dy, axis=1)[:, :, 1:-1]
    residual = h + v
    mag = np.abs(residual)
    change = np.abs(np.diff(dx, axis=1))
    for group, value in {
        "light.mean": y.mean(), "light.spread": y.std(),
        "light.white": (y >= 248).mean(), "light.black": (y <= 7).mean(),
        "edges.mean": grad.mean(), "edges.spread": grad.std(),
        "edges.sharp": (grad > 40).mean(), "edges.flat": (grad < 2).mean(),
        "edges.direction": np.abs(np.abs(h)-np.abs(v)).mean() / (mag.mean()+.01),
        "noise.mean": mag.mean(), "noise.spread": mag.std(),
        "noise.low": (mag < 2).mean(), "noise.none": (mag == 0).mean(),
        "noise.relative": mag.mean() / (grad.mean()+.01),
        "noise.cross": change.mean() / (mag.mean()+.01),
        "noise.bright": (mag * center).mean() / ((mag.mean()+.01)*(center.mean()+.01)),
        "texture.cross": (change == 0).mean(),
        "texture.range": mag.mean(axis=(1, 2)).std() / (mag.mean()+.01),
    }.items():
        out[group + prefix] = float(value)

    for key, channel in [("rg", r-g), ("bg", b-g)]:
        d = np.abs(np.diff(channel, axis=2))
        out["color." + key + prefix] = float(d.mean() / (grad.mean()+.01))
        out["color.flat_" + key + prefix] = float((d == 0).mean())
        out["color.strong_" + key + prefix] = float((d > 5).mean())
        out["color.spread_" + key + prefix] = float(channel.std())

    # Периодичность в разных направлениях и на разных расстояниях.
    noise = np.clip(residual, -10, 10)
    energy = np.mean(noise**2) + .001
    for k in (1, 2, 3, 4, 8, 16):
        x_corr = (noise[:, :, k:] * noise[:, :, :-k]).mean()
        y_corr = (noise[:, k:] * noise[:, :-k]).mean()
        out[f"pattern.axis{k}" + prefix] = float((x_corr + y_corr) / (2 * energy))
        out[f"pattern.diag{k}" + prefix] = float(
            (noise[:, k:, k:] * noise[:, :-k, :-k]).mean() / energy)
    for k in (2, 4, 8, 16):
        profile = change[:, :112, :112].reshape(len(y), 112//k, k, 112//k, k).mean(axis=(0, 1, 3))
        out[f"pattern.grid{k}" + prefix] = float(profile.std() / (profile.mean()+.01))
    spectrum = np.abs(np.fft.fft2(noise, s=(128, 128), axes=(-2, -1))).mean(axis=0)
    for k in (8, 16, 32, 64):
        out[f"pattern.peak{k}" + prefix] = float(
            (spectrum[k, 0] + spectrum[0, k] + spectrum[k, k]) /
            (spectrum[k-2:k+3, :3].mean()+spectrum[:3, k-2:k+3].mean()+
             spectrum[k-2:k+3, k-2:k+3].mean()+.01))


def details(image):
    values = {"texture." + name: float(v) for name, v in zip(NAMES, extract_image_features(image))}
    small = image.resize((PATCH, PATCH), Image.Resampling.LANCZOS)
    _texture(np.asarray(small, dtype=np.float32)[None], ".small", values)
    patches = []
    for a in (.25, .75):
        for b in (.25, .75):
            x = int((image.width-PATCH)*a) // 8 * 8
            y = int((image.height-PATCH)*b) // 8 * 8
            patches.append(np.asarray(image.crop((x, y, x+PATCH, y+PATCH))))
    _texture(np.asarray(patches, dtype=np.float32), ".native", values)
    return values


def score(values, params):
    """Деревья хранятся в JSON. Вклад признака — изменение оценки при переходе к потомку."""
    if list(values) != params["features"]:
        raise ValueError("Набор признаков крупного изображения изменился")
    vector = np.array(list(values.values()), dtype=np.float32)
    contributions = dict.fromkeys(GROUPS, 0.)
    total = params["bias"]
    for tree in params["trees"]:
        node = 0
        while tree[node][0] >= 0:
            i, cut, left, right, parent = tree[node]
            # Как в sklearn, сравниваем float32-признак с порогом двойной точности.
            node = left if float(vector[i]) <= cut else right
            group = params["features"][i].split(".")[0]
            contributions[group] += tree[node][4] - parent
        total += tree[node][4]
    return 1 / (1 + math.exp(-total)), contributions
