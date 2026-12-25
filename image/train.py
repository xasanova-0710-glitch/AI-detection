"""python -m image.train path/to/cifake.zip"""
import argparse
import hashlib
import io
import json
import random
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler

from .features import NAMES, extract_image_features

SEED = 42
SIZES = {"train": 6000, "validation": 1500, "test": 2000, "holdout": 2000}
MAX_VALIDATION_FPR = 0.15


def samples(archive):
    rng = random.Random(SEED)
    seen = set()
    for split, count in SIZES.items():
        rows, labels = [], []
        for label, category in enumerate(("REAL", "FAKE")):
            prefix = "test" if split in ("test", "holdout") else "train"
            paths = sorted(p for p in archive.namelist() if p.startswith(f"{prefix}/{category}/")
                           and p.lower().endswith(".jpg")
                           and (prefix == "test" or "3000" <= p.split("/")[-1] < "3760"))
            rng.shuffle(paths)
            accepted = 0
            for path in paths:
                with Image.open(io.BytesIO(archive.read(path))) as source:
                    image = source.convert("RGB")
                digest = hashlib.sha256(image.tobytes()).digest()
                if digest in seen:
                    continue
                seen.add(digest)
                rows.append(extract_image_features(image))
                labels.append(label)
                accepted += 1
                if accepted == count:
                    break
            if accepted != count:
                raise ValueError(f"Недостаточно данных в {prefix}/{category}")
        print(split, len(rows), flush=True)
        yield np.array(rows), np.array(labels)


def choose_threshold(labels, scores):
    """Максимум F1 при заданном ограничении на ложные срабатывания."""
    fpr, recall, thresholds = roc_curve(labels, scores, drop_intermediate=False)
    positives = np.count_nonzero(labels)
    tp = recall * positives
    fp = fpr * (len(labels) - positives)
    f1 = 2 * tp / (positives + tp + fp)
    allowed = (fpr <= MAX_VALIDATION_FPR) & np.isfinite(thresholds)
    if not allowed.any():
        raise ValueError("Нет порога с допустимой долей ложных срабатываний")
    return float(thresholds[np.argmax(np.where(allowed, f1, -1))])


def evaluate(labels, scores, threshold):
    predicted = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(labels, predicted).ravel().tolist()
    return {
        "roc_auc": roc_auc_score(labels, scores), "precision": precision_score(labels, predicted),
        "recall": recall_score(labels, predicted), "f1": f1_score(labels, predicted),
        "fpr": fp / (tn + fp), "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def save_model(path, artifact):
    """Одна строка на дерево, прочие параметры оставляем читаемыми."""
    data = dict(artifact)
    if "details" in data:
        detail = data["details"] = dict(data["details"])
        trees = detail.pop("trees")
        detail["trees"] = "__TREES__"
        lines = [json.dumps(tree, separators=(",", ":")) for tree in trees]
        text = json.dumps(data, indent=2).replace('"__TREES__"', "[\n      " + ",\n      ".join(lines) + "\n    ]")
    else:
        text = json.dumps(data, indent=2)
    path.write_text(text + "\n", encoding="utf-8")


def train(path):
    with ZipFile(path) as archive:
        batches = samples(archive)
        x, y = next(batches)
        val, vlabels = next(batches)
        scaler = StandardScaler().fit(x)
        model = LogisticRegression(max_iter=500, random_state=SEED).fit(scaler.transform(x), y)
        validation = model.predict_proba(scaler.transform(val))[:, 1]
        threshold = choose_threshold(vlabels, validation)
        results = {"validation_metrics": evaluate(vlabels, validation, threshold)}
        for split in ("test", "holdout"):
            test, labels = next(batches)
            scores = model.predict_proba(scaler.transform(test))[:, 1]
            results[f"{split}_metrics"] = evaluate(labels, scores, threshold)
    artifact = {
        "dataset": "birdy654/cifake-real-and-ai-generated-synthetic-images",
        "seed": SEED, "train_ids": [3000, 3759], "per_class": SIZES, "features": list(NAMES),
        "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
        "weights": model.coef_[0].tolist(), "intercept": float(model.intercept_[0]),
        "threshold": threshold, "max_validation_fpr": MAX_VALIDATION_FPR, **results,
    }
    print(threshold, results)
    path = Path(__file__).with_name("model.json")
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if "details" in existing:
            artifact["details"] = existing["details"]
    save_model(path, artifact)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    train(parser.parse_args().archive)
