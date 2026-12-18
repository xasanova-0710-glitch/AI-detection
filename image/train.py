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
from sklearn.metrics import precision_recall_curve, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from .features import NAMES, extract_image_features

SEED = 42
SIZES = {"train": 6000, "validation": 1500, "test": 2000}


def samples(archive):
    rng = random.Random(SEED)
    seen = set()
    for split, count in SIZES.items():
        rows, labels = [], []
        for label, category in enumerate(("REAL", "FAKE")):
            prefix = "test" if split == "test" else "train"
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


def train(path):
    with ZipFile(path) as archive:
        (x, y), (val, vlabels), (test, labels) = samples(archive)
    scaler = StandardScaler().fit(x)
    model = LogisticRegression(max_iter=500, random_state=SEED).fit(scaler.transform(x), y)
    validation = model.predict_proba(scaler.transform(val))[:, 1]
    precision, recall, thresholds = precision_recall_curve(vlabels, validation)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    threshold = float(thresholds[np.argmax(f1[:-1])])
    scores = model.predict_proba(scaler.transform(test))[:, 1]
    predicted = scores >= threshold
    metrics = {
        "roc_auc": roc_auc_score(labels, scores), "precision": precision_score(labels, predicted),
        "recall": recall_score(labels, predicted), "f1": f1_score(labels, predicted),
        "fpr": float(predicted[labels == 0].mean()),
    }
    artifact = {
        "dataset": "birdy654/cifake-real-and-ai-generated-synthetic-images",
        "seed": SEED, "train_ids": [3000, 3759], "per_class": SIZES, "features": list(NAMES),
        "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
        "weights": model.coef_[0].tolist(), "intercept": float(model.intercept_[0]),
        "threshold": threshold, "test_metrics": metrics,
    }
    print(metrics)
    Path(__file__).with_name("model.json").write_text(json.dumps(artifact, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    train(parser.parse_args().archive)
