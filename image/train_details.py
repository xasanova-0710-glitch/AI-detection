"""Обучение модели для изображений от 128 пикселей по короткой стороне."""
import argparse
import hashlib
import io
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from sklearn.ensemble import GradientBoostingClassifier

from .benchmark import ntire, defactify
from .details import PATCH, details, score
from .image import MAX_PIXELS
from .train import SEED, evaluate, save_model

DATA = {"NTIRE": ntire, "Defactify": defactify}


def extract(sample):
    _, label, _, _, payload = sample
    with Image.open(io.BytesIO(payload)) as source:
        if min(source.size) < PATCH or source.width * source.height > MAX_PIXELS:
            return None
        image = ImageOps.exif_transpose(source).convert("RGB")
        digest = hashlib.sha256(payload).hexdigest()
        return digest, label, details(image)


def prepare(directory, name, split):
    cache = directory / f"{name}-{split}-features.json"
    if not cache.exists():
        with ProcessPoolExecutor(max_workers=4) as pool:
            rows = [r for r in pool.map(extract, DATA[name](directory, split), chunksize=8) if r]
        cache.write_text(json.dumps(rows), encoding="utf-8")
    rows = json.loads(cache.read_text(encoding="utf-8"))
    print(name, split, len(rows), flush=True)
    return rows


def training_data(directory):
    # Исключаем точные дубликаты с контролем, затем внутри обучения и валидации.
    seen = {hashlib.sha256(payload).hexdigest() for reader in DATA.values()
            for block in ("test", "extra") for *_, payload in reader(directory, block)}
    for split in ("validation", "train"):
        for name in DATA:
            rows = []
            for digest, label, values in prepare(directory, name, split):
                if digest not in seen:
                    seen.add(digest)
                    rows.append((label, values))
            yield name, rows


def export(clf, names):
    trees = []
    for estimator in clf.estimators_[:, 0]:
        tree = estimator.tree_
        trees.append([[int(tree.feature[i]), float(tree.threshold[i]),
                       int(tree.children_left[i]), int(tree.children_right[i]),
                       clf.learning_rate * float(tree.value[i, 0, 0])]
                      for i in range(tree.node_count)])
    prior = clf.init_.class_prior_
    return dict(features=names, bias=float(np.log(prior[1]/prior[0])), trees=trees)


def threshold_for(validation):
    # Один порог для писем из неизвестного источника. Ограничение относится
    # к общей валидации, а не к каждой отдельной группе фотографий.
    real = np.concatenate([scores[labels == 0] for labels, scores in validation.values()])
    boundary = np.sort(real)[::-1][int(.15 * len(real))]
    return float(np.nextafter(boundary, 1.))


def fit(directory):
    batches = iter(training_data(directory))
    validation = dict(next(batches) for _ in DATA)
    train = dict(batches)
    names = list(next(iter(train.values()))[0][1])
    x, y, weights = [], [], []
    counts = {}
    for name, rows in train.items():
        counts[name] = np.bincount([label for label, _ in rows]).tolist()
        for label, features in rows:
            if list(features) != names:
                raise ValueError("Разные версии признаков")
            x.append(list(features.values()))
            y.append(label)
            # Одинаковый суммарный вес у каждого класса в каждом источнике.
            weights.append(1 / counts[name][label])
    candidates = []
    for depth, fraction in [(4, .35), (5, .25)]:
        clf = GradientBoostingClassifier(n_estimators=180, learning_rate=.065, max_depth=depth,
                                         min_samples_leaf=12, max_features=fraction, random_state=SEED)
        clf.fit(x, y, sample_weight=weights)
        checks = {}
        for name, rows in validation.items():
            proba = clf.predict_proba([list(features.values()) for _, features in rows])[:, 1]
            checks[name] = (np.array([label for label, _ in rows]), proba)
        threshold = threshold_for(checks)
        avg = np.mean([evaluate(yval, p, threshold)["f1"] for yval, p in checks.values()])
        candidates.append((avg, clf))
        print("Глубина", depth, "средний F1 на валидации", avg, flush=True)
    clf = max(candidates, key=lambda pair: pair[0])[1]
    params = export(clf, names)
    params["depth"] = clf.max_depth
    params["training_counts"] = counts
    print("Обучение", counts, flush=True)
    checks = {}
    for name, rows in validation.items():
        scores = np.array([score(features, params)[0] for _, features in rows])
        reference = clf.predict_proba([list(features.values()) for _, features in rows])[:, 1]
        np.testing.assert_allclose(scores, reference, rtol=1e-10)
        checks[name] = (np.array([label for label, _ in rows]), scores)
    params["threshold"] = threshold_for(checks)
    print("Порог", params["threshold"])
    params["validation"] = {name: evaluate(labels, scores, params["threshold"])
                            for name, (labels, scores) in checks.items()}
    print(params["validation"])
    return params


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--install", action="store_true", help="Добавить модель в image/model.json")
    args = parser.parse_args()
    args.directory.mkdir(exist_ok=True, parents=True)
    params = fit(args.directory)
    (args.directory / "details.json").write_text(json.dumps(params), encoding="utf-8")
    if args.install:
        path = Path(__file__).with_name("model.json")
        artifact = json.loads(path.read_text(encoding="utf-8"))
        artifact["details"] = params
        save_model(path, artifact)
