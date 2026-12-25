"""Проверка модуля на фиксированных выборках NTIRE и Defactify."""
import argparse
import csv
import hashlib
import io
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from .image import analyze_image, model
from .train import evaluate

BASE = "https://huggingface.co/datasets/"
NTIRE = (BASE + "deepfakesMSU/NTIRE-RobustAIGenDetection-train/resolve/"
         "b85af61d93cd4fd5e558b3ee69f6d93639fce83f/shard_5.zip")
DEF = (BASE + "Rajarshi-Roy-research/Defactify_Image_Dataset/resolve/"
       "1c3b714c9691eb6dd11c2c1e92eab1ac29584fa0/data/test-00000-of-00008.parquet")
SOURCES = ["MS COCO", "SD 2.1", "SDXL", "SD 3", "DALL-E 3", "Midjourney v6"]


class SampleFile(io.RawIOBase):
    """Чтение частей большого файла. Смещения сохраняются для ZIP64 и Parquet."""

    def __init__(self, size, url, cache):
        self.size, self.url, self.cache = size, url, cache
        self.blocks = {}
        self.pos = 0

    def add(self, name, start, end):
        path = self.cache / name
        if not path.exists() or path.stat().st_size != end - start:
            subprocess.run(["curl", "-fsSL", "--retry", "2", "--range", f"{start}-{end-1}",
                            "--max-filesize", str(end-start), self.url, "-o", str(path)], check=True)
        if path.stat().st_size != end - start:
            raise IOError(f"Неполная загрузка {name}")
        self.blocks[start] = path.read_bytes()

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, self.size)[whence] + offset
        return self.pos

    def read(self, n=-1):
        p = self.pos
        end = self.size if n < 0 else min(p + n, self.size)
        for start, data in self.blocks.items():
            if start <= p <= end <= start + len(data):
                self.pos = end
                return data[p-start:end-start]
        raise IOError(f"Нет блока {p}–{end}")


def ntire(cache, split="test"):
    starts, count, prefix = {
        "test": ([0, 9000, 18000, 27000], 100, "ntire"),
        "extra": ([3500, 25000], 150, "ntire-extra"),
        "train": (range(2000, 18000, 2000), 200, "ntire-fit"),
        "validation": ([20000, 22000], 200, "ntire-fit"),
    }[split]
    f = SampleFile(11370161676, NTIRE, cache)
    f.add("ntire-tail.bin", f.size - 4200000, f.size)
    with ZipFile(f) as z:
        labels = csv.DictReader(io.StringIO(z.read("shard_5/labels.csv").decode()))
        lookup = {r["image_name"]: int(r["label"]) for r in labels}
        files = [i for i in z.infolist() if i.filename.endswith(".jpg")]
        for i, k in enumerate(starts, 8 if split == "validation" else 0):
            start = files[k].header_offset if k else 0
            f.add(f"{prefix}-{i}.bin", start, files[k+count].header_offset)
            for entry in files[k:k+count]:
                name = Path(entry.filename).name
                yield name, lookup[name], "", "", z.read(entry)
            del f.blocks[start]


def defactify(cache, split="test"):
    size, head, shards, groups = {
        "test": (318333820, 70387523, 8, 1),
        "extra": (462192453, 67997160, 8, 1),
        "train": (448176166, 198230010, 7, 2),
        "validation": (333255675, 97640841, 2, 1),
    }[split]
    url = DEF.rsplit("/", 1)[0] + f"/{split}-00000-of-{shards:05d}.parquet"
    if split == "extra":
        url = DEF.replace("test-00000-", "test-00001-")
    f = SampleFile(size, url, cache)
    f.add("def.bin" if split == "test" else f"{split}-tail.bin", size - 131072, size)
    f.add("def-head.bin" if split == "test" else f"{split}-head.bin", 0, head)
    group = pq.ParquetFile(f).read_row_groups(list(range(groups)))
    for i, row in enumerate(group.to_pylist()):
        label, source = row["Label_A"], row["Label_B"]
        if label != int(source != 0):
            raise ValueError(f"Метки не согласованы в строке {i}")
        yield i, label, SOURCES[source], row["Caption"], row["Image"]["bytes"]


def check_sample(sample):
    key, label, source, caption, payload = sample
    try:
        image = analyze_image(payload)
    except (ValueError, OSError, SyntaxError, RuntimeError, Image.DecompressionBombError) as exc:
        image = dict(probability=None, included_in_index=False, width=None, height=None,
                     format=None, sha256=hashlib.sha256(payload).hexdigest(), error=str(exc))
    return key, label, source, caption, image


def init_worker(baseline):
    if baseline:
        # Меняем только копию в памяти отдельного процесса проверки.
        model().pop("details", None)


def run(name, samples, cache, output, split, pool):
    rows, captions = [], set()
    for key, label, source, caption, image in pool.map(check_sample, samples(cache, split), chunksize=8):
        if caption:
            captions.add(caption)
        score = image["probability"]
        threshold = image.get("threshold")
        rows.append(dict(id=key, label=label, source=source, score=score,
                         threshold=threshold, model=image.get("model"),
                         prediction=int(score >= threshold) if score is not None else None,
                         included=image["included_in_index"], width=image["width"],
                         height=image["height"], format=image["format"], sha256=image["sha256"],
                         reason=image.get("review") or image.get("error") or
                         (image["explanation"] if score is None else "")))
        if len(rows) % 100 == 0:
            print(name, len(rows), flush=True)
    with (output / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    result = dict(total=len(rows), unique_files=len({r["sha256"] for r in rows}),
                  captions=len(captions), thresholds={r["model"]: r["threshold"] for r in rows if r["model"]})
    for scope in ("scored", "included"):
        subset = [r for r in rows if r["score"] is not None and (scope == "scored" or r["included"])]
        y = np.array([r["label"] for r in subset])
        scores = np.array([r["score"] for r in subset])
        thresholds = np.array([r["threshold"] for r in subset])
        result[scope] = evaluate(y, scores, thresholds) if len(set(y)) == 2 else None
    print(name, result, flush=True)
    (output / (name + ".json")).write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Сохранить блоки данных и результаты здесь")
    parser.add_argument("--output", type=Path, help="Сохранить отчёт отдельно от кэша")
    parser.add_argument("--extra", action="store_true", help="Независимая выборка")
    parser.add_argument("--baseline", action="store_true", help="Только исходная модель CIFAKE")
    args = parser.parse_args()
    cache = args.directory
    output = args.output or cache
    cache.mkdir(exist_ok=True, parents=True)
    output.mkdir(exist_ok=True, parents=True)
    split = "extra" if args.extra else "test"
    with ProcessPoolExecutor(max_workers=4, initializer=init_worker, initargs=(args.baseline,)) as pool:
        run("Defactify", defactify, cache, output, split, pool)
        run("NTIRE", ntire, cache, output, split, pool)
