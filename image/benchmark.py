"""Проверка неизменённой модели на фиксированных выборках NTIRE и Defactify."""
import argparse
import csv
import hashlib
import io
import json
import subprocess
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


def ntire(cache):
    f = SampleFile(11370161676, NTIRE, cache)
    f.add("ntire-tail.bin", f.size - 4200000, f.size)
    with ZipFile(f) as z:
        labels = csv.DictReader(io.StringIO(z.read("shard_5/labels.csv").decode()))
        lookup = {r["image_name"]: int(r["label"]) for r in labels}
        files = [i for i in z.infolist() if i.filename.endswith(".jpg")]
        for i, k in enumerate([0, 9000, 18000, 27000]):
            start = files[k].header_offset if k else 0
            f.add(f"ntire-{i}.bin", start, files[k+100].header_offset)
            for entry in files[k:k+100]:
                name = Path(entry.filename).name
                yield name, lookup[name], "", "", z.read(entry)
            del f.blocks[start]


def defactify(cache):
    f = SampleFile(318333820, DEF, cache)
    f.add("def.bin", f.size - 131072, f.size)
    f.add("def-head.bin", 0, 70387523)
    group = pq.ParquetFile(f).read_row_group(0)
    for i, row in enumerate(group.to_pylist()):
        label, source = row["Label_A"], row["Label_B"]
        if label != int(source != 0):
            raise ValueError(f"Метки не согласованы в строке {i}")
        yield i, label, SOURCES[source], row["Caption"], row["Image"]["bytes"]


def run(name, samples, cache):
    rows, captions = [], set()
    threshold = model()["threshold"]
    for key, label, source, caption, payload in samples(cache):
        if caption:
            captions.add(caption)
        try:
            image = analyze_image(payload)
        except (ValueError, OSError, SyntaxError, RuntimeError, Image.DecompressionBombError) as exc:
            image = dict(probability=None, included_in_index=False, width=None, height=None,
                         format=None, sha256=hashlib.sha256(payload).hexdigest(), error=str(exc))
        score = image["probability"]
        rows.append(dict(id=key, label=label, source=source, score=score,
                         prediction=int(score >= threshold) if score is not None else None,
                         included=image["included_in_index"], width=image["width"],
                         height=image["height"], format=image["format"], sha256=image["sha256"],
                         reason=image.get("review") or image.get("error") or
                         (image["explanation"] if score is None else "")))
        if len(rows) % 100 == 0:
            print(name, len(rows), flush=True)
    with (cache / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    result = dict(total=len(rows), unique_files=len({r["sha256"] for r in rows}),
                  captions=len(captions), threshold=threshold)
    for scope in ("scored", "included"):
        subset = [r for r in rows if r["score"] is not None and (scope == "scored" or r["included"])]
        y = np.array([r["label"] for r in subset])
        scores = np.array([r["score"] for r in subset])
        result[scope] = evaluate(y, scores, threshold) if len(set(y)) == 2 else None
    print(name, result, flush=True)
    (cache / (name + ".json")).write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Сохранить блоки данных и результаты здесь")
    cache = parser.parse_args().directory
    cache.mkdir(exist_ok=True, parents=True)
    run("Defactify", defactify, cache)
    run("NTIRE", ntire, cache)
