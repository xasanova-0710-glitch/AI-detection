"""Сводка обработки вложений в открытых архивах SpamAssassin, без экспорта писем."""
import argparse
import json
import tarfile
from collections import Counter
from pathlib import Path

from dwmail.pipeline import MAX_BYTES, parse_eml_bytes
from .image import analyze_images


def check(archives):
    counts = Counter(messages=0, errors=0, with_images=0, with_remote=0, images=0, skipped=0)
    unique = {}
    for path in archives:
        with tarfile.open(path, "r:bz2") as archive:
            for entry in archive:
                if not entry.isfile() or Path(entry.name).name == "cmds":
                    continue
                counts["messages"] += 1
                try:
                    raw = archive.extractfile(entry).read(MAX_BYTES + 1)
                    mail = parse_eml_bytes(raw)
                    result = analyze_images(mail["images"])
                except Exception:
                    counts["errors"] += 1
                    continue
                counts["with_remote"] += int(mail["html"]["remote_images"] > 0)
                counts["with_images"] += int(bool(mail["images"]))
                counts["skipped"] += result["skipped_images"]
                for image in result["images"]:
                    counts["images"] += 1
                    if "error" in image:
                        counts["errors"] += 1
                        continue
                    unique[image["sha256"]] = image
    counts["unique_images"] = len(unique)
    counts["technical_only"] = sum(i["probability"] is None for i in unique.values())
    counts["review"] = sum("review" in i for i in unique.values())
    counts["included"] = sum(i["included_in_index"] for i in unique.values())
    counts["above_threshold_before_review"] = sum(
        i["probability"] is not None and i["probability"] >= i["threshold"] for i in unique.values()
    )
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path, nargs="+")
    print(json.dumps(check(parser.parse_args().archives), indent=2))
