import argparse
import json
import os
from pathlib import Path

from analyze_email import THRESHOLD
from .pipeline import MAX_BYTES, analyze_email


def save(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Анализ письма или каталога EML")
    parser.add_argument("source", type=Path)
    parser.add_argument("-o", "--output", type=Path, default=Path("reports"))
    parser.add_argument("--threshold", type=float, default=os.getenv("DW_THRESHOLD", THRESHOLD))
    args = parser.parse_args()
    directory = args.source.is_dir()
    paths = sorted(p for p in args.source.rglob("*") if p.is_file() and p.suffix.lower() == ".eml") if directory else [args.source]
    if not paths or not 0 <= args.threshold <= 1:
        parser.error("Нужны файлы EML и порог от 0 до 1.")
    summary = []
    failed = False
    for path in paths:
        name = path.relative_to(args.source) if directory else Path(path.name)
        try:
            with path.open("rb") as stream:
                report = analyze_email(stream.read(MAX_BYTES + 1), str(name), threshold=args.threshold)
            save(args.output / (str(name) + ".json"), report)
            print(name, report["verdict"], report["explanation"])
            summary.append({key: report[key] for key in ("filename", "index", "verdict", "qr_count")})
        except Exception as exc:
            failed = True
            print(name, "Ошибка обработки:", exc)
            summary.append({"filename": str(name), "error": str(exc)})
    if directory:
        save(args.output / "summary.json", summary)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
