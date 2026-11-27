"""Build the controlled HTML dataset and fine-tune DistilBERT locally."""
from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
from html import escape
import json
from pathlib import Path
import random
import sys
import types

from authored_layouts import LAYOUTS
from preprocessing import HTMLRecord, SourceParser, Span, configure_console, digest, extract_text_data, model_input


ROOT = Path(__file__).resolve().parent
SPLITS = ("train", "validation", "test")
SEED = 42
CHECKPOINT = "distilbert/distilbert-base-multilingual-cased"
REVISION = "45c032ab32cc946ad88a166f7cb282f58c753c2e"
AUTHOR = "ChatGPT (Codex)"
METHOD = "assistant_authored_template"
USER_INSTRUCTION = "лучше не локалькую генерацию тогда запускать, а тебе самому написать датасет"
MAX_HTML_CHARS = 12000
FRAGMENT_PARENTS = {"a", "button", "font", "p", "span", "b", "i", "u", "strong", "em",
                    "h1", "h2", "h3", "table", "tr", "thead", "tfoot", "tbody", "ul", "ol", "dl"}


def import_notebook_modules():
    path = ROOT / "pipeline_colab.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    modules = {}
    for cell in notebook["cells"]:
        source = "".join(cell.get("source", []))
        marker, _, code = source.partition("\n")
        if marker not in ("%%module notebook_dataset", "%%module notebook_training"):
            continue
        name = marker.split()[1]
        if name not in modules:
            modules[name] = sys.modules[name] = types.ModuleType(name)
        exec(compile(code, f"{path}:{name}", "exec"), vars(modules[name]))
    return modules["notebook_dataset"], modules["notebook_training"]


def preserved_content(raw, dataset):
    """Collect visible text and the original subtrees with protected attributes."""
    source = SourceParser(raw)
    offsets = []
    last = -1
    for mapped in source.mapping:
        if mapped:
            last = mapped[0]
        offsets.append(last if mapped else last + .5)
    paragraphs, pending, head = [], [], []

    def append_text(text):
        lines = text.split("\n")
        pending.append(escape(lines[0], quote=False))
        for line in lines[1:]:
            if "".join(pending).strip():
                paragraphs.append("".join(pending))
            pending[:] = [escape(line, quote=False)]

    cursor = end = 0
    for node in source.nodes:
        if node.start < end or (node.tag not in {"a", "img", "button"}
                               and not dataset.PROTECTED_ATTRIBUTES.intersection(node.attrs)):
            continue
        fragment = raw[node.start:node.end]
        end = node.end
        start_index = max(cursor, bisect_left(offsets, node.start))
        append_text(source.text[cursor:start_index])
        cursor = max(start_index, bisect_left(offsets, end))
        if node.tag in {"meta", "link", "base"}:
            head.append(fragment)
        else:
            pending.append(fragment)
    append_text(source.text[cursor:])
    if "".join(pending).strip():
        paragraphs.append("".join(pending))
    return paragraphs, head


def rewrite(raw, layout, dataset, *, full):
    paragraphs, head = preserved_content(raw, dataset)
    if not paragraphs or (head and not full):
        raise ValueError("No replaceable content in source block")
    body = layout.render(paragraphs)
    if full and (head or any(node.tag in {"html", "body"} for node in SourceParser(raw).nodes)):
        body = '<!doctype html><html><head><meta charset="utf-8">' + "".join(head) + \
            "</head><body>" + body + "</body></html>"
    return dataset.check_generated_html(raw, body)


def partial_spans(parent, dataset, rng):
    nodes = {node.start: node for node in SourceParser(parent.html).nodes}
    spans = []
    for span in dataset.GenerationHTML(parent.html).blocks:
        node = nodes.get(span.start)
        if (node and node.tag not in {"tr", "td", "th"}
                and (node.parent is None or node.parent.tag not in FRAGMENT_PARENTS)
                and 45 <= span.end - span.start <= 3000
                and span != Span(0, len(parent.html))):
            spans.append(span)
    rng.shuffle(spans)
    return spans[:10]


def variant_of(parent, mode, span, layout, dataset, timestamp):
    old = parent.html[span.start:span.end]
    if len(dataset.visible_content(old)) < 15:
        raise ValueError("Insufficient visible content")
    replacement = rewrite(old, layout, dataset, full=mode == "full_generation")
    html = parent.html[:span.start] + replacement + parent.html[span.end:]
    if dataset.visible_content(parent.html) != dataset.visible_content(html):
        raise ValueError("Rewritten span changed the visible parent text")
    if mode == "partial_rewrite" and dataset.GenerationHTML(parent.html).balanced \
            and not dataset.GenerationHTML(html).balanced:
        raise ValueError("Substitution unbalanced the parent")
    request = digest(json.dumps([parent.id, mode, asdict(span), layout.name, SEED]))
    identity = "email_" + digest(request + html)[:20]
    return HTMLRecord(
        id=identity, group_id=parent.group_id, html=html, label=1,
        ai_spans=[Span(span.start, span.start + len(replacement))], language=parent.language,
        email_type=parent.email_type, generation_method=mode, generator_model=AUTHOR,
        annotation_source="controlled_generation", split=parent.split,
        parent_id=parent.id, source=parent.source,
        generation={
            "version": 1, "mode": mode, "prompt_id": "assistant-authored-html-v1",
            "prompt_sha256": digest(USER_INSTRUCTION), "creation_method": METHOD,
            "parent_length": len(parent.html), "parent_html_sha256": digest(parent.html),
            "source_span": asdict(span), "response_html_sha256": digest(replacement),
            "parameters": {"layout_id": layout.name, "seed": SEED},
            "layout_sha256": digest(json.dumps(asdict(layout), ensure_ascii=False)),
            "model_requested": AUTHOR, "model_returned": AUTHOR, "request_sha256": request,
            "created_at": timestamp,
        },
    )


def dataset_counts(records):
    return {split: dict(Counter(row.label for row in records if row.split == split))
            for split in SPLITS}


def prepare(dataset, root):
    source = ROOT / "data" / "dataset.jsonl"
    expected = json.loads(source.with_suffix(".manifest.json").read_text(encoding="utf-8"))["input_sha256"]
    if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
        raise ValueError("Starter dataset differs from the manifest.")
    records = dataset.read_records(source)
    dataset.ensure_splits(records, SEED)
    dataset.validate_generation_links(records)
    ids = {row.id for row in records}
    exact = {digest(row.html) for row in records}
    normalized = {digest(model_input(row)): row.group_id for row in records}
    rng = random.Random(SEED)
    timestamp = datetime.now(timezone.utc).isoformat()
    generated = {split: Counter() for split in SPLITS}
    failures = Counter()

    for split, quota in zip(SPLITS, (395, 91, 85)):
        parents = [row for row in records if row.split == split and row.label == 0
                   and 60 <= len(row.html) <= MAX_HTML_CHARS]
        rng.shuffle(parents)
        for mode in ("full_generation", "partial_rewrite"):
            for parent in parents:
                target = quota // 2 if mode == "full_generation" else quota
                if sum(generated[split].values()) >= target:
                    break
                if mode == "full_generation":
                    spans = [Span(0, len(parent.html))] if len(parent.html) <= 5500 else []
                else:
                    spans = partial_spans(parent, dataset, rng)
                layouts = list(LAYOUTS[split])
                rng.shuffle(layouts)
                for attempt, span in enumerate(spans):
                    try:
                        row = variant_of(parent, mode, span, layouts[attempt % len(layouts)], dataset, timestamp)
                    except ValueError as error:
                        failures[str(error)] += 1
                        continue
                    raw_key = digest(row.html)
                    normalized_key = digest(model_input(row))
                    if row.id in ids or raw_key in exact or (
                            normalized_key in normalized and normalized[normalized_key] != row.group_id):
                        failures["Duplicate HTML or normalized structure across groups"] += 1
                        continue
                    row.validate()
                    records.append(row)
                    ids.add(row.id)
                    exact.add(raw_key)
                    normalized[normalized_key] = row.group_id
                    generated[split][mode] += 1
                    break
            print(f"{split} / {mode}: {generated[split][mode]} authored variants", flush=True)
    dataset.assert_no_leakage(records)
    dataset.validate_generation_links(records)
    # Avoid holding unusually long documents in GPU memory during the first fine-tune.
    fit = [row for row in records if len(row.html) <= MAX_HTML_CHARS]
    fit_ids = {row.id for row in fit if row.label == 0}
    fit = [row for row in fit if row.label == 0 or row.parent_id in fit_ids]
    dataset.validate_generation_links(fit)
    dataset.assert_no_leakage(fit)
    dataset.write_records(root / "dataset.jsonl", records)
    dataset.write_records(root / "training_input.jsonl", fit)
    dataset.write_data(root / "text.jsonl", [extract_text_data(row) for row in records])
    manifest = {
        "starter_sha256": expected,
        "dataset_sha256": hashlib.sha256((root / "dataset.jsonl").read_bytes()).hexdigest(),
        "training_input_sha256": hashlib.sha256((root / "training_input.jsonl").read_bytes()).hexdigest(),
        "creation_method": METHOD, "author": AUTHOR, "seed": SEED,
        "max_training_html_chars": MAX_HTML_CHARS,
        "full_dataset": dataset_counts(records), "training_input": dataset_counts(fit),
        "new_ai_examples_by_mode": generated,
        "layout_families": {split: [layout.name for layout in LAYOUTS[split]] for split in SPLITS},
        "validation_rejections": failures,
        "limitations": [
            "New positives use deterministic content substitution into assistant-authored HTML.",
            "Historic negative provenance is inherited from the SpamAssassin starter corpus.",
            "Template-family holdout measures a controlled set, with no independent modern site corpus.",
        ],
    }
    dataset.write_data(root / "dataset.manifest.json", manifest)
    print(f"Prepared dataset: {root / 'dataset.jsonl'}", flush=True)
    print(f"Training split counts (0 human, 1 AI): {dataset_counts(fit)}", flush=True)


def train(dataset, training, root, args):
    manifest = json.loads((root / "dataset.manifest.json").read_text(encoding="utf-8"))
    path = root / "training_input.jsonl"
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["training_input_sha256"]:
        raise ValueError("Training input differs from the manifest.")
    records = dataset.read_records(path)
    dataset.validate_generation_links(records)
    counts = dataset_counts(records)
    if any(set(counts[split]) != {0, 1} for split in SPLITS):
        raise ValueError("Both classes are required in every split.")
    if (root / "model").exists():
        raise ValueError("This run already contains a model directory.")
    from model import resolve_device
    device = resolve_device(args.device).type
    if device == "cpu":
        import torch
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    print(f"Starting DistilBERT fine-tuning on {device}: {counts}", flush=True)
    classifier = training.train_model(
        records, device=device, epochs=args.epochs, batch_size=2, max_length=192,
        stride=32, chunk_batch_size=2, seed=SEED, checkpoint=CHECKPOINT, revision=REVISION,
        freeze_embeddings=True, progress_every=20,
    )
    classifier.artifact["dataset_sha256"] = manifest["training_input_sha256"]
    classifier.artifact["test_metrics"] = training.evaluate_model(records, classifier)
    classifier.save(root / "model")
    dataset.write_data(root / "metrics.json", {
        "validation": classifier.artifact["validation_metrics"],
        "test": classifier.artifact["test_metrics"],
        "training_seconds": classifier.artifact["training_seconds"],
    })
    print(f"Weights saved to {root / 'model'}", flush=True)


def main():
    configure_console()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "authored_html")
    parser.add_argument("--stage", choices=("all", "prepare", "train"), default="all")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--epochs", type=int, default=2)
    args = parser.parse_args()
    if args.epochs <= 0:
        parser.error("--epochs must be positive.")
    root = args.output.resolve()
    if args.stage in ("all", "prepare") and (root / "dataset.manifest.json").exists():
        parser.error("This output directory already contains a prepared dataset. Use --stage train.")
    dataset, training = import_notebook_modules()
    if args.stage in ("all", "prepare"):
        prepare(dataset, root)
    if args.stage in ("all", "train"):
        train(dataset, training, root, args)


if __name__ == "__main__":
    main()
