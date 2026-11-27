"""Load, save and apply a DistilBERT HTML classifier."""
from __future__ import annotations

import json
import math
from pathlib import Path

if __package__:
    from .preprocessing import (PROCESSING, encode_document, model_input, markup_features, make_record)
else:
    from preprocessing import (PROCESSING, encode_document, model_input, markup_features, make_record)

DEFAULT_CHECKPOINT = "distilbert/distilbert-base-multilingual-cased"
BACKEND = "html_distilbert"
FORMAT_VERSION = 3


def dependencies():
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as error:
        raise RuntimeError("Install dependencies: python -m pip install -r requirements.txt") from error
    return torch, AutoModelForSequenceClassification, AutoTokenizer


def resolve_device(name):
    torch, *_ = dependencies()
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is not available; use --device cpu")
    if name == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is not available; use --device cpu")
    return torch.device(name)


def document_logit(model, tokenizer, windows, chunk_batch_size, device):
    torch, *_ = dependencies()
    margins = []
    for start in range(0, len(windows), chunk_batch_size):
        batch = tokenizer.pad(windows[start:start + chunk_batch_size], padding=True, return_tensors="pt")
        batch = {key: value.to(device) for key, value in batch.items()
                 if key in ("input_ids", "attention_mask")}
        logits = model(**batch).logits
        margins.append(logits[:, 1] - logits[:, 0])
    values = torch.cat(margins)
    return torch.logsumexp(values, dim=0) - math.log(len(windows))


def validate_metadata(artifact):
    if artifact.get("format_version") != FORMAT_VERSION or artifact.get("backend") != BACKEND:
        raise ValueError("Unsupported/legacy model; retrain with DistilBERT")
    if artifact.get("processing") != PROCESSING:
        raise ValueError("Unsupported HTML preprocessing configuration")
    inference = artifact["inference"]
    if inference.get("aggregation") != "logmeanexp_margin":
        raise ValueError("Unsupported window aggregation")
    if (type(inference["max_length"]) is not int or inference["max_length"] < 8
            or type(inference["stride"]) is not int or not 0 <= inference["stride"] < inference["max_length"] - 2
            or type(inference["chunk_batch_size"]) is not int or inference["chunk_batch_size"] < 1):
        raise ValueError("Invalid window settings")
    threshold = artifact["threshold"]
    if (type(threshold) not in (int, float) or not math.isfinite(threshold)
            or not 0 <= threshold <= math.nextafter(1.0, math.inf)):
        raise ValueError("Invalid decision threshold")


class HTMLClassifier:
    def __init__(self, model, tokenizer, artifact, device="cpu"):
        validate_metadata(artifact)
        if model.config.model_type != "distilbert" or model.config.num_labels != 2:
            raise ValueError("Expected a DistilBERT classifier with two outputs")
        if artifact["inference"]["max_length"] > model.config.max_position_embeddings:
            raise ValueError("max_length exceeds the model position limit")
        self.model, self.tokenizer, self.artifact = model, tokenizer, artifact
        self.device = resolve_device(device)
        self.model.to(self.device)
        self.model.eval()

    @classmethod
    def load(cls, path, device="auto"):
        path = Path(path)
        metadata = path / "metadata.json" if path.is_dir() else path
        artifact = json.loads(metadata.read_text(encoding="utf-8-sig"))
        validate_metadata(artifact)
        root = metadata.parent
        _, AutoModelForSequenceClassification, AutoTokenizer = dependencies()
        tokenizer = AutoTokenizer.from_pretrained(root, use_fast=True, local_files_only=True,
                                                  trust_remote_code=False)
        model = AutoModelForSequenceClassification.from_pretrained(
            root, local_files_only=True, use_safetensors=True, trust_remote_code=False,
            attn_implementation="eager",
        )
        return cls(model, tokenizer, artifact, device)

    def save(self, path):
        path = Path(path)
        if path.exists() and (not path.is_dir() or any(path.iterdir())):
            raise ValueError("Model output must be a new or empty directory")
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path, safe_serialization=True)
        self.tokenizer.save_pretrained(path)
        (path / "metadata.json").write_text(
            json.dumps(self.artifact, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def predict(self, record):
        record.validate()
        torch, *_ = dependencies()
        settings = self.artifact["inference"]
        windows = encode_document(record, self.tokenizer, settings)
        self.model.eval()
        with torch.inference_mode():
            logit = document_logit(self.model, self.tokenizer, windows,
                                   settings["chunk_batch_size"], self.device)
            probability = float(torch.sigmoid(logit).item())
        return {"html_ai_probability": probability,
                "html_ai_label": int(probability >= self.artifact["threshold"])}


def predict_html(raw, classifier):
    return classifier.predict(make_record(raw))
