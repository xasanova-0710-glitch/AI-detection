"""Decode email/HTML, separate text, mask content and split markup into windows."""
from __future__ import annotations

import base64
import binascii
import hashlib
import html
import math
import re
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field, fields
from email import policy
from email.parser import BytesParser
from html.parser import HTMLParser
from pathlib import Path, PurePosixPath
from urllib.parse import unquote_to_bytes, urlsplit

@dataclass
class Span:
    start: int
    end: int

    def validate(self, length):
        if type(self.start) is not int or type(self.end) is not int or not 0 <= self.start < self.end <= length:
            raise ValueError(f"Invalid Unicode span [{self.start}, {self.end}) for length {length}")


@dataclass
class HTMLRecord:
    id: str
    group_id: str
    html: str
    label: int | None = None
    ai_spans: list[Span] | None = None
    language: str | None = None
    email_type: str | None = None
    generation_method: str | None = None
    generator_model: str | None = None
    annotation_source: str | None = None
    split: str | None = None
    parent_id: str | None = None
    source: str | None = None
    prediction: dict | None = None
    generation: dict | None = None

    def validate(self):
        for name in ("id", "group_id"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise ValueError(f"{name} must be a nonempty string")
        if not isinstance(self.html, str) or not self.html.strip():
            raise ValueError("html must be a nonempty decoded string")
        if self.label is not None and (type(self.label) is not int or self.label not in (0, 1)):
            raise ValueError("label must be 0, 1 or null")
        if self.label is not None and (not isinstance(self.annotation_source, str) or not self.annotation_source.strip()):
            raise ValueError("Known HTML labels require nonempty annotation_source")
        if self.label is None and self.ai_spans is not None:
            raise ValueError("Unknown provenance requires ai_spans=null")
        if self.label == 0 and self.ai_spans != []:
            raise ValueError("Human HTML requires ai_spans=[]")
        if self.label == 1 and self.ai_spans == []:
            raise ValueError("Positive HTML requires nonempty ai_spans or null for unknown boundaries")
        if self.ai_spans is not None:
            if not isinstance(self.ai_spans, list):
                raise ValueError("ai_spans must be an array or null")
            for span in self.ai_spans:
                if not isinstance(span, Span):
                    raise ValueError("Each ai_spans item must have start/end")
                span.validate(len(self.html))
        if self.split not in (None, "train", "validation", "test"):
            raise ValueError("split must be train, validation, test or null")
        for name in ("language", "email_type", "generation_method", "generator_model",
                     "annotation_source", "parent_id", "source"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{name} must be a nonempty string or null")
        if self.prediction is not None:
            if not isinstance(self.prediction, dict) or set(self.prediction) != {"html_ai_probability", "html_ai_label"}:
                raise ValueError("prediction may contain only html_ai_probability and html_ai_label")
            probability = self.prediction["html_ai_probability"]
            label = self.prediction["html_ai_label"]
            if type(probability) not in (int, float) or not math.isfinite(probability) or not 0 <= probability <= 1:
                raise ValueError("Invalid prediction probability")
            if type(label) is not int or label not in (0, 1):
                raise ValueError("Invalid predicted HTML label")

        if self.generation is not None:
            validate_generation(self)

    def to_dict(self):
        self.validate()
        data = asdict(self)
        return {key: value for key, value in data.items()
                if value is not None or key in ("label", "ai_spans")}

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise ValueError("Each record must be a JSON object")
        if "raw_html" in data and "email_id" in data:
            data = migrate_legacy(data)
        data = dict(data)
        unknown = set(data) - {item.name for item in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown record fields: {sorted(unknown)}")
        spans = data.get("ai_spans")
        if spans is not None:
            if not isinstance(spans, list):
                raise ValueError("ai_spans must be an array or null")
            try:
                data["ai_spans"] = [Span(**span) for span in spans]
            except (TypeError, KeyError) as error:
                raise ValueError("Invalid ai_spans item") from error
        try:
            record = cls(**data)
        except TypeError as error:
            raise ValueError(f"Invalid record schema: {error}") from error
        record.validate()
        return record


def migrate_legacy(data):
    """Only a confirmed whole-document HTML zone can supply the document label."""
    raw = data["raw_html"]
    if not isinstance(raw, str):
        raise ValueError("Legacy raw_html must be a string")
    confirmed = []
    for zone in data.get("zones", []):
        if not isinstance(zone, dict) or zone.get("zone_type") != "html":
            continue
        label, origin = zone.get("label_ai"), zone.get("annotation_source")
        if type(label) is int and label in (0, 1) and isinstance(origin, str) and origin.strip():
            if (zone.get("source_field") == "raw_html" and zone.get("start") == 0
                    and zone.get("end") == len(raw) and zone.get("zone_text") == raw):
                confirmed.append(zone)
    labels = {zone["label_ai"] for zone in confirmed}
    if len(labels) > 1:
        raise ValueError("Conflicting legacy whole-document HTML labels")
    chosen = confirmed[0] if confirmed else None
    label = chosen["label_ai"] if chosen else None
    if label == 0 and chosen.get("ai_spans"):
        raise ValueError("Legacy human HTML cannot have AI spans")
    if label == 0 and any(
        isinstance(zone, dict) and zone.get("zone_type") == "html"
        and type(zone.get("label_ai")) is int and zone["label_ai"] == 1
        and isinstance(zone.get("annotation_source"), str) and zone["annotation_source"].strip()
        for zone in data.get("zones", [])
    ):
        raise ValueError("Legacy human document conflicts with a confirmed AI HTML zone")
    converted = {"id": data["email_id"], "group_id": data.get("group_id") or data["email_id"],
                 "html": raw, "label": label,
                 "ai_spans": [] if label == 0 else (chosen.get("ai_spans") or None) if label == 1 else None}
    if chosen:
        converted["annotation_source"] = chosen["annotation_source"]
    for name in ("language", "email_type", "generation_method", "generator_model", "split"):
        if data.get(name) is not None:
            converted[name] = data[name]
    for new, old in (("parent_id", "parent_email_id"), ("source", "source_path")):
        if data.get(old) is not None:
            converted[new] = data[old]

    return converted


VOID = set("area base br col embed hr img input link meta param source track wbr".split())


HIDDEN = {"script", "style", "head", "template"}


BLOCKS = {"p", "div", "td", "li", "section", "article", "table"}


CTA = re.compile(
    r"(?<!\w)(?:ответьте|позвоните|подтвердите|узнать|узнайте|подробнее|"
    r"купить|купите|открыть|откройте|перейдите|скачать|скачайте|"
    r"зарегистрируйтесь|посмотреть|подписаться|"
    r"reply|call|confirm|learn more|read more|buy|shop|open|click|"
    r"download|sign up|register|subscribe|view)(?!\w)", re.I
)


ENTITY = re.compile(r"&(?:#[xX][0-9a-fA-F]+;?|#[0-9]+;?|[A-Za-z][A-Za-z0-9]+;?)")




@dataclass
class Node:
    tag: str
    attrs: dict
    start: int
    open_end: int
    end: int
    path: str
    parent: "Node | None" = None
    children: list["Node"] = field(default_factory=list)


class SourceParser(HTMLParser):
    def __init__(self, raw: str):
        super().__init__(convert_charrefs=False)
        self.raw = raw
        self.lines = [0] + [m.end() for m in re.finditer("\n", raw)]
        self.nodes: list[Node] = []
        self.stack: list[Node] = []
        self.pieces: list[str] = []
        self.mapping: list[list[int] | None] = []
        self.feed(raw)
        self.close()
        self.text = "".join(self.pieces)

    def source_offset(self) -> int:
        line, column = self.getpos()
        return self.lines[line - 1] + column

    def handle_starttag(self, tag, attrs):
        if tag in BLOCKS or tag in {"br", "tr", "hr", "h1", "h2", "h3"}:
            self.separator()
        start = self.source_offset()
        parent = self.stack[-1] if self.stack else None
        siblings = parent.children if parent else [n for n in self.nodes if n.parent is None]
        index = 1 + sum(n.tag == tag for n in siblings)
        path = (parent.path if parent else "") + f"/{tag}[{index}]"
        node = Node(tag, dict(attrs), start, start + len(self.get_starttag_text()),
                    len(self.raw), path, parent)
        self.nodes.append(node)
        if parent:
            parent.children.append(node)
        if tag in VOID:
            node.end = node.open_end
        else:
            self.stack.append(node)

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        node = self.nodes[-1]
        node.end = node.open_end
        if self.stack and self.stack[-1] is node:
            self.stack.pop()

    def handle_endtag(self, tag):
        if tag in BLOCKS or tag in {"tr", "h1", "h2", "h3"}:
            self.separator()
        end = self.raw.find(">", self.source_offset())
        end = len(self.raw) if end < 0 else end + 1
        for index in range(len(self.stack) - 1, -1, -1):
            if self.stack[index].tag == tag:
                for node in self.stack[index:]:
                    node.end = end
                del self.stack[index:]
                break

    def separator(self):
        if self.mapping and self.mapping[-1] is not None:
            self.pieces.append("\n")
            self.mapping.append(None)

    def append_text(self, decoded: str, mappings: list[list[int]]):
        if not decoded or any(node.tag in HIDDEN for node in self.stack):
            return
        self.pieces.append(decoded)
        self.mapping.extend(mappings)

    def handle_data(self, data):
        start = self.source_offset()
        self.append_text(data, [[start + i, start + i + 1] for i in range(len(data))])

    def handle_entityref(self, name):
        self.entity()

    def handle_charref(self, name):
        self.entity()

    def entity(self):
        start = self.source_offset()
        match = ENTITY.match(self.raw, start)
        if match:
            decoded = html.unescape(match.group())

            if not any(node.tag in HIDDEN for node in self.stack):
                self.pieces.append(decoded)
                self.mapping.extend([[start, match.end()]] * len(decoded))


def extract_text_data(record, parser=None):
    """Team handoff only: no labels and no features for the HTML classifier."""
    parser = parser or SourceParser(record.html)
    links, candidates = [], []
    for node in parser.nodes:
        if node.tag not in ("a", "button"):
            continue
        positions = [index for index, span in enumerate(parser.mapping)
                     if span and node.open_end <= span[0] < node.end]
        first, last = (positions[0], positions[-1] + 1) if positions else (0, 0)
        while first < last and parser.text[first].isspace():
            first += 1
        while last > first and parser.text[last - 1].isspace():
            last -= 1
        anchor = parser.text[first:last]
        if node.tag == "a":
            links.append({"anchor": anchor, "href": node.attrs.get("href")})
        if anchor and (node.tag == "button" or CTA.search(anchor)):
            candidates.append((first, last))
    candidates.extend(match.span() for match in re.finditer(r"[^\n.!?]+[.!?]?", parser.text)
                      if not any(match.start() < end and match.end() > start for start, end in candidates))
    ctas = [parser.text[start:end].strip() for start, end in sorted(set(candidates))
            if CTA.search(parser.text[start:end]) or any(
                node.tag == "button" and node.open_end <= (parser.mapping[start] or [len(record.html)])[0] < node.end
                for node in parser.nodes)]
    return {"id": record.id, "text": parser.text, "ctas": ctas, "links": links}


class SkippedSource(ValueError):
    pass


def make_record(raw, source=None, email_type=None):
    identity = hashlib.sha256(((source or "") + "\0" + raw).encode("utf-8")).hexdigest()[:20]
    return HTMLRecord("email_" + identity, "email_" + identity, raw,
                      source=source, email_type=email_type)


def _text_content(part):
    try:
        return part.get_content()
    except LookupError:
        payload = part.get_payload(decode=True)
        return payload.decode("utf-8", errors="replace") if payload is not None else None


def _html_record_from_eml(message, source):
    body = message.get_body(preferencelist=("html",))
    if body is None or body.get_content_type() != "text/html":
        raise SkippedSource("EML без HTML: пропущено для модели разметки")
    raw = _text_content(body)
    if not isinstance(raw, str) or not raw.strip():
        raise SkippedSource("Пустая HTML-часть EML: пропущено")
    record = make_record(raw, source)
    record.validate()
    return record


def load_eml_bytes(payload, source):
    message = BytesParser(policy=policy.default).parsebytes(payload)
    return _html_record_from_eml(message, source)


def load_email(path):
    if is_eml_name(path.name):
        return load_eml_bytes(path.read_bytes(), str(path.resolve()))
    with path.open(encoding="utf-8-sig", newline="") as stream:
        raw = stream.read()
    record = make_record(raw, str(path.resolve()), "webpage")
    record.validate()
    return record


def is_url(value):
    return urlsplit(value).scheme.lower() in ("http", "https")


def load_url(url, timeout=30):
    if not is_url(url) or not urlsplit(url).hostname:
        raise ValueError("Expected http/https URL")
    try:
        from playwright.sync_api import Error, sync_playwright
    except ImportError as error:
        raise RuntimeError("Install requirements.txt and run python -m playwright install chromium") from error
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            try:
                page = browser.new_page(accept_downloads=False)
                response = page.goto(url, wait_until="domcontentloaded", timeout=timeout * 1000)
                if response is None or response.status >= 400:
                    raise ValueError(f"HTTP {response.status if response else 'no response'}: {url}")
                content_type = response.headers.get("content-type", "").lower()
                if content_type and "html" not in content_type:
                    raise ValueError(f"Expected HTML, received {content_type}")
                page.wait_for_timeout(1000)
                raw, final_url = page.content(), page.url
            finally:
                browser.close()
    except Error as error:
        raise RuntimeError(f"Chromium could not load {url}: {error}") from error
    record = make_record(raw, url, "webpage")
    record.source = final_url
    record.validate()
    return record


def is_eml_name(name):
    return name.lower().endswith(".eml") or bool(re.fullmatch(r"\d{4,5}\.[a-fA-F0-9]{32}", PurePosixPath(name).name))


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def validate_generation(record):
    data = record.generation
    if not isinstance(data, dict) or type(data.get("version")) is not int or data["version"] != 1:
        raise ValueError("Invalid generation log")
    if (record.label != 1 or record.annotation_source != "controlled_generation"
            or not record.parent_id or not record.generator_model
            or data.get("mode") not in ("full_generation", "partial_rewrite")
            or data["mode"] != record.generation_method
            or not record.ai_spans or len(record.ai_spans) != 1):
        raise ValueError("Generated variants require controlled provenance and one generated span")
    for key in ("parent_html_sha256", "response_html_sha256", "request_sha256", "prompt_sha256"):
        if not isinstance(data.get(key), str) or not re.fullmatch("[a-f0-9]{64}", data[key]):
            raise ValueError(f"Invalid generation hash: {key}")
    length = data.get("parent_length")
    if type(length) is not int or length < 1:
        raise ValueError("Invalid parent_length")
    try:
        source = Span(**data["source_span"])
        source.validate(length)
    except (TypeError, KeyError) as error:
        raise ValueError("Invalid generation source_span") from error
    target = record.ai_spans[0]
    if (target.start != source.start
            or len(record.html) != length - (source.end - source.start) + target.end - target.start
            or digest(record.html[target.start:target.end]) != data["response_html_sha256"]):
        raise ValueError("Generation span/hash does not match HTML")
    if data["mode"] == "full_generation" and (
            source != Span(0, length) or target != Span(0, len(record.html))):
        raise ValueError("Full generation must cover the complete HTML")
    if data["mode"] == "partial_rewrite" and source == Span(0, length):
        raise ValueError("Partial generation must leave part of the parent unchanged")
    parameters = data.get("parameters")
    if data.get("creation_method") == "assistant_authored_template":
        layout_hash = data.get("layout_sha256")
        if (not isinstance(parameters, dict) or set(parameters) != {"layout_id", "seed"}
                or not isinstance(parameters["layout_id"], str) or not parameters["layout_id"]
                or not isinstance(layout_hash, str) or not re.fullmatch(r"[a-f0-9]{64}", layout_hash)
                or type(parameters["seed"]) is not int or not 0 <= parameters["seed"] < 2**31):
            raise ValueError("Invalid authored layout provenance")
    elif (not isinstance(parameters, dict)
            or set(parameters) != {"temperature", "max_tokens", "seed"}
            or type(parameters["temperature"]) not in (float, int)
            or not math.isfinite(parameters["temperature"]) or not 0 <= parameters["temperature"] <= 2
            or type(parameters["max_tokens"]) is not int or parameters["max_tokens"] < 1
            or type(parameters["seed"]) is not int or not 0 <= parameters["seed"] < 2**31):
        raise ValueError("Invalid generation parameters")
    for key in ("prompt_id", "model_requested", "model_returned", "created_at"):
        if not isinstance(data.get(key), str) or not data[key].strip():
            raise ValueError(f"Missing generation field: {key}")
    if data["model_returned"] != record.generator_model:
        raise ValueError("Generator model conflicts with generation log")


def configure_console():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


FEATURE_NAMES = ("tags", "unique_tags", "max_depth", "attributes", "inline_styles",
                 "style_tags", "tables", "links", "images", "comments", "text_nodes")


PROCESSING = {"version": 1, "text": "[TEXT]", "urls": "[URL]", "identifiers": "[ID]",
              "scripts": "[SCRIPT]", "comments": "[COMMENT]", "css": "canonical_declarations_v1",
              "structural_features": list(FEATURE_NAMES)}


URL_ATTRS = {"href", "src", "srcset", "action", "formaction", "poster", "background",
             "cite", "longdesc", "xlink:href", "ping", "manifest"}


TEXT_ATTRS = {"title", "alt", "aria-label", "placeholder", "value", "label", "content"}


ID_ATTRS = {"id", "class", "name", "for", "headers", "aria-labelledby", "aria-describedby"}


SEMANTIC_ATTRS = {"role", "type", "dir", "lang", "charset", "http-equiv", "rel", "target",
                  "align", "valign", "colspan", "rowspan", "width", "height", "border",
                  "cellpadding", "cellspacing", "bgcolor", "color"}


KEYWORDS = set(("none auto inherit initial unset normal bold bolder lighter italic oblique "
                "block inline inline-block inline-flex inline-grid flex grid table table-row table-cell "
                "contents static relative absolute fixed sticky left right center justify top bottom middle "
                "baseline both hidden visible collapse solid dotted dashed double transparent currentcolor "
                "border-box content-box wrap nowrap row column stretch start end space-between space-around "
                "button link presentation img heading paragraph list listitem navigation main article section "
                "text password checkbox radio submit reset email number tel url search file "
                "ltr rtl utf-8 text/html stylesheet noopener noreferrer _blank _self ru en").split())


def normalized_value(value):
    value = re.sub(r"url\s*\([^)]*\)", "[URL]", value, flags=re.I)
    value = re.sub(r"(['\"]).*?\1", "[STR]", value, flags=re.S)
    value = re.sub(r"#[0-9a-fA-F]{3,8}\b", "[COLOR]", value)
    tokens = re.findall(r"\[[A-Z]+\]|[-+]?(?:\d*\.)?\d+(?:[a-zA-Z%]+)?|[a-zA-Z_][-a-zA-Z_]*|[^\w\s]", value)
    result = []
    for token in tokens:
        lower = token.lower()
        if token.startswith("["):
            result.append(token)
        elif re.fullmatch(r"[-+]?(?:\d*\.)?\d+(?:[a-zA-Z%]+)?", token):
            unit = re.sub(r"^[-+]?(?:\d*\.)?\d+", "", lower)
            result.append("[N]" + (unit if unit in {"px", "pt", "em", "rem", "%", "vh", "vw", "ch", "ex", "cm", "mm", "in", "pc", "s", "ms", "deg"} else ""))
        elif lower in KEYWORDS:
            result.append(lower)
        elif re.fullmatch(r"[a-zA-Z_][-a-zA-Z_]*", token):
            result.append("[VALUE]")
        else:
            result.append(token)
    return " ".join(result)


def normalize_css(value):
    value = re.sub(r"/\*.*?\*/", "", value, flags=re.S)
    declarations = []
    for name, content in re.findall(r"([-\w]+)\s*:\s*([^;{}]+)", value):
        name = "--CUSTOM" if name.startswith("--") else name.lower()
        declarations.append(name + ":" + ("[TEXT]" if name == "content" else normalized_value(content)))
    return ";".join(sorted(declarations)) or "[CSS]"


class MarkupParser(HTMLParser):
    def __init__(self, raw):
        super().__init__(convert_charrefs=False)
        self.tokens, self.stack, self.tags, self.counts = [], [], set(), Counter()
        self.feed(raw)
        self.close()

    def literal(self, marker):
        if not self.tokens or self.tokens[-1] != marker:
            self.tokens.append(marker)

    def handle_starttag(self, tag, attrs):
        self.counts["tags"] += 1
        self.tags.add(tag)
        self.counts["attributes"] += len(attrs)
        self.counts["tables"] += tag == "table"
        self.counts["links"] += tag == "a"
        self.counts["images"] += tag == "img"
        self.counts["style_tags"] += tag == "style"
        normalized = []
        for key, value in sorted(attrs, key=lambda pair: pair[0]):
            if value is None:
                normalized.append(key)
            elif key in URL_ATTRS:
                normalized.append(key + "=[URL]")
            elif key in TEXT_ATTRS:
                normalized.append(key + "=[TEXT]")
            elif key in ID_ATTRS or key.startswith("data-") or key.startswith("on"):
                normalized.append(key + "=[ID]")
            elif key == "style":
                self.counts["inline_styles"] += 1
                normalized.append(key + "=" + normalize_css(value))
            elif key in SEMANTIC_ATTRS:
                normalized.append(key + "=" + normalized_value(value.lower()))
            else:
                normalized.append(key + "=[VALUE]")
        self.tokens.append("<" + tag + (" " + " ".join(normalized) if normalized else "") + ">")
        self.counts["max_depth"] = max(self.counts["max_depth"], len(self.stack) + 1)
        if tag not in VOID:
            self.stack.append(tag)

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag not in VOID:
            self.handle_endtag(tag)

    def handle_endtag(self, tag):
        self.tokens.append("</" + tag + ">")
        if tag in self.stack:
            index = len(self.stack) - 1 - self.stack[::-1].index(tag)
            del self.stack[index:]

    def handle_data(self, value):
        if not value.strip():
            return
        if "script" in self.stack:
            self.literal("[SCRIPT]")
        elif "style" in self.stack:
            self.tokens.append(normalize_css(value))
        else:
            if not self.tokens or self.tokens[-1] != "[TEXT]":
                self.counts["text_nodes"] += 1
            self.literal("[TEXT]")

    def handle_entityref(self, name):
        self.handle_data(html.unescape("&" + name + ";"))

    def handle_charref(self, name):
        self.handle_data(html.unescape("&#" + name + ";"))

    def handle_comment(self, value):
        self.counts["comments"] += 1
        self.tokens.append("[COMMENT]")

    def handle_decl(self, value):
        self.tokens.append("<!DOCTYPE>")

    def representation(self):
        return " ".join(self.tokens)

    def features(self):
        self.counts["unique_tags"] = len(self.tags)
        return [math.log1p(self.counts[name]) for name in FEATURE_NAMES]


def markup_features(raw):
    parser = MarkupParser(raw)
    return parser.representation(), parser.features()




PROCESSING["neural_input"] = "canonical_markup_with_log_structural_counts_v1"


def model_input(record):
    markup, counts = markup_features(record.html)
    structure = " ".join(f"{name}={value:.4f}" for name, value in zip(FEATURE_NAMES, counts))
    return "[STRUCTURE] " + structure + " [MARKUP] " + markup


def encode_document(record, tokenizer, settings):
    encoded = tokenizer(
        model_input(record), max_length=settings["max_length"], stride=settings["stride"],
        truncation=True, return_overflowing_tokens=True, return_token_type_ids=False,
        padding=False,
    )
    return [{"input_ids": ids, "attention_mask": mask}
            for ids, mask in zip(encoded["input_ids"], encoded["attention_mask"])]

@dataclass(frozen=True)
class DocumentImage:
    data: bytes
    mime_type: str
    disposition: str
    filename: str | None = None
    content_id: str | None = None


def _mime_images(part):
    if part.get_content_maintype() == "multipart":
        for child in part.iter_parts():
            yield from _mime_images(child)
        return
    if part.get_content_maintype() != "image" and not (
        part.get_content_type() == "application/octet-stream"
        and Path(part.get_filename() or "").suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".tiff"}
    ):
        return
    data = part.get_payload(decode=True) or b""
    content_id = str(part.get("Content-ID") or "").strip().strip("<>") or None
    disposition = part.get_content_disposition()
    if disposition not in ("attachment", "inline"):
        disposition = "inline" if content_id or part.get("Content-Location") else "attachment"
    yield DocumentImage(data, part.get_content_type(), disposition, part.get_filename(), content_id)


def _html_images(parsed):
    for node in parsed.nodes:
        if node.tag != "img":
            continue
        uri = (node.attrs.get("src") or "").strip()
        if not uri.lower().startswith("data:image/"):
            continue
        header, comma, payload = uri[5:].partition(",")
        mime_type, *parameters = header.lower().split(";")
        if not comma or not re.fullmatch(r"image/[a-z0-9.+_-]+", mime_type):
            continue
        data = unquote_to_bytes(payload)
        if "base64" in parameters:
            try:
                data = base64.b64decode(b"".join(data.split()), validate=True)
            except binascii.Error:
                data = b""
        yield DocumentImage(data, mime_type, "inline")


@dataclass
class LoadedDocument:
    id: str
    text: str
    record: HTMLRecord | None
    images: tuple[DocumentImage, ...] = ()


def _document_with_html(record, text=None, images=()):
    parsed = SourceParser(record.html)
    return LoadedDocument(
        record.id, text if isinstance(text, str) else parsed.text,
        record, (*images, *_html_images(parsed)),
    )


def load_document(source, timeout=30):
    source = str(source)
    if is_url(source):
        return _document_with_html(load_url(source, timeout))
    path = Path(source)
    if not path.is_file():
        raise ValueError("Expected an EML/HTML file or an http/https URL")
    if is_eml_name(path.name):
        payload = path.read_bytes()
        message = BytesParser(policy=policy.default).parsebytes(payload)
        plain = message.get_body(preferencelist=("plain",))
        text = _text_content(plain) if plain is not None else None
        images = tuple(_mime_images(message))
        try:
            record = _html_record_from_eml(message, str(path.resolve()))
        except SkippedSource:
            identity = "email_" + hashlib.sha256(payload).hexdigest()[:20]
            return LoadedDocument(identity, text if isinstance(text, str) else "", None, images)
        return _document_with_html(record, text, images)
    if path.suffix.lower() not in (".html", ".htm"):
        raise ValueError("Expected .eml, .html or .htm; datasets are handled in pipeline_colab.ipynb")
    return _document_with_html(load_email(path))
