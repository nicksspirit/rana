# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo>=0.26",
#     "liteparse>=2.25",
#     "pillow>=11",
#     "altair>=5.5",
#     "anthropic>=2.21",
#     "google-genai>=3.10",
#     "mistralai>=3.12",
#     "ollama>=0.6.5",
# ]
# ///
"""Rana V1 OCR / vision backend evaluation (issue #20).

Run:  uvx marimo edit --sandbox notebooks/ocr_eval.py

No numpy/pandas/polars on purpose: the target home server is an old x86 CPU
(no SSE4.2) where current wheels of those crash with "Illegal instruction".
"""

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full", app_title="Rana OCR evaluation")

with app.setup:
    import base64
    import csv
    import hashlib
    import io
    import json
    import os
    import random
    import re
    import statistics
    import time
    import zipfile
    from pathlib import Path

    import altair as alt
    import marimo as mo
    from PIL import Image, ImageChops, ImageEnhance, ImageFilter, ImageOps

    # Bump when the vision prompt/schema or the text extractor changes so the
    # on-disk cache is not reused across incompatible runs.
    PROMPT_VERSION = "v3"

    # Receipts taller than this (px, at ~600px width) count as "long".
    LONG_RECEIPT_PX = 1500

    # USD list prices, checked 2026-12-15. Verify before using them for a
    # decision: providers change prices often, and the Gemini 3 Flash output
    # price was not confirmed on the official page.
    PRICES = {
        "claude-haiku": {"in_per_mtok": 0.10, "out_per_mtok": 0.50},
        "gemini-3-flash": {"in_per_mtok": 0.50, "out_per_mtok": 3.00},
        # OCR ($4/1000 pages) plus document annotations; unverified estimate.
        "mistral-ocr": {"per_page": 0.005},
        # Runs on a local Ollama server (e.g. on the fold3 phone): no API cost.
        "deepseek-ocr-ollama": {"per_page": 0.0},
        # Ollama Cloud is billed as a subscription, so marginal cost is $0.
        "deepseek-v4.1-flash-ollama-cloud": {"per_page": 0.0},
        "ocria-nano": {"per_page": 0.0},
        "tesseract": {"per_page": 0.0},
    }

    # Local Ollama OCR models: name -> (model env var, default tag, prompt the model card documents).
    LOCAL_OLLAMA_OCR = {
        "deepseek-ocr-ollama": ("DEEPSEEK_OCR_MODEL", "deepseek-ocr:3b", "Free OCR."),
    }

    VISION_PROMPT = (
        "You are reading a photographed or scanned shopping/restaurant receipt. "
        "Transcribe every visible line of text into raw_text, top to bottom, "
        "keeping line breaks. Then extract the purchased line items exactly as "
        "printed (keep cryptic shorthand such as 'PPR,BELL GRN' as-is; do not "
        "expand it), each with its final line price. Weight/quantity detail "
        "lines (e.g. '1.97 lb @ .88 / lb') are not separate items. Report "
        "subtotal, tax and total as printed, or null when absent. Set readable "
        "to false if the image is too blurry or cut off to read the total."
    )

    _NULLABLE_NUMBER = {"anyOf": [{"type": "number"}, {"type": "null"}]}
    _NULLABLE_STRING = {"anyOf": [{"type": "string"}, {"type": "null"}]}
    RECEIPT_SCHEMA = {
        "type": "object",
        "properties": {
            "raw_text": {"type": "string"},
            "merchant": _NULLABLE_STRING,
            "date": _NULLABLE_STRING,
            "line_items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "price": _NULLABLE_NUMBER,
                    },
                    "required": ["name", "price"],
                    "additionalProperties": False,
                },
            },
            "subtotal": _NULLABLE_NUMBER,
            "tax": _NULLABLE_NUMBER,
            "total": _NULLABLE_NUMBER,
            "readable": {"type": "boolean"},
        },
        "required": ["raw_text", "merchant", "date", "line_items", "subtotal", "tax", "total", "readable"],
        "additionalProperties": False,
    }


# --------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------


@app.function
def ensure_receipts(folder: Path) -> Path:
    """Extract the sample-receipt zip(s) next to `folder` when it has no images yet."""
    folder.mkdir(parents=True, exist_ok=True)
    if any(p.suffix.lower() in {".jpg", ".jpeg", ".png"} for p in folder.iterdir()):
        return folder
    for zpath in sorted(folder.parent.glob("*.zip")):
        with zipfile.ZipFile(zpath) as zf:
            for member in zf.namelist():
                name = Path(member).name
                if member.startswith("__MACOSX") or name.startswith("."):
                    continue
                if Path(name).suffix.lower() in {".jpg", ".jpeg", ".png"}:
                    (folder / name).write_bytes(zf.read(member))
    return folder


@app.function
def float_or_none(value):
    try:
        return float(value) if value not in (None, "") else None
    except ValueError:
        return None


@app.function
def load_receipts(folder: Path) -> list[dict]:
    """Images in `folder`, tagged from labels.csv
    (filename,condition,expected_total,expected_item_count,notes)."""
    labels = {}
    if (folder / "labels.csv").exists():
        with (folder / "labels.csv").open(newline="") as f:
            labels = {row["filename"]: row for row in csv.DictReader(f)}
    receipts = []
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        with Image.open(path) as im:
            width, height = im.size
        label = labels.get(path.name, {})
        receipts.append(
            {
                "receipt": path.name,
                "path": path,
                "condition": label.get("condition") or "unlabeled",
                "expected_total": float_or_none(label.get("expected_total")),
                "expected_item_count": float_or_none(label.get("expected_item_count")),
                "width": width,
                "height": height,
                "long_receipt": height >= LONG_RECEIPT_PX,
            }
        )
    return receipts


@app.function
def degrade_to_messy_photo(image_bytes: bytes, seed: int) -> bytes:
    """Simulate a hand-held phone photo: tilt, blur, shadow, noise, low contrast, JPEG."""
    rng = random.Random(seed)
    im = Image.open(io.BytesIO(image_bytes)).convert("L")
    im = ImageOps.expand(im, border=40, fill=255)
    im = im.rotate(rng.uniform(-5, 5), expand=True, fillcolor=235, resample=Image.Resampling.BILINEAR)
    w, h = im.size
    shear = rng.uniform(-0.04, 0.04)
    im = im.transform((w, h), Image.Transform.AFFINE, (1, shear, -shear * h / 2, 0, 1, 0), fillcolor=235)
    im = im.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.8, 1.6)))
    # Shadow falling across the receipt from one side.
    low = int(255 * rng.uniform(0.55, 0.75))
    shadow = Image.linear_gradient("L").rotate(90 if rng.random() < 0.5 else -90).resize((w, h))
    shadow = shadow.point(lambda v: low + v * (255 - low) // 255)
    im = ImageChops.multiply(im, shadow)
    # Sensor noise (effect_noise is centred on 128).
    im = ImageChops.add(im, Image.effect_noise((w, h), 12), scale=1.0, offset=-128)
    im = ImageEnhance.Contrast(im).enhance(rng.uniform(0.6, 0.85))
    # Warm paper tint and phone-camera JPEG compression.
    rgb = Image.merge("RGB", (im, im.point(lambda v: int(v * 0.97)), im.point(lambda v: int(v * 0.9))))
    out = io.BytesIO()
    rgb.save(out, format="JPEG", quality=rng.randint(30, 50))
    return out.getvalue()


# --------------------------------------------------------------------------
# Extraction and scoring (pure functions)
# --------------------------------------------------------------------------


@app.function
def extract_from_text(text: str) -> dict:
    """Heuristic receipt parser for OCR-only backends (no LLM).

    Returns line items (name, price), subtotal, tax and total. The vision
    backends return the same shape from the model, so both are scored alike.
    """
    price_re = re.compile(r"(-?\$?\d{0,5}[.,]\d{2})\s*-?\s*(?:[A-Z]{1,2})?\s*$")
    skip = re.compile(
        r"SUBTOTAL|SUB TOTAL|\bTAX\b|TOTAL|BALANCE|CHANGE|CASH|TENDER|PAYMENT|"
        r"AMOUNT|CARD|DEBIT|CREDIT|VISA|MASTERCARD|SAVINGS|YOU SAVED|ITEMS|"
        r"APPRVL|AUTH|REF",
        re.IGNORECASE,
    )
    items, subtotal, tax, total, fallback_total = [], None, None, None, None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        match = price_re.search(line)
        if not match:
            continue
        value = float(match.group(1).replace("$", "").replace(",", "."))
        label = line[: match.start()].strip()
        upper = label.upper()
        if re.search(r"SUB\s*TOTAL", upper):
            subtotal = subtotal if subtotal is not None else value
        elif re.search(r"\bTAX\b", upper):
            tax = tax if tax is not None else value
        elif re.search(r"\bTOTAL\b", upper):
            total = total if total is not None else value
        elif re.search(r"BALANCE|AMOUNT DUE|PAYMENT AMOUNT", upper):
            fallback_total = fallback_total if fallback_total is not None else value
        elif "@" in line or skip.search(upper) or not re.search(r"[A-Za-z]{2}", label):
            continue
        else:
            # Drop trailing UPC/PLU codes so names are comparable across backends.
            name = re.sub(r"(\s+[\d\-]{4,}\S*)+$", "", label).strip(" .-")
            if name:
                items.append({"name": name, "price": value})
    total = total if total is not None else fallback_total
    return {
        "line_items": items,
        "subtotal": subtotal,
        "tax": tax,
        "total": total,
        "readable": bool(items) or total is not None,
    }


@app.function
def shorthand_ratio(names: list[str]) -> float:
    """Share of item-name tokens that look like grocery shorthand (BRY, PPR,BELL)."""
    tokens = [t for n in names for t in n.split() if re.search(r"[A-Za-z]", t)]
    if not tokens:
        return 0.0

    def is_shorthand(token):
        letters = re.sub(r"[^A-Za-z]", "", token)
        vowels = sum(c in "AEIOUaeiou" for c in letters)
        return ("," in token or "/" in token) or (2 <= len(letters) <= 5 and vowels <= 1)

    return sum(is_shorthand(t) for t in tokens) / len(tokens)


@app.function
def as_number(value) -> float | None:
    """A number, or a string like "$1,196.28"; anything else is None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        return float_or_none(value.replace("$", "").replace(",", "").strip())
    return None


@app.function
def normalize_extraction(data):
    """Map common schema drift (models that ignore the JSON schema) onto the
    receipt schema: items/lineItems -> line_items, description/item -> name,
    amount/total -> price. Values are left as-is; score() converts amounts."""
    if not isinstance(data, dict):
        return None
    out = dict(data)
    if not out.get("line_items"):
        for alias in ("items", "lineItems", "line items", "products"):
            if isinstance(out.get(alias), list):
                out["line_items"] = out.pop(alias)
                break
    items = []
    for item in out.get("line_items") or []:
        if isinstance(item, dict):
            name = next((item[k] for k in ("name", "description", "item", "product") if item.get(k)), "")
            price = next((item[k] for k in ("price", "amount", "total", "line_total") if k in item), None)
            items.append({"name": str(name), "price": price})
    out["line_items"] = items
    return out


@app.function
def score(extraction: dict | None, receipt: dict) -> dict:
    """Ground-truth-free checks, plus label checks where labels.csv has values."""
    ex = extraction or {}
    items = [i for i in (ex.get("line_items") or []) if isinstance(i, dict)]
    # Models that ignore the schema may send amounts as strings ("$196.28").
    prices = [p for p in (as_number(i.get("price")) for i in items) if p is not None]
    items_sum = round(sum(prices), 2) if prices else None
    total, subtotal, tax = (as_number(ex.get(k)) for k in ("total", "subtotal", "tax"))
    target = subtotal if subtotal is not None else (total - (tax or 0) if total is not None else None)
    sum_check = None if items_sum is None or target is None else abs(items_sum - target) <= 0.05
    exp_total, exp_count = receipt.get("expected_total"), receipt.get("expected_item_count")
    return {
        "readable": bool(ex.get("readable")) and total is not None,
        "total": total,
        "item_count": len(items),
        "items_sum": items_sum,
        "sum_check": sum_check,
        "total_correct": None if exp_total is None or total is None else abs(total - exp_total) <= 0.01,
        "item_count_error": None if exp_count is None else int(len(items) - exp_count),
        "shorthand_ratio": round(shorthand_ratio([i.get("name", "") for i in items]), 2),
    }


@app.function
def estimate_cost(provider: str, input_tokens, output_tokens, pages) -> float:
    price = PRICES.get(provider, {})
    if "per_page" in price:
        return price["per_page"] * (pages or 1)
    return (input_tokens or 0) / 1e6 * price.get("in_per_mtok", 0) + (output_tokens or 0) / 1e6 * price.get(
        "out_per_mtok", 0
    )


@app.function
def rate(values) -> float | None:
    """Mean of booleans, ignoring None (no data); None when nothing to average."""
    known = [bool(v) for v in values if v is not None]
    return round(sum(known) / len(known), 2) if known else None


@app.function
def summarize(rows: list[dict], keys: tuple[str, ...]) -> list[dict]:
    """Group result rows by `keys` and compute the comparison metrics."""
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    out = []
    for key, group in sorted(groups.items(), key=lambda kv: tuple(str(k) for k in kv[0])):
        fresh = [r["latency_s"] for r in group if not r["cached"] and r["error"] is None]
        out.append(
            dict(zip(keys, key))
            | {
                "n": len(group),
                "readable_rate": rate(r["readable"] for r in group),
                "sum_check_rate": rate(r["sum_check"] for r in group),
                "total_correct_rate": rate(r["total_correct"] for r in group),
                "median_latency_s": round(statistics.median(fresh), 2) if fresh else None,
                "usd_per_1000": round(1000 * statistics.fmean(r["cost_usd"] for r in group), 3),
                "errors": sum(r["error"] is not None for r in group),
            }
        )
    return out


# --------------------------------------------------------------------------
# Backends
# --------------------------------------------------------------------------


@app.function
def data_url(image_bytes: bytes, mime: str) -> str:
    return f"data:{mime};base64,{base64.standard_b64encode(image_bytes).decode()}"


@app.function
def liteparse_status(backend: str):
    try:
        from liteparse import models
    except ImportError:
        return False, "liteparse not installed"
    if backend == "ocria-nano" and "ocria-nano" not in {m.name for m in models.list() if m.complete}:
        return False, "weights missing: use the download button below (one-time, ~110 MB)"
    return True, "local CPU, offline"


@app.function
def run_liteparse(backend: str, image_bytes: bytes, mime: str, _parsers={}) -> dict:
    from liteparse import LiteParse

    parser = _parsers.get(backend)
    if parser is None:  # reuse the parser so model load is paid once
        parser = _parsers[backend] = LiteParse(ocr_backend=backend, output_format="text", quiet=True)
    result = parser.parse(image_bytes)
    return {"raw_text": result.text, "extraction": None, "pages": result.total_pages or 1}


@app.function
def run_claude(image_bytes: bytes, mime: str) -> dict:
    import anthropic

    client = anthropic.Anthropic()
    response = client.messages.create(
        model=os.environ.get("CLAUDE_MODEL", "claude-haiku-5-5"),
        max_tokens=16000,
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": RECEIPT_SCHEMA}},
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": mime,
                            "data": base64.standard_b64encode(image_bytes).decode(),
                        },
                    },
                    {"type": "text", "text": VISION_PROMPT},
                ],
            }
        ],
    )
    if response.stop_reason in ("refusal", "max_tokens"):
        raise RuntimeError(f"stop_reason={response.stop_reason}")
    data = json.loads(next(b.text for b in response.content if b.type == "text"))
    return {
        "raw_text": data.get("raw_text", ""),
        "extraction": data,
        "input_tokens": response.usage.input_tokens,
        "output_tokens": response.usage.output_tokens,
    }


@app.function
def run_gemini(image_bytes: bytes, mime: str) -> dict:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
    response = client.models.generate_content(
        model=os.environ.get("GEMINI_MODEL", "gemini-3-flash-preview"),
        contents=[types.Part.from_bytes(data=image_bytes, mime_type=mime), VISION_PROMPT],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_json_schema=RECEIPT_SCHEMA,
        ),
    )
    data = json.loads(response.text)
    usage = response.usage_metadata
    return {
        "raw_text": data.get("raw_text", ""),
        "extraction": data,
        "input_tokens": getattr(usage, "prompt_token_count", None),
        "output_tokens": (getattr(usage, "candidates_token_count", 0) or 0)
        + (getattr(usage, "thoughts_token_count", 0) or 0),
    }


@app.function
def run_mistral(image_bytes: bytes, mime: str) -> dict:
    """Mistral OCR plus a document annotation in the shared receipt schema.

    Its markdown puts labels and amounts on separate lines, so the heuristic text
    parser cannot pair them; the annotation gives a like-for-like extraction."""
    from mistralai.client import Mistral

    schema = {
        **RECEIPT_SCHEMA,
        "properties": {k: v for k, v in RECEIPT_SCHEMA["properties"].items() if k != "raw_text"},
        "required": [k for k in RECEIPT_SCHEMA["required"] if k != "raw_text"],
    }
    client = Mistral(api_key=os.environ["MISTRAL_API_KEY"])
    response = client.ocr.process(
        model=os.environ.get("MISTRAL_OCR_MODEL", "mistral-ocr-latest"),
        document={"type": "image_url", "image_url": data_url(image_bytes, mime)},
        document_annotation_format={
            "type": "json_schema",
            "json_schema": {"name": "receipt", "schema": schema, "strict": True},
        },
    )
    raw_text = "\n\n".join(p.markdown for p in response.pages)
    extraction = json.loads(response.document_annotation) if response.document_annotation else None
    return {"raw_text": raw_text, "extraction": extraction, "pages": response.usage_info.pages_processed}


@app.function
def run_ollama_ocr(provider: str, image_bytes: bytes, mime: str) -> dict:
    """An OCR model on a local Ollama server. Text-only output goes through the
    heuristic parser, like Tesseract and OCRia-nano. Output is capped so a model
    that loops (or a slow CPU) cannot stall the batch forever."""
    from ollama import Client

    env_var, default, prompt = LOCAL_OLLAMA_OCR[provider]
    client = Client(host=os.environ["OLLAMA_LOCAL_URL"], timeout=float(os.environ.get("OLLAMA_LOCAL_TIMEOUT", 900)))
    response = client.chat(
        model=os.environ.get(env_var, default),
        messages=[{"role": "user", "content": prompt, "images": [image_bytes]}],
        options={"temperature": 0, "num_predict": 1536},
    )
    return {"raw_text": response.message.content, "extraction": None}


@app.function
def ollama_local_status(provider: str):
    env_var, default, _ = LOCAL_OLLAMA_OCR[provider]
    model = os.environ.get(env_var, default)
    url = os.environ.get("OLLAMA_LOCAL_URL")
    if not url:
        return False, f"set OLLAMA_LOCAL_URL to a local Ollama server with {model} pulled"
    try:
        from ollama import Client

        names = {m.model for m in Client(host=url, timeout=5).list().models}
    except Exception as exc:  # server down or unreachable
        return False, f"Ollama at {url} unreachable: {type(exc).__name__}"
    return (True, f"{model} on {url}") if model in names else (False, f"{model} not pulled on {url}")


@app.function
def parse_json_reply(text: str) -> dict:
    """JSON from a model reply that may wrap it in a ```json fence or add prose."""
    body = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text.strip())
    try:
        return json.loads(body)
    except json.JSONDecodeError:
        start, end = body.find("{"), body.rfind("}")
        if start == -1 or end <= start:
            raise
        return json.loads(body[start : end + 1])


@app.function
def run_ollama_cloud(image_bytes: bytes, mime: str) -> dict:
    """A vision model on Ollama Cloud, returning the shared receipt JSON."""
    from ollama import Client

    client = Client(
        host="https://ollama.com",
        headers={"Authorization": f"Bearer {os.environ['OLLAMA_API_KEY']}"},
        timeout=300,
    )
    response = client.chat(
        model=os.environ.get("OLLAMA_CLOUD_MODEL", "deepseek-v4.1-flash"),
        messages=[{"role": "user", "content": VISION_PROMPT, "images": [image_bytes]}],
        format=RECEIPT_SCHEMA,
        options={"temperature": 0},
    )
    # Cloud models may ignore `format` and fence the JSON in markdown.
    data = parse_json_reply(response.message.content or "")
    return {
        "raw_text": data.get("raw_text", ""),
        "extraction": data,
        "input_tokens": response.prompt_eval_count,
        "output_tokens": response.eval_count,
    }


@app.function
def env_status(*keys):
    found = [k for k in keys if os.environ.get(k)]
    return (True, f"{found[0]} set") if found else (False, f"set {' or '.join(keys)} to enable")


@app.function
def anthropic_status():
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return True, "Anthropic credentials set"
    if (Path.home() / ".config" / "anthropic").exists():
        return True, "ant auth profile found"
    return False, "set ANTHROPIC_API_KEY (or run `ant auth login`) to enable"


@app.function
def provider_registry() -> dict:
    """name -> (kind, tier, status_fn, run_fn). kind: ocr = text only, vision = LLM JSON."""
    return {
        "ocria-nano": ("ocr", "local offline baseline", lambda: liteparse_status("ocria-nano"),
                       lambda b, m: run_liteparse("ocria-nano", b, m)),
        "tesseract": ("ocr", "local offline comparison", lambda: liteparse_status("tesseract"),
                      lambda b, m: run_liteparse("tesseract", b, m)),
        "deepseek-ocr-ollama": ("ocr", "local OCR model (Ollama)", lambda: ollama_local_status("deepseek-ocr-ollama"),
                                lambda b, m: run_ollama_ocr("deepseek-ocr-ollama", b, m)),
        "deepseek-v4.1-flash-ollama-cloud": ("vision", "dev vision (Ollama Cloud)", lambda: env_status("OLLAMA_API_KEY"),
                                             run_ollama_cloud),
        "gemini-3-flash": ("vision", "production", lambda: env_status("GEMINI_API_KEY", "GOOGLE_API_KEY"),
                           run_gemini),
        "claude-haiku": ("vision", "production", anthropic_status, run_claude),
        "mistral-ocr": ("vision", "production OCR fallback (+ annotations)", lambda: env_status("MISTRAL_API_KEY"),
                        run_mistral),
    }


@app.function
def run_one(provider: str, run_fn, image_bytes: bytes, mime: str, cache_dir: Path) -> dict:
    """Run a backend on one image, with an on-disk JSON cache keyed by image hash."""
    digest = hashlib.sha256(image_bytes).hexdigest()[:16]
    cache_path = cache_dir / provider / f"{digest}-{PROMPT_VERSION}.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text()) | {"cached": True}
    started = time.perf_counter()
    try:
        out, error = run_fn(image_bytes, mime), None
    except Exception as exc:  # one failing backend must not stop the batch
        out, error = {"raw_text": "", "extraction": None}, f"{type(exc).__name__}: {exc}"[:300]
    latency = time.perf_counter() - started
    if out.get("extraction") is None and out.get("raw_text"):
        out["extraction"] = extract_from_text(out["raw_text"])
    out["extraction"] = normalize_extraction(out.get("extraction"))
    record = {
        "raw_text": out.get("raw_text", ""),
        "extraction": out.get("extraction"),
        "latency_s": round(latency, 2),
        "input_tokens": out.get("input_tokens"),
        "output_tokens": out.get("output_tokens"),
        "cost_usd": estimate_cost(provider, out.get("input_tokens"), out.get("output_tokens"), out.get("pages")),
        "error": error,
    }
    if error is None:  # never cache failures, so a retry re-runs them
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(record, indent=1))
    return record | {"cached": False}


# --------------------------------------------------------------------------
# Notebook UI
# --------------------------------------------------------------------------


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Rana V1 — OCR & vision backend evaluation

    Research notebook for [issue #20](https://github.com/nicksspirit/rana/issues/20).
    It runs each candidate backend on the sample receipts and compares
    **raw text, extracted line items and totals, latency, and estimated cost**,
    split by **clean scans vs messy photos**.

    * Local backends (`OCRia-nano-1` via LiteParse, Tesseract) run on CPU, fully offline.
    * Cloud backends run only when their key is set; otherwise they are skipped.
    * Results are cached in `data/ocr_eval_cache/`, so re-runs are free and fast.
    * OCR-only backends (OCRia-nano, Tesseract, DeepSeek-OCR) go through a heuristic
      text parser; vision LLMs and Mistral OCR (document annotations) return
      structured JSON in the same receipt schema.
    """)
    return


@app.cell
def _():
    repo_root = Path(mo.notebook_dir()).parent
    folder_input = mo.ui.text(
        value=str(repo_root / "data" / "sample_receipts"),
        label="Receipt folder (JPG/PNG + optional labels.csv)",
        full_width=True,
    )
    folder_input
    return folder_input, repo_root


@app.cell
def _(folder_input, repo_root):
    receipt_folder = ensure_receipts(Path(folder_input.value).expanduser())
    receipts = load_receipts(receipt_folder)
    cache_dir = repo_root / "data" / "ocr_eval_cache"
    mo.vstack(
        [
            mo.md(
                f"**{len(receipts)} receipts** in `{receipt_folder}` — "
                f"{sum(r['long_receipt'] for r in receipts)} long (≥{LONG_RECEIPT_PX}px). "
                "Tag each one in `labels.csv` (`condition` = `clean_scan` / `messy_photo`; "
                "`expected_total` and `expected_item_count` turn on accuracy checks)."
            ),
            mo.ui.table(
                [{k: v for k, v in r.items() if k != "path"} for r in receipts], selection=None, page_size=6
            ),
        ]
    )
    return cache_dir, receipts


@app.cell
def _():
    pull_button = mo.ui.run_button(label="Download OCRia-nano weights (one-time, ~110 MB)")
    return (pull_button,)


@app.cell
def _(pull_button):
    pull_message = None
    if pull_button.value:
        from liteparse import models as _models

        with mo.status.spinner("Downloading OCRia-nano…"):
            _models.pull("ocria-nano")
        pull_message = mo.md("OCRia-nano installed. It now runs offline.")
    return (pull_message,)


@app.cell
def _(pull_button, pull_message):
    registry = provider_registry()
    status_rows = []
    for _name, (_kind, _tier, _status_fn, _run_fn) in registry.items():
        _ok, _reason = _status_fn()
        status_rows.append({"provider": _name, "tier": _tier, "kind": _kind, "ready": _ok, "status": _reason})
    ready_providers = [r["provider"] for r in status_rows if r["ready"]]
    _items = [mo.md("### Backends"), mo.ui.table(status_rows, selection=None)]
    if not liteparse_status("ocria-nano")[0]:
        _items.append(pull_button)
    if pull_message is not None:
        _items.append(pull_message)
    mo.vstack(_items)
    return ready_providers, registry


@app.cell
def _(ready_providers, receipts, registry):
    provider_select = mo.ui.multiselect(
        options=list(registry),
        value=ready_providers,
        label="Backends to run (unready ones are skipped)",
    )
    limit_slider = mo.ui.slider(
        1, max(1, len(receipts)), value=min(6, len(receipts)), label="Receipts", show_value=True
    )
    messy_toggle = mo.ui.checkbox(
        value=True, label="Also run synthetic messy-photo copies (blur, tilt, shadow, noise, JPEG)"
    )
    run_button = mo.ui.run_button(label="Run evaluation")
    mo.vstack(
        [
            mo.md("### Run"),
            mo.hstack([provider_select, limit_slider], justify="start", gap=2),
            messy_toggle,
            mo.md(
                "_Cloud runs cost money; cached results are reused. "
                "OCRia-nano's first call also loads the model, so expect a slow first receipt._"
            ),
            run_button,
        ]
    )
    return limit_slider, messy_toggle, provider_select, run_button


@app.cell
def _(
    cache_dir,
    limit_slider,
    messy_toggle,
    provider_select,
    ready_providers,
    receipts,
    registry,
    run_button,
):
    mo.stop(not run_button.value, mo.md("Press **Run evaluation** to start."))

    _selected = [p for p in provider_select.value if p in ready_providers]
    _skipped = [p for p in provider_select.value if p not in ready_providers]

    # Each receipt as-is, plus an optional synthetic messy copy.
    images = {}
    for _i, _r in enumerate(receipts[: limit_slider.value]):
        _bytes = _r["path"].read_bytes()
        _mime = "image/png" if _r["path"].suffix.lower() == ".png" else "image/jpeg"
        images[(_r["receipt"], "original")] = (_r, _r["condition"], _bytes, _mime)
        if messy_toggle.value:
            images[(_r["receipt"], "synthetic_messy")] = (
                _r,
                "messy_photo (synthetic)",
                degrade_to_messy_photo(_bytes, seed=_i),
                "image/jpeg",
            )

    _jobs = [(p, key) for key in images for p in _selected]
    results, records = [], {}
    for _provider, _key in mo.status.progress_bar(_jobs, title="Running backends", show_eta=True):
        _r, _condition, _bytes, _mime = images[_key]
        _rec = run_one(_provider, registry[_provider][3], _bytes, _mime, cache_dir)
        records[(_provider, *_key)] = _rec
        results.append(
            {
                "provider": _provider,
                "receipt": _key[0],
                "variant": _key[1],
                "condition": _condition,
                "long_receipt": _r["long_receipt"],
                "latency_s": _rec["latency_s"],
                "cost_usd": _rec["cost_usd"],
                "cached": _rec["cached"],
                "error": _rec["error"],
                **score(_rec["extraction"], _r),
            }
        )
    if results:
        with (cache_dir / "results.csv").open("w", newline="") as _f:
            _w = csv.DictWriter(_f, fieldnames=list(results[0]))
            _w.writeheader()
            _w.writerows(results)
    mo.md(
        f"Ran **{len(_selected)}** backends on **{len(images)}** images ({len(_jobs)} calls). "
        + (f"Skipped (not configured): {', '.join(_skipped)}." if _skipped else "")
    )
    return images, records, results


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Summary by backend and condition

    * **readable** — a total was found (and the model did not flag the image unreadable).
    * **sum_check** — line items add up to the subtotal (or total − tax) within 5¢.
      This needs no ground truth, so it is the main accuracy proxy.
    * **total_correct** — matches `expected_total` in `labels.csv` (labeled receipts only).
    * Latency counts only fresh (uncached, successful) calls; cost is per 1,000 receipts.
    """)
    return


@app.cell
def _(results):
    mo.stop(not results)
    summary = summarize(results, ("provider", "condition"))
    mo.ui.table(summary, selection=None)
    return (summary,)


@app.cell
def _(results, summary):
    mo.stop(not results)
    _rate = (
        alt.Chart(alt.Data(values=[s | {"sum_check_rate": s["sum_check_rate"] or 0} for s in summary]))
        .mark_bar()
        .encode(
            x=alt.X("provider:N", title=None),
            xOffset="condition:N",
            y=alt.Y("sum_check_rate:Q", title="Items add up to total", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("condition:N", title="Condition"),
            tooltip=["provider:N", "condition:N", alt.Tooltip("sum_check_rate:Q", format=".0%")],
        )
        .properties(width=360, height=240, title="Extraction consistency")
    )
    _fresh = [r for r in results if not r["cached"] and r["error"] is None]
    _latency = (
        alt.Chart(alt.Data(values=_fresh))
        .mark_boxplot()
        .encode(
            x=alt.X("provider:N", title=None),
            y=alt.Y("latency_s:Q", title="Seconds per receipt"),
            color=alt.Color("condition:N", title="Condition"),
        )
        .properties(width=360, height=240, title="Latency (fresh calls)")
    )
    (_rate | _latency) if _fresh else _rate
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Failure modes

    `sum_check` pass rate on the slices issue #20 cares about: messy photos,
    long receipts (≥1500px), and shorthand-heavy receipts (≥30% of item tokens
    look like `PPR,BELL` / `BRY` in at least one backend's read).
    """)
    return


@app.cell
def _(results):
    mo.stop(not results)
    _shorthand = {}
    for _row in results:
        _shorthand[_row["receipt"]] = max(_shorthand.get(_row["receipt"], 0), _row["shorthand_ratio"])
    _slices = {
        "all": lambda r: True,
        "clean scans": lambda r: r["variant"] == "original",
        "messy photos": lambda r: r["variant"] == "synthetic_messy",
        "long receipts": lambda r: r["long_receipt"],
        "shorthand-heavy": lambda r: _shorthand[r["receipt"]] >= 0.3,
    }
    failure_modes = []
    for _provider in sorted({r["provider"] for r in results}):
        _rows = [r for r in results if r["provider"] == _provider]
        failure_modes.append(
            {"provider": _provider}
            | {
                f"{_name} (n={sum(map(_fn, _rows))})": rate(r["sum_check"] for r in _rows if _fn(r))
                for _name, _fn in _slices.items()
            }
        )
    _unreadable = [
        {k: r[k] for k in ("provider", "receipt", "variant", "error")}
        for r in results
        if not r["readable"] or r["error"]
    ]
    mo.vstack(
        [
            mo.md("**sum_check pass rate by slice**"),
            mo.ui.table(failure_modes, selection=None),
            mo.md(f"**Unreadable or errored calls: {len(_unreadable)}**"),
            mo.ui.table(_unreadable, selection=None, page_size=8) if _unreadable else mo.md("None."),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## Receipt explorer
    Pick a receipt to see the image beside each backend's raw text and extraction.
    """)
    return


@app.cell
def _(images):
    mo.stop(not images)
    _options = {f"{name} · {variant}": (name, variant) for name, variant in images}
    receipt_picker = mo.ui.dropdown(options=_options, value=next(iter(_options)), label="Receipt", searchable=True)
    receipt_picker
    return (receipt_picker,)


@app.cell
def _(images, receipt_picker, records, results):
    _name, _variant = receipt_picker.value
    _r, _condition, _bytes, _mime = images[(_name, _variant)]
    _tabs = {}
    for _row in results:
        if (_row["receipt"], _row["variant"]) != (_name, _variant):
            continue
        _rec = records[(_row["provider"], _name, _variant)]
        _ex = _rec["extraction"] or {}
        _metrics = mo.md(
            f"total **{_row['total']}** · items {_row['item_count']} (sum {_row['items_sum']}) · "
            f"sum_check **{_row['sum_check']}** · {_rec['latency_s']}s · ${_rec['cost_usd']:.5f}"
            + (f"\n\n⚠️ `{_rec['error']}`" if _rec["error"] else "")
        )
        _tabs[_row["provider"]] = mo.vstack(
            [
                _metrics,
                mo.hstack(
                    [
                        mo.vstack([mo.md("**Raw text**"), mo.plain_text(_rec["raw_text"] or "(empty)")]),
                        mo.vstack(
                            [
                                mo.md(
                                    f"**Line items** · subtotal {_ex.get('subtotal')} · "
                                    f"tax {_ex.get('tax')} · total {_ex.get('total')}"
                                ),
                                mo.ui.table(_ex.get("line_items") or [], selection=None, page_size=40),
                            ]
                        ),
                    ],
                    widths=[1, 1],
                    align="start",
                ),
            ]
        )
    mo.hstack(
        [
            mo.vstack([mo.md(f"**{_condition}** · {_r['width']}×{_r['height']}px"), mo.image(_bytes, width=380)]),
            mo.ui.tabs(_tabs) if _tabs else mo.md("No results for this receipt."),
        ],
        widths=[1, 3],
        align="start",
    )
    return


if __name__ == "__main__":
    app.run()
