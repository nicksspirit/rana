from __future__ import annotations

import argparse
import csv
import io
import json
import re
import tempfile
import time
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import httpx
from fastapi.testclient import TestClient
from PIL import Image

from rana.app import create_app
from rana.config import LOCAL_PROVIDER_NAME, load_settings
from rana.filestore import InMemoryFileStore
from rana.schemas import ReceiptExtraction, ReceiptOut

_MIME_BY_SUFFIX: dict[str, str] = {
    ".pdf": "application/pdf",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
}


@dataclass(frozen=True)
class BenchmarkLabel:
    filename: str
    condition: str = "clean_scan"
    expected_raw_text: str | None = None
    expected_line_items: tuple[str, ...] = ()
    expected_normalized_names: tuple[str, ...] = ()
    expected_merchant: str | None = None
    expected_total: float | None = None
    expected_item_count: int | None = None


@dataclass(frozen=True)
class ReceiptScore:
    filename: str
    condition: str
    readable: bool
    raw_text_score: float | None
    line_items_match_rate: float | None
    item_count_correct: bool | None
    item_count_error: int | None
    total_correct: bool | None
    normalized_names_match_rate: float | None
    merchant_correct: bool | None
    latency_s: float
    status: str
    error: str | None = None


@dataclass(frozen=True)
class DimensionSummary:
    total_cases: int
    readable_count: int
    readability_rate: float
    error_count: int
    raw_text_evaluated: int
    raw_text_score: float | None
    line_items_evaluated: int
    line_items_match_rate: float | None
    item_count_evaluated: int
    item_count_accuracy: float | None
    mean_item_count_error: float | None
    total_evaluated: int
    total_accuracy: float | None
    normalized_names_evaluated: int
    normalized_names_accuracy: float | None
    merchant_evaluated: int
    merchant_accuracy: float | None
    mean_latency_s: float


@dataclass(frozen=True)
class ExactHashTrialResult:
    total_files: int
    identical_pairs_tested: int
    identical_matches: int
    recompressed_pairs_tested: int
    recompressed_distinct: int
    exact_match_rate: float
    passed: bool


@dataclass(frozen=True)
class BenchmarkReport:
    dataset_name: str
    provider: str
    overall: DimensionSummary
    by_condition: Mapping[str, DimensionSummary]
    scores: tuple[ReceiptScore, ...]
    exact_hash_trial: ExactHashTrialResult | None = None


def _norm_text(value: str | None) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (value or "").lower()).strip()


def _tokenize(value: str | None) -> list[str]:
    return re.findall(r"[a-z0-9]+", (value or "").lower())


def _token_f1(expected: str, actual: str) -> float:
    exp_tokens = _tokenize(expected)
    act_tokens = _tokenize(actual)
    if not exp_tokens and not act_tokens:
        return 1.0
    if not exp_tokens or not act_tokens:
        return 0.0
    exp_counts = Counter(exp_tokens)
    act_counts = Counter(act_tokens)
    overlap = sum((exp_counts & act_counts).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(act_tokens)
    recall = overlap / len(exp_tokens)
    return round(2.0 * precision * recall / (precision + recall), 4)


def _match_name_list(expected: Sequence[str], actual: Sequence[str]) -> float:
    if not expected:
        return 1.0
    norm_actual = [_norm_text(a) for a in actual if _norm_text(a)]
    used: set[int] = set()
    hits = 0
    for exp_raw in expected:
        exp = _norm_text(exp_raw)
        if not exp:
            continue
        for idx, act in enumerate(norm_actual):
            if idx in used:
                continue
            matched = exp == act or (
                len(exp) >= 3 and len(act) >= 3 and (exp in act or act in exp)
            )
            if matched:
                used.add(idx)
                hits += 1
                break
    return round(hits / len(expected), 4)


def _parse_optional_float(raw: str | None) -> float | None:
    if raw is None or not raw.strip():
        return None
    cleaned = raw.strip().lstrip("$").replace(",", "")
    return float(cleaned)


def _parse_optional_int(raw: str | None) -> int | None:
    if raw is None or not raw.strip():
        return None
    return int(float(raw.strip()))


def _parse_delimited_list(raw: str | None) -> tuple[str, ...]:
    if raw is None or not raw.strip():
        return ()
    return tuple(part.strip() for part in re.split(r"[|;]", raw) if part.strip())


def load_benchmark_labels(labels_csv: Path) -> tuple[BenchmarkLabel, ...]:
    """Load golden benchmark labels from any UTF-8 (with or without BOM) CSV file."""
    labels: list[BenchmarkLabel] = []
    with labels_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            filename = (
                row.get("filename") or row.get("file") or row.get("image") or ""
            ).strip()
            if not filename:
                continue
            condition = (row.get("condition") or "clean_scan").strip() or "clean_scan"
            raw_text = (
                row.get("expected_raw_text") or row.get("raw_text") or ""
            ).strip() or None
            line_items = _parse_delimited_list(
                row.get("expected_line_items") or row.get("line_items")
            )
            normalized_names = _parse_delimited_list(
                row.get("expected_normalized_names") or row.get("normalized_names")
            )
            merchant = (
                row.get("expected_merchant") or row.get("merchant") or ""
            ).strip() or None
            total = _parse_optional_float(row.get("expected_total") or row.get("total"))
            item_count = _parse_optional_int(
                row.get("expected_item_count") or row.get("item_count")
            )
            labels.append(
                BenchmarkLabel(
                    filename=filename,
                    condition=condition,
                    expected_raw_text=raw_text,
                    expected_line_items=line_items,
                    expected_normalized_names=normalized_names,
                    expected_merchant=merchant,
                    expected_total=total,
                    expected_item_count=item_count,
                )
            )
    return tuple(labels)


def score_receipt_extraction(
    label: BenchmarkLabel,
    extraction: ReceiptExtraction | ReceiptOut | None,
    *,
    latency_s: float,
    status: str,
    error: str | None = None,
) -> ReceiptScore:
    """Score a receipt across raw_text, line_items, totals, and normalized_names."""
    readable = status == "ok" and extraction is not None

    if label.expected_raw_text is not None:
        raw_text_score: float | None = (
            _token_f1(label.expected_raw_text, extraction.raw_text)
            if readable and extraction is not None
            else 0.0
        )
    else:
        raw_text_score = (
            1.0
            if (readable and extraction is not None and bool(extraction.raw_text.strip()))
            else 0.0
        )

    line_items_match_rate: float | None = None
    if label.expected_line_items:
        line_items_match_rate = (
            _match_name_list(
                label.expected_line_items,
                [item.name for item in extraction.line_items],
            )
            if readable and extraction is not None
            else 0.0
        )

    expected_count = (
        label.expected_item_count
        if label.expected_item_count is not None
        else (len(label.expected_line_items) if label.expected_line_items else None)
    )
    item_count_correct: bool | None = None
    item_count_error: int | None = None
    if expected_count is not None:
        if readable and extraction is not None:
            actual_count = len(extraction.line_items)
            item_count_error = abs(actual_count - expected_count)
            item_count_correct = item_count_error == 0
        else:
            item_count_error = expected_count
            item_count_correct = False

    total_correct: bool | None = None
    if label.expected_total is not None:
        total_correct = bool(
            readable
            and extraction is not None
            and extraction.total is not None
            and abs(float(extraction.total) - label.expected_total) <= 0.01
        )

    normalized_names_match_rate: float | None = None
    if label.expected_normalized_names:
        normalized_names_match_rate = (
            _match_name_list(
                label.expected_normalized_names,
                [
                    item.canonical_name
                    for item in extraction.line_items
                    if item.canonical_name
                ],
            )
            if readable and extraction is not None
            else 0.0
        )

    merchant_correct: bool | None = None
    if label.expected_merchant is not None:
        exp_m = _norm_text(label.expected_merchant)
        act_m = _norm_text(extraction.merchant if extraction else None)
        merchant_correct = bool(
            readable
            and exp_m
            and act_m
            and (
                exp_m == act_m or (len(act_m) >= 3 and (exp_m in act_m or act_m in exp_m))
            )
        )

    return ReceiptScore(
        filename=label.filename,
        condition=label.condition,
        readable=readable,
        raw_text_score=raw_text_score,
        line_items_match_rate=line_items_match_rate,
        item_count_correct=item_count_correct,
        item_count_error=item_count_error,
        total_correct=total_correct,
        normalized_names_match_rate=normalized_names_match_rate,
        merchant_correct=merchant_correct,
        latency_s=round(float(latency_s), 4),
        status=status,
        error=error,
    )


def _mean_optional(values: Sequence[float | None]) -> tuple[int, float | None]:
    present = [v for v in values if v is not None]
    if not present:
        return 0, None
    return len(present), round(sum(present) / len(present), 4)


def _rate_optional(values: Sequence[bool | None]) -> tuple[int, float | None]:
    present = [v for v in values if v is not None]
    if not present:
        return 0, None
    return len(present), round(sum(1 for v in present if v) / len(present), 4)


def _summarize_scores(scores: Sequence[ReceiptScore]) -> DimensionSummary:
    total_cases = len(scores)
    readable_count = sum(1 for s in scores if s.readable)
    error_count = sum(1 for s in scores if s.status == "error")
    readability_rate = round(readable_count / total_cases, 4) if total_cases else 0.0

    raw_eval, raw_score = _mean_optional([s.raw_text_score for s in scores])
    li_eval, li_rate = _mean_optional([s.line_items_match_rate for s in scores])
    ic_eval, ic_acc = _rate_optional([s.item_count_correct for s in scores])
    _, mean_ic_err = _mean_optional(
        [
            float(s.item_count_error) if s.item_count_error is not None else None
            for s in scores
        ]
    )
    t_eval, t_acc = _rate_optional([s.total_correct for s in scores])
    nn_eval, nn_acc = _mean_optional([s.normalized_names_match_rate for s in scores])
    m_eval, m_acc = _rate_optional([s.merchant_correct for s in scores])

    mean_latency = (
        round(sum(s.latency_s for s in scores) / total_cases, 4) if total_cases else 0.0
    )
    return DimensionSummary(
        total_cases=total_cases,
        readable_count=readable_count,
        readability_rate=readability_rate,
        error_count=error_count,
        raw_text_evaluated=raw_eval,
        raw_text_score=raw_score,
        line_items_evaluated=li_eval,
        line_items_match_rate=li_rate,
        item_count_evaluated=ic_eval,
        item_count_accuracy=ic_acc,
        mean_item_count_error=mean_ic_err,
        total_evaluated=t_eval,
        total_accuracy=t_acc,
        normalized_names_evaluated=nn_eval,
        normalized_names_accuracy=nn_acc,
        merchant_evaluated=m_eval,
        merchant_accuracy=m_acc,
        mean_latency_s=mean_latency,
    )


def aggregate_benchmark_report(
    scores: Sequence[ReceiptScore],
    *,
    provider: str,
    dataset_name: str,
    exact_hash_trial: ExactHashTrialResult | None = None,
) -> BenchmarkReport:
    """Aggregate per-receipt scores overall and split by condition."""
    overall = _summarize_scores(scores)
    grouped: dict[str, list[ReceiptScore]] = {}
    for s in scores:
        grouped.setdefault(s.condition, []).append(s)
    by_condition = {
        cond: _summarize_scores(items) for cond, items in sorted(grouped.items())
    }
    return BenchmarkReport(
        dataset_name=dataset_name,
        provider=provider,
        overall=overall,
        by_condition=by_condition,
        scores=tuple(scores),
        exact_hash_trial=exact_hash_trial,
    )


@contextmanager
def _open_pipeline_client(
    base_url: str | None = None,
) -> Iterator[Any]:
    if base_url:
        with httpx.Client(base_url=base_url.rstrip("/"), timeout=60.0) as client:
            yield client
        return

    with tempfile.TemporaryDirectory(prefix="rana-bench-") as tmpdir:
        tmp = Path(tmpdir)
        cfg = replace(
            load_settings(),
            db_path=tmp / "bench.db",
            image_dir=tmp / "images",
            batch_root_dir=tmp / "batches",
        )
        app = create_app(settings=cfg, file_store=InMemoryFileStore())
        with TestClient(app) as client:
            yield client


def _mime_for_filename(name: str) -> str:
    return _MIME_BY_SUFFIX.get(Path(name).suffix.lower(), "image/jpeg")


def _post_receipt_to_api(
    client: Any,
    filename: str,
    blob: bytes,
    mime: str,
    provider_name: str,
) -> ReceiptOut:
    resp = client.post(
        "/api/receipts",
        files={"file": (filename, blob, mime)},
        params={"provider": provider_name},
    )
    if resp.status_code >= 400:
        raise RuntimeError(f"API error {resp.status_code}: {resp.text[:200]}")
    return ReceiptOut.model_validate(resp.json())


def _recompress_jpeg(raw: bytes) -> bytes:
    try:
        with Image.open(io.BytesIO(raw)) as img:
            out = io.BytesIO()
            img.convert("RGB").save(out, format="JPEG", quality=82)
            return out.getvalue()
    except Exception:
        return raw + b"\x00"


def run_exact_hash_trial(
    file_bytes_by_name: Mapping[str, bytes],
    *,
    client: Any | None = None,
    base_url: str | None = None,
    provider_name: str = LOCAL_PROVIDER_NAME,
) -> ExactHashTrialResult:
    """Verify exact-copy duplicate=True vs JPEG re-compression via ReceiptPipeline API."""
    identical_tested = 0
    identical_matches = 0
    recomp_tested = 0
    recomp_distinct = 0

    def _run_with(api_client: Any) -> None:
        nonlocal identical_tested, identical_matches, recomp_tested, recomp_distinct
        for name, raw in sorted(file_bytes_by_name.items()):
            if not raw:
                continue
            mime = _mime_for_filename(name)
            first = _post_receipt_to_api(api_client, name, raw, mime, provider_name)
            dup = _post_receipt_to_api(api_client, name, bytes(raw), mime, provider_name)
            identical_tested += 1
            if dup.duplicate and dup.id == first.id:
                identical_matches += 1

            recompressed = _recompress_jpeg(raw)
            recomp_name = f"{Path(name).stem}_recomp.jpg"
            second = _post_receipt_to_api(
                api_client, recomp_name, recompressed, "image/jpeg", provider_name
            )
            recomp_tested += 1
            if not second.duplicate and second.id != first.id:
                recomp_distinct += 1

    if client is not None:
        _run_with(client)
    else:
        with _open_pipeline_client(base_url=base_url) as api_client:
            _run_with(api_client)

    match_rate = (
        round(identical_matches / identical_tested, 4) if identical_tested else 0.0
    )
    passed = (
        identical_tested > 0
        and identical_matches == identical_tested
        and recomp_distinct == recomp_tested
    )
    return ExactHashTrialResult(
        total_files=len(file_bytes_by_name),
        identical_pairs_tested=identical_tested,
        identical_matches=identical_matches,
        recompressed_pairs_tested=recomp_tested,
        recompressed_distinct=recomp_distinct,
        exact_match_rate=match_rate,
        passed=passed,
    )


def report_to_dict(report: BenchmarkReport) -> dict[str, Any]:
    return asdict(report)


def _fmt_pct(val: float | None) -> str:
    return f"{val * 100:.1f}%" if val is not None else "n/a"


def format_benchmark_markdown(report: BenchmarkReport) -> str:
    lines = [
        f"# Rana Accuracy Benchmark — {report.dataset_name}",
        f"- **Provider:** `{report.provider}`",
        f"- **Total receipts:** {report.overall.total_cases}",
        f"- **Errors:** {report.overall.error_count}",
        "",
        "| Slice | Cases | Readable | Raw Text | Line Items | Item Count "
        "| Totals ($0.01) | Norm Names | Merchant (diag) | Mean Latency |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    slices: list[tuple[str, DimensionSummary]] = [("overall", report.overall)] + list(
        report.by_condition.items()
    )
    for name, s in slices:
        lines.append(
            f"| {name} | {s.total_cases} | {_fmt_pct(s.readability_rate)} "
            f"| {_fmt_pct(s.raw_text_score)} | {_fmt_pct(s.line_items_match_rate)} "
            f"| {_fmt_pct(s.item_count_accuracy)} | {_fmt_pct(s.total_accuracy)} "
            f"| {_fmt_pct(s.normalized_names_accuracy)} "
            f"| {_fmt_pct(s.merchant_accuracy)} | {s.mean_latency_s:.3f}s |"
        )
    if report.exact_hash_trial is not None:
        t = report.exact_hash_trial
        lines.extend(
            [
                "",
                "## Exact-Hash Identity Trial (SHA-256 via Pipeline API)",
                f"- **Files tested:** {t.total_files}",
                f"- **Identical match rate:** {_fmt_pct(t.exact_match_rate)} "
                f"({t.identical_matches}/{t.identical_pairs_tested})",
                f"- **Recompressed distinct:** "
                f"{t.recompressed_distinct}/{t.recompressed_pairs_tested}",
                f"- **Passed:** {t.passed}",
            ]
        )
    return "\n".join(lines) + "\n"


def run_benchmark_dataset(
    dataset_dir: Path,
    *,
    provider_name: str = LOCAL_PROVIDER_NAME,
    limit: int | None = None,
    include_exact_hash_trial: bool = False,
    offline_only: bool = False,
    base_url: str | None = None,
) -> BenchmarkReport:
    labels_csv = dataset_dir / "labels.csv"
    if not labels_csv.exists():
        raise FileNotFoundError(f"Benchmark labels.csv not found in {dataset_dir}")

    labels = load_benchmark_labels(labels_csv)
    if limit is not None and limit > 0:
        labels = labels[:limit]

    effective_provider = LOCAL_PROVIDER_NAME if offline_only else provider_name
    scores: list[ReceiptScore] = []
    file_bytes_map: dict[str, bytes] = {}

    with _open_pipeline_client(base_url=base_url) as client:
        for label in labels:
            media_path = dataset_dir / label.filename
            if not media_path.exists():
                scores.append(
                    score_receipt_extraction(
                        label,
                        None,
                        latency_s=0.0,
                        status="error",
                        error=f"File not found: {label.filename}",
                    )
                )
                continue
            blob = media_path.read_bytes()
            file_bytes_map[label.filename] = blob
            mime = _mime_for_filename(label.filename)
            t0 = time.perf_counter()
            receipt_out: ReceiptOut | None = None
            status = "ok"
            err_msg: str | None = None
            try:
                receipt_out = _post_receipt_to_api(
                    client, label.filename, blob, mime, effective_provider
                )
                status = receipt_out.status
            except Exception as exc:
                receipt_out = None
                status = "error"
                err_msg = str(exc)
            dt = time.perf_counter() - t0
            scores.append(
                score_receipt_extraction(
                    label,
                    receipt_out,
                    latency_s=dt,
                    status=status,
                    error=err_msg,
                )
            )

    trial = (
        run_exact_hash_trial(
            file_bytes_map,
            base_url=base_url,
            provider_name=effective_provider,
        )
        if include_exact_hash_trial
        else None
    )
    return aggregate_benchmark_report(
        scores,
        provider=effective_provider,
        dataset_name=dataset_dir.name,
        exact_hash_trial=trial,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Rana Golden-30 accuracy benchmark harness."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="Dataset directory containing labels.csv",
    )
    parser.add_argument(
        "--provider", default=LOCAL_PROVIDER_NAME, help="OCR provider name"
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="Max receipts to evaluate"
    )
    parser.add_argument(
        "--exact-hash-trial",
        action="store_true",
        help="Include SHA-256 exact-hash trial",
    )
    parser.add_argument(
        "--offline-only",
        action="store_true",
        help="Run offline using local ocria-nano through ReceiptPipeline",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="Optional running Rana server base URL (e.g. http://127.0.0.1:8000)",
    )
    parser.add_argument(
        "--json-out", type=Path, default=None, help="Optional JSON report output path"
    )
    parser.add_argument(
        "--md-out", type=Path, default=None, help="Optional Markdown report output path"
    )
    args = parser.parse_args(argv)

    report = run_benchmark_dataset(
        args.dataset,
        provider_name=args.provider,
        limit=args.limit,
        include_exact_hash_trial=args.exact_hash_trial,
        offline_only=args.offline_only,
        base_url=args.base_url,
    )
    md = format_benchmark_markdown(report)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(report_to_dict(report), indent=2), encoding="utf-8"
        )
    if args.md_out:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
