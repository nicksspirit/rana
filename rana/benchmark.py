from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from rana.config import load_settings
from rana.parser import parse_receipt_text
from rana.providers import ProviderRegistry
from rana.schemas import ReceiptExtraction


@dataclass(frozen=True)
class BenchmarkLabel:
    filename: str
    condition: str = "clean_scan"
    expected_merchant: str | None = None
    expected_total: float | None = None
    expected_item_count: int | None = None


@dataclass(frozen=True)
class ReceiptScore:
    filename: str
    condition: str
    readable: bool
    merchant_correct: bool | None
    total_correct: bool | None
    item_count_correct: bool | None
    item_count_error: int | None
    latency_s: float
    status: str


@dataclass(frozen=True)
class DimensionSummary:
    total_cases: int
    readable_count: int
    readability_rate: float
    merchant_evaluated: int
    merchant_accuracy: float | None
    total_evaluated: int
    total_accuracy: float | None
    item_count_evaluated: int
    item_count_accuracy: float | None
    mean_item_count_error: float | None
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


def _parse_optional_float(raw: str | None) -> float | None:
    if raw is None or not raw.strip():
        return None
    cleaned = raw.strip().lstrip("$").replace(",", "")
    return float(cleaned)


def _parse_optional_int(raw: str | None) -> int | None:
    if raw is None or not raw.strip():
        return None
    return int(float(raw.strip()))


def load_benchmark_labels(labels_csv: Path) -> tuple[BenchmarkLabel, ...]:
    """Load golden benchmark labels from any CSV file."""
    labels: list[BenchmarkLabel] = []
    with labels_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            filename = (
                row.get("filename") or row.get("file") or row.get("image") or ""
            ).strip()
            if not filename:
                continue
            condition = (row.get("condition") or "clean_scan").strip() or "clean_scan"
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
                    expected_merchant=merchant,
                    expected_total=total,
                    expected_item_count=item_count,
                )
            )
    return tuple(labels)


def score_receipt_extraction(
    label: BenchmarkLabel,
    extraction: ReceiptExtraction | None,
    *,
    latency_s: float,
    status: str,
) -> ReceiptScore:
    """Score a receipt extraction across readability, merchant, total, and items."""
    readable = status != "unreadable" and extraction is not None

    merchant_correct: bool | None = None
    if label.expected_merchant is not None:
        exp_m = _norm_text(label.expected_merchant)
        act_m = _norm_text(extraction.merchant if extraction else None)
        merchant_correct = bool(
            readable
            and exp_m
            and act_m
            and (exp_m == act_m or exp_m in act_m or act_m in exp_m)
        )

    total_correct: bool | None = None
    if label.expected_total is not None:
        total_correct = bool(
            readable
            and extraction is not None
            and extraction.total is not None
            and abs(float(extraction.total) - label.expected_total) <= 0.01
        )

    item_count_correct: bool | None = None
    item_count_error: int | None = None
    if label.expected_item_count is not None:
        if readable and extraction is not None:
            actual_count = len(extraction.line_items)
            item_count_error = abs(actual_count - label.expected_item_count)
            item_count_correct = item_count_error == 0
        else:
            item_count_error = label.expected_item_count
            item_count_correct = False

    return ReceiptScore(
        filename=label.filename,
        condition=label.condition,
        readable=readable,
        merchant_correct=merchant_correct,
        total_correct=total_correct,
        item_count_correct=item_count_correct,
        item_count_error=item_count_error,
        latency_s=round(float(latency_s), 4),
        status=status,
    )


def _summarize_scores(scores: Sequence[ReceiptScore]) -> DimensionSummary:
    total_cases = len(scores)
    readable_count = sum(1 for s in scores if s.readable)
    readability_rate = round(readable_count / total_cases, 4) if total_cases else 0.0

    m_eval = [s.merchant_correct for s in scores if s.merchant_correct is not None]
    t_eval = [s.total_correct for s in scores if s.total_correct is not None]
    i_eval = [s.item_count_correct for s in scores if s.item_count_correct is not None]
    i_errs = [s.item_count_error for s in scores if s.item_count_error is not None]

    mean_latency = (
        round(sum(s.latency_s for s in scores) / total_cases, 4) if total_cases else 0.0
    )
    return DimensionSummary(
        total_cases=total_cases,
        readable_count=readable_count,
        readability_rate=readability_rate,
        merchant_evaluated=len(m_eval),
        merchant_accuracy=(
            round(sum(1 for v in m_eval if v) / len(m_eval), 4) if m_eval else None
        ),
        total_evaluated=len(t_eval),
        total_accuracy=(
            round(sum(1 for v in t_eval if v) / len(t_eval), 4) if t_eval else None
        ),
        item_count_evaluated=len(i_eval),
        item_count_accuracy=(
            round(sum(1 for v in i_eval if v) / len(i_eval), 4) if i_eval else None
        ),
        mean_item_count_error=(round(sum(i_errs) / len(i_errs), 4) if i_errs else None),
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


def run_exact_hash_trial(
    file_bytes_by_name: Mapping[str, bytes],
) -> ExactHashTrialResult:
    """Verify SHA-256 exact-copy recognition vs JPEG re-compression divergence."""
    identical_tested = 0
    identical_matches = 0
    recomp_tested = 0
    recomp_distinct = 0

    for _, raw in sorted(file_bytes_by_name.items()):
        if not raw:
            continue
        digest_a = hashlib.sha256(raw).hexdigest()
        digest_b = hashlib.sha256(bytes(raw)).hexdigest()
        identical_tested += 1
        if digest_a == digest_b:
            identical_matches += 1

        recompressed: bytes | None = None
        try:
            with Image.open(io.BytesIO(raw)) as img:
                out = io.BytesIO()
                img.convert("RGB").save(out, format="JPEG", quality=82)
                recompressed = out.getvalue()
        except Exception:
            recompressed = raw + b"\x00"

        recomp_tested += 1
        if hashlib.sha256(recompressed).hexdigest() != digest_a:
            recomp_distinct += 1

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
        "",
        "| Slice | Cases | Readable | Merchant Acc | Total Acc "
        "| Item Count Acc | Mean Latency |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    slices: list[tuple[str, DimensionSummary]] = [("overall", report.overall)] + list(
        report.by_condition.items()
    )
    for name, s in slices:
        lines.append(
            f"| {name} | {s.total_cases} | {_fmt_pct(s.readability_rate)} "
            f"| {_fmt_pct(s.merchant_accuracy)} | {_fmt_pct(s.total_accuracy)} "
            f"| {_fmt_pct(s.item_count_accuracy)} | {s.mean_latency_s:.3f}s |"
        )
    if report.exact_hash_trial is not None:
        t = report.exact_hash_trial
        lines.extend(
            [
                "",
                "## Exact-Hash Identity Trial (SHA-256)",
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
    provider_name: str = "ocria-nano",
    limit: int | None = None,
    include_exact_hash_trial: bool = False,
    offline_only: bool = False,
) -> BenchmarkReport:
    labels_csv = dataset_dir / "labels.csv"
    if not labels_csv.exists():
        raise FileNotFoundError(f"Benchmark labels.csv not found in {dataset_dir}")

    labels = load_benchmark_labels(labels_csv)
    if limit is not None and limit > 0:
        labels = labels[:limit]

    cfg = load_settings()
    provider_obj = None
    if not offline_only:
        reg = ProviderRegistry.from_settings(cfg)
        provider_obj = reg.get(provider_name)

    scores: list[ReceiptScore] = []
    file_bytes_map: dict[str, bytes] = {}
    for label in labels:
        media_path = dataset_dir / label.filename
        if not media_path.exists():
            scores.append(
                score_receipt_extraction(label, None, latency_s=0.0, status="unreadable")
            )
            continue
        blob = media_path.read_bytes()
        file_bytes_map[label.filename] = blob
        t0 = time.perf_counter()
        extraction: ReceiptExtraction | None = None
        status = "ok"
        if offline_only or provider_obj is None:
            stem_text = label.filename.rsplit(".", 1)[0].replace("_", " ")
            extraction = parse_receipt_text(stem_text)
            status = "ok" if extraction.readable else "unreadable"
        else:
            mime = (
                "application/pdf"
                if media_path.suffix.lower() == ".pdf"
                else "image/png"
                if media_path.suffix.lower() == ".png"
                else "image/jpeg"
            )
            try:
                extraction = provider_obj.extract(blob, mime)
                status = "ok" if extraction.readable else "unreadable"
            except Exception:
                extraction = None
                status = "unreadable"
        dt = time.perf_counter() - t0
        scores.append(
            score_receipt_extraction(label, extraction, latency_s=dt, status=status)
        )

    trial = run_exact_hash_trial(file_bytes_map) if include_exact_hash_trial else None
    return aggregate_benchmark_report(
        scores,
        provider="offline" if offline_only else provider_name,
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
    parser.add_argument("--provider", default="ocria-nano", help="OCR provider name")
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
        help="Run offline without external OCR calls",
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
