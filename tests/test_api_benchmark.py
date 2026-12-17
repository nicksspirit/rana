from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from rana.benchmark import (
    BenchmarkLabel,
    aggregate_benchmark_report,
    format_benchmark_markdown,
    load_benchmark_labels,
    report_to_dict,
    run_exact_hash_trial,
    score_receipt_extraction,
)
from rana.benchmark import main as benchmark_main
from rana.schemas import LineItem, ReceiptExtraction
from tests.conftest import make_readable_image


def test_four_dimension_scorer_and_condition_split() -> None:
    clean_label = BenchmarkLabel(
        filename="clean_1.jpg",
        condition="clean_scan",
        expected_merchant="Safeway",
        expected_total=12.50,
        expected_item_count=2,
    )
    messy_label = BenchmarkLabel(
        filename="messy_1.jpg",
        condition="messy_photo",
        expected_merchant="Trader Joe's",
        expected_total=8.00,
        expected_item_count=1,
    )
    unreadable_label = BenchmarkLabel(
        filename="messy_2.jpg",
        condition="messy_photo",
        expected_merchant="Whole Foods",
        expected_total=15.00,
        expected_item_count=3,
    )

    s1 = score_receipt_extraction(
        clean_label,
        ReceiptExtraction(
            raw_text="SAFEWAY #101",
            merchant="Safeway #101",
            total=12.50,
            line_items=[
                LineItem(name="MILK", price=5.0),
                LineItem(name="EGGS", price=7.5),
            ],
        ),
        latency_s=0.2,
        status="ok",
    )
    s2 = score_receipt_extraction(
        messy_label,
        ReceiptExtraction(
            raw_text="TRADER JOES",
            merchant="Trader Joe's",
            total=9.00,  # off by $1.00
            line_items=[LineItem(name="APPLES", price=9.0)],
        ),
        latency_s=0.4,
        status="ok",
    )
    s3 = score_receipt_extraction(
        unreadable_label,
        None,
        latency_s=0.1,
        status="unreadable",
    )

    report = aggregate_benchmark_report(
        [s1, s2, s3],
        provider="ocria-nano",
        dataset_name="golden-30-fixture",
    )
    assert report.overall.total_cases == 3
    assert report.overall.readable_count == 2
    assert report.overall.readability_rate == pytest.approx(2 / 3, abs=1e-3)
    assert report.overall.merchant_accuracy == pytest.approx(2 / 3, abs=1e-3)
    assert report.overall.total_accuracy == pytest.approx(1 / 3, abs=1e-3)
    assert report.overall.item_count_accuracy == pytest.approx(2 / 3, abs=1e-3)

    assert report.by_condition["clean_scan"].readability_rate == 1.0
    assert report.by_condition["clean_scan"].total_accuracy == 1.0
    assert report.by_condition["messy_photo"].readability_rate == 0.5
    assert report.by_condition["messy_photo"].total_accuracy == 0.0

    md = format_benchmark_markdown(report)
    assert "clean_scan" in md
    assert "messy_photo" in md
    d = report_to_dict(report)
    assert d["overall"]["total_cases"] == 3


def test_exact_hash_trial_identical_vs_recompressed() -> None:
    img1 = make_readable_image(fmt="JPEG", width=400, seed=1)
    img2 = make_readable_image(fmt="PNG", width=420, seed=2)
    trial = run_exact_hash_trial({"a.jpg": img1, "b.png": img2})
    assert trial.total_files == 2
    assert trial.identical_matches == 2
    assert trial.exact_match_rate == 1.0
    assert trial.recompressed_distinct == 2
    assert trial.passed is True


def test_benchmark_cli_offline_runner_and_outputs(tmp_path: Path) -> None:
    ds = tmp_path / "golden_fixture"
    ds.mkdir()
    (ds / "r1.jpg").write_bytes(make_readable_image(fmt="JPEG", width=400, seed=1))
    (ds / "r2.jpg").write_bytes(make_readable_image(fmt="JPEG", width=420, seed=2))

    with (ds / "labels.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "filename",
                "condition",
                "expected_merchant",
                "expected_total",
                "expected_item_count",
            ]
        )
        writer.writerow(["r1.jpg", "clean_scan", "Safeway", "5.00", "1"])
        writer.writerow(["r2.jpg", "messy_photo", "Target", "10.00", "2"])

    labels = load_benchmark_labels(ds / "labels.csv")
    assert len(labels) == 2

    json_out = tmp_path / "out" / "report.json"
    md_out = tmp_path / "out" / "report.md"
    rc = benchmark_main(
        [
            "--dataset",
            str(ds),
            "--offline-only",
            "--exact-hash-trial",
            "--json-out",
            str(json_out),
            "--md-out",
            str(md_out),
        ]
    )
    assert rc == 0
    assert json_out.exists()
    assert md_out.exists()
    parsed = json.loads(json_out.read_text(encoding="utf-8"))
    assert parsed["overall"]["total_cases"] == 2
    assert parsed["exact_hash_trial"]["passed"] is True
