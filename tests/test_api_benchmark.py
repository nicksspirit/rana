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
        expected_raw_text="SAFEWAY #101 MILK 5.00 EGGS 7.50 TOTAL 12.50",
        expected_line_items=("MILK", "EGGS"),
        expected_normalized_names=("Milk", "Eggs"),
        expected_merchant="Safeway",
        expected_total=12.50,
        expected_item_count=2,
    )
    messy_label = BenchmarkLabel(
        filename="messy_1.jpg",
        condition="messy_photo",
        expected_raw_text="TRADER JOES APPLES 8.00",
        expected_line_items=("APPLES",),
        expected_normalized_names=("Apples",),
        expected_merchant="Trader Joe's",
        expected_total=8.00,
        expected_item_count=1,
    )
    unreadable_label = BenchmarkLabel(
        filename="messy_2.jpg",
        condition="messy_photo",
        expected_raw_text="WHOLE FOODS BREAD",
        expected_line_items=("BREAD",),
        expected_normalized_names=("Bread",),
        expected_merchant="Whole Foods",
        expected_total=15.00,
        expected_item_count=3,
    )

    s1 = score_receipt_extraction(
        clean_label,
        ReceiptExtraction(
            raw_text="SAFEWAY #101 MILK 5.00 EGGS 7.50 TOTAL 12.50",
            merchant="Safeway #101",
            total=12.50,
            line_items=[
                LineItem(name="MILK", canonical_name="Milk", price=5.0),
                LineItem(name="EGGS", canonical_name="Eggs", price=7.5),
            ],
        ),
        latency_s=0.2,
        status="ok",
    )
    # 1-char merchant "T" must NOT falsely match "Trader Joe's"
    s2 = score_receipt_extraction(
        messy_label,
        ReceiptExtraction(
            raw_text="TRADER JOES APPLES 9.00",
            merchant="T",
            total=9.00,  # off by $1.00
            line_items=[LineItem(name="APPLES", canonical_name="Apples", price=9.0)],
        ),
        latency_s=0.4,
        status="ok",
    )
    s3 = score_receipt_extraction(
        unreadable_label,
        None,
        latency_s=0.1,
        status="error",
        error="provider timeout",
    )

    assert s1.raw_text_score == 1.0
    assert s1.line_items_match_rate == 1.0
    assert s1.normalized_names_match_rate == 1.0
    assert s1.merchant_correct is True
    assert s2.merchant_correct is False
    assert s3.status == "error"
    assert s3.error == "provider timeout"
    assert s3.readable is False

    report = aggregate_benchmark_report(
        [s1, s2, s3],
        provider="ocria-nano",
        dataset_name="golden-30-fixture",
    )
    assert report.overall.total_cases == 3
    assert report.overall.readable_count == 2
    assert report.overall.error_count == 1
    assert report.overall.readability_rate == pytest.approx(2 / 3, abs=1e-3)
    assert report.overall.raw_text_score is not None
    assert report.overall.raw_text_score > 0.5
    assert report.overall.line_items_match_rate == pytest.approx(2 / 3, abs=1e-3)
    assert report.overall.normalized_names_accuracy == pytest.approx(2 / 3, abs=1e-3)
    assert report.overall.total_accuracy == pytest.approx(1 / 3, abs=1e-3)
    assert report.overall.item_count_accuracy == pytest.approx(2 / 3, abs=1e-3)

    assert report.by_condition["clean_scan"].readability_rate == 1.0
    assert report.by_condition["clean_scan"].total_accuracy == 1.0
    assert report.by_condition["clean_scan"].normalized_names_accuracy == 1.0
    assert report.by_condition["messy_photo"].readability_rate == 0.5
    assert report.by_condition["messy_photo"].total_accuracy == 0.0

    md = format_benchmark_markdown(report)
    assert "Raw Text" in md
    assert "Line Items" in md
    assert "Totals ($0.01)" in md
    assert "Norm Names" in md
    assert "clean_scan" in md
    assert "messy_photo" in md
    d = report_to_dict(report)
    assert d["overall"]["total_cases"] == 3


def test_load_benchmark_labels_utf8_bom_and_delimited_lists(tmp_path: Path) -> None:
    csv_path = tmp_path / "labels_bom.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "filename",
                "condition",
                "expected_raw_text",
                "expected_line_items",
                "expected_normalized_names",
                "expected_total",
            ]
        )
        writer.writerow(
            [
                "r1.jpg",
                "clean_scan",
                "SAFEWAY MILK 5.00",
                "ORG MLK|BANANAS",
                "Organic Milk;Bananas",
                "5.00",
            ]
        )

    labels = load_benchmark_labels(csv_path)
    assert len(labels) == 1
    assert labels[0].filename == "r1.jpg"
    assert labels[0].expected_raw_text == "SAFEWAY MILK 5.00"
    assert labels[0].expected_line_items == ("ORG MLK", "BANANAS")
    assert labels[0].expected_normalized_names == ("Organic Milk", "Bananas")
    assert labels[0].expected_total == 5.00


def test_exact_hash_trial_identical_vs_recompressed() -> None:
    img1 = make_readable_image(fmt="JPEG", width=400, seed=1)
    img2 = make_readable_image(fmt="PNG", width=420, seed=2)
    trial = run_exact_hash_trial({"a.jpg": img1, "b.png": img2})
    assert trial.total_files == 2
    assert trial.identical_matches == 2
    assert trial.exact_match_rate == 1.0
    assert trial.recompressed_distinct == 2
    assert trial.passed is True


def test_benchmark_cli_reports_deterministic_fixture_scores_by_condition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rana import app as app_module
    from rana.providers import ProviderRegistry

    class FixtureProvider:
        name = "ocria-nano"
        kind = "local"

        def status(self) -> tuple[bool, str]:
            return True, "fixture"

        def extract(self, image_bytes: bytes, mime_type: str, *, timeout_s: float = 30.0) -> ReceiptExtraction:
            marker = image_bytes[-1]
            if marker == 1:
                return ReceiptExtraction(
                    raw_text="SAFEWAY MILK 5.00 TOTAL 5.00",
                    merchant="Safeway",
                    total=5.00,
                    line_items=[LineItem(name="MILK", canonical_name="Milk", price=5.00)],
                )
            return ReceiptExtraction(
                raw_text="TARGET BREAD 10.00 EGGS TOTAL 20.00",
                merchant="Target",
                total=20.00,
                line_items=[
                    LineItem(name="BREAD", canonical_name="Bread", price=10.00),
                    LineItem(name="EGGS", canonical_name="Eggs", price=10.00),
                ],
            )

    monkeypatch.setattr(
        app_module.ProviderRegistry,
        "from_settings",
        lambda settings: ProviderRegistry({"ocria-nano": FixtureProvider()}),
    )
    ds = tmp_path / "golden_fixture"
    ds.mkdir()
    (ds / "clean.jpg").write_bytes(make_readable_image(fmt="JPEG", width=400, seed=1) + b"\x01")
    (ds / "messy.jpg").write_bytes(make_readable_image(fmt="JPEG", width=420, seed=2) + b"\x02")
    with (ds / "labels.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "condition", "expected_raw_text", "expected_line_items", "expected_normalized_names", "expected_merchant", "expected_total", "expected_item_count"])
        writer.writerow(["clean.jpg", "clean_scan", "SAFEWAY MILK 5.00 TOTAL 5.00", "MILK", "Milk", "Safeway", "5.00", "1"])
        writer.writerow(["messy.jpg", "messy_photo", "TARGET BREAD 10.00 EGGS TOTAL 10.00", "BREAD|EGGS", "Bread|Eggs", "Target", "10.00", "2"])

    outputs = []
    for n in (1, 2):
        out = tmp_path / f"report-{n}.json"
        assert benchmark_main(["--dataset", str(ds), "--offline-only", "--json-out", str(out)]) == 0
        outputs.append(json.loads(out.read_text(encoding="utf-8")))

    def without_timing(report: dict) -> dict:
        report = json.loads(json.dumps(report))
        report["overall"].pop("mean_latency_s")
        for summary in report["by_condition"].values():
            summary.pop("mean_latency_s")
        for score in report["scores"]:
            score.pop("latency_s")
        return report

    assert without_timing(outputs[0]) == without_timing(outputs[1])
    assert outputs[0]["by_condition"]["clean_scan"]["raw_text_score"] == 1.0
    assert outputs[0]["by_condition"]["clean_scan"]["line_items_match_rate"] == 1.0
    assert outputs[0]["by_condition"]["clean_scan"]["total_accuracy"] == 1.0
    assert outputs[0]["by_condition"]["clean_scan"]["normalized_names_accuracy"] == 0.0
    assert outputs[0]["by_condition"]["messy_photo"]["raw_text_score"] == 0.875
    assert outputs[0]["by_condition"]["messy_photo"]["line_items_match_rate"] == 1.0
    assert outputs[0]["by_condition"]["messy_photo"]["total_accuracy"] == 0.0
    assert outputs[0]["by_condition"]["messy_photo"]["normalized_names_accuracy"] == 1.0
