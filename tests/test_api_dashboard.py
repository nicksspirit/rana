from __future__ import annotations

import pytest

from rana.schemas import LineItem, ReceiptExtraction
from tests.conftest import StubProvider, make_readable_image


def test_dashboard_api_endpoints_filters_and_backlog_exclusion(app_factory) -> None:
    ext1 = ReceiptExtraction(
        raw_text="SAFEWAY #101\n2026-03-01\nORG MLK 1GAL 5.00\nTAX 0.50\nTOTAL 5.50",
        merchant="Safeway #101",
        address="100 Main St",
        receipt_date="2026-03-01",
        subtotal=5.00,
        tax=0.50,
        total=5.50,
        line_items=[LineItem(name="ORG MLK 1GAL", price=5.00, quantity=1, unit="gal")],
    )
    ext2 = ReceiptExtraction(
        raw_text="SAFEWAY #202\n2026-03-05\nORG MLK 1GAL 6.00\nTOTAL 6.00",
        merchant="Safeway #202",
        address="200 Oak Ave",
        receipt_date="2026-03-05",
        subtotal=6.00,
        tax=0.00,
        total=6.00,
        line_items=[LineItem(name="ORG MLK 1GAL", price=6.00, quantity=1, unit="gal")],
    )
    ext3 = ReceiptExtraction(
        raw_text="WHOLE FOODS\n2026-03-10\nORG MLK 1GAL 7.00\nTOTAL 7.00",
        merchant="Whole Foods",
        address="300 Pine St",
        receipt_date="2026-03-10",
        subtotal=7.00,
        tax=0.00,
        total=7.00,
        line_items=[LineItem(name="ORG MLK 1GAL", price=7.00, quantity=1, unit="gal")],
    )
    # Low-confidence receipt -> quarantined in backlog, must NOT appear in dashboard!
    ext_low = ReceiptExtraction(
        raw_text="MYSTERY\nXYZ 99.00",
        merchant="Mystery",
        receipt_date=None,
        total=None,
        line_items=[LineItem(name="XYZ", price=99.00)],
    )

    ext_seq = [ext1, ext2, ext3, ext_low]
    call_idx = {"n": 0}

    def _next(*_args, **_kwargs):
        res = ext_seq[call_idx["n"]]
        call_idx["n"] += 1
        return res

    client, _, _ = app_factory(
        providers={
            "ocria-nano": StubProvider(handler=_next),
        }
    )

    for idx in range(4):
        img = make_readable_image(fmt="JPEG", seed=10 + idx)
        res = client.post(
            "/api/receipts",
            files={"file": (f"r{idx}.jpg", img, "image/jpeg")},
        )
        assert res.status_code == 201

    summary = client.get("/api/dashboard/summary").json()
    assert summary["receipt_count"] == 3
    assert summary["total_spend"] == pytest.approx(18.50, abs=0.01)
    assert summary["excluded_backlog_count"] == 1
    assert summary["store_counts"] == {"Safeway": 2, "Whole Foods": 1}
    assert summary["most_expensive_store"] == "Whole Foods"

    # Date filter excludes 2026-03-01
    filtered_summary = client.get(
        "/api/dashboard/summary?date_from=2026-03-04&date_to=2026-03-31"
    ).json()
    assert filtered_summary["receipt_count"] == 2
    assert filtered_summary["total_spend"] == pytest.approx(13.00, abs=0.01)

    variants = client.get("/api/dashboard/variants?q=milk").json()
    assert variants["total"] >= 1
    milk = variants["variants"][0]
    assert milk["purchase_count"] == 3
    assert milk["median_price"] == pytest.approx(6.00, abs=0.01)
    assert milk["most_expensive_store"] == "Whole Foods"

    parents = client.get("/api/dashboard/parents").json()
    by_parent = {p["parent_category"]: p for p in parents["parents"]}
    # excludes 0.50 tax
    assert by_parent["Milk"]["total_spend"] == pytest.approx(18.00, abs=0.01)

    preds = client.get("/api/dashboard/predictions").json()
    assert len(preds["variants"]) >= 1
    assert preds["variants"][0]["status"] == "ready"
    assert preds["variants"][0]["predicted_price"] == pytest.approx(
        round(6.00 / 128.0, 2), abs=0.01
    )
    assert preds["parents"][0]["predicted_price"] == pytest.approx(6.00, abs=0.01)
