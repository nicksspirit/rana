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
    assert "most_expensive_store" not in summary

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
    assert preds["variants"][0]["variant_key"] == milk["variant_key"]
    assert preds["variants"][0]["predicted_price"] == pytest.approx(
        round(6.00 / 128.0, 4), abs=1e-4
    )
    assert preds["variants"][0]["trend"] == "up"
    assert preds["parents"][0]["predicted_price"] == pytest.approx(6.00, abs=0.01)


def test_dashboard_api_seam_m5_edge_cases(app_factory) -> None:
    # 6 buys of 1-gal milk (5-buy window), 2 buys of half-gal milk (<3 -> insufficient),
    # 4 buys of bunch kale (unconvertible -> "not comparable", ready line-total pred),
    # 3 restaurant burgers (excluded from grocery predictions).
    extractions: list[ReceiptExtraction] = []
    for idx, price in enumerate([4.0, 5.0, 6.0, 7.0, 8.0, 9.0], start=1):
        merchant = "Whole Foods" if idx == 6 else "Safeway #10"
        extractions.append(
            ReceiptExtraction(
                raw_text=(
                    f"{merchant}\n2026-03-0{idx}\n"
                    f"ORG MLK 1GAL {price:.2f}\nTOTAL {price:.2f}"
                ),
                merchant=merchant,
                address=f"{idx}00 Main St",
                receipt_date=f"2026-03-0{idx}",
                subtotal=price,
                total=price,
                line_items=[
                    LineItem(
                        name="ORG MLK 1GAL",
                        price=price,
                        quantity=1,
                        unit="gal",
                    )
                ],
            )
        )
    # 2 half-gallon milk buys at Trader Joe's (more expensive per gal than Safeway's,
    # must stay isolated in variant most_expensive_store!)
    for idx in (10, 11):
        extractions.append(
            ReceiptExtraction(
                raw_text=f"TRADER JOE'S\n2026-03-{idx}\nORG MLK HGAL 4.50\nTOTAL 4.50",
                merchant="Trader Joe's",
                address=f"{idx}0 Oak St",
                receipt_date=f"2026-03-{idx}",
                subtotal=4.50,
                total=4.50,
                line_items=[
                    LineItem(
                        name="ORG MLK HGAL",
                        price=4.50,
                        quantity=0.5,
                        unit="gal",
                    )
                ],
            )
        )
    # 3 unconvertible kale bunch buys
    for idx in (12, 13, 14):
        extractions.append(
            ReceiptExtraction(
                raw_text=f"LOCAL MARKET\n2026-03-{idx}\nKALE BUNCH 3.00\nTOTAL 3.00",
                merchant="Local Market",
                address=f"{idx}0 Elm St",
                receipt_date=f"2026-03-{idx}",
                subtotal=3.00,
                total=3.00,
                line_items=[
                    LineItem(
                        name="KALE BUNCH",
                        price=3.00,
                        quantity=1,
                        unit="bunch",
                        item_type="grocery",
                        parent_category="greens",
                    )
                ],
            )
        )
    # 4th unconvertible kale bunch buy
    extractions.append(
        ReceiptExtraction(
            raw_text="SAFEWAY #10\n2026-03-15\nKALE BUNCH 3.00\nTOTAL 3.00",
            merchant="Safeway #10",
            address="100 Main St",
            receipt_date="2026-03-15",
            subtotal=3.00,
            total=3.00,
            line_items=[
                LineItem(
                    name="KALE BUNCH",
                    price=3.00,
                    quantity=1,
                    unit="bunch",
                    item_type="grocery",
                    parent_category="greens",
                )
            ],
        )
    )
    # 3 restaurant burger buys -> excluded from grocery predictions
    for idx in (16, 17, 18):
        extractions.append(
            ReceiptExtraction(
                raw_text=f"BURGER JOINT\n2026-03-{idx}\nCHEESEBURGER 12.00\nTOTAL 12.00",
                merchant="Burger Joint",
                address="500 Pine St",
                receipt_date=f"2026-03-{idx}",
                subtotal=12.00,
                total=12.00,
                store_type="restaurant",
                line_items=[
                    LineItem(
                        name="CHEESEBURGER",
                        price=12.00,
                        item_type="restaurant",
                        parent_category="burger",
                    )
                ],
            )
        )

    idx_box = {"n": 0}

    def _next(*_args, **_kwargs):
        res = extractions[idx_box["n"]]
        idx_box["n"] += 1
        return res

    client, _, _ = app_factory(providers={"ocria-nano": StubProvider(handler=_next)})
    client.get("/api/items/parents")
    for store in ("Local Market", "Safeway #10"):
        seed_res = client.post(
            "/api/aliases",
            json={
                "store_key": store,
                "shorthand_raw": "KALE BUNCH",
                "canonical_name": "kale bunch",
                "item_type": "grocery",
                "parent_category": "greens",
            },
        )
        assert seed_res.status_code == 201
    for idx in range(len(extractions)):
        img = make_readable_image(fmt="JPEG", width=400 + idx * 2, seed=idx)
        res = client.post(
            "/api/receipts", files={"file": (f"e{idx}.jpg", img, "image/jpeg")}
        )
        assert res.status_code == 201, res.text

    summary = client.get("/api/dashboard/summary").json()
    assert summary["excluded_backlog_count"] == 0, summary
    assert summary["receipt_count"] == len(extractions)
    # total_spend = (4+5+6+7+8+9)=39 + 9 + 12 + 36 = 96.0 over 15 totals
    assert summary["average_receipt"] == pytest.approx(96.0 / 15.0, abs=0.01)

    variants = client.get("/api/dashboard/variants").json()["variants"]
    by_var = {v["canonical_name"].lower(): v for v in variants}
    gal_milk = next(v for k, v in by_var.items() if "1-gallon" in k or "1gal" in k)
    hgal_milk = next(v for k, v in by_var.items() if "half-gallon" in k or "hgal" in k)
    assert gal_milk["most_expensive_store"] == "Whole Foods"
    assert hgal_milk["most_expensive_store"] == "Trader Joe's"

    parents = client.get("/api/dashboard/parents").json()
    by_parent = {p["parent_category"].lower(): p for p in parents["parents"]}
    assert by_parent["milk"]["unit_comparison_status"] == "comparable"
    assert by_parent["greens"]["unit_comparison_status"] == "not comparable"
    assert by_parent["greens"]["purchase_count"] == 4  # includes partial total=None line
    assert parents["most_bought"][0]["parent_category"].lower() == "milk"
    assert parents["least_bought"][0]["parent_category"].lower() == "burger"

    preds = client.get("/api/dashboard/predictions").json()
    assert client.get("/api/dashboard/variants?parent=not-milk").json()["total"] == len(variants)
    stat_keys = {v["variant_key"] for v in variants}
    prediction_keys = {v["variant_key"] for v in preds["variants"]}
    assert prediction_keys <= stat_keys
    v_preds = {p["canonical_name"].lower(): p for p in preds["variants"]}
    p_preds = {p["parent_category"].lower(): p for p in preds["parents"]}
    assert not any("burger" in k for k in v_preds)
    assert not any("burger" in k for k in p_preds)
    gal_pred = next(v for k, v in v_preds.items() if "1-gallon" in k or "1gal" in k)
    hgal_pred = next(v for k, v in v_preds.items() if "half-gallon" in k or "hgal" in k)
    # Last 5 of [4,5,6,7,8,9] = [5,6,7,8,9], avg = 7.00 / 128 fl oz
    assert gal_pred["status"] == "ready"
    assert gal_pred["predicted_price"] == pytest.approx(round(7.0 / 128.0, 4), abs=1e-4)
    assert hgal_pred["status"] == "insufficient_history"
    assert p_preds["greens"]["status"] == "ready"
    assert p_preds["greens"]["predicted_price"] == pytest.approx(3.0, abs=0.01)
