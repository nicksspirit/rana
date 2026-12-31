from __future__ import annotations

import pytest

from rana.analytics import (
    compute_dashboard_summary,
    compute_grocery_predictions,
    compute_parent_analytics,
    compute_variant_stats,
    convert_to_base_unit,
    normalize_chain_name,
)
from rana.schemas import LineItem, ReceiptOut


def _receipt(
    rid: int,
    *,
    merchant: str = "Safeway #101",
    receipt_date: str = "2026-03-14",
    total: float | None = 10.0,
    tax: float | None = 1.0,
    fees: float | None = 0.5,
    status: str = "ok",
    store_type: str = "grocery",
    excluded_from_stats: bool = False,
    items: list[LineItem] | None = None,
) -> ReceiptOut:
    return ReceiptOut(
        id=rid,
        status=status,  # type: ignore[arg-type]
        image_path=f"receipts/{rid}.jpg",
        image_size_bytes=100,
        image_sha256=f"sha{rid}",
        image_url=f"/api/receipts/{rid}/image",
        mime_type="image/jpeg",
        provider="ocria-nano",
        merchant=merchant,
        receipt_date=receipt_date,
        tax=tax,
        fees=fees,
        total=total,
        store_type=store_type,  # type: ignore[arg-type]
        excluded_from_stats=excluded_from_stats,
        line_items=items or [],
        created_at="2026-03-14T00:00:00Z",
        updated_at="2026-03-14T00:00:00Z",
    )


def test_convert_to_base_unit_mass_volume_count_and_unconvertible() -> None:
    assert convert_to_base_unit(1, "lb") == (16.0, "oz")
    assert convert_to_base_unit(8, "oz") == (8.0, "oz")
    assert convert_to_base_unit(1, "kg") == (35.274, "oz")
    assert convert_to_base_unit(100, "g") == (3.5274, "oz")

    assert convert_to_base_unit(1, "gal") == (128.0, "fl oz")
    assert convert_to_base_unit(2, "qt") == (64.0, "fl oz")
    assert convert_to_base_unit(1, "pt") == (16.0, "fl oz")
    assert convert_to_base_unit(12, "fl oz") == (12.0, "fl oz")
    assert convert_to_base_unit(1, "l") == (33.814, "fl oz")
    assert convert_to_base_unit(500, "ml") == (16.907, "fl oz")

    assert convert_to_base_unit(12, "ct") == (12.0, "ct")
    assert convert_to_base_unit(2, "pk") == (2.0, "ct")
    assert convert_to_base_unit(1, "ea") == (1.0, "ct")

    assert convert_to_base_unit(1, "bunch") is None
    assert convert_to_base_unit(None, "oz") is None
    assert convert_to_base_unit(1, None) is None


def test_normalize_chain_name_groups_locations() -> None:
    assert normalize_chain_name("Safeway #1234") == "Safeway"
    assert normalize_chain_name("SAFEWAY Store #99") == "Safeway"
    assert normalize_chain_name("Trader Joe's") == "Trader Joe's"


def test_summary_excludes_backlog_and_includes_partial() -> None:
    receipts = [
        _receipt(1, merchant="Safeway #1", total=20.0, status="ok"),
        _receipt(2, merchant="Safeway #2", total=10.0, status="partial"),
        _receipt(3, merchant="Whole Foods", total=100.0, excluded_from_stats=True),
    ]
    summary = compute_dashboard_summary(receipts)
    assert summary["receipt_count"] == 2
    assert summary["total_spend"] == 30.0
    assert summary["average_receipt"] == 15.0
    assert summary["store_counts"] == {"Safeway": 2}
    assert summary["excluded_backlog_count"] == 1
    assert summary["partial_count"] == 1
    assert "most_expensive_store" not in summary


def test_variant_stats_median_stores_and_most_expensive() -> None:
    receipts = [
        _receipt(
            1,
            merchant="Safeway #1",
            receipt_date="2026-03-01",
            items=[
                LineItem(
                    name="ORG MLK",
                    canonical_name="1-gallon organic milk",
                    variant_id=10,
                    item_type="grocery",
                    parent_category="milk",
                    price=5.00,
                    quantity=1,
                    unit="gal",
                )
            ],
        ),
        _receipt(
            2,
            merchant="Whole Foods",
            receipt_date="2026-03-05",
            items=[
                LineItem(
                    name="ORG MLK",
                    canonical_name="1-gallon organic milk",
                    variant_id=10,
                    item_type="grocery",
                    parent_category="milk",
                    price=7.00,
                    quantity=1,
                    unit="gal",
                )
            ],
        ),
        _receipt(
            3,
            merchant="Safeway #2",
            receipt_date="2026-03-10",
            items=[
                LineItem(
                    name="ORG MLK",
                    canonical_name="1-gallon organic milk",
                    variant_id=10,
                    item_type="grocery",
                    parent_category="milk",
                    price=5.50,
                    quantity=1,
                    unit="gal",
                )
            ],
        ),
    ]
    stats = compute_variant_stats(receipts)
    assert len(stats) == 1
    milk = stats[0]
    assert milk["purchase_count"] == 3
    assert milk["min_price"] == 5.00
    assert milk["max_price"] == 7.00
    assert milk["median_price"] == 5.50
    assert milk["stores"] == ["Safeway", "Whole Foods"]
    assert milk["store_count"] == 2
    assert milk["most_expensive_store"] == "Whole Foods"


def test_parent_analytics_excludes_tax_fees_and_handles_not_comparable() -> None:
    receipts = [
        _receipt(
            1,
            status="partial",
            tax=5.00,
            fees=2.00,
            total=14.00,
            items=[
                LineItem(
                    name="BANANAS LB",
                    canonical_name="bananas 1lb",
                    item_type="grocery",
                    parent_category="produce",
                    price=3.00,
                    quantity=2,
                    unit="lb",
                ),
                LineItem(
                    name="MILK",
                    canonical_name="1-gallon organic milk",
                    item_type="grocery",
                    parent_category="milk",
                    price=4.00,
                    quantity=1,
                    unit="gal",
                ),
            ],
        ),
        _receipt(
            2,
            tax=1.00,
            fees=0.00,
            items=[
                LineItem(
                    name="BANANAS BUNCH",
                    canonical_name="banana bunch",
                    item_type="grocery",
                    parent_category="produce",
                    price=2.50,
                    quantity=1,
                    unit="bunch",
                ),
                LineItem(
                    name="EGGS CT",
                    canonical_name="eggs 12ct",
                    item_type="grocery",
                    parent_category="eggs",
                    price=4.00,
                    quantity=12,
                    unit="ct",
                ),
            ],
        ),
        _receipt(
            3,
            items=[
                LineItem(
                    name="EGGS LB",
                    canonical_name="eggs by weight",
                    item_type="grocery",
                    parent_category="eggs",
                    price=6.00,
                    quantity=2,
                    unit="lb",
                ),
            ],
        ),
    ]
    res = compute_parent_analytics(receipts)
    by_parent = {p["parent_category"]: p for p in res["parents"]}

    # Produce: 1 convertible (2 lb = 32 oz) + 1 unconvertible (bunch); spend = 5.50
    assert by_parent["produce"]["total_spend"] == 5.50
    assert by_parent["produce"]["unit_comparison_status"] == "comparable"
    assert by_parent["produce"]["base_unit"] == "oz"

    # Count units do not participate in parent per-unit comparisons.
    assert by_parent["eggs"]["unit_comparison_status"] == "comparable"
    assert by_parent["eggs"]["base_unit"] == "oz"
    assert by_parent["eggs"]["total_spend"] == 10.00

    # Partial receipt line items count in most/least bought
    assert res["most_bought"][0]["purchase_count"] == 2
    assert res["least_bought"][0]["parent_category"] == "milk"
    assert res["least_bought"][0]["purchase_count"] == 1


def test_grocery_predictions_window_min_buys_and_non_grocery_exclusion() -> None:
    # 6 grocery buys for milk (window=5), 2 buys for bread (<3 -> insufficient),
    # 4 restaurant buys for burger (excluded!)
    receipts: list[ReceiptOut] = []
    milk_prices = [4.00, 5.00, 6.00, 7.00, 8.00, 9.00]  # last 5 avg = 7.00
    for idx, price in enumerate(milk_prices, start=1):
        receipts.append(
            _receipt(
                idx,
                receipt_date=f"2026-03-0{idx}",
                store_type="grocery",
                items=[
                    LineItem(
                        name="MILK",
                        canonical_name="milk 1gal",
                        variant_id=1,
                        item_type="grocery",
                        parent_category="milk",
                        price=price,
                    )
                ],
            )
        )
    for idx in range(10, 12):
        receipts.append(
            _receipt(
                idx,
                receipt_date=f"2026-03-{idx}",
                store_type="grocery",
                items=[
                    LineItem(
                        name="BREAD",
                        canonical_name="sourdough bread",
                        variant_id=2,
                        item_type="grocery",
                        parent_category="bakery",
                        price=4.50,
                    )
                ],
            )
        )
    for idx in range(20, 24):
        receipts.append(
            _receipt(
                idx,
                receipt_date=f"2026-03-{idx}",
                store_type="restaurant",
                merchant="Burger Joint",
                items=[
                    LineItem(
                        name="BURGER",
                        canonical_name="cheeseburger",
                        variant_id=3,
                        item_type="restaurant",
                        parent_category="burger",
                        price=12.00,
                    )
                ],
            )
        )

    preds = compute_grocery_predictions(receipts)
    v_map = {p["canonical_name"]: p for p in preds["variants"]}
    p_map = {p["parent_category"]: p for p in preds["parents"]}

    assert "cheeseburger" not in v_map
    assert "burger" not in p_map

    assert v_map["milk 1gal"]["status"] == "ready"
    assert v_map["milk 1gal"]["base_unit"] == "fl oz"
    assert v_map["milk 1gal"]["predicted_price"] == pytest.approx(
        round(7.00 / 128.0, 4), abs=1e-4
    )
    assert v_map["milk 1gal"]["trend"] == "up"

    assert v_map["sourdough bread"]["status"] == "insufficient_history"
    assert v_map["sourdough bread"]["predicted_price"] is None

    assert p_map["milk"]["status"] == "ready"
    assert p_map["milk"]["predicted_price"] == pytest.approx(7.00, abs=0.01)


def test_negative_discounts_partial_none_and_quantity_pack_size() -> None:
    receipts = [
        _receipt(
            1,
            merchant="Safeway # 10",
            receipt_date="2026-03-01",
            total=10.0,
            items=[
                LineItem(
                    name="ORG MLK 1GAL",
                    canonical_name="1-gallon organic milk",
                    variant_id=1,
                    item_type="grocery",
                    parent_category="Milk",
                    price=10.0,
                    quantity=2.0,
                    unit=None,
                ),
                LineItem(
                    name="COUPON MILK",
                    canonical_name="1-gallon organic milk",
                    variant_id=1,
                    item_type="grocery",
                    parent_category="milk",
                    price=-2.0,
                ),
            ],
        ),
        _receipt(
            2,
            merchant="SAFEWAY",
            receipt_date="2026-03-02",
            total=None,
            status="partial",
            items=[
                LineItem(
                    name="ORG MLK 1GAL",
                    canonical_name="1-gallon organic milk",
                    variant_id=1,
                    item_type="grocery",
                    parent_category="Milk",
                    price=6.0,
                    quantity=1.0,
                    unit="gal",
                )
            ],
        ),
        _receipt(
            3,
            merchant="Safeway",
            receipt_date="unknown-date",
            total=12.0,
            items=[
                LineItem(
                    name="ORG MLK 1GAL",
                    canonical_name="1-gallon organic milk",
                    variant_id=1,
                    item_type="grocery",
                    parent_category="Milk",
                    price=12.0,
                    quantity=1.0,
                    unit="gal",
                )
            ],
        ),
    ]
    # Whitespace-only date filter should not drop undated receipts
    summary = compute_dashboard_summary(receipts, date_from="   ", date_to=" ")
    assert summary["receipt_count"] == 3
    # average_receipt ignores total=None partial receipt: (10 + 12) / 2 = 11.0
    assert summary["average_receipt"] == pytest.approx(11.0, abs=0.01)
    assert summary["store_counts"] == {"Safeway": 3}

    variants = compute_variant_stats(receipts)
    assert len(variants) == 1
    milk = variants[0]
    # Negative coupon line excluded from purchase_count; 2x1gal = 256 fl oz -> 10/256
    assert milk["purchase_count"] == 3
    assert milk["min_price"] == 6.0
    assert milk["median_per_unit_price"] == pytest.approx(6.0 / 128.0, abs=1e-4)

    parents = compute_parent_analytics(receipts)
    assert len(parents["parents"]) == 1
    p_milk = parents["parents"][0]
    assert p_milk["purchase_count"] == 3
    # Net spend includes -2.0 coupon: 10 - 2 + 6 + 12 = 26.0
    assert p_milk["total_spend"] == pytest.approx(26.0, abs=0.01)

    preds = compute_grocery_predictions(receipts)
    assert preds["variants"][0]["status"] == "ready"
    assert preds["variants"][0]["base_unit"] == "fl oz"


def test_unconvertible_only_parent_prediction_and_not_comparable() -> None:
    receipts = [
        _receipt(
            idx,
            merchant="Local Market",
            store_type="other",
            receipt_date=f"2026-03-0{idx}",
            items=[
                LineItem(
                    name="BUNCH KALE",
                    canonical_name="kale bunch",
                    variant_id=9,
                    item_type="grocery",
                    parent_category="greens",
                    price=float(idx + 1),
                    quantity=1.0,
                    unit="bunch",
                )
            ],
        )
        for idx in range(1, 5)
    ]
    parents = compute_parent_analytics(receipts)
    assert parents["parents"][0]["unit_comparison_status"] == "not comparable"
    preds = compute_grocery_predictions(receipts)
    assert preds["parents"][0]["status"] == "ready"
    assert preds["parents"][0]["predicted_price"] == pytest.approx(3.5, abs=0.01)


def test_analytics_respects_explicit_units_unifies_sizes_and_handles_zero_and_missing_prices() -> None:
    receipts = [
        _receipt(i, receipt_date=f"2026-03-0{i}", items=[LineItem(
            name=name, canonical_name="milk", variant_id=7, item_type="grocery",
            parent_category="milk", price=price, quantity=quantity, unit=unit,
        )])
        for i, (name, price, quantity, unit) in enumerate([
            ("MILK 1GAL", 0.0, 128, "fl oz"),
            ("MILK 128 FL OZ", 8.0, 1, "gal"),
            ("MILK 1GAL", 12.0, 1, "gal"),
        ], start=1)
    ]

    stats = compute_variant_stats(receipts)
    predictions = compute_grocery_predictions(receipts)

    assert len(stats) == 1
    assert stats[0]["variant_key"] == predictions["variants"][0]["variant_key"]
    assert (stats[0]["size_value"], stats[0]["size_unit"]) == (1.0, "gal")
    assert stats[0]["purchase_count"] == 3
    assert stats[0]["median_price"] == 8.0
    assert stats[0]["median_per_unit_price"] == pytest.approx(8.0 / 128.0, abs=1e-4)
    assert predictions["variants"][0]["status"] == "ready"
    assert predictions["variants"][0]["predicted_price"] == pytest.approx(0.0521, abs=1e-4)


def test_package_counts_use_named_package_size_for_unit_price() -> None:
    receipt = _receipt(1, items=[
        LineItem(name="milk 1gal", price=16, quantity=2, unit="ea")
    ])

    result = compute_variant_stats([receipt])[0]

    assert result["base_unit"] == "fl oz"
    assert result["median_per_unit_price"] == 0.0625


def test_explicit_count_is_not_multiplied_by_package_size() -> None:
    receipt = _receipt(1, items=[
        LineItem(name="eggs 12ct", price=3, quantity=12, unit="ct")
    ])

    result = compute_variant_stats([receipt])[0]

    assert result["base_unit"] == "ct"
    assert result["median_per_unit_price"] == 0.25


def test_tiny_positive_quantity_does_not_crash_analytics() -> None:
    receipt = _receipt(1, items=[
        LineItem(name="milk", price=1, quantity=1e-12, unit="gal")
    ])

    result = compute_variant_stats([receipt])[0]

    assert result["median_per_unit_price"] is not None


def test_zero_quantity_is_not_a_measurable_unit() -> None:
    receipt = _receipt(1, items=[LineItem(name="milk 1gal", price=4, quantity=0, unit="gal")])

    result = compute_variant_stats([receipt])[0]

    assert result["median_per_unit_price"] is None


def test_parent_analytics_ignores_missing_prices_and_discrete_units_for_average() -> None:
    receipts = [_receipt(1, items=[
        LineItem(name="milk", canonical_name="milk", parent_category="milk", price=None, quantity=1, unit="gal"),
        LineItem(name="eggs", canonical_name="eggs", parent_category="milk", price=4, quantity=12, unit="ct"),
        LineItem(name="milk", canonical_name="milk", parent_category="milk", price=2, quantity=1, unit="gal"),
        LineItem(name="discount", canonical_name="milk", parent_category="milk", price=-1, quantity=1, unit="gal"),
    ])]

    result = compute_parent_analytics(receipts)["parents"][0]

    assert result["purchase_count"] == 3
    assert result["total_spend"] == 5.0
    assert result["unit_comparison_status"] == "comparable"
    assert result["unit_price"] == pytest.approx(2 / 128, abs=1e-4)


def test_variant_prediction_marks_incompatible_recent_window_and_shares_identity() -> None:
    receipts = [
        _receipt(
            idx,
            receipt_date=f"2026-03-0{idx}",
            items=[LineItem(
                name="MILK", canonical_name="milk", variant_id=1,
                item_type="grocery", parent_category="milk", price=float(idx),
                quantity=1, unit="gal" if idx < 4 else "bunch",
            )],
        )
        for idx in range(1, 5)
    ]

    stats = compute_variant_stats(receipts)
    predictions = compute_grocery_predictions(receipts)

    assert len(stats) == 1
    assert stats[0]["variant_key"] == predictions["variants"][0]["variant_key"]
    assert predictions["variants"][0]["status"] == "not_comparable"
    assert predictions["variants"][0]["predicted_price"] is None
