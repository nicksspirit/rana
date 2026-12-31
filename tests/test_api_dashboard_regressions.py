from __future__ import annotations

import pytest

from rana.schemas import LineItem, ReceiptExtraction
from tests.conftest import StubProvider, make_readable_image


def _ingest_receipts(app_factory, extractions: list[ReceiptExtraction]):
    index = {"value": 0}

    def next_extraction(*_args, **_kwargs):
        result = extractions[index["value"]]
        index["value"] += 1
        return result

    client, _, _ = app_factory(
        providers={"ocria-nano": StubProvider(handler=next_extraction)}
    )
    for idx in range(len(extractions)):
        response = client.post(
            "/api/receipts",
            files={
                "file": (
                    f"regression-{idx}.jpg",
                    make_readable_image(fmt="JPEG", seed=idx),
                    "image/jpeg",
                )
            },
        )
        assert response.status_code == 201, response.text
    return client


def _receipt(
    day: int, items: list[LineItem], total: float | None = None, *, fees: float = 0
):
    return ReceiptExtraction(
        raw_text=f"MARKET\n2026-04-{day:02d}",
        merchant="Market",
        receipt_date=f"2026-04-{day:02d}",
        subtotal=sum(item.price for item in items if item.price is not None),
        total=total,
        fees=fees,
        line_items=items,
    )


def test_variant_median_is_per_unit_and_parent_average_excludes_counts_and_missing_prices(
    app_factory,
) -> None:
    # Arrange
    extractions = [
        _receipt(
            1,
            [
                LineItem(name="MILK 1GAL", price=4.0, quantity=1, unit="gal", item_type="grocery", parent_category="milk"),
                LineItem(name="MILK 1L", price=2.0, quantity=1, unit="liter", item_type="grocery", parent_category="milk"),
                LineItem(name="EGGS", price=3.0, quantity=1, unit="count", item_type="grocery", parent_category="dairy"),
                LineItem(name="ZZZ BUNCH", price=5.0, quantity=1, unit="bunch", item_type="grocery"),
            ],
            16.0,
            fees=2.0,
        ),
        _receipt(
            2,
            [
                LineItem(name="MILK 1GAL", price=8.0, quantity=2, unit="gal", item_type="grocery", parent_category="milk"),
                LineItem(name="MILK 1L", price=3.0, quantity=1, unit="liter", item_type="grocery", parent_category="milk"),
                LineItem(name="EGGS", price=None, quantity=1, unit="count", item_type="grocery", parent_category="dairy"),
                LineItem(name="ZZZ BUNCH", price=None, quantity=1, unit="bunch", item_type="grocery"),
            ],
            13.0,
            fees=2.0,
        ),
    ]
    client = _ingest_receipts(app_factory, extractions)

    # Act
    variants = client.get("/api/dashboard/variants").json()["variants"]
    parents = client.get("/api/dashboard/parents").json()["parents"]

    # Assert
    milk_variants = [variant for variant in variants if "MILK" in variant["canonical_name"].upper()]
    assert len(milk_variants) == 2
    medians = sorted(variant["median_per_unit_price"] for variant in milk_variants)
    assert medians == pytest.approx([4.0 / 128.0, 2.5 / 33.814], abs=1e-4)
    by_parent = {parent["parent_category"].lower(): parent for parent in parents}
    assert by_parent["uncategorized"]["unit_comparison_status"] == "comparable"
    assert by_parent["uncategorized"]["purchase_count"] == 6
    assert by_parent["uncategorized"]["total_spend"] == 22.0
    assert by_parent["uncategorized"]["unit_price"] == pytest.approx(
        ((4.0 / 128.0) + (2.0 / 33.814) + (4.0 / 128.0) + (3.0 / 33.814)) / 4,
        abs=1e-4,
    )
    assert by_parent["dairy"]["unit_comparison_status"] == "not comparable"
    assert by_parent["dairy"]["unit_price"] is None


@pytest.mark.parametrize(
    ("incompatible_day", "expected_status", "expected_prices"),
    [(1, "ready", [value / 128.0 for value in (5.0, 6.0, 7.0, 8.0, 9.0)]), (6, "not_comparable", [])],
)
def test_variant_prediction_uses_recent_compatibility_window(
    app_factory, incompatible_day: int, expected_status: str, expected_prices: list[float]
) -> None:
    # Arrange
    extractions = []
    for day, price in enumerate((4.0, 5.0, 6.0, 7.0, 8.0, 9.0), start=1):
        unit = "bunch" if day == incompatible_day else "gal"
        extractions.append(
            _receipt(
                day,
                [
                    LineItem(
                        name="MILK",
                        price=price,
                        quantity=1,
                        unit=unit,
                        item_type="grocery",
                        parent_category="milk",
                    )
                ],
                price,
            )
        )
    client = _ingest_receipts(app_factory, extractions)

    # Act
    predictions = client.get("/api/dashboard/predictions").json()["variants"]

    # Assert
    assert len(predictions) == 1
    assert predictions[0]["status"] == expected_status
    assert predictions[0]["window_prices"] == expected_prices
    if expected_status == "ready":
        assert predictions[0]["predicted_price"] == pytest.approx(7.0 / 128.0, abs=1e-4)
    else:
        assert predictions[0]["predicted_price"] is None
