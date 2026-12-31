from __future__ import annotations

from pathlib import Path

import pytest

from rana.integrity import evaluate_totals_mismatch
from rana.nested import collapse_nested_items, item_is_reconciled
from rana.parser import parse_receipt_text
from rana.schemas import LineItem, ReceiptExtraction

COLUMBIA = (Path(__file__).parent / "fixtures_columbia.txt").read_text(encoding="utf-8")


def test_columbia_blocks_fold_into_one_item_each() -> None:
    parsed = parse_receipt_text(COLUMBIA)

    assert [it.name for it in parsed.line_items] == [
        "Hart Mountain™ Quilted Half Snap PO",
        "Columbia Trek™ Long Sleeve Rugby Shirt",
        "Point Park™ Insulated Jacket",
        "Helvetia™ Hoodie",
        "Landroamer™ Pant",
        "Charity",
    ]
    assert [it.price for it in parsed.line_items] == [
        32.39,
        21.6,
        86.4,
        38.88,
        40.5,
        0.23,
    ]
    assert [it.list_price for it in parsed.line_items] == [
        36.0,
        24.0,
        96.0,
        54.0,
        45.0,
        0.23,
    ]
    # Discounts are read from the printed discount lines, not derived.
    assert [it.discount for it in parsed.line_items] == [3.61, 2.4, 9.6, 15.12, 4.5, 0.0]
    assert all(item_is_reconciled(it) for it in parsed.line_items)
    assert sum(it.price for it in parsed.line_items) == pytest.approx(220.0)
    assert parsed.total == 220.0


def test_columbia_receipt_now_reconciles_with_its_total() -> None:
    parsed = parse_receipt_text(COLUMBIA)

    result = evaluate_totals_mismatch(
        parsed.line_items, parsed.subtotal, parsed.tax, parsed.fees, parsed.total
    )

    assert result.mismatch is False


def test_a_discount_that_does_not_add_up_is_flagged() -> None:
    text = COLUMBIA.replace("Promotion Percentage Discount (10.00%) ($2.40)", "")
    parsed = parse_receipt_text(text)

    shirt = next(it for it in parsed.line_items if "Rugby" in it.name)
    assert shirt.discount == 0.0
    assert not item_is_reconciled(shirt)
    result = evaluate_totals_mismatch(
        parsed.line_items, parsed.subtotal, parsed.tax, parsed.fees, parsed.total
    )
    assert result.mismatch is True
    assert "Rugby" in (result.reason or "")


def test_cloud_style_items_without_raw_text_derive_the_discount() -> None:
    items = [
        LineItem(name="Jacket", price=96.0),
        LineItem(name="Final Price", price=86.4),
        LineItem(name="Socks", price=5.0),
    ]

    folded = collapse_nested_items(items, "")

    assert [(i.name, i.price, i.list_price, i.discount) for i in folded] == [
        ("Jacket", 86.4, 96.0, 9.6),
        ("Socks", 5.0, None, None),
    ]


def test_extraction_validation_folds_and_is_idempotent() -> None:
    extraction = ReceiptExtraction(
        raw_text="",
        line_items=[
            LineItem(name="Jacket", price=96.0),
            LineItem(name="Final Price", price=86.4),
        ],
    )

    again = ReceiptExtraction.model_validate(extraction.model_dump())

    assert len(extraction.line_items) == 1
    assert again.line_items == extraction.line_items


def test_orphan_final_price_row_is_left_alone() -> None:
    items = [LineItem(name="Final Price", price=5.0)]

    assert collapse_nested_items(items, "") == items


def test_startup_repair_folds_receipts_stored_before_the_fix(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from rana.app import create_app
    from rana.config import Settings
    from rana.providers import ProviderRegistry
    from rana.storage import ReceiptRepository
    from tests.conftest import StubProvider

    db = tmp_path / "rana.db"
    repo = ReceiptRepository(db)
    repo.initialize()
    parsed = parse_receipt_text(COLUMBIA)
    # Old behaviour: every "Final Price" row stored as its own item.
    legacy = ReceiptExtraction.model_construct(
        raw_text=COLUMBIA,
        merchant="Columbia",
        total=220.0,
        subtotal=220.0,
        tax=0.0,
        fees=None,
        address=None,
        receipt_date="12/31/23",
        card_last4=None,
        currency=None,
        readable=True,
        line_items=[
            LineItem(name=n, price=p)
            for n, p in [
                ("Hart Mountain", 36.0),
                ("Final Price", 32.39),
                ("Shirt", 24.0),
                ("Final Price", 21.6),
                ("Jacket", 96.0),
                ("Final Price", 86.4),
                ("Hoodie", 54.0),
                ("Final Price", 38.88),
                ("Pant", 45.0),
                ("Final Price", 40.5),
                ("Charity", 0.23),
                ("Final Price", 0.23),
            ]
        ],
    )
    del parsed
    receipt = repo.create_receipt(
        status="ok",
        unreadable_reason=None,
        image_path="c.pdf",
        image_size_bytes=1,
        image_sha256="c",
        mime_type="application/pdf",
        provider="mistral-ocr",
        fallback_from=None,
        enrichment_error=None,
        extraction=legacy,
        chunks=(),
    )
    assert len(receipt.line_items) == 12

    app = create_app(
        settings=Settings(db_path=db, image_dir=tmp_path / "img"),
        registry=ProviderRegistry({"ocria-nano": StubProvider()}),
    )
    with TestClient(app) as client:
        fixed = client.get(f"/api/receipts/{receipt.id}").json()
        again = client.get(f"/api/receipts/{receipt.id}").json()

    assert [i["price"] for i in fixed["line_items"]] == [
        32.39,
        21.6,
        86.4,
        38.88,
        40.5,
        0.23,
    ]
    assert fixed["line_items"][0]["list_price"] == 36.0
    assert fixed["totals_mismatch"] is False
    assert again["line_items"] == fixed["line_items"]
