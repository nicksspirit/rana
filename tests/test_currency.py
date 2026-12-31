from __future__ import annotations

import pytest

from rana.currency import detect_currency, format_amount, normalize_currency
from rana.fx import FxRefresher
from rana.schemas import LineItem, ReceiptExtraction
from tests.conftest import StubProvider, make_readable_image


def test_detect_currency_uses_only_unambiguous_markers() -> None:
    assert detect_currency("Hairvolution\nTotal ₦88,000.00") == "NGN"
    assert detect_currency("Amount: 5000 NAIRA") == "NGN"
    assert detect_currency("TOTAL $12.50") is None
    assert detect_currency("N500 only") is None
    assert detect_currency(None) is None


def test_normalize_and_format_amounts() -> None:
    assert normalize_currency(None) == "USD"
    assert normalize_currency(" ngn ") == "NGN"
    with pytest.raises(ValueError):
        normalize_currency("XXXX")
    assert format_amount(88000, "NGN") == "₦88,000.00"
    assert format_amount(55.0, "USD") == "$55.00"
    assert format_amount(None, "USD") is None


def _upload(app_factory, extraction: ReceiptExtraction):
    client, _, _ = app_factory(providers={"ocria-nano": StubProvider(result=extraction)})
    res = client.post(
        "/api/receipts",
        files={"file": ("r.png", make_readable_image(seed=5), "image/png")},
    )
    assert res.status_code in (200, 201)
    return client, res.json()


def _naira_scan() -> ReceiptExtraction:
    return ReceiptExtraction(
        merchant="Hairvolution Natural Hair Color",
        total=88000.0,
        subtotal=88000.0,
        raw_text="Hairvolution\nColor ₦88,000.00\nTOTAL ₦88,000.00",
        line_items=[LineItem(name="Hair color", price=88000.0)],
    )


def test_naira_receipt_is_detected_and_converted_by_generated_columns(
    app_factory,
) -> None:
    client, receipt = _upload(app_factory, _naira_scan())

    assert receipt["currency"] == "NGN"
    assert receipt["total"] == 88000.0
    assert receipt["total_display"] == "₦88,000.00"
    assert receipt["total_usd"] == pytest.approx(88000.0 * 0.00065, abs=0.01)
    assert receipt["total_usd_display"] == "$57.20"
    assert receipt["line_items"][0]["price_usd"] == receipt["total_usd"]


def test_refreshing_cached_rate_updates_existing_receipts_via_triggers(
    app_factory,
) -> None:
    client, receipt = _upload(app_factory, _naira_scan())
    repo = client.app.state.container.repo
    refresher = FxRefresher(repo, interval_s=60, fetcher=lambda: {"NGN": 1600.0})

    assert refresher.refresh_once() == 1

    updated = client.get(f"/api/receipts/{receipt['id']}").json()
    assert updated["fx_usd_per_unit"] == pytest.approx(1 / 1600)
    assert updated["total_usd"] == 55.0
    assert updated["line_items"][0]["price_usd"] == 55.0
    assert refresher.is_stale() is False


def test_patching_currency_recomputes_usd_and_rejects_unknown(app_factory) -> None:
    scan = ReceiptExtraction(
        merchant="Corner Shop", total=100.0, raw_text="Corner Shop\nTOTAL 100.00"
    )
    client, receipt = _upload(app_factory, scan)
    assert receipt["currency"] == "USD"
    assert receipt["total_usd"] == 100.0

    patched = client.patch(f"/api/receipts/{receipt['id']}", json={"currency": "NGN"})
    assert patched.status_code == 200
    assert patched.json()["currency"] == "NGN"
    assert patched.json()["total_usd"] == pytest.approx(0.07)

    bad = client.patch(f"/api/receipts/{receipt['id']}", json={"currency": "XXXX"})
    assert bad.status_code == 422


def test_first_init_backfills_currency_for_existing_receipts(tmp_path) -> None:
    import sqlite3

    from rana.storage import ReceiptRepository

    db = tmp_path / "old.db"
    repo = ReceiptRepository(db)
    repo.initialize()
    with sqlite3.connect(db) as conn:
        for trg in (
            "trg_receipts_fx_insert",
            "trg_receipts_fx_currency",
            "trg_line_items_fx_insert",
            "trg_fx_rates_insert",
            "trg_fx_rates_update",
        ):
            conn.execute(f"DROP TRIGGER {trg}")
        conn.execute(
            "INSERT INTO receipts (status, image_path, image_size_bytes, image_sha256,"
            " mime_type, provider, total, raw_text, chunks_total, chunks_succeeded,"
            " chunks_failed, created_at, updated_at) VALUES "
            "('ok','a',1,'sha','image/png','ocria-nano',88000,'TOTAL ₦88,000.00',"
            "1,1,0,'t','t')"
        )
        # Simulate a pre-currency database.
        conn.execute("ALTER TABLE receipts DROP COLUMN total_usd")
        conn.execute("ALTER TABLE receipts DROP COLUMN subtotal_usd")
        conn.execute("ALTER TABLE receipts DROP COLUMN tax_usd")
        conn.execute("ALTER TABLE receipts DROP COLUMN fees_usd")
        conn.execute("ALTER TABLE receipts DROP COLUMN currency")
        conn.execute("ALTER TABLE receipts DROP COLUMN fx_usd_per_unit")
    ReceiptRepository(db).initialize(force=True)

    receipt = ReceiptRepository(db).get(1)
    assert receipt is not None
    assert receipt.currency == "NGN"
    assert receipt.total_usd_display == "$57.20"
