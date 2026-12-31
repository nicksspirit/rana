from __future__ import annotations

from rana.integrity import (
    AliasEditEvent,
    DuplicateCandidate,
    apply_sticky_edits,
    compute_ocr_confidence,
    evaluate_duplicate_check,
    evaluate_review_routing,
    evaluate_totals_mismatch,
    find_alias_promotion_candidate,
    normalize_address_key,
    normalize_date_key,
)
from rana.schemas import LineItem, ReceiptExtraction


def test_normalize_address_key_and_missing_cases() -> None:
    assert normalize_address_key("123 Main Street") == "123 main st"
    assert normalize_address_key("123 Main St., Portland, OR 97205") == "123 main st"
    assert (
        normalize_address_key("3810 SE Hawthorne Boulevard") == "3810 se hawthorne blvd"
    )

    # Store-number-only and city-only lines count as missing
    assert normalize_address_key("Store #1234") is None
    assert normalize_address_key("#4412") is None
    assert normalize_address_key("Portland, OR") is None
    assert normalize_address_key("Portland, OR 97205") is None
    assert normalize_address_key("97205 OR") is None
    assert normalize_address_key(None) is None
    assert normalize_address_key("   ") is None


def test_normalize_date_key() -> None:
    assert normalize_date_key("2026-03-14") == "2026-03-14"
    assert normalize_date_key("03/14/2026") == "2026-03-14"
    assert normalize_date_key("Mar 14, 2026") == "2026-03-14"
    assert normalize_date_key(None) is None


def test_evaluate_duplicate_check_exact_address_vs_skipped() -> None:
    existing = [
        DuplicateCandidate(
            id=1,
            address_key=normalize_address_key("123 Main Street"),
            date_key=normalize_date_key("03/14/2026"),
            total=24.50,
        ),
        DuplicateCandidate(
            id=2,
            address_key=normalize_address_key("999 Oak Road"),
            date_key=normalize_date_key("2026-03-14"),
            total=24.50,
        ),
    ]

    # Exact match on normalized street address + date + total
    hit = evaluate_duplicate_check("123 Main St", "2026-03-14", 24.50, existing)
    assert hit.status == "suspected_duplicate"
    assert hit.duplicate_of_id == 1

    # Different physical address on same day & same total -> clear
    clear = evaluate_duplicate_check("456 Pine Ave", "2026-03-14", 24.50, existing)
    assert clear.status == "checked_clear"
    assert clear.duplicate_of_id is None

    # Missing address -> skipped_missing_fields with explicit skip_reason
    skipped_addr = evaluate_duplicate_check("Store #1234", "2026-03-14", 24.50, existing)
    assert skipped_addr.status == "skipped_missing_fields"
    assert skipped_addr.skip_reason == "duplicate check skipped — address missing"

    # Missing total -> skipped_missing_fields
    skipped_tot = evaluate_duplicate_check("123 Main St", "2026-03-14", None, existing)
    assert skipped_tot.status == "skipped_missing_fields"
    assert "total missing" in (skipped_tot.skip_reason or "")


def test_evaluate_totals_mismatch_discounts_tax_fees_and_missing_total() -> None:
    # Negative discount item + tax + fees reconciles
    ok = evaluate_totals_mismatch(
        [
            LineItem(name="MILK", price=5.00),
            LineItem(name="COUPON", price=-1.00),
        ],
        subtotal=4.00,
        tax=0.40,
        fees=0.10,
        total=4.50,
    )
    assert ok.mismatch is False

    # Missing final total -> mismatch
    missing_tot = evaluate_totals_mismatch(
        [LineItem(name="MILK", price=5.00)],
        subtotal=5.00,
        tax=0.0,
        fees=0.0,
        total=None,
    )
    assert missing_tot.mismatch is True
    assert missing_tot.reason == "Missing final receipt total"

    # Real discrepancy -> mismatch with delta
    bad = evaluate_totals_mismatch(
        [LineItem(name="MILK", price=5.00), LineItem(name="BREAD", price=4.00)],
        subtotal=9.00,
        tax=0.0,
        fees=0.0,
        total=12.00,
    )
    assert bad.mismatch is True
    assert bad.reason == "Items sum ($9.00) differs from total ($12.00) by $3.00"

    # Non-zero tax and fees mention actual components
    bad_with_tax = evaluate_totals_mismatch(
        [LineItem(name="MILK", price=5.00)],
        subtotal=5.00,
        tax=0.50,
        fees=0.0,
        total=7.00,
    )
    assert bad_with_tax.mismatch is True
    assert (
        bad_with_tax.reason == "Items + tax ($5.50) differs from total ($7.00) by $1.50"
    )

    bad_with_both = evaluate_totals_mismatch(
        [LineItem(name="MILK", price=5.00)],
        subtotal=5.00,
        tax=0.50,
        fees=0.25,
        total=7.00,
    )
    assert bad_with_both.mismatch is True
    assert (
        bad_with_both.reason
        == "Items + tax + fees ($5.75) differs from total ($7.00) by $1.25"
    )


def test_apply_sticky_edits_preserves_human_overrides() -> None:
    fresh = ReceiptExtraction(
        raw_text="OCR",
        merchant="OCR Merchant",
        total=99.99,
        line_items=[
            LineItem(position=0, name="OCR ITEM A", price=10.00),
            LineItem(position=1, name="OCR ITEM B", price=5.00),
        ],
    )
    manual_fields = {"merchant": "Human Merchant", "total": 15.00}
    manual_items = [
        LineItem(
            position=0,
            name="Human Item A",
            ocr_name="OCR ITEM A",
            name_manually_edited=True,
            price=10.00,
            ocr_price=10.00,
            price_manually_edited=False,
        )
    ]
    merged = apply_sticky_edits(fresh, manual_fields, manual_items)
    assert merged.merchant == "Human Merchant"
    assert merged.total == 15.00
    assert merged.line_items[0].name == "Human Item A"
    assert merged.line_items[0].name_manually_edited is True
    assert merged.line_items[1].name == "OCR ITEM B"


def test_find_alias_promotion_candidate_three_receipt_rule() -> None:
    events = [
        AliasEditEvent(
            1, "winco", "WF ORG MLK", "wf org mlk", "1-gallon organic milk", 1, "grocery"
        ),
        AliasEditEvent(
            2, "winco", "WF ORG MLK", "wf org mlk", "1-gallon organic milk", 1, "grocery"
        ),
        AliasEditEvent(
            3, "winco", "WF ORG MLK", "wf org mlk", "1-gallon organic milk", 1, "grocery"
        ),
        # Only 2 distinct receipts -> should not trigger
        AliasEditEvent(1, "winco", "X ITEM", "x item", "other", 2, "grocery"),
        AliasEditEvent(1, "winco", "X ITEM", "x item", "other", 2, "grocery"),
        AliasEditEvent(2, "winco", "X ITEM", "x item", "other", 2, "grocery"),
    ]
    cands = find_alias_promotion_candidate(events, threshold=3)
    assert len(cands) == 1
    assert cands[0].shorthand_norm == "wf org mlk"
    assert cands[0].receipt_ids == (1, 2, 3)


def test_review_routing_precedence_and_confidence() -> None:
    full_ext = ReceiptExtraction(
        raw_text="SAFEWAY\nMILK 4.00\nTOTAL 4.00",
        merchant="Safeway",
        receipt_date="2026-03-14",
        total=4.00,
        line_items=[LineItem(name="MILK", price=4.00, normalization_status="matched")],
    )
    conf = compute_ocr_confidence(full_ext, "ok")
    assert conf >= 0.9

    clear = evaluate_review_routing("ok", conf, False, "checked_clear", False)
    assert clear.needs_review is False
    assert clear.excluded_from_stats is False

    # partial-only and missing_image bypass backlog quarantine
    d1 = evaluate_review_routing("partial", 0.9, False, "checked_clear", True)
    assert d1.needs_review is False
    assert d1.review_reason is None
    assert d1.excluded_from_stats is False

    # low_confidence + partial enters backlog
    d2 = evaluate_review_routing("partial", 0.50, True, "suspected_duplicate", False)
    assert d2.review_reason == "low_confidence"
    assert d2.excluded_from_stats is True


def test_normalize_address_key_accepts_lot_designators() -> None:
    assert (
        normalize_address_key("Plot 1095 Umar Shuaibu Avenue, Wuye, Abuja")
        == "plot 1095 umar shuaibu ave"
    )
    assert normalize_address_key("No. 5 Adetokunbo Ademola Street") == (
        "no 5 adetokunbo ademola st"
    )
    # A designator with no street, and non-street prefixes, are still rejected.
    assert normalize_address_key("Plot 12") is None
    assert normalize_address_key("Plot Avenue Road") is None
    assert normalize_address_key("Suite 200 Main St") is None


def test_approved_lenient_address_key_only_applies_when_approved() -> None:
    from rana.integrity import lenient_address_key

    assert normalize_address_key("ACCRA MALL") is None
    assert lenient_address_key("ACCRA MALL, Tetteh Quarshie") == (
        "accra mall tetteh quarshie"
    )
    approved = {"accra mall"}
    assert normalize_address_key("Accra  Mall", approved) == "accra mall"
    assert normalize_address_key("Kotoka Airport", approved) is None
    # A strict street address is unaffected by the approved set.
    assert normalize_address_key("123 Main Street", approved) == "123 main st"
