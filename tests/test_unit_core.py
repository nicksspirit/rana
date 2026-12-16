from __future__ import annotations

from rana.chunking import dedupe_chunk_items
from rana.parser import parse_receipt_text
from rana.pipeline import build_highlight_boxes, merge_chunk_extractions
from rana.schemas import ChunkRecord, LineItem, ReceiptExtraction, ReceiptOut, as_number
from tests.conftest import StubProvider, make_blank_image, make_readable_image


def test_parse_receipt_text_thousands_dates_and_word_boundaries() -> None:
    text = "\n".join(
        [
            "TRADER JOE'S",
            "Date: 03.29.25",
            "03/15/25 05.14 PM",
            "CASHEWS 6.99",
            "CARDIGAN 12.60",
            "CARDAMOM 5.99",
            "AUTHORITY DOG FOOD 18.99",
            "SUBTOTAL $1,234.56",
            "TOTAL $1,234.56",
        ]
    )
    ext = parse_receipt_text(text)

    names = [it.name for it in ext.line_items]
    assert names == ["CASHEWS", "CARDIGAN", "CARDAMOM", "AUTHORITY DOG FOOD"]
    assert ext.subtotal == 1234.56
    assert ext.total == 1234.56


def test_build_highlight_boxes_strips_word_split_pii_and_classifies_lines() -> None:
    receipt = ReceiptOut(
        id=1,
        status="ok",
        image_path="abc.png",
        image_size_bytes=100,
        image_sha256="abc",
        image_url="/api/receipts/1/image",
        mime_type="image/png",
        provider="ocria-nano",
        merchant="TRADER JOE'S",
        tax=0.0,
        total=9.99,
        raw_text="",
        line_items=[LineItem(name="TRADER JOE'S SALSA", price=9.99, raw_line="TRADER JOE'S SALSA 9.99")],
        created_at="2025-01-01T00:00:00Z",
        updated_at="2025-01-01T00:00:00Z",
    )

    raw_boxes = [
        # Word-split phone
        {"x": 0.1, "y": 0.05, "w": 0.1, "h": 0.03, "text": "Phone:"},
        {"x": 0.25, "y": 0.05, "w": 0.1, "h": 0.03, "text": "(503)"},
        {"x": 0.4, "y": 0.05, "w": 0.15, "h": 0.03, "text": "590-0543"},
        # Word-split loyalty
        {"x": 0.1, "y": 0.10, "w": 0.15, "h": 0.03, "text": "LOYALTY"},
        {"x": 0.3, "y": 0.10, "w": 0.05, "h": 0.03, "text": "#"},
        {"x": 0.4, "y": 0.10, "w": 0.2, "h": 0.03, "text": "99887766"},
        # Word-split masked card
        {"x": 0.1, "y": 0.15, "w": 0.1, "h": 0.03, "text": "VISA"},
        {"x": 0.25, "y": 0.15, "w": 0.1, "h": 0.03, "text": "****"},
        {"x": 0.4, "y": 0.15, "w": 0.1, "h": 0.03, "text": "4321"},
        # Store-brand single-item receipt where item.price == total == 9.99
        {"x": 0.1, "y": 0.25, "w": 0.4, "h": 0.03, "text": "TRADER JOE'S SALSA"},
        {"x": 0.6, "y": 0.25, "w": 0.1, "h": 0.03, "text": "9.99"},
        # Word-split SUB TOTAL 9.99
        {"x": 0.1, "y": 0.35, "w": 0.1, "h": 0.03, "text": "SUB"},
        {"x": 0.25, "y": 0.35, "w": 0.1, "h": 0.03, "text": "TOTAL"},
        {"x": 0.6, "y": 0.35, "w": 0.1, "h": 0.03, "text": "9.99"},
        # Word-split TOTAL SAVINGS 2.00
        {"x": 0.1, "y": 0.40, "w": 0.1, "h": 0.03, "text": "TOTAL"},
        {"x": 0.25, "y": 0.40, "w": 0.15, "h": 0.03, "text": "SAVINGS"},
        {"x": 0.6, "y": 0.40, "w": 0.1, "h": 0.03, "text": "2.00"},
        # 0.00 CHANGE line (not tax)
        {"x": 0.1, "y": 0.45, "w": 0.15, "h": 0.03, "text": "CHANGE"},
        {"x": 0.6, "y": 0.45, "w": 0.1, "h": 0.03, "text": "0.00"},
        # True total line
        {"x": 0.1, "y": 0.50, "w": 0.15, "h": 0.03, "text": "TOTAL"},
        {"x": 0.6, "y": 0.50, "w": 0.1, "h": 0.03, "text": "9.99"},
    ]

    boxes = build_highlight_boxes(raw_boxes, receipt)
    texts = [b.text for b in boxes]
    assert "(503)" not in texts
    assert "590-0543" not in texts
    assert "99887766" not in texts
    assert "****" not in texts
    assert "4321" not in texts

    by_y_text = {(round(b.y, 2), b.text): b.kind for b in boxes}
    assert by_y_text[(0.25, "TRADER JOE'S SALSA")] == "item"
    assert by_y_text[(0.25, "9.99")] == "item"
    assert by_y_text[(0.35, "TOTAL")] == "text"
    assert by_y_text[(0.35, "9.99")] == "text"
    assert by_y_text[(0.40, "TOTAL")] == "text"
    assert by_y_text[(0.45, "0.00")] == "text"
    assert by_y_text[(0.50, "TOTAL")] == "total"
    assert by_y_text[(0.50, "9.99")] == "total"


def test_cropped_file_falls_back_to_readable_original(app_factory) -> None:
    good_ext = ReceiptExtraction(
        raw_text="SAFEWAY\nMILK 3.99\nTOTAL 3.99",
        merchant="SAFEWAY",
        total=3.99,
        line_items=[LineItem(name="MILK", price=3.99)],
    )
    client, _, _ = app_factory(
        providers={"ocria-nano": StubProvider(name="ocria-nano", kind="local", result=good_ext)},
        default_provider="ocria-nano",
    )
    good_png = make_readable_image(fmt="PNG")
    blank_png = make_blank_image(fmt="PNG")

    res = client.post(
        "/api/receipts",
        files=[
            ("file", ("receipt.png", good_png, "image/png")),
            ("cropped_file", ("cropped.png", blank_png, "image/png")),
        ],
    )
    assert res.status_code == 201
    body = res.json()
    assert body["status"] == "ok"
    assert body["merchant"] == "SAFEWAY"
    assert body["total"] == 3.99


def test_merge_chunk_extractions_failed_plus_empty_is_unreadable() -> None:
    chunks = [
        ChunkRecord(chunk_index=0, y_start=0, y_end=800, status="failed", error="timeout"),
        ChunkRecord(chunk_index=1, y_start=700, y_end=1500, status="ok", raw_text="---"),
    ]
    surviving = [(1, ReceiptExtraction(raw_text="---", line_items=[]))]
    status, reason, merged = merge_chunk_extractions(chunks, surviving)
    assert status == "unreadable"
    assert reason is not None
    assert merged.readable is False


def test_failed_cloud_reprocess_preserves_existing_cloud_items(app_factory) -> None:
    cloud_ext = ReceiptExtraction(
        raw_text="NEW SEASONS\nCOFFEE 12.99\nBREAD 4.50\nTOTAL 17.49",
        merchant="NEW SEASONS",
        total=17.49,
        line_items=[
            LineItem(name="COFFEE", price=12.99),
            LineItem(name="BREAD", price=4.50),
        ],
    )
    local_ext = ReceiptExtraction(
        raw_text="NEW SEASONS\nTOTAL 17.49",
        merchant="NEW SEASONS",
        total=17.49,
        line_items=[],
    )
    client, _, _ = app_factory(
        providers={
            "ocria-nano": StubProvider(name="ocria-nano", kind="local", result=local_ext),
            "mistral-ocr": StubProvider(name="mistral-ocr", kind="cloud", result=cloud_ext),
            "ollama-cloud": StubProvider(
                name="ollama-cloud",
                kind="cloud",
                error=RuntimeError("upstream timeout"),
            ),
        },
        default_provider="ocria-nano",
        enrichment_enabled=True,
    )
    png = make_readable_image(fmt="PNG", seed=7)

    created = client.post(
        "/api/receipts?provider=mistral-ocr",
        files={"file": ("receipt.png", png, "image/png")},
    )
    assert created.status_code == 201
    rid = created.json()["id"]
    assert len(created.json()["line_items"]) == 2

    reprocessed = client.post(f"/api/receipts/{rid}/reprocess?provider=ollama-cloud")
    assert reprocessed.status_code == 200
    body = reprocessed.json()
    assert body["provider"] == "mistral-ocr"
    assert body["fallback_from"] == "ollama-cloud"
    assert "upstream timeout" in (body["enrichment_error"] or "")
    assert [it["name"] for it in body["line_items"]] == ["COFFEE", "BREAD"]


def test_as_number_rejects_non_finite() -> None:
    assert as_number("NaN") is None
    assert as_number("Infinity") is None
    assert as_number("-inf") is None
    assert as_number(float("nan")) is None
    assert as_number(float("inf")) is None
    assert as_number("$12.34") == 12.34


def test_build_highlight_boxes_vertical_rotated_lines() -> None:
    receipt = ReceiptOut(
        id=1,
        status="ok",
        image_path="rot.jpg",
        image_size_bytes=100,
        image_sha256="rot",
        image_url="/api/receipts/1/image",
        mime_type="image/jpeg",
        provider="ocria-nano",
        merchant="NEW SEASONS",
        address="14805 SW Barrows Road",
        receipt_date="12/15/26",
        tax=0.0,
        total=8.68,
        raw_text="",
        line_items=[LineItem(name="CEREBELLY BABY", price=4.39, raw_line="CEREBELLY BABY 4.39")],
        created_at="2026-12-15T16:24:00Z",
        updated_at="2026-12-15T16:24:00Z",
    )

    # 90-degree rotated landscape receipt: each text line runs vertically (h > w * 1.5)
    # at its own x column, with tokens ordered top-to-bottom along y.
    raw_boxes = [
        {"x": 0.10, "y": 0.20, "w": 0.02, "h": 0.25, "text": "NEW SEASONS"},
        {"x": 0.15, "y": 0.18, "w": 0.02, "h": 0.30, "text": "14805 SW Barrows Road"},
        {"x": 0.30, "y": 0.15, "w": 0.02, "h": 0.28, "text": "CEREBELLY BABY"},
        {"x": 0.30, "y": 0.65, "w": 0.02, "h": 0.10, "text": "4.39"},
        {"x": 0.40, "y": 0.15, "w": 0.02, "h": 0.10, "text": "TAX"},
        {"x": 0.40, "y": 0.65, "w": 0.02, "h": 0.10, "text": "0.00"},
        {"x": 0.45, "y": 0.15, "w": 0.02, "h": 0.18, "text": "BALANCE"},
        {"x": 0.45, "y": 0.65, "w": 0.02, "h": 0.10, "text": "8.68"},
        {"x": 0.55, "y": 0.20, "w": 0.02, "h": 0.25, "text": "12/15/26 16:24"},
    ]

    boxes = build_highlight_boxes(raw_boxes, receipt)
    kinds = {b.text: b.kind for b in boxes}
    assert kinds == {
        "NEW SEASONS": "merchant",
        "14805 SW Barrows Road": "address",
        "CEREBELLY BABY": "item",
        "4.39": "item",
        "TAX": "tax",
        "0.00": "tax",
        "BALANCE": "total",
        "8.68": "total",
        "12/15/26 16:24": "date",
    }


def test_parse_receipt_text_costco_amount_and_tender_fallbacks() -> None:
    costco_footer = "\n".join(
        [
            "SUBTOTAL 251.63",
            "TAX 0.00",
            "TOTAL 25 63",
            "APPROVED - Purchase",
            "AMOUNT: $251.63",
            "Visa 251.63",
        ]
    )
    ext = parse_receipt_text(costco_footer)
    assert ext.total == 251.63

    tender_only = "\n".join(["COFFEE 12.40", "BAGEL 6.00", "Visa 18.40"])
    tender_ext = parse_receipt_text(tender_only)
    assert tender_ext.total == 18.40

    items_only = "\n".join(["48757 SPRING MIX 4.99", "12345 BANANAS 1.99"])
    items_ext = parse_receipt_text(items_only)
    assert items_ext.total is None


def test_dedupe_chunk_items_strips_single_letter_flag_prefix() -> None:
    chunk0 = [LineItem(name="48757 SPRING MIX", price=4.99, chunk_index=0)]
    chunk1 = [
        LineItem(name="E 48757 SPRING MIX", price=4.99, chunk_index=1),
        LineItem(name="99999 ALMOND MILK", price=6.49, chunk_index=1),
    ]
    merged = dedupe_chunk_items([(0, chunk0), (1, chunk1)])
    assert [(it.name, it.price) for it in merged] == [
        ("48757 SPRING MIX", 4.99),
        ("99999 ALMOND MILK", 6.49),
    ]


def test_extract_merchant_costco_wholesale_chick_fil_a_and_generic_wholesale() -> None:
    costco = parse_receipt_text("WHOLESALE\nBOB Count 1\nKS SPIN RAV 12.99\nTOTAL 12.99")
    assert costco.merchant == "COSTCO"

    chick_fil_a = parse_receipt_text("Welcome to Chick-i X05\nForgot-10 Sean Chick-f1l A app\nTOTAL 8.49")
    assert chick_fil_a.merchant == "CHICK-FIL-A"

    generic = parse_receipt_text("ACME WHOLESALE FOODS\nMILK 3.99\nTOTAL 3.99")
    assert generic.merchant == "ACME WHOLESALE FOODS"
