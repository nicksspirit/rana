from __future__ import annotations

import math
from pathlib import Path

import pytest

from rana.chunking import dedupe_chunk_items, plan_chunk_ranges, should_chunk
from rana.config import LOCAL_PROVIDER_NAME, Settings, parse_settings
from rana.parser import (
    _extract_address,
    _extract_merchant,
    _stdlib_osa_distance,
    classify_priced_line,
    osa_distance,
    parse_receipt_text,
)
from rana.pipeline import (
    _ProcessedImage,
    build_highlight_boxes,
    merge_chunk_extractions,
    resolve_enrichment_result,
)
from rana.providers import (
    ProviderRoutePlan,
    _MistralReceipt,
    _parse_json_reply,
    plan_provider_route,
)
from rana.quality import (
    ImageQualityMetrics,
    assess_extraction_readability,
    evaluate_image_metrics,
)
from rana.sanitize import find_pii_spans, strip_pii_text
from rana.schemas import (
    ChunkRecord,
    LineItem,
    ReceiptExtraction,
    ReceiptOut,
    as_number,
    normalize_extraction_dict,
)
from rana.storage import summarize_chunk_counts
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
        line_items=[
            LineItem(
                name="TRADER JOE'S SALSA", price=9.99, raw_line="TRADER JOE'S SALSA 9.99"
            )
        ],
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
        providers={
            "ocria-nano": StubProvider(name="ocria-nano", kind="local", result=good_ext)
        },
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
        ChunkRecord(
            chunk_index=0, y_start=0, y_end=800, status="failed", error="timeout"
        ),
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
            "mistral-ocr": StubProvider(
                name="mistral-ocr", kind="cloud", result=cloud_ext
            ),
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
        line_items=[
            LineItem(name="CEREBELLY BABY", price=4.39, raw_line="CEREBELLY BABY 4.39")
        ],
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

    chick_fil_a = parse_receipt_text(
        "Welcome to Chick-i X05\nForgot-10 Sean Chick-f1l A app\nTOTAL 8.49"
    )
    assert chick_fil_a.merchant == "CHICK-FIL-A"

    generic = parse_receipt_text("ACME WHOLESALE FOODS\nMILK 3.99\nTOTAL 3.99")
    assert generic.merchant == "ACME WHOLESALE FOODS"


@pytest.mark.parametrize("dist_fn", [osa_distance, _stdlib_osa_distance])
@pytest.mark.parametrize(
    ("label", "raw_line", "after_subtotal", "expected"),
    [
        ("Sub. Totah", "Sub. Totah 21.92", False, "subtotal"),
        ("Sub. Tatah", "Sub. Tatah 21.92", False, "subtotal"),
        ("Sub-T0ta1", "Sub-T0ta1 21.92", False, "subtotal"),
        ("Tota Fie", "Tota Fie 21.92", True, "total"),
        ("Tota Fie", "Tota Fie 21.92", False, "total"),
        ("Tota", "Tota 21.92", True, "total"),
        ("Tota", "Tota 21.92", False, "total"),
        ("Totah", "Totah 21.92", False, "total"),
        ("ax", "ax 0.00", True, "tax"),
        ("ax", "ax 0.00", False, "skip"),
        ("Rastercard:", "Rastercard: 21.92", True, "tender"),
        ("V1sa", "V1sa 251.63", True, "tender"),
        ("AM0UNT:", "AM0UNT: $251.63", True, "fallback_total"),
        ("Tota Savngs", "Tota Savngs 3.50", True, "skip"),
    ],
)
def test_classify_priced_line_live_ocr_typos(
    dist_fn, label: str, raw_line: str, after_subtotal: bool, expected: str
) -> None:
    assert (
        classify_priced_line(
            label, raw_line, after_subtotal=after_subtotal, dist_fn=dist_fn
        )
        == expected
    )


@pytest.mark.parametrize("dist_fn", [osa_distance, _stdlib_osa_distance])
@pytest.mark.parametrize(
    ("label", "raw_line", "after_subtotal", "expected"),
    [
        ("POTATO", "POTATO 2.99", False, "item"),
        ("TATERS", "TATERS 3.49", False, "item"),
        ("TOMATO", "TOMATO 1.99", False, "item"),
        ("TORTA", "TORTA 8.99", False, "item"),
        ("TOAST", "TOAST 3.50", False, "item"),
        ("TOFU", "TOFU 2.49", False, "item"),
        ("TUNA", "TUNA 1.99", False, "item"),
        ("TAMAL", "TAMAL 3.99", False, "item"),
        ("WAX PAPER", "WAX PAPER 4.99", False, "item"),
        ("AXE SPRAY", "AXE SPRAY 5.99", False, "item"),
        ("FLAX SEED", "FLAX SEED 4.49", False, "item"),
        ("MAXI PAD", "MAXI PAD 6.99", False, "item"),
        ("CASHEWS", "CASHEWS 6.99", False, "item"),
        ("CARDIGAN", "CARDIGAN 12.60", False, "item"),
        ("CARDAMOM", "CARDAMOM 5.99", False, "item"),
        ("CUSTARD", "CUSTARD 4.29", False, "item"),
        ("MASTER LOCK", "MASTER LOCK 9.99", False, "item"),
        ("SUBWAY SANDWICH", "SUBWAY SANDWICH 8.99", False, "item"),
        ("SUB ROLL", "SUB ROLL 3.49", False, "item"),
        ("SUB TOAST", "SUB TOAST 5.99", False, "item"),
        ("MOUNT", "MOUNT 19.99", False, "item"),
        ("VALANCE", "VALANCE 14.99", False, "item"),
        ("COCONUT SHAVINGS", "COCONUT SHAVINGS 3.99", False, "item"),
        ("EASTER CARD", "EASTER CARD 3.99", False, "skip"),
        ("TOTAL CEREAL", "TOTAL CEREAL 5.49", False, "skip"),
    ],
)
def test_classify_priced_line_lookalike_negatives(
    dist_fn, label: str, raw_line: str, after_subtotal: bool, expected: str
) -> None:
    assert (
        classify_priced_line(
            label, raw_line, after_subtotal=after_subtotal, dist_fn=dist_fn
        )
        == expected
    )


def test_parse_receipt_text_end_to_end_chick_fil_a() -> None:
    text = (
        "Welcome to Chick-i X05\n"
        "SPICY DELUXE 11.49\n"
        "WAFFLE FRIES 5.29\n"
        "LEMONADE 5.14\n"
        "Sub. Tatah 21.92\n"
        "ax 0.00\n"
        "Tota 21.92\n"
        "Rastercard: 21.92\n"
        "Visit-chick-f1l=a.com/Forgoi2Scan"
    )
    ext = parse_receipt_text(text)
    assert ext.merchant == "CHICK-FIL-A"
    assert ext.subtotal == 21.92
    assert ext.tax == 0.0
    assert ext.total == 21.92
    assert [i.name for i in ext.line_items] == [
        "SPICY DELUXE",
        "WAFFLE FRIES",
        "LEMONADE",
    ]


@pytest.mark.parametrize(
    "header",
    [
        "KFC",
        "CINCO DE MAYO",
        "WALL ART STUDIO",
        "JOE'S DINER",
        "FOUR SEASONS",
        "CHICKEN HUT",
        "ACME WHOLESALE FOODS",
    ],
)
def test_extract_merchant_preserves_local_stores_verbatim(header: str) -> None:
    assert _extract_merchant([header, "ITEM 1.00", "TOTAL 1.00"]) == header


def test_extract_merchant_prefers_multi_word_line_above_address_over_logo_fragment() -> (
    None
):
    lines = [
        "little",
        "bic",
        "burgen",
        "jera",
        "little big burger",
        "12345 sw horizon blvd #41",
        "beaverton, or 97007",
    ]
    assert _extract_merchant(lines) == "little big burger"


def test_extract_merchant_keeps_multi_word_top_header_with_non_latin_above_address() -> (
    None
):
    lines = [
        "CAM Asia Supermarket",
        "克城华欣超市",
        "21200 Miles Rd.",
        "North Randall, OH 44128",
    ]
    assert _extract_merchant(lines) == "CAM Asia Supermarket"


def test_extract_merchant_ignores_store_number_line_above_address() -> None:
    lines = ["BOBA", "Store #12", "100 Main St"]
    assert _extract_merchant(lines) == "BOBA"


def test_parse_receipt_text_ace_hardware_address_anchored_and_inline_subtotal_tax() -> (
    None
):
    text = "\n".join(
        [
            "OE Progress",
            "Hardware Ridge",
            "THANK YOU FOR SHOPPING AT",
            "ACE PROGRESS RIDGE 18685",
            "14805 SW BARROWS ROAD, #101",
            "BEAVERTON, OR 97007",
            'MOUNTNG TAPE 1X60" 12.99',
            "SUB-TOTAL: 12.99 TAX: .00",
            "TOTAL: $ 12.99",
            "BC AMT: 12.99",
        ]
    )
    ext = parse_receipt_text(text)

    assert ext.merchant == "ACE PROGRESS RIDGE 18685"
    assert ext.address == "14805 SW BARROWS ROAD, #101, BEAVERTON, OR 97007"
    assert ext.subtotal == 12.99
    assert ext.tax == 0.0
    assert ext.total == 12.99
    assert [i.name for i in ext.line_items] == ['MOUNTNG TAPE 1X60"']


@pytest.mark.parametrize(
    ("width", "height", "expected"),
    [
        (615, 1623, False),
        (600, 1800, True),
        (610, 1872, True),
        (600, 2147, True),
    ],
)
def test_should_chunk_thresholds(width: int, height: int, expected: bool) -> None:
    assert should_chunk(width, height) is expected


def test_strip_pii_text_preserves_store_numbers_across_newlines() -> None:
    raw = (
        "Tisard #111\n"
        "7850 SW Dartmouth\n"
        "Tigard, OR 97223\n"
        "CARD # *000000000005506\n"
        "VISA ****1234\n"
        "Phone: (503) 555-0199"
    )
    cleaned = strip_pii_text(raw)
    assert "Tisard #111" in cleaned
    assert "7850 SW Dartmouth" in cleaned
    assert "Tigard, OR 97223" in cleaned
    assert "000000000005506" not in cleaned
    assert "1234" not in cleaned
    assert "555-0199" not in cleaned


def test_extract_address_costco_directional_fallback() -> None:
    lines = ["WHOLESALE", "Tisard #111", "7850 SW Dartmouth", "Tigard, OR 97223"]
    assert _extract_address(lines) == "7850 SW Dartmouth, Tigard, OR 97223"


def test_extract_address_chick_fil_a_city_state_fallback() -> None:
    lines = ["Welcome to Chick-", "Cedar Hills Blvd FSR () 7", "Beaverton, OR"]
    assert _extract_address(lines) == "Cedar Hills Blvd FSR () 7, Beaverton, OR"


def test_extract_address_non_address_lines_return_none() -> None:
    assert _extract_address(["PPR, BELL GRN 1.99", "DRIVE THRU"]) is None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (True, None),
        (False, None),
        (None, None),
        (42, 42.0),
        (3.5, 3.5),
        (math.inf, None),
        (-math.inf, None),
        (math.nan, None),
        (".75", 0.75),
        ("-12.50 T", -12.5),
        ("$1,234.56 FS", 1234.56),
        ("not-a-number", None),
    ],
)
def test_as_number_edge_cases(raw: object, expected: float | None) -> None:
    assert as_number(raw) == expected


def test_normalize_extraction_dict_aliases_and_filtering() -> None:
    normalized = normalize_extraction_dict(
        {
            "date": "2025-03-15",
            "lineItems": [
                {"item_name": "APPLES", "final_price": "$3.50 T", "qty": "2"},
                {"description": "BREAD", "amount": "4.25", "unit": "ea"},
                {"item_name": "", "final_price": 1.00},
            ],
            "products": [{"item_name": "IGNORED"}],
            "total": "$7.75",
            "card_last4": "VISA ****9876",
            "raw_text": None,
        }
    )
    assert normalized["receipt_date"] == "2025-03-15"
    assert [i["name"] for i in normalized["line_items"]] == ["APPLES", "BREAD"]
    assert normalized["line_items"][0]["price"] == 3.5
    assert normalized["line_items"][0]["quantity"] == 2.0
    assert normalized["line_items"][1]["price"] == 4.25
    assert normalized["total"] == 7.75
    assert normalized["card_last4"] == "9876"
    assert normalized["raw_text"] == ""


def test_parse_json_reply_and_strict_schema_for_mistral() -> None:
    assert _parse_json_reply('```json\n{"merchant": "ACME", "total": 12.5}\n```') == {
        "merchant": "ACME",
        "total": 12.5,
    }
    assert _parse_json_reply('Here is the JSON: {"merchant": "ACME"} done.') == {
        "merchant": "ACME"
    }
    with pytest.raises(ValueError, match="Expected JSON object"):
        _parse_json_reply("[1, 2, 3]")

    schema = _MistralReceipt.model_json_schema()
    assert "raw_text" not in schema["properties"]
    assert "raw_text" not in schema.get("required", [])
    assert schema["additionalProperties"] is False


def test_parse_settings_defaults_and_blank_env_strings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    names = (
        "RANA_DB_PATH",
        "RANA_IMAGE_DIR",
        "RANA_BATCH_ROOT_DIR",
        "RANA_STORAGE_BACKEND",
        "RANA_S3_BUCKET",
        "RANA_S3_PREFIX",
        "RANA_S3_ENDPOINT_URL",
        "RANA_S3_REGION",
        "RANA_PROVIDER",
        "RANA_ENRICHMENT_ENABLED",
        "RANA_ENRICHMENT_MODE",
        "OLLAMA_API_KEY",
        "MISTRAL_API_KEY",
        "RANA_PROVIDER_TIMEOUT_S",
        "RANA_LONG_RECEIPT_PX",
        "RANA_LONG_RECEIPT_RATIO",
        "RANA_CHUNK_TARGET_HEIGHT_PX",
        "RANA_CHUNK_OVERLAP_PX",
        "OLLAMA_CLOUD_MODEL",
        "MISTRAL_OCR_MODEL",
        "RANA_GEMINI_MODEL",
        "RANA_CLAUDE_MODEL",
        "RANA_PYDANTIC_AI_MODEL",
    )
    for name in names:
        monkeypatch.delenv(name, raising=False)
    defaults = parse_settings()
    assert defaults == Settings(fx_refresh_interval_s=86400.0)

    for name, value in {
        "RANA_DB_PATH": "  ",
        "RANA_PROVIDER_TIMEOUT_S": "",
        "RANA_ENRICHMENT_ENABLED": "YES",
        "RANA_GEMINI_MODEL": "google:gemini-2.5-pro",
        "RANA_CLAUDE_MODEL": "anthropic:claude-sonnet-4",
        "RANA_PYDANTIC_AI_MODEL": "  ",
    }.items():
        monkeypatch.setenv(name, value)
    parsed = parse_settings()
    assert parsed.db_path == Path("data/rana.db")
    assert parsed.provider_timeout_s == 30.0
    assert parsed.enrichment_enabled is True
    assert parsed.gemini_model == "google:gemini-2.5-pro"
    assert parsed.claude_model == "anthropic:claude-sonnet-4"
    assert parsed.pydantic_ai_model is None


def test_parse_settings_rejects_invalid_values(monkeypatch: pytest.MonkeyPatch) -> None:
    from environs import EnvError

    monkeypatch.setenv("RANA_PROVIDER_TIMEOUT_S", "not-a-number")
    with pytest.raises(EnvError):
        parse_settings()

    monkeypatch.setenv("RANA_PROVIDER_TIMEOUT_S", "30")
    monkeypatch.setenv("RANA_ENRICHMENT_ENABLED", "sometimes")
    with pytest.raises(EnvError):
        parse_settings()

    monkeypatch.delenv("RANA_ENRICHMENT_ENABLED")
    monkeypatch.setenv("RANA_STORAGE_BACKEND", "unknown")
    with pytest.raises(ValueError, match="RANA_STORAGE_BACKEND"):
        parse_settings()


@pytest.mark.parametrize(
    ("requested", "default_provider", "enrichment_enabled", "target_status", "expected"),
    [
        (
            None,
            LOCAL_PROVIDER_NAME,
            False,
            (True, "local"),
            ProviderRoutePlan(provider_name=LOCAL_PROVIDER_NAME),
        ),
        (
            LOCAL_PROVIDER_NAME,
            "gemini",
            False,
            (True, "local"),
            ProviderRoutePlan(provider_name=LOCAL_PROVIDER_NAME),
        ),
        (
            None,
            "gemini",
            False,
            (True, "ok"),
            ProviderRoutePlan(
                provider_name=LOCAL_PROVIDER_NAME,
                fallback_from="gemini",
                enrichment_error="Cloud enrichment disabled; used offline baseline",
            ),
        ),
        (
            "bogus",
            LOCAL_PROVIDER_NAME,
            True,
            None,
            ProviderRoutePlan(
                provider_name=LOCAL_PROVIDER_NAME,
                fallback_from="bogus",
                enrichment_error="Unknown provider 'bogus'",
            ),
        ),
        (
            "gemini",
            LOCAL_PROVIDER_NAME,
            True,
            (False, "missing GEMINI_API_KEY"),
            ProviderRoutePlan(
                provider_name=LOCAL_PROVIDER_NAME,
                fallback_from="gemini",
                enrichment_error="gemini not configured: missing GEMINI_API_KEY",
            ),
        ),
        (
            "gemini",
            LOCAL_PROVIDER_NAME,
            True,
            (True, "configured"),
            ProviderRoutePlan(provider_name="gemini"),
        ),
    ],
)
def test_plan_provider_route_all_cases(
    requested: str | None,
    default_provider: str,
    enrichment_enabled: bool,
    target_status: tuple[bool, str] | None,
    expected: ProviderRoutePlan,
) -> None:
    plan = plan_provider_route(
        requested,
        default_provider=default_provider,
        enrichment_enabled=enrichment_enabled,
        target_status=target_status,
    )
    assert plan == expected


@pytest.mark.parametrize(
    ("metrics", "expected_ok", "expected_substr"),
    [
        (ImageQualityMetrics(width=79, height=200), False, "too small"),
        (
            ImageQualityMetrics(
                width=400,
                height=600,
                mean_luma=20.0,
                std_luma=30.0,
                edge_mean=10.0,
                edge_std=30.0,
            ),
            False,
            "too dark",
        ),
        (
            ImageQualityMetrics(
                width=400,
                height=600,
                mean_luma=120.0,
                std_luma=8.0,
                edge_mean=10.0,
                edge_std=30.0,
            ),
            False,
            "blank or lacks contrast",
        ),
        (
            ImageQualityMetrics(
                width=400,
                height=600,
                mean_luma=252.0,
                std_luma=12.0,
                edge_mean=10.0,
                edge_std=30.0,
            ),
            False,
            "overexposed",
        ),
        (
            ImageQualityMetrics(
                width=400,
                height=600,
                mean_luma=180.0,
                std_luma=40.0,
                edge_mean=4.0,
                edge_std=20.0,
            ),
            False,
            "too blurry",
        ),
        (
            ImageQualityMetrics(
                width=400,
                height=600,
                mean_luma=180.0,
                std_luma=40.0,
                edge_mean=12.0,
                edge_std=35.0,
            ),
            True,
            None,
        ),
    ],
)
def test_evaluate_image_metrics_all_thresholds(
    metrics: ImageQualityMetrics,
    expected_ok: bool,
    expected_substr: str | None,
) -> None:
    ok, reason = evaluate_image_metrics(metrics)
    assert ok is expected_ok
    if expected_substr is None:
        assert reason is None
    else:
        assert reason is not None and expected_substr in reason


def test_assess_extraction_readability() -> None:
    ok_ext = ReceiptExtraction(merchant="TRADER JOE'S", total=9.99)
    assert assess_extraction_readability(ok_ext, "TRADER JOE'S TOTAL 9.99") == (
        True,
        None,
    )
    assert assess_extraction_readability(ok_ext, "hi") == (
        False,
        "OCR extracted too little readable text.",
    )
    empty_ext = ReceiptExtraction()
    assert assess_extraction_readability(empty_ext, "1234567890abcdef") == (
        False,
        "Could not identify merchant, line items, or total.",
    )


def test_plan_chunk_ranges_overlap_sliver_and_stall_clamp() -> None:
    # Non-chunked
    assert plan_chunk_ranges(600, 1200) == ((0, 1200),)

    # Overlap math with exact cursor splits
    ranges = plan_chunk_ranges(
        600, 2300, find_split=lambda y: y, target_height=950, overlap=140
    )
    assert ranges == ((0, 1020), (880, 1970), (1830, 2300))

    # Sliver-tail suppression: height=1200 with height_threshold=1000, aspect=1.5,
    # target=950 -> tail < 950//3
    sliver_ranges = plan_chunk_ranges(
        600,
        1200,
        find_split=lambda y: y,
        height_threshold=1000,
        aspect_threshold=1.5,
        target_height=950,
        overlap=140,
    )
    assert sliver_ranges == ((0, 1200),)

    # Stalled find_split (always returns 10) clamps to cursor
    stalled = plan_chunk_ranges(
        600, 2300, find_split=lambda _y: 10, target_height=950, overlap=140
    )
    assert stalled == ((0, 1020), (880, 1970), (1830, 2300))


def test_find_pii_spans_matches_strip_pii_text_rules() -> None:
    line = "VISA ****1234 Tel: (503) 555-0199"
    spans = find_pii_spans(line)
    masked = [line[s:e] for s, e in spans]
    assert " ****1234" in masked
    assert "Tel: (503) 555-0199" in masked
    assert find_pii_spans("") == ()


def test_resolve_enrichment_result_preserves_ok_local_on_cloud_fallback() -> None:
    existing = ReceiptOut(
        id=1,
        status="ok",
        image_path="a.png",
        image_size_bytes=100,
        image_sha256="abc",
        image_url="/api/receipts/1/image",
        mime_type="image/png",
        provider="ocria-nano",
        merchant="ACME",
        total=10.0,
        raw_text="ACME 10.00",
        line_items=[LineItem(name="MILK", price=10.0)],
        chunks=[ChunkRecord(chunk_index=0, y_start=0, y_end=500, status="ok")],
        created_at="2025-01-01T00:00:00Z",
        updated_at="2025-01-01T00:00:00Z",
    )
    fallback_processed = _ProcessedImage(
        status="unreadable",
        unreadable_reason="bad",
        provider="ocria-nano",
        fallback_from="gemini",
        enrichment_error="timeout",
        extraction=ReceiptExtraction(readable=False),
    )
    # Preserves existing when existing.provider ("ocria-nano") != fallback? Wait:
    # When existing.provider == "gemini" (or different from processed.provider), it
    # preserves.
    existing_cloud = existing.model_copy(update={"provider": "claude"})
    preserved = resolve_enrichment_result(existing_cloud, fallback_processed)
    assert preserved.status == "ok"
    assert preserved.provider == "claude"
    assert preserved.fallback_from == "gemini"
    assert preserved.enrichment_error == "timeout"
    assert preserved.extraction.merchant == "ACME"

    # When fallback_from is None, returns processed directly.
    direct = _ProcessedImage(
        status="ok",
        unreadable_reason=None,
        provider="gemini",
        fallback_from=None,
        enrichment_error=None,
        extraction=ReceiptExtraction(
            merchant="NEW", total=12.0, line_items=[LineItem(name="Tea", price=12.0)]
        ),
    )
    assert resolve_enrichment_result(existing, direct) == direct


def test_merge_chunk_extractions_and_summarize_chunk_counts() -> None:
    ext0 = ReceiptExtraction(
        raw_text="ACME\n123 MAIN ST\n03/15/25\nMILK 3.50\nTOTAL 3.50",
        merchant="ACME",
        address="123 MAIN ST",
        receipt_date="03/15/25",
        total=3.50,
        line_items=[LineItem(name="MILK", price=3.50, chunk_index=0)],
    )
    ext1 = ReceiptExtraction(
        raw_text="BREAD 2.50\nTAX 0.50\nTOTAL 6.50\nCARD 4321",
        merchant="IGNORED FOOTER",
        tax=0.50,
        total=6.50,
        card_last4="4321",
        line_items=[LineItem(name="BREAD", price=2.50, chunk_index=1)],
    )
    rec0 = ChunkRecord(
        chunk_index=0,
        y_start=0,
        y_end=950,
        status="ok",
        raw_text=ext0.raw_text,
        item_count=1,
        extracted_total=3.50,
    )
    rec1 = ChunkRecord(
        chunk_index=1,
        y_start=880,
        y_end=1800,
        status="ok",
        raw_text=ext1.raw_text,
        item_count=1,
        extracted_total=6.50,
    )
    status, reason, merged = merge_chunk_extractions([rec0, rec1], [(0, ext0), (1, ext1)])
    assert status == "ok"
    assert reason is None
    assert merged.merchant == "ACME"
    assert merged.address == "123 MAIN ST"
    assert merged.total == 6.50
    assert merged.tax == 0.50
    assert merged.card_last4 == "4321"
    assert [i.name for i in merged.line_items] == ["MILK", "BREAD"]

    # Failed final chunk -> total=None and status="partial"
    failed_rec1 = ChunkRecord(
        chunk_index=1, y_start=880, y_end=1800, status="failed", error="timeout"
    )
    partial_status, partial_reason, partial_ext = merge_chunk_extractions(
        [rec0, failed_rec1], [(0, ext0)]
    )
    assert partial_status == "partial"
    assert partial_reason is None
    assert partial_ext.total is None

    assert summarize_chunk_counts([rec0, failed_rec1], "partial") == (2, 1, 1)
    assert summarize_chunk_counts([], "unreadable") == (1, 0, 0)
    assert summarize_chunk_counts([], "ok") == (1, 1, 0)


def test_batch_pure_helpers_and_validate_media_bytes() -> None:
    from rana.batch import (
        classify_batch_outcome,
        is_ignored_batch_entry,
        plan_crash_outcome,
    )
    from rana.quality import NON_RECEIPT_REASON
    from rana.schemas import ReceiptOut
    from rana.storage import UnsupportedMediaError, validate_media_bytes

    assert is_ignored_batch_entry("") is True
    assert is_ignored_batch_entry("__MACOSX") is True
    assert is_ignored_batch_entry(".DS_Store") is True
    assert is_ignored_batch_entry("._receipt.jpg") is True
    assert is_ignored_batch_entry("Thumbs.db") is True
    assert is_ignored_batch_entry("receipt.pdf") is False

    assert plan_crash_outcome(1) == "retry"
    assert plan_crash_outcome(2) == "fail"

    base = ReceiptOut(
        id=1,
        status="ok",
        image_path="a.jpg",
        image_url="/api/receipts/1/image",
        preview_url="/api/receipts/1/preview",
        image_size_bytes=100,
        image_sha256="abc",
        mime_type="image/jpeg",
        provider="ocria-nano",
        created_at="2026-01-01T00:00:00Z",
        updated_at="2026-01-01T00:00:00Z",
    )
    assert classify_batch_outcome(base, created=False) == (
        "duplicate",
        "Duplicate of receipt #1",
    )
    assert classify_batch_outcome(base, created=True) == ("completed", None)
    non_receipt = base.model_copy(
        update={"status": "unreadable", "unreadable_reason": NON_RECEIPT_REASON}
    )
    assert classify_batch_outcome(non_receipt, created=True) == (
        "skipped",
        NON_RECEIPT_REASON,
    )
    blurry = base.model_copy(
        update={"status": "unreadable", "unreadable_reason": "Image is too blurry"}
    )
    assert classify_batch_outcome(blurry, created=True) == (
        "unreadable",
        "Image is too blurry",
    )

    # validate_media_bytes strips ; charset=... parameters
    mime, ext = validate_media_bytes(
        b"%PDF-1.4\n%", filename="r.pdf", content_type="application/pdf; charset=binary"
    )
    assert (mime, ext) == ("application/pdf", "pdf")
    with pytest.raises(UnsupportedMediaError):
        validate_media_bytes(
            b"not a media file", filename="x.txt", content_type="text/plain"
        )


def test_parse_receipt_text_spaced_decimals_split_items_and_discount_summary() -> None:
    raw = (
        "CAM ASIA SUPERMARKET\n"
        "1234 SE POWELL BLVD\n"
        "03. 14. 25\n"
        "LIVE DUNGENESS CRAB\n"
        "100 9.49\n"
        "BOK CHOY 2. 50\n"
        "COUPON -1.00\n"
        "TOTAL DISCOUNT 1.00\n"
        "DISCOUNT 1.00\n"
        "TOTAL\n"
        "52.98\n"
    )
    ext = parse_receipt_text(raw)
    assert [(it.name, it.price) for it in ext.line_items] == [
        ("LIVE DUNGENESS CRAB", 9.49),
        ("BOK CHOY", 2.50),
        ("COUPON", -1.00),
    ]
    assert all(it.name != "100" and it.name != "TOTAL" for it in ext.line_items)
    assert ext.receipt_date is None  # 03. 14. 25 was not mangled into a price

    spaced_total = parse_receipt_text("CAM ASIA SUPERMARKET\nMILK 2. 50\nTOTAL $52. 98\n")
    assert spaced_total.total == 52.98
    assert [(it.name, it.price) for it in spaced_total.line_items] == [("MILK", 2.50)]


def test_dotted_date_and_phone_prefix_are_not_paired_as_prices() -> None:
    dated = parse_receipt_text("ACME MART\nEGGS 2.20\nFRESH CRAB\n03. 14. 25\nTOTAL 9.49")
    phone = parse_receipt_text(
        "ACME MART\nEGGS 2.20\nFRESH CRAB\n(123) 456-7890 9.49\nTOTAL 9.49"
    )

    assert [(item.name, item.price) for item in dated.line_items] == [("EGGS", 2.2)]
    assert [(item.name, item.price) for item in phone.line_items] == [("EGGS", 2.2)]


def test_enrichment_auto_when_cloud_key_present(monkeypatch: pytest.MonkeyPatch) -> None:
    for k in ("RANA_ENRICHMENT_ENABLED", "RANA_ENRICHMENT_MODE", "OLLAMA_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    assert parse_settings().enrichment_mode == "off"
    monkeypatch.setenv("MISTRAL_API_KEY", "k")
    assert parse_settings().enrichment_mode == "auto"
    monkeypatch.setenv("RANA_ENRICHMENT_ENABLED", "false")
    assert parse_settings().enrichment_mode == "off"
