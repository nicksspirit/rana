from __future__ import annotations

import hashlib
import io
import json
import sqlite3
import zipfile
from pathlib import Path

import pytest
from PIL import Image

from rana.parser import parse_receipt_text
from rana.schemas import LineItem, ReceiptExtraction
from tests.conftest import (
    SAMPLE_RECEIPTS_DIR,
    StubProvider,
    make_readable_image,
)


@pytest.mark.parametrize(
    ("fmt", "filename", "mime_type"),
    [
        ("PNG", "receipt.png", "image/png"),
        ("JPEG", "receipt.jpg", "image/jpeg"),
    ],
)
def test_upload_stores_exact_bytes_on_disk_and_no_blobs_in_sqlite(
    app_factory, fmt: str, filename: str, mime_type: str
) -> None:
    # Arrange
    client, settings, _ = app_factory()
    raw_bytes = make_readable_image(fmt=fmt, seed=1)
    expected_sha = hashlib.sha256(raw_bytes).hexdigest()

    # Act
    res = client.post("/api/receipts", files={"file": (filename, raw_bytes, mime_type)})

    # Assert
    assert res.status_code == 201
    body = res.json()
    assert body["duplicate"] is False
    assert body["image_sha256"] == expected_sha
    assert body["image_size_bytes"] == len(raw_bytes)
    assert body["mime_type"] == mime_type

    stored_path = settings.image_dir / Path(body["image_path"]).name
    assert stored_path.exists()
    assert stored_path.read_bytes() == raw_bytes

    img_res = client.get(f"/api/receipts/{body['id']}/image")
    assert img_res.status_code == 200
    assert img_res.content == raw_bytes

    # SQLite schema has zero BLOB columns and DB file does not contain image bytes.
    with sqlite3.connect(settings.db_path) as conn:
        tables = [
            r[0]
            for r in conn.execute(
                (
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT "
                    "LIKE 'sqlite_%'"
                )
            ).fetchall()
        ]
        assert set(tables) >= {"receipts", "line_items", "receipt_chunks"}
        for table in tables:
            cols = conn.execute(f"PRAGMA table_info({table})").fetchall()
            for col in cols:
                assert "BLOB" not in (col[2] or "").upper()
        row = conn.execute(
            "SELECT * FROM receipts WHERE id = ?", (body["id"],)
        ).fetchone()
        assert row is not None

    assert raw_bytes not in settings.db_path.read_bytes()


def test_duplicate_upload_returns_200_and_same_receipt_id(app_factory) -> None:
    # Arrange
    client, _, _ = app_factory()
    raw_bytes = make_readable_image(fmt="PNG", seed=2)

    # Act
    first = client.post(
        "/api/receipts", files={"file": ("r.png", raw_bytes, "image/png")}
    )
    second = client.post(
        "/api/receipts", files={"file": ("r.png", raw_bytes, "image/png")}
    )

    # Assert
    assert first.status_code == 201
    assert second.status_code == 200
    assert first.json()["duplicate"] is False
    assert second.json()["duplicate"] is True
    assert second.json()["id"] == first.json()["id"]
    assert client.get("/api/receipts").json()["total"] == 1


def test_real_ocria_nano_safeway_receipt_and_phone_stripping(
    app_factory, real_ocria_provider
) -> None:
    # Arrange
    sample_path = SAMPLE_RECEIPTS_DIR / "reciept_20250329_20481396.png"
    assert sample_path.exists(), f"Missing sample receipt: {sample_path}"
    raw_bytes = sample_path.read_bytes()
    client, settings, _ = app_factory(providers={"ocria-nano": real_ocria_provider})

    # Act
    res = client.post(
        "/api/receipts",
        files={"file": (sample_path.name, raw_bytes, "image/png")},
    )

    # Assert
    assert res.status_code == 201
    body = res.json()
    assert body["status"] == "ok"
    assert body["provider"] == "ocria-nano"
    assert body["merchant"] and "SAFEWAY" in body["merchant"].upper()
    assert body["address"]
    assert body["receipt_date"]
    assert body["total"] == pytest.approx(9.99, abs=0.05)
    assert body["tax"] == pytest.approx(0.0, abs=0.05)
    assert body["card_last4"] == "5506"
    assert len(body["line_items"]) >= 1

    serialized = json.dumps(body)
    for phone in ("(503) 590-0543", "(503) 590-0411", "590-0543", "590-0411"):
        assert phone not in serialized

    with sqlite3.connect(settings.db_path) as conn:
        db_dump = " ".join(
            str(v)
            for table in ("receipts", "line_items", "receipt_chunks")
            for row in conn.execute(f"SELECT * FROM {table}").fetchall()
            for v in row
            if v is not None
        )
    for phone in ("(503) 590-0543", "(503) 590-0411", "590-0543", "590-0411"):
        assert phone not in db_dump


def test_pii_loyalty_and_phone_numbers_stripped_from_all_fields_and_db(
    app_factory,
) -> None:
    # Arrange
    pii_extraction = ReceiptExtraction(
        raw_text=(
            "ACME GROCERY\n"
            "123 Main St 503-555-0199\n"
            "CALL 1-800-555-0123\n"
            "LOYALTY # 9988776655\n"
            "REWARDS MEMBER 123456789\n"
            "CLUB CARD: 4455667788\n"
            "APPLES 3.50\n"
            "TOTAL 3.50"
        ),
        merchant="ACME GROCERY 503-555-0199",
        address="123 Main St, Portland, OR 97201 1-800-555-0123",
        total=3.50,
        line_items=[
            LineItem(
                name="APPLES 503-555-0199",
                price=3.50,
                raw_line="APPLES 503-555-0199 3.50",
            ),
            LineItem(
                name="LOYALTY # 9988776655",
                price=0.0,
                raw_line="LOYALTY # 9988776655 0.00",
            ),
        ],
        readable=True,
    )
    client, settings, _ = app_factory(
        providers={"ocria-nano": StubProvider(result=pii_extraction)}
    )
    raw_bytes = make_readable_image(fmt="PNG", seed=3)

    # Act
    res = client.post(
        "/api/receipts", files={"file": ("pii.png", raw_bytes, "image/png")}
    )

    # Assert
    assert res.status_code == 201
    body = res.json()
    sensitive_tokens = [
        "9988776655",
        "123456789",
        "4455667788",
        "503-555-0199",
        "1-800-555-0123",
    ]
    serialized = json.dumps(body)
    for token in sensitive_tokens:
        assert token not in serialized

    with sqlite3.connect(settings.db_path) as conn:
        receipt_row = dict(
            zip(
                [d[0] for d in conn.execute("SELECT * FROM receipts").description],
                conn.execute(
                    "SELECT * FROM receipts WHERE id = ?", (body["id"],)
                ).fetchone(),
            )
        )
        item_rows = conn.execute(
            "SELECT name, raw_line FROM line_items WHERE receipt_id = ?", (body["id"],)
        ).fetchall()
        chunk_rows = conn.execute(
            "SELECT raw_text FROM receipt_chunks WHERE receipt_id = ?", (body["id"],)
        ).fetchall()

    combined_db = " ".join(
        [
            receipt_row.get("raw_text") or "",
            receipt_row.get("merchant") or "",
            receipt_row.get("address") or "",
            *[f"{n} {rl or ''}" for n, rl in item_rows],
            *[rt or "" for (rt,) in chunk_rows],
        ]
    )
    for token in sensitive_tokens:
        assert token not in combined_db


def test_fees_tax_subtotal_total_and_card_last4_persisted(app_factory) -> None:
    # Arrange
    receipt_text = (
        "FRESH MARKET\n"
        "456 Oak Ave\n"
        "03/15/2025\n"
        "ORGANIC MILK 6.00\n"
        "SOURDOUGH BREAD 14.00\n"
        "SUBTOTAL 20.00\n"
        "DELIVERY FEE 4.99\n"
        "BAG FEE 0.50\n"
        "TAX 1.60\n"
        "TOTAL 27.09\n"
        "VISA **** 4321\n"
    )
    extraction = parse_receipt_text(receipt_text)
    client, settings, _ = app_factory(
        providers={"ocria-nano": StubProvider(result=extraction)}
    )
    raw_bytes = make_readable_image(fmt="PNG", seed=4)

    # Act
    res = client.post(
        "/api/receipts", files={"file": ("fees.png", raw_bytes, "image/png")}
    )

    # Assert
    assert res.status_code == 201
    body = res.json()
    assert body["subtotal"] == pytest.approx(20.00)
    assert body["fees"] == pytest.approx(5.49)
    assert body["tax"] == pytest.approx(1.60)
    assert body["total"] == pytest.approx(27.09)
    assert body["card_last4"] == "4321"

    fetched = client.get(f"/api/receipts/{body['id']}").json()
    assert fetched["fees"] == pytest.approx(5.49)
    assert fetched["card_last4"] == "4321"


def _make_webp_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (100, 100), (200, 200, 200)).save(buf, format="WEBP")
    return buf.getvalue()


@pytest.mark.parametrize(
    ("filename", "payload", "content_type"),
    [
        ("notes.txt", b"hello world receipt text", "text/plain"),
        ("photo.webp", _make_webp_bytes(), "image/webp"),
        ("fake.jpg", b"%PDF-1.4\npretending to be jpg", "image/jpeg"),
        ("program.exe", b"MZ\x90\x00not a receipt", "application/octet-stream"),
    ],
)
def test_non_jpeg_png_uploads_rejected_with_415(
    app_factory, filename: str, payload: bytes, content_type: str
) -> None:
    # Arrange
    client, _, _ = app_factory()

    # Act
    res = client.post("/api/receipts", files={"file": (filename, payload, content_type)})

    # Assert
    assert res.status_code == 415
    assert "detail" in res.json()
    assert client.get("/api/receipts").json()["total"] == 0


def test_pwa_endpoints_return_200_and_valid_manifest(app_factory) -> None:
    # Arrange
    client, _, _ = app_factory()

    # Act & Assert
    index_res = client.get("/")
    assert index_res.status_code == 200
    assert "text/html" in index_res.headers["content-type"]

    manifest_res = client.get("/manifest.webmanifest")
    assert manifest_res.status_code == 200
    manifest = manifest_res.json()
    assert manifest["name"]
    assert len(manifest["icons"]) >= 2

    sw_res = client.get("/sw.js")
    assert sw_res.status_code == 200

    for asset in (
        "/static/icons/icon-192.png",
        "/static/icons/icon-512.png",
        "/static/queue.js",
        "/static/autocrop.js",
        "/static/vendor/scanic.js",
        "/static/app.js",
        "/static/styles.css",
    ):
        r = client.get(asset)
        assert r.status_code == 200, f"Asset {asset} returned {r.status_code}"


def test_exif_rotated_photo_is_transposed_for_ocr_while_preserving_original_bytes(
    app_factory,
) -> None:
    # Arrange: 600x300 landscape image with EXIF Orientation=6 (90° CW -> 300x600
    # upright).
    raw_img = Image.open(
        io.BytesIO(make_readable_image(fmt="JPEG", width=600, height=300, seed=42))
    )
    exif = Image.Exif()
    exif[274] = 6
    buf = io.BytesIO()
    raw_img.save(buf, format="JPEG", exif=exif.tobytes())
    raw_bytes = buf.getvalue()

    seen_sizes: list[tuple[int, int]] = []

    def handler(
        image_bytes: bytes, mime_type: str, timeout_s: float
    ) -> ReceiptExtraction:
        with Image.open(io.BytesIO(image_bytes)) as seen:
            seen_sizes.append(seen.size)
        return ReceiptExtraction(
            raw_text="TEST MARKET\nMILK 3.50\nTOTAL 3.50",
            merchant="TEST MARKET",
            line_items=[LineItem(name="MILK", price=3.50, raw_line="MILK 3.50")],
            total=3.50,
            readable=True,
        )

    client, settings, _ = app_factory(
        providers={"ocria-nano": StubProvider(handler=handler)}
    )

    # Act
    res = client.post(
        "/api/receipts", files={"file": ("rotated.jpg", raw_bytes, "image/jpeg")}
    )

    # Assert
    assert res.status_code == 201
    assert seen_sizes == [(300, 600)]
    body = res.json()
    stored_path = settings.image_dir / Path(body["image_path"]).name
    assert stored_path.read_bytes() == raw_bytes


def test_sanitize_preserves_club_items_and_blocks_account_card_leak() -> None:
    # Arrange
    from rana.sanitize import sanitize_extraction

    raw_text = "\n".join(
        [
            "SAM'S CLUB",
            "100 Country Club Rd",
            "LOYALTY # 123456",
            "SAFEWAY CLUB # 998877",
            "ACCOUNT # 9988776655",
            "CLUB SODA 2.50",
            "TURKEY CLUB 8.99",
            "TOTAL 11.49",
        ]
    )

    # Act
    parsed = parse_receipt_text(raw_text)
    sanitized = sanitize_extraction(parsed)

    # Assert
    assert parsed.card_last4 is None
    assert "SAM'S CLUB" in sanitized.raw_text
    assert "100 Country Club Rd" in sanitized.raw_text
    assert "CLUB SODA" in sanitized.raw_text
    assert "TURKEY CLUB" in sanitized.raw_text
    assert "123456" not in sanitized.raw_text
    assert "998877" not in sanitized.raw_text


def test_parser_total_savings_guard_and_hyphenated_subtotal() -> None:
    # Arrange
    raw_text = "\n".join(
        [
            "GROCERY STORE",
            "APPLES 41.00",
            "SUB-TOTAL 41.00",
            "TAX 0.00",
            "TOTAL 45.12",
            "TOTAL SAVINGS 3.50",
        ]
    )

    # Act
    parsed = parse_receipt_text(raw_text)

    # Assert
    assert parsed.subtotal == pytest.approx(41.00)
    assert parsed.total == pytest.approx(45.12)


def test_new_seasons_regression_address_trailing_minus_and_card_number_pii() -> None:
    # Arrange
    from rana.parser import _parse_amount
    from rana.sanitize import sanitize_extraction

    raw_text = "\n".join(
        [
            "NEW SEASONS MARKET",
            "Welcome to Progress Ridge",
            "Cashier: Alex",
            "12/15/26 05:14 PM",
            "ORGANIC BANANAS 2.49",
            "SOURDOUGH BOULE 5.99",
            "LOCAL KOMBUCHA 3.25",
            "MEMBER COUPON 3.00-",
            "MP BAG IT FORWARD 0.05-",
            "SUBTOTAL 8.68",
            "TAX 0.00",
            "TOTAL 8.68",
            "Card Number: ****9876",
            "AUTH CODE 441299",
            "Thank you for shopping with us!",
            "14805 SW Barrows Road",
            "Beaverton, OR 97007",
            "Store Phone: (503) 555-0199",
        ]
    )

    # Act
    parsed = parse_receipt_text(raw_text)
    sanitized = sanitize_extraction(parsed)

    # Assert
    assert _parse_amount("0.05-") == pytest.approx(-0.05)
    assert _parse_amount("-$1.25") == pytest.approx(-1.25)
    assert sanitized.merchant == "NEW SEASONS"
    assert sanitized.address == "14805 SW Barrows Road, Beaverton, OR 97007"
    assert sanitized.receipt_date == "12/15/26"
    assert sanitized.total == pytest.approx(8.68)
    assert sanitized.card_last4 == "9876"

    bag_item = next(it for it in sanitized.line_items if "BAG IT FORWARD" in it.name)
    assert bag_item.price == pytest.approx(-0.05)

    assert "****9876" not in sanitized.raw_text
    assert "9876" not in sanitized.raw_text
    assert "555-0199" not in sanitized.raw_text


def test_optional_cropped_file_on_upload_and_retake_preserves_original_bytes(
    app_factory,
) -> None:
    # Arrange
    orig_bytes = make_readable_image(fmt="PNG", width=500, height=700, seed=101)
    cropped_bytes = make_readable_image(fmt="JPEG", width=320, height=480, seed=102)
    retake_orig_bytes = make_readable_image(fmt="PNG", width=520, height=720, seed=103)
    retake_cropped_bytes = make_readable_image(
        fmt="JPEG", width=300, height=460, seed=104
    )

    seen_sizes: list[tuple[int, int]] = []

    def handler(
        image_bytes: bytes, mime_type: str, timeout_s: float
    ) -> ReceiptExtraction:
        with Image.open(io.BytesIO(image_bytes)) as seen:
            seen_sizes.append(seen.size)
        return ReceiptExtraction(
            raw_text="CROP MART\nAPPLES 4.00\nTOTAL 4.00",
            merchant="CROP MART",
            line_items=[LineItem(name="APPLES", price=4.00, raw_line="APPLES 4.00")],
            total=4.00,
            readable=True,
        )

    client, settings, _ = app_factory(
        providers={"ocria-nano": StubProvider(handler=handler)}
    )

    # Act: upload with valid cropped_file
    up_res = client.post(
        "/api/receipts",
        files={
            "file": ("orig.png", orig_bytes, "image/png"),
            "cropped_file": ("crop.jpg", cropped_bytes, "image/jpeg"),
        },
    )

    # Assert upload
    assert up_res.status_code == 201
    up_body = up_res.json()
    assert up_body["image_sha256"] == hashlib.sha256(orig_bytes).hexdigest()
    assert (
        settings.image_dir / Path(up_body["image_path"]).name
    ).read_bytes() == orig_bytes
    assert seen_sizes == [(320, 480)]

    # Act: retake with valid cropped_file
    rt_res = client.post(
        f"/api/receipts/{up_body['id']}/retake",
        files={
            "file": ("retake_orig.png", retake_orig_bytes, "image/png"),
            "cropped_file": ("retake_crop.jpg", retake_cropped_bytes, "image/jpeg"),
        },
    )

    # Assert retake
    assert rt_res.status_code == 200
    rt_body = rt_res.json()
    assert rt_body["image_sha256"] == hashlib.sha256(retake_orig_bytes).hexdigest()
    assert (
        settings.image_dir / Path(rt_body["image_path"]).name
    ).read_bytes() == retake_orig_bytes
    assert seen_sizes == [(320, 480), (300, 460)]

    # Act: upload with invalid cropped_file falls back gracefully to original file
    fallback_orig = make_readable_image(fmt="PNG", width=440, height=640, seed=105)
    fb_res = client.post(
        "/api/receipts",
        files={
            "file": ("fb.png", fallback_orig, "image/png"),
            "cropped_file": ("bad.txt", b"not an image", "text/plain"),
        },
    )
    assert fb_res.status_code == 201
    assert seen_sizes[-1] == (440, 640)


def test_reprocess_endpoint_reprocesses_existing_ok_receipt(app_factory) -> None:
    # Arrange
    calls = 0

    def handler(
        image_bytes: bytes, mime_type: str, timeout_s: float
    ) -> ReceiptExtraction:
        nonlocal calls
        calls += 1
        total = 10.00 if calls == 1 else 12.34
        return ReceiptExtraction(
            raw_text=f"REPROCESS MART\nITEM {total:.2f}\nTOTAL {total:.2f}",
            merchant="REPROCESS MART",
            line_items=[LineItem(name="ITEM", price=total, raw_line=f"ITEM {total:.2f}")],
            total=total,
            readable=True,
        )

    client, _, _ = app_factory(providers={"ocria-nano": StubProvider(handler=handler)})
    raw_bytes = make_readable_image(fmt="PNG", seed=201)
    created = client.post(
        "/api/receipts", files={"file": ("r.png", raw_bytes, "image/png")}
    )
    assert created.status_code == 201
    rid = created.json()["id"]
    assert created.json()["status"] == "ok"
    assert created.json()["total"] == pytest.approx(10.00)

    # Act
    reproc = client.post(f"/api/receipts/{rid}/reprocess")

    # Assert
    assert reproc.status_code == 200
    body = reproc.json()
    assert body["id"] == rid
    assert body["status"] == "ok"
    assert body["provider"] == "ocria-nano"
    assert body["total"] == pytest.approx(12.34)
    assert calls == 2

    missing = client.post("/api/receipts/99999/reprocess")
    assert missing.status_code == 404


def test_highlights_endpoint_stub_classifies_fields_and_strips_pii(app_factory) -> None:
    # Arrange
    def highlights_handler(image_bytes: bytes):
        return (
            400,
            600,
            [
                {
                    "x": 0.1,
                    "y": 0.05,
                    "w": 0.5,
                    "h": 0.06,
                    "text": "TEST MARKET",
                    "confidence": 0.99,
                },
                {
                    "x": 0.1,
                    "y": 0.12,
                    "w": 0.6,
                    "h": 0.04,
                    "text": "Main:(503) 555-1234",
                    "confidence": 0.95,
                },
                {
                    "x": 0.1,
                    "y": 0.18,
                    "w": 0.6,
                    "h": 0.04,
                    "text": "LOYALTY # 99887766",
                    "confidence": 0.94,
                },
                {
                    "x": 0.1,
                    "y": 0.24,
                    "w": 0.6,
                    "h": 0.04,
                    "text": "123 Main St, Portland, OR 97201",
                    "confidence": 0.97,
                },
                {
                    "x": 0.1,
                    "y": 0.30,
                    "w": 0.4,
                    "h": 0.04,
                    "text": "01/15/25",
                    "confidence": 0.96,
                },
                {
                    "x": 0.1,
                    "y": 0.40,
                    "w": 0.5,
                    "h": 0.04,
                    "text": "MILK 4.50",
                    "confidence": 0.98,
                },
                {
                    "x": 0.1,
                    "y": 0.50,
                    "w": 0.5,
                    "h": 0.04,
                    "text": "TAX 0.00",
                    "confidence": 0.98,
                },
                {
                    "x": 0.1,
                    "y": 0.60,
                    "w": 0.5,
                    "h": 0.05,
                    "text": "TOTAL 12.50",
                    "confidence": 0.99,
                },
            ],
        )

    stub = StubProvider(
        result=ReceiptExtraction(
            raw_text=(
                "TEST MARKET\n123 Main St, Portland, OR 97201\n01/15/25\nMILK "
                "4.50\nTAX 0.00\nTOTAL 12.50"
            ),
            merchant="TEST MARKET",
            address="123 Main St, Portland, OR 97201",
            receipt_date="01/15/25",
            tax=0.0,
            total=12.50,
            line_items=[LineItem(name="MILK", price=4.50, raw_line="MILK 4.50")],
            readable=True,
        ),
        highlights_handler=highlights_handler,
    )
    client, _, _ = app_factory(providers={"ocria-nano": stub})
    raw_bytes = make_readable_image(fmt="PNG", seed=301)
    created = client.post(
        "/api/receipts", files={"file": ("r.png", raw_bytes, "image/png")}
    )
    rid = created.json()["id"]

    # Act
    res = client.get(f"/api/receipts/{rid}/highlights")

    # Assert
    assert res.status_code == 200
    body = res.json()
    assert body["receipt_id"] == rid
    assert body["provider"] == "ocria-nano"
    assert body["image_width"] == 400
    assert body["image_height"] == 600

    by_text = {b["text"]: b for b in body["boxes"]}
    assert by_text["TEST MARKET"]["kind"] == "merchant"
    assert by_text["123 Main St, Portland, OR 97201"]["kind"] == "address"
    assert by_text["01/15/25"]["kind"] == "date"
    assert by_text["MILK 4.50"]["kind"] == "item"
    assert by_text["TAX 0.00"]["kind"] == "tax"
    assert by_text["TOTAL 12.50"]["kind"] == "total"

    serialized = json.dumps(body)
    assert "555-1234" not in serialized
    assert "99887766" not in serialized
    assert client.get("/api/receipts/99999/highlights").status_code == 404


def test_real_ocria_nano_highlights_safeway_normalized_and_no_phone_leak(
    app_factory, real_ocria_provider
) -> None:
    # Arrange
    sample_path = SAMPLE_RECEIPTS_DIR / "reciept_20250329_20481396.png"
    assert sample_path.exists()
    client, _, _ = app_factory(providers={"ocria-nano": real_ocria_provider})
    up = client.post(
        "/api/receipts",
        files={"file": (sample_path.name, sample_path.read_bytes(), "image/png")},
    )
    assert up.status_code == 201
    rid = up.json()["id"]

    # Act
    res = client.get(f"/api/receipts/{rid}/highlights")

    # Assert
    assert res.status_code == 200
    body = res.json()
    assert body["receipt_id"] == rid
    assert body["provider"] == "ocria-nano"
    assert body["image_width"] > 0
    assert body["image_height"] > 0
    assert len(body["boxes"]) >= 5

    kinds = {b["kind"] for b in body["boxes"]}
    assert "merchant" in kinds
    assert "total" in kinds

    for box in body["boxes"]:
        assert 0.0 <= box["x"] <= 1.0
        assert 0.0 <= box["y"] <= 1.0
        assert 0.0 <= box["w"] <= 1.0
        assert 0.0 <= box["h"] <= 1.0
        assert box["text"].strip()

    serialized = json.dumps(body)
    assert "590-0543" not in serialized
    assert "590-0411" not in serialized
    assert "(503)" not in serialized


def test_corrupt_pdf_persists_as_unreadable_and_preserves_original_bytes(
    app_factory, real_ocria_provider
) -> None:
    # Arrange
    client, settings, _ = app_factory(providers={"ocria-nano": real_ocria_provider})
    corrupt_pdf = b"%PDF-1.4\n%corrupt pdf payload without valid xref\n"

    # Act
    res = client.post(
        "/api/receipts",
        files={"file": ("corrupt.pdf", corrupt_pdf, "application/pdf")},
    )

    # Assert
    assert res.status_code == 201
    body = res.json()
    assert body["status"] == "unreadable"
    assert body["mime_type"] == "application/pdf"
    assert body["unreadable_reason"]
    saved = (settings.image_dir / Path(body["image_path"]).name).read_bytes()
    assert saved == corrupt_pdf

    img_res = client.get(f"/api/receipts/{body['id']}/image")
    assert img_res.status_code == 200
    assert img_res.headers["content-type"] == "application/pdf"
    assert img_res.content == corrupt_pdf

    prev_res = client.get(f"/api/receipts/{body['id']}/preview")
    assert prev_res.status_code == 422


def test_real_pdf_receipt_intake_preview_and_highlights(
    app_factory, real_ocria_provider
) -> None:
    # Arrange
    zip_path = (
        Path(__file__).resolve().parent.parent / "data" / "more_sample_reciepts.zip"
    )
    if not zip_path.is_file():
        pytest.skip("more_sample_reciepts.zip not available")

    with zipfile.ZipFile(zip_path) as zf:
        pdf_names = sorted(
            n
            for n in zf.namelist()
            if n.lower().endswith(".pdf")
            and "__MACOSX" not in n
            and not Path(n).name.startswith("._")
        )
        assert pdf_names
        pdf_bytes = zf.read(pdf_names[0])

    client, _, _ = app_factory(providers={"ocria-nano": real_ocria_provider})

    # Act
    up = client.post(
        "/api/receipts",
        files={"file": (Path(pdf_names[0]).name, pdf_bytes, "application/pdf")},
    )

    # Assert
    assert up.status_code == 201
    body = up.json()
    assert body["status"] == "ok"
    assert body["mime_type"] == "application/pdf"
    assert body["total"] is not None or len(body["line_items"]) > 0

    img_res = client.get(f"/api/receipts/{body['id']}/image")
    assert img_res.status_code == 200
    assert img_res.headers["content-type"] == "application/pdf"
    assert img_res.content == pdf_bytes

    prev_res = client.get(f"/api/receipts/{body['id']}/preview")
    assert prev_res.status_code == 200
    assert prev_res.headers["content-type"] == "image/png"
    assert prev_res.content.startswith(b"\x89PNG\r\n\x1a\n")

    hl_res = client.get(f"/api/receipts/{body['id']}/highlights")
    assert hl_res.status_code == 200
    hl = hl_res.json()
    assert hl["image_width"] > 0
    assert hl["image_height"] > 0
    assert len(hl["boxes"]) > 0
