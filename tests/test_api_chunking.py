from __future__ import annotations

import pytest

import rana.pipeline as pipeline_mod
from rana.schemas import LineItem, ReceiptExtraction
from tests.conftest import (
    SAMPLE_RECEIPTS_DIR,
    StubProvider,
    make_readable_image,
    make_tall_image,
)


def test_long_sample_receipt_with_real_ocria_nano_chunks_and_dedupes(
    app_factory, real_ocria_provider
) -> None:
    # Arrange
    sample_path = SAMPLE_RECEIPTS_DIR / "reciept_20250329_20514786.png"
    assert sample_path.exists(), f"Missing sample receipt: {sample_path}"
    raw_bytes = sample_path.read_bytes()
    client, _, _ = app_factory(providers={"ocria-nano": real_ocria_provider})

    # Act
    res = client.post(
        "/api/receipts", files={"file": (sample_path.name, raw_bytes, "image/png")}
    )

    # Assert
    assert res.status_code == 201
    body = res.json()
    assert body["status"] in {"ok", "partial"}
    assert body["chunks_total"] >= 2
    assert body["chunks_succeeded"] >= 2
    assert len(body["chunks"]) == body["chunks_total"]
    assert len(body["line_items"]) > 0
    assert body["total"] == pytest.approx(195.28, abs=1.0)


def test_short_receipt_stays_single_chunk(app_factory) -> None:
    # Arrange
    stub = StubProvider()
    client, _, _ = app_factory(providers={"ocria-nano": stub})
    raw_bytes = make_readable_image(fmt="PNG", width=400, height=600, seed=30)

    # Act
    res = client.post(
        "/api/receipts", files={"file": ("short.png", raw_bytes, "image/png")}
    )

    # Assert
    assert res.status_code == 201
    body = res.json()
    assert body["status"] == "ok"
    assert body["chunks_total"] == 1
    assert body["chunks_succeeded"] == 1
    assert body["chunks_failed"] == 0
    assert len(stub.calls) == 1


def test_portrait_phone_photo_not_chunked_while_tall_narrow_receipt_is_chunked(
    app_factory,
) -> None:
    # Arrange: 1800x2400 (aspect 1.33, resized to 1400x1867) must NOT chunk; 600x1800
    # (aspect 3.0) MUST chunk.
    stub_portrait = StubProvider()
    client1, _, _ = app_factory(providers={"ocria-nano": stub_portrait})
    portrait_bytes = make_readable_image(fmt="PNG", width=1800, height=2400, seed=50)

    stub_tall = StubProvider()
    client2, _, _ = app_factory(providers={"ocria-nano": stub_tall})
    tall_bytes = make_tall_image(fmt="PNG", width=600, height=1800, seed=51)

    # Act
    res_portrait = client1.post(
        "/api/receipts", files={"file": ("portrait.png", portrait_bytes, "image/png")}
    )
    res_tall = client2.post(
        "/api/receipts", files={"file": ("tall.png", tall_bytes, "image/png")}
    )

    # Assert
    assert res_portrait.status_code == 201
    assert res_portrait.json()["chunks_total"] == 1
    assert len(stub_portrait.calls) == 1

    assert res_tall.status_code == 201
    assert res_tall.json()["chunks_total"] >= 2
    assert len(stub_tall.calls) >= 2


def test_chunking_error_falls_back_to_single_full_image_chunk(
    app_factory, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    def boom(*args, **kwargs):
        raise RuntimeError("slicer crashed")

    monkeypatch.setattr(pipeline_mod, "slice_receipt_image", boom)
    stub = StubProvider()
    client, _, _ = app_factory(providers={"ocria-nano": stub})
    raw_bytes = make_tall_image(fmt="PNG", width=400, height=2000, seed=31)

    # Act
    res = client.post(
        "/api/receipts", files={"file": ("tall_fallback.png", raw_bytes, "image/png")}
    )

    # Assert
    assert res.status_code == 201
    body = res.json()
    assert body["status"] == "ok"
    assert body["chunks_total"] == 1
    assert body["chunks_succeeded"] == 1
    assert body["chunks_failed"] == 0
    assert len(stub.calls) == 1


def test_partial_chunk_survival_reads_total_from_final_chunk(app_factory) -> None:
    # Arrange: 3-chunk tall image where chunk 1 fails OCR while chunks 0 and 2 succeed.
    call_idx = {"n": 0}

    def handler(
        image_bytes: bytes, mime_type: str, timeout_s: float
    ) -> ReceiptExtraction:
        idx = call_idx["n"]
        call_idx["n"] += 1
        if idx == 0:
            return ReceiptExtraction(
                raw_text="WINCO FOODS\nAPPLES 3.00",
                merchant="WINCO FOODS",
                line_items=[LineItem(name="APPLES", price=3.00, raw_line="APPLES 3.00")],
                total=None,
                readable=True,
            )
        if idx == 1:
            raise RuntimeError("OCR timeout on middle chunk")
        return ReceiptExtraction(
            raw_text="BREAD 4.50\nTOTAL 19.99",
            line_items=[LineItem(name="BREAD", price=4.50, raw_line="BREAD 4.50")],
            total=19.99,
            readable=True,
        )

    client, _, _ = app_factory(
        providers={"ocria-nano": StubProvider(handler=handler)},
        long_receipt_height_px=1500,
        chunk_target_height_px=700,
        chunk_overlap_px=100,
    )
    raw_bytes = make_tall_image(fmt="PNG", width=400, height=2000, seed=32)

    # Act
    res = client.post(
        "/api/receipts", files={"file": ("partial.png", raw_bytes, "image/png")}
    )

    # Assert
    assert res.status_code == 201
    body = res.json()
    assert body["status"] == "partial"
    assert body["chunks_total"] == 3
    assert body["chunks_succeeded"] == 2
    assert body["chunks_failed"] == 1
    assert [it["name"] for it in body["line_items"]] == ["APPLES", "BREAD"]
    assert body["total"] == pytest.approx(19.99)
    assert body["chunks"][1]["status"] == "failed"


def test_final_chunk_failure_never_guesses_total_from_earlier_chunks(app_factory) -> None:
    # Arrange: 3-chunk tall image where chunk 0 has TOTAL 50.00, chunk 1 succeeds, chunk 2
    # fails.
    call_idx = {"n": 0}

    def handler(
        image_bytes: bytes, mime_type: str, timeout_s: float
    ) -> ReceiptExtraction:
        idx = call_idx["n"]
        call_idx["n"] += 1
        if idx == 0:
            return ReceiptExtraction(
                raw_text="STORE\nITEM A 10.00\nTOTAL 50.00",
                merchant="STORE",
                line_items=[
                    LineItem(name="ITEM A", price=10.00, raw_line="ITEM A 10.00")
                ],
                total=50.00,
                readable=True,
            )
        if idx == 1:
            return ReceiptExtraction(
                raw_text="ITEM B 15.00",
                line_items=[
                    LineItem(name="ITEM B", price=15.00, raw_line="ITEM B 15.00")
                ],
                total=None,
                readable=True,
            )
        raise RuntimeError("Final chunk unreadable")

    client, _, _ = app_factory(
        providers={"ocria-nano": StubProvider(handler=handler)},
        long_receipt_height_px=1500,
        chunk_target_height_px=700,
        chunk_overlap_px=100,
    )
    raw_bytes = make_tall_image(fmt="PNG", width=400, height=2000, seed=33)

    # Act
    res = client.post(
        "/api/receipts", files={"file": ("final_fail.png", raw_bytes, "image/png")}
    )

    # Assert
    assert res.status_code == 201
    body = res.json()
    assert body["status"] == "partial"
    assert body["chunks_total"] == 3
    assert body["chunks_succeeded"] == 2
    assert body["chunks_failed"] == 1
    assert [it["name"] for it in body["line_items"]] == ["ITEM A", "ITEM B"]
    assert body["total"] is None


def test_final_chunk_without_total_never_guesses_total(app_factory) -> None:
    # Arrange: 2-chunk tall image where chunk 0 has Subtotal 20.00 and chunk 1 has items
    # but no total.
    call_idx = {"n": 0}

    def handler(
        image_bytes: bytes, mime_type: str, timeout_s: float
    ) -> ReceiptExtraction:
        idx = call_idx["n"]
        call_idx["n"] += 1
        if idx == 0:
            return ReceiptExtraction(
                raw_text="STORE\nITEM A 20.00\nSUBTOTAL 20.00",
                merchant="STORE",
                subtotal=20.00,
                line_items=[
                    LineItem(name="ITEM A", price=20.00, raw_line="ITEM A 20.00")
                ],
                total=None,
                readable=True,
            )
        return ReceiptExtraction(
            raw_text="ITEM B 5.00",
            line_items=[LineItem(name="ITEM B", price=5.00, raw_line="ITEM B 5.00")],
            total=None,
            readable=True,
        )

    client, _, _ = app_factory(
        providers={"ocria-nano": StubProvider(handler=handler)},
        long_receipt_height_px=1500,
        chunk_target_height_px=800,
        chunk_overlap_px=100,
    )
    raw_bytes = make_tall_image(fmt="PNG", width=400, height=1600, seed=34)

    # Act
    res = client.post(
        "/api/receipts", files={"file": ("no_total.png", raw_bytes, "image/png")}
    )

    # Assert
    assert res.status_code == 201
    body = res.json()
    assert body["status"] == "ok"
    assert body["chunks_total"] == 2
    assert body["chunks_succeeded"] == 2
    assert body["subtotal"] == pytest.approx(20.00)
    assert body["total"] is None
