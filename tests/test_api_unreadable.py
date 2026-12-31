from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from rana.schemas import ReceiptExtraction
from tests.conftest import (
    StubProvider,
    make_blank_image,
    make_blurred_image,
    make_dark_image,
    make_readable_image,
)


@pytest.mark.parametrize(
    ("kind", "builder"),
    [
        ("blank", make_blank_image),
        ("dark", make_dark_image),
        ("blurred", make_blurred_image),
    ],
)
def test_unreadable_images_are_persisted_never_dropped(
    app_factory, kind: str, builder
) -> None:
    # Arrange
    client, settings, _ = app_factory()
    raw_bytes = builder(fmt="PNG")

    # Act
    res = client.post(
        "/api/receipts", files={"file": (f"{kind}.png", raw_bytes, "image/png")}
    )

    # Assert
    assert res.status_code == 201
    body = res.json()
    assert body["status"] == "unreadable"
    assert body["unreadable_reason"]
    stored_path = settings.image_dir / Path(body["image_path"]).name
    assert stored_path.exists()
    assert stored_path.read_bytes() == raw_bytes

    list_res = client.get("/api/receipts").json()
    assert any(
        r["id"] == body["id"] and r["status"] == "unreadable"
        for r in list_res["receipts"]
    )

    detail_res = client.get(f"/api/receipts/{body['id']}").json()
    assert detail_res["status"] == "unreadable"
    assert detail_res["unreadable_reason"] == body["unreadable_reason"]


def test_empty_or_garbage_ocr_persists_as_unreadable(app_factory) -> None:
    # Arrange
    garbage = ReceiptExtraction(raw_text="... ---", readable=False)
    client, settings, _ = app_factory(
        providers={"ocria-nano": StubProvider(result=garbage)}
    )
    raw_bytes = make_readable_image(fmt="PNG", seed=20)

    # Act
    res = client.post(
        "/api/receipts", files={"file": ("garbage.png", raw_bytes, "image/png")}
    )

    # Assert
    assert res.status_code == 201
    body = res.json()
    assert body["status"] == "unreadable"
    assert body["unreadable_reason"]
    assert (settings.image_dir / Path(body["image_path"]).name).read_bytes() == raw_bytes


def test_retake_reprocesses_receipt_and_clears_unreadable_status(app_factory) -> None:
    # Arrange
    client, settings, _ = app_factory()
    bad_bytes = make_blank_image(fmt="PNG")
    good_bytes = make_readable_image(fmt="JPEG", seed=21)

    initial = client.post(
        "/api/receipts", files={"file": ("bad.png", bad_bytes, "image/png")}
    ).json()
    assert initial["status"] == "unreadable"
    rid = initial["id"]

    # Act
    retake = client.post(
        f"/api/receipts/{rid}/retake",
        files={"file": ("good.jpg", good_bytes, "image/jpeg")},
    )

    # Assert
    assert retake.status_code == 200
    body = retake.json()
    assert body["id"] == rid
    assert body["status"] == "ok"
    assert body["unreadable_reason"] is None
    assert body["image_sha256"] == hashlib.sha256(good_bytes).hexdigest()
    assert body["image_size_bytes"] == len(good_bytes)
    assert body["mime_type"] == "image/jpeg"
    assert body["merchant"] == "TEST MARKET"
    assert len(body["line_items"]) == 2
    assert (settings.image_dir / Path(body["image_path"]).name).read_bytes() == good_bytes


def test_retake_error_cases_415_404_409(app_factory) -> None:
    # Arrange
    client, _, _ = app_factory()
    img1 = make_blank_image(fmt="PNG")
    img2 = make_readable_image(fmt="PNG", seed=22)

    r1 = client.post(
        "/api/receipts", files={"file": ("r1.png", img1, "image/png")}
    ).json()
    client.post("/api/receipts", files={"file": ("r2.png", img2, "image/png")})

    # Act & Assert: 415 on unsupported text file
    txt_res = client.post(
        f"/api/receipts/{r1['id']}/retake",
        files={"file": ("doc.txt", b"not an image", "text/plain")},
    )
    assert txt_res.status_code == 415

    # 404 on missing receipt id
    missing_res = client.post(
        "/api/receipts/99999/retake",
        files={"file": ("ok.png", make_readable_image(seed=23), "image/png")},
    )
    assert missing_res.status_code == 404

    # 409 on SHA-256 collision with another receipt
    dup_res = client.post(
        f"/api/receipts/{r1['id']}/retake",
        files={"file": ("r2.png", img2, "image/png")},
    )
    assert dup_res.status_code == 409
