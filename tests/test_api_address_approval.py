from __future__ import annotations

from rana.schemas import LineItem, ReceiptExtraction
from tests.conftest import StubProvider, make_readable_image


def _scan(address: str = "ACCRA MALL") -> ReceiptExtraction:
    return ReceiptExtraction(
        merchant="Shoprite",
        address=address,
        receipt_date="2026-03-13",
        total=10.0,
        raw_text=f"Shoprite\n{address}\nMilk 10.00\nTOTAL 10.00",
        line_items=[LineItem(name="Milk", price=10.0)],
    )


def _upload(client, seed: int) -> dict:
    res = client.post(
        "/api/receipts",
        files={"file": ("r.png", make_readable_image(seed=seed), "image/png")},
    )
    assert res.status_code in (200, 201), res.text
    return res.json()


def test_human_can_approve_a_place_name_as_the_duplicate_key(app_factory) -> None:
    client, _, _ = app_factory(providers={"ocria-nano": StubProvider(result=_scan())})
    first = _upload(client, 101)
    assert first["duplicate_status"] == "skipped_missing_fields"
    assert first["address_key"] is None
    assert first["address_approved"] is False

    approved = client.put(f"/api/receipts/{first['id']}/address-approval")

    assert approved.status_code == 200
    body = approved.json()
    assert body["address_approved"] is True
    assert body["address_key"] == "accra mall"
    assert body["duplicate_status"] == "checked_clear"

    # Approval is a reusable rule: the same place on a new scan is checked at once.
    second = _upload(client, 102)
    assert second["address_key"] == "accra mall"
    assert second["address_approved"] is True
    assert second["duplicate_status"] == "suspected_duplicate"
    assert second["duplicate_of_receipt_id"] == first["id"]


def test_revoking_approval_restores_the_skip(app_factory) -> None:
    client, _, _ = app_factory(providers={"ocria-nano": StubProvider(result=_scan())})
    receipt = _upload(client, 103)
    client.put(f"/api/receipts/{receipt['id']}/address-approval")

    revoked = client.delete(f"/api/receipts/{receipt['id']}/address-approval")

    assert revoked.status_code == 200
    assert revoked.json()["address_approved"] is False
    assert revoked.json()["address_key"] is None
    assert revoked.json()["duplicate_status"] == "skipped_missing_fields"


def test_approval_needs_an_address_and_an_existing_receipt(app_factory) -> None:
    scan = _scan()
    scan.address = None
    client, _, _ = app_factory(providers={"ocria-nano": StubProvider(result=scan)})
    receipt = _upload(client, 104)

    assert (
        client.put(f"/api/receipts/{receipt['id']}/address-approval").status_code == 422
    )
    assert client.put("/api/receipts/99999/address-approval").status_code == 404
