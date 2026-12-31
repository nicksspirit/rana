from __future__ import annotations

from rana.schemas import LineItem, ReceiptExtraction
from tests.conftest import StubProvider, make_readable_image


def _scan(*items: tuple[str, float], total: float = 10.0) -> ReceiptExtraction:
    return ReceiptExtraction(
        merchant="Corner Shop",
        address="12 Main St",
        receipt_date="2026-03-13",
        total=total,
        raw_text="Corner Shop\n12 Main St\nMilk 4.00\nTOTAL 10.00",
        line_items=[LineItem(name=name, price=price) for name, price in items],
    )


def _setup(app_factory, first: ReceiptExtraction, second: ReceiptExtraction):
    local = StubProvider(name="ocria-nano", kind="local", result=first)
    cloud = StubProvider(name="mistral-ocr", kind="cloud", result=second)
    client, _, _ = app_factory(providers={"ocria-nano": local, "mistral-ocr": cloud})
    receipt = client.post(
        "/api/receipts",
        files={"file": ("r.png", make_readable_image(seed=77), "image/png")},
    ).json()
    return client, receipt


def _patch(client, receipt, *items):
    return client.patch(
        f"/api/receipts/{receipt['id']}", json={"line_items": list(items)}
    )


def _rescan(client, receipt):
    res = client.post(f"/api/receipts/{receipt['id']}/reprocess?provider=mistral-ocr")
    return res.json()


def _rows(body) -> list[tuple[str, float | None]]:
    return [(i["name"], i["price"]) for i in body["line_items"]]


def test_adding_the_missing_item_clears_review_and_removing_it_reopens(
    app_factory,
) -> None:
    # Arrange
    scan = _scan(("Milk", 4.0))
    client, receipt = _setup(app_factory, scan, scan)
    assert receipt["needs_review"] is True

    # Act
    added = _patch(client, receipt, {"added": True, "name": "Eggs", "price": 6.0})
    item_id = added.json()["line_items"][-1]["id"]
    removed = _patch(client, receipt, {"id": item_id, "removed": True})

    # Assert
    assert _rows(added.json()) == [("Milk", 4.0), ("Eggs", 6.0)]
    assert added.json()["needs_review"] is False, added.json()["review_reason"]
    assert _rows(removed.json()) == [("Milk", 4.0)]
    assert removed.json()["backlog_status"] == "pending"


def test_blank_name_is_rejected_and_nothing_is_saved(app_factory) -> None:
    scan = _scan(("Milk", 4.0))
    client, receipt = _setup(app_factory, scan, scan)

    res = _patch(client, receipt, {"added": True, "name": "  ", "price": 1.0})

    assert res.status_code == 422
    assert _rows(client.get(f"/api/receipts/{receipt['id']}").json()) == [("Milk", 4.0)]


def test_added_item_survives_a_scan_that_misses_it(app_factory) -> None:
    scan = _scan(("Milk", 4.0))
    client, receipt = _setup(app_factory, scan, scan)
    _patch(client, receipt, {"added": True, "name": "Eggs", "price": 2.0})

    body = _rescan(client, receipt)

    assert _rows(body) == [("Milk", 4.0), ("Eggs", 2.0)]


def test_slightly_different_reading_keeps_only_your_version(app_factory) -> None:
    client, receipt = _setup(
        app_factory,
        _scan(("Milk", 4.0)),
        _scan(("Milk", 4.0), ("Large Egqs 12ct", 2.0)),
    )
    _patch(client, receipt, {"added": True, "name": "Large Eggs", "price": 2.0})

    body = _rescan(client, receipt)

    assert _rows(body) == [("Milk", 4.0), ("Large Eggs", 2.0)]


def test_unmatched_line_is_ignored_once_your_list_adds_up(app_factory) -> None:
    client, receipt = _setup(
        app_factory, _scan(("Milk", 4.0)), _scan(("Milk", 4.0), ("Zzz", 6.0))
    )
    _patch(client, receipt, {"added": True, "name": "Eggs", "price": 6.0})

    body = _rescan(client, receipt)

    assert _rows(body) == [("Milk", 4.0), ("Eggs", 6.0)]


def test_unmatched_line_is_added_while_there_is_a_gap(app_factory) -> None:
    client, receipt = _setup(
        app_factory, _scan(("Milk", 4.0)), _scan(("Milk", 4.0), ("Bread", 3.0))
    )
    _patch(client, receipt, {"added": True, "name": "Eggs", "price": 2.0})

    body = _rescan(client, receipt)

    assert _rows(body) == [("Milk", 4.0), ("Bread", 3.0), ("Eggs", 2.0)]


def test_removed_item_stays_removed_and_its_twin_stays(app_factory) -> None:
    scan = _scan(("Milk", 4.0), ("Gum", 1.0), ("Gum", 1.0))
    client, receipt = _setup(app_factory, scan, scan)
    _patch(client, receipt, {"id": receipt["line_items"][2]["id"], "removed": True})

    body = _rescan(client, receipt)

    assert _rows(body) == [("Milk", 4.0), ("Gum", 1.0)]


def test_backup_restore_keeps_additions_and_removals(app_factory) -> None:
    # Arrange
    scan = _scan(("Milk", 4.0), ("Gum", 1.0))
    client, receipt = _setup(app_factory, scan, scan)
    _patch(client, receipt, {"added": True, "name": "Refund", "price": -1.0})
    _patch(client, receipt, {"id": receipt["line_items"][1]["id"], "removed": True})
    archive = client.get("/api/backup/export").content

    # Act
    restored = client.post(
        "/api/backup/restore",
        files={"file": ("b.zip", archive, "application/zip")},
    )
    body = _rescan(client, receipt)

    # Assert
    assert restored.status_code == 200, restored.text
    assert _rows(body) == [("Milk", 4.0), ("Refund", -1.0)]
