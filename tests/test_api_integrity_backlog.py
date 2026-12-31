from __future__ import annotations

from rana.schemas import LineItem, ReceiptExtraction
from tests.conftest import StubProvider, make_readable_image


def test_physical_address_duplicate_detection_and_resolution(app_factory) -> None:
    seq = [
        ReceiptExtraction(
            raw_text="SAFEWAY\n123 Main Street\n2026-03-14\nMILK 4.00\nTOTAL 4.00",
            merchant="Safeway",
            address="123 Main Street",
            receipt_date="2026-03-14",
            total=4.00,
            line_items=[LineItem(name="MILK", price=4.00)],
        ),
        # Same normalized address + date + total -> suspected_duplicate (never
        # auto-deleted!)
        ReceiptExtraction(
            raw_text=(
                "SAFEWAY\n123 Main St., Portland, OR\n03/14/2026\nMILK 4.00\nTOTAL 4.00"
            ),
            merchant="Safeway",
            address="123 Main St., Portland, OR",
            receipt_date="03/14/2026",
            total=4.00,
            line_items=[LineItem(name="MILK", price=4.00)],
        ),
        # Different physical address of same chain, same day, same total -> checked_clear
        ReceiptExtraction(
            raw_text="SAFEWAY\n456 Oak Ave\n2026-03-14\nMILK 4.00\nTOTAL 4.00",
            merchant="Safeway",
            address="456 Oak Ave",
            receipt_date="2026-03-14",
            total=4.00,
            line_items=[LineItem(name="MILK", price=4.00)],
        ),
        # Store-number-only line -> skipped_missing_fields
        ReceiptExtraction(
            raw_text="SAFEWAY\nStore #1234\n2026-03-14\nMILK 4.00\nTOTAL 4.00",
            merchant="Safeway",
            address="Store #1234",
            receipt_date="2026-03-14",
            total=4.00,
            line_items=[LineItem(name="MILK", price=4.00)],
        ),
    ]
    idx = {"i": 0}

    def _next(_b: bytes, _m: str, _t: float) -> ReceiptExtraction:
        res = seq[idx["i"]]
        idx["i"] += 1
        return res

    client, _, _ = app_factory(providers={"ocria-nano": StubProvider(handler=_next)})

    r1 = client.post(
        "/api/receipts",
        files={"file": ("r1.jpg", make_readable_image(fmt="JPEG", seed=1), "image/jpeg")},
    ).json()
    assert r1["duplicate_status"] == "checked_clear"

    r2 = client.post(
        "/api/receipts",
        files={"file": ("r2.jpg", make_readable_image(fmt="JPEG", seed=2), "image/jpeg")},
    ).json()
    assert r2["duplicate_status"] == "suspected_duplicate"
    assert r2["duplicate_of_receipt_id"] == r1["id"]
    assert r2["needs_review"] is True
    assert r2["excluded_from_stats"] is True

    r3 = client.post(
        "/api/receipts",
        files={"file": ("r3.jpg", make_readable_image(fmt="JPEG", seed=3), "image/jpeg")},
    ).json()
    assert r3["duplicate_status"] == "checked_clear"

    r4 = client.post(
        "/api/receipts",
        files={"file": ("r4.jpg", make_readable_image(fmt="JPEG", seed=4), "image/jpeg")},
    ).json()
    assert r4["duplicate_status"] == "skipped_missing_fields"
    assert r4["duplicate_skip_reason"] == "duplicate check skipped — address missing"
    assert r4["excluded_from_stats"] is False

    # Resolve r2 as keep_both -> clears duplicate flag and review quarantine
    kept = client.post(
        f"/api/receipts/{r2['id']}/duplicate-resolution", json={"action": "keep_both"}
    )
    assert kept.status_code == 200
    assert kept.json()["duplicate_status"] == "resolved_not_duplicate"
    assert kept.json()["needs_review"] is False


def test_totals_mismatch_discounts_and_missing_total(app_factory) -> None:
    seq = [
        ReceiptExtraction(
            raw_text="WINCO\nMILK 5.00\nCOUPON -1.00\nTAX 0.40\nTOTAL 4.40",
            merchant="WinCo",
            address="100 Main St",
            receipt_date="2026-03-14",
            subtotal=4.00,
            tax=0.40,
            total=4.40,
            line_items=[
                LineItem(name="MILK", price=5.00),
                LineItem(name="COUPON", price=-1.00),
            ],
        ),
        ReceiptExtraction(
            raw_text="WINCO\nMILK 5.00\nTOTAL 9.99",
            merchant="WinCo",
            address="100 Main St",
            receipt_date="2026-03-15",
            total=9.99,
            line_items=[LineItem(name="MILK", price=5.00)],
        ),
        ReceiptExtraction(
            raw_text="WINCO\nMILK 5.00",
            merchant="WinCo",
            address="100 Main St",
            receipt_date="2026-03-16",
            total=None,
            line_items=[LineItem(name="MILK", price=5.00)],
        ),
    ]
    idx = {"i": 0}

    def _next(_b: bytes, _m: str, _t: float) -> ReceiptExtraction:
        res = seq[idx["i"]]
        idx["i"] += 1
        return res

    client, _, _ = app_factory(providers={"ocria-nano": StubProvider(handler=_next)})

    ok = client.post(
        "/api/receipts",
        files={
            "file": ("ok.jpg", make_readable_image(fmt="JPEG", seed=10), "image/jpeg")
        },
    ).json()
    assert ok["totals_mismatch"] is False

    bad = client.post(
        "/api/receipts",
        files={
            "file": ("bad.jpg", make_readable_image(fmt="JPEG", seed=11), "image/jpeg")
        },
    ).json()
    assert bad["totals_mismatch"] is True
    assert bad["needs_review"] is True
    assert bad["excluded_from_stats"] is True

    missing_tot = client.post(
        "/api/receipts",
        files={
            "file": ("mt.jpg", make_readable_image(fmt="JPEG", seed=12), "image/jpeg")
        },
    ).json()
    assert missing_tot["totals_mismatch"] is True
    assert missing_tot["totals_mismatch_reason"] == "Missing final receipt total"


def test_sticky_manual_edits_survive_reprocess_and_three_receipt_alias_promotion(
    app_factory,
) -> None:
    ext = ReceiptExtraction(
        raw_text="SAFEWAY\n100 Main St\n2026-03-14\nXZ99 ITEM 5.00\nTOTAL 5.00",
        merchant="Safeway",
        address="100 Main St",
        receipt_date="2026-03-14",
        total=5.00,
        line_items=[LineItem(name="XZ99 ITEM", price=5.00)],
    )
    client, _, _ = app_factory(providers={"ocria-nano": StubProvider(result=ext)})

    ids: list[int] = []
    for seed in (21, 22, 23):
        rec = client.post(
            "/api/receipts",
            files={
                "file": (
                    f"s{seed}.jpg",
                    make_readable_image(fmt="JPEG", seed=seed),
                    "image/jpeg",
                )
            },
        ).json()
        ids.append(rec["id"])
        item_id = rec["line_items"][0]["id"]
        patched = client.patch(
            f"/api/receipts/{rec['id']}",
            json={
                "merchant": "Safeway Verified",
                "total": 6.25,
                "line_items": [
                    {
                        "id": item_id,
                        "name": "Artisan Cheese",
                        "price": 6.25,
                        "canonical_name": "artisan cheddar cheese",
                        "parent_category": "Dairy",
                        "subcategory": "Cheese",
                    }
                ],
            },
        )
        assert patched.status_code == 200
        pbody = patched.json()
        assert pbody["is_manual_edit"] is True
        assert pbody["ocr_total"] == 5.00
        assert pbody["total"] == 6.25
        assert pbody["totals_mismatch"] is False

    # Reprocess receipt #1 -> sticky edits MUST survive fresh OCR output!
    reproc = client.post(f"/api/backlog/{ids[0]}/reprocess")
    assert reproc.status_code == 200
    rbody = reproc.json()
    assert rbody["merchant"] == "Safeway Verified"
    assert rbody["total"] == 6.25
    assert rbody["line_items"][0]["name"] == "Artisan Cheese"
    assert rbody["line_items"][0]["name_manually_edited"] is True

    # 3-receipt suggested alias promotion
    sugs = client.get("/api/aliases/suggestions").json()["suggestions"]
    assert len(sugs) == 1
    assert sugs[0]["canonical_name"] == "artisan cheddar cheese"
    assert sugs[0]["receipt_count"] == 3

    promoted = client.post(f"/api/aliases/suggestions/{sugs[0]['id']}/promote")
    assert promoted.status_code == 200
    assert promoted.json()["canonical_name"] == "artisan cheddar cheese"
    assert promoted.json()["source"] == "promoted"

    # Delete receipt
    deleted = client.delete(f"/api/receipts/{ids[2]}")
    assert deleted.status_code == 200
    assert client.get(f"/api/receipts/{ids[2]}").status_code == 404


def test_backlog_quarantine_approve_and_missing_image_reattach(app_factory) -> None:
    ext = ReceiptExtraction(
        raw_text="SOME STORE\n123 Main St\n2026-03-14\nXYZQQQ ITEM 4.00\nTOTAL 4.00",
        merchant="Some Store",
        address=None,
        receipt_date=None,
        total=None,
        line_items=[LineItem(name="XYZQQQ ITEM", price=4.00)],
    )
    client, _, _ = app_factory(providers={"ocria-nano": StubProvider(result=ext)})

    rec = client.post(
        "/api/receipts",
        files={
            "file": ("low.jpg", make_readable_image(fmt="JPEG", seed=41), "image/jpeg")
        },
    ).json()
    assert rec["needs_review"] is True
    assert rec["excluded_from_stats"] is True
    assert rec["review_reason"] == "low_confidence"

    backlog = client.get("/api/backlog?reason=low_confidence").json()
    assert backlog["total"] == 1
    assert backlog["items"][0]["id"] == rec["id"]

    approved = client.post(f"/api/backlog/{rec['id']}/approve")
    assert approved.status_code == 200
    assert approved.json()["needs_review"] is False
    assert approved.json()["excluded_from_stats"] is False

    # Delete stored image from FileStore -> check-images & GET /image flag
    # missing_image=True
    file_store = client.app.state.container.file_store
    file_store.delete(rec["image_path"])

    img_res = client.get(f"/api/receipts/{rec['id']}/image")
    assert img_res.status_code == 404

    check_res = client.post("/api/receipts/check-images").json()
    assert check_res["missing_count"] == 1
    assert rec["id"] in check_res["missing_ids"]

    flagged = client.get(f"/api/receipts/{rec['id']}").json()
    assert flagged["missing_image"] is True
    assert flagged["needs_review"] is False
    assert flagged["excluded_from_stats"] is False

    # Reject and re-open backlog flow
    rejected = client.post(f"/api/backlog/{rec['id']}/reject")
    assert rejected.status_code == 200
    assert rejected.json()["backlog_status"] == "rejected"
    assert rejected.json()["excluded_from_stats"] is True

    reopened = client.post(f"/api/backlog/{rec['id']}/reopen")
    assert reopened.status_code == 200
    assert reopened.json()["backlog_status"] == "pending"

    # Non-OCR reprocess succeeds even while image is missing
    reproc = client.post(f"/api/backlog/{rec['id']}/reprocess")
    assert reproc.status_code == 200

    # Re-attach a new file -> clears missing_image and re-runs full pipeline
    reattached = client.post(
        f"/api/receipts/{rec['id']}/reattach",
        files={
            "file": (
                "restored.jpg",
                make_readable_image(fmt="JPEG", seed=42),
                "image/jpeg",
            )
        },
    )
    assert reattached.status_code == 200
    assert reattached.json()["missing_image"] is False


def test_approve_totals_mismatch_preserves_approval_and_includes_in_dashboard(
    app_factory,
) -> None:
    ext = ReceiptExtraction(
        raw_text="WINCO\n100 Main St\n2026-03-15\nMILK 5.00\nTOTAL 9.99",
        merchant="WinCo",
        address="100 Main St",
        receipt_date="2026-03-15",
        total=9.99,
        line_items=[LineItem(name="MILK", price=5.00)],
    )
    client, _, _ = app_factory(providers={"ocria-nano": StubProvider(result=ext)})

    rec = client.post(
        "/api/receipts",
        files={
            "file": ("bad.jpg", make_readable_image(fmt="JPEG", seed=50), "image/jpeg")
        },
    ).json()
    assert rec["totals_mismatch"] is True
    assert rec["needs_review"] is True
    assert rec["excluded_from_stats"] is True
    assert rec["review_reason"] == "totals_mismatch"

    approved = client.post(f"/api/backlog/{rec['id']}/approve")
    assert approved.status_code == 200
    body = approved.json()
    assert body["needs_review"] is False
    assert body["excluded_from_stats"] is False
    assert body["review_reason"] is None

    pending = client.get("/api/backlog").json()
    assert all(item["id"] != rec["id"] for item in pending["items"])

    summary = client.get("/api/dashboard/summary").json()
    assert summary["receipt_count"] == 1
    assert summary["total_spend"] == 9.99
