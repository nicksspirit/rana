from __future__ import annotations

import io
import zipfile

from rana.backup import validate_backup_archive_members
from rana.schemas import LineItem, ReceiptExtraction
from tests.conftest import StubProvider, make_readable_image


def test_validate_backup_archive_members_unit() -> None:
    ok, warns, err = validate_backup_archive_members([])
    assert not ok
    assert err is not None

    for bad in ("../rana.db", "/etc/passwd", "receipt_images/../../x.jpg", "C:rana.db"):
        ok, _, err = validate_backup_archive_members([bad])
        assert not ok
        assert err is not None and "Unsafe" in err

    ok, _, err = validate_backup_archive_members(["manifest.json"])
    assert not ok
    assert err is not None and "rana.db" in err

    ok, warns, err = validate_backup_archive_members(["rana.db", "manifest.json"])
    assert ok
    assert err is None
    assert len(warns) == 1 and "receipt_images/" in warns[0]

    ok, warns, err = validate_backup_archive_members(
        ["rana.db", "manifest.json", "receipt_images/abc.jpg"]
    )
    assert ok
    assert err is None
    assert warns == []


def test_paired_backup_export_and_restore_roundtrip(app_factory) -> None:
    ext = ReceiptExtraction(
        raw_text="SAFEWAY\n2026-03-10\nORG MLK 1GAL 5.00\nTOTAL 5.00",
        merchant="Safeway #1",
        address="100 Main St",
        receipt_date="2026-03-10",
        subtotal=5.00,
        total=5.00,
        line_items=[LineItem(name="ORG MLK 1GAL", price=5.00, quantity=1, unit="gal")],
    )
    client, _, _ = app_factory(
        providers={"ocria-nano": StubProvider(handler=lambda *_a, **_kw: ext)}
    )
    img1 = make_readable_image(fmt="JPEG", width=400, seed=1)
    img2 = make_readable_image(fmt="PNG", width=420, seed=2)

    r1 = client.post("/api/receipts", files={"file": ("r1.jpg", img1, "image/jpeg")})
    r2 = client.post("/api/receipts", files={"file": ("r2.png", img2, "image/png")})
    assert r1.status_code == 201
    assert r2.status_code == 201
    id1, key1 = r1.json()["id"], r1.json()["image_path"]
    id2, key2 = r2.json()["id"], r2.json()["image_path"]

    export_res = client.get("/api/backup/export")
    assert export_res.status_code == 200
    assert export_res.headers["content-type"] == "application/zip"
    backup_bytes = export_res.content

    with zipfile.ZipFile(io.BytesIO(backup_bytes), "r") as zf:
        names = set(zf.namelist())
        assert "rana.db" in names
        assert "manifest.json" in names
        assert f"receipt_images/{key1}" in names
        assert f"receipt_images/{key2}" in names

    # Mutate live state: delete receipt 2 and wipe image 1
    del_res = client.delete(f"/api/receipts/{id2}")
    assert del_res.status_code == 200
    file_store = client.app.state.container.file_store
    file_store.delete(key1)
    assert not file_store.exists(key1)

    # Restore paired backup
    rest_res = client.post(
        "/api/backup/restore",
        files={"file": ("backup.zip", backup_bytes, "application/zip")},
    )
    assert rest_res.status_code == 200
    body = rest_res.json()
    assert body["restored_receipts"] == 2
    assert body["restored_files"] == 2
    assert body["missing_images_count"] == 0
    assert body["missing_image_folder_warning"] is False

    # Verify both records and exact image bytes are back
    assert client.get(f"/api/receipts/{id1}/image").content == img1
    assert client.get(f"/api/receipts/{id2}/image").content == img2


def test_restore_rejects_corrupt_archives_leaving_live_state_untouched(
    app_factory,
) -> None:
    ext = ReceiptExtraction(
        raw_text="TRADER JOE'S\n2026-03-11\nAPPLES 3.00\nTOTAL 3.00",
        merchant="Trader Joe's",
        address="200 Oak Ave",
        receipt_date="2026-03-11",
        subtotal=3.00,
        total=3.00,
        line_items=[LineItem(name="APPLES", price=3.00)],
    )
    client, _, _ = app_factory(
        providers={"ocria-nano": StubProvider(handler=lambda *_a, **_kw: ext)}
    )
    img = make_readable_image(fmt="JPEG", width=400, seed=3)
    created = client.post("/api/receipts", files={"file": ("r.jpg", img, "image/jpeg")})
    assert created.status_code == 201
    rid = created.json()["id"]

    # 1. Corrupt non-zip payload
    bad_zip = client.post(
        "/api/backup/restore",
        files={"file": ("bad.zip", b"not-a-zip", "application/zip")},
    )
    assert bad_zip.status_code == 400

    # 2. Zip with non-SQLite rana.db
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("rana.db", b"not-sqlite-data")
    bad_db = client.post(
        "/api/backup/restore",
        files={"file": ("bad_db.zip", buf.getvalue(), "application/zip")},
    )
    assert bad_db.status_code == 400

    # 3. Zip-slip member
    buf2 = io.BytesIO()
    with zipfile.ZipFile(buf2, "w") as zf:
        zf.writestr("../evil.txt", b"x")
        zf.writestr("rana.db", b"x")
    slip = client.post(
        "/api/backup/restore",
        files={"file": ("slip.zip", buf2.getvalue(), "application/zip")},
    )
    assert slip.status_code == 400

    # Live state untouched
    still_there = client.get(f"/api/receipts/{rid}")
    assert still_there.status_code == 200
    assert client.get(f"/api/receipts/{rid}/image").content == img


def test_restore_db_only_backup_warns_and_flags_missing_images(app_factory) -> None:
    ext = ReceiptExtraction(
        raw_text="WHOLE FOODS\n2026-03-12\nBREAD 4.50\nTOTAL 4.50",
        merchant="Whole Foods",
        address="300 Pine St",
        receipt_date="2026-03-12",
        subtotal=4.50,
        total=4.50,
        line_items=[LineItem(name="BREAD", price=4.50)],
    )
    client, _, _ = app_factory(
        providers={"ocria-nano": StubProvider(handler=lambda *_a, **_kw: ext)}
    )
    img = make_readable_image(fmt="JPEG", width=400, seed=4)
    created = client.post("/api/receipts", files={"file": ("r.jpg", img, "image/jpeg")})
    assert created.status_code == 201
    rid = created.json()["id"]
    key = created.json()["image_path"]

    full_zip = client.post("/api/backup/export").content
    db_only_buf = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(full_zip), "r") as src_zf:
        with zipfile.ZipFile(db_only_buf, "w") as dst_zf:
            dst_zf.writestr("rana.db", src_zf.read("rana.db"))

    # Remove image from FileStore before restoring DB-only archive
    file_store = client.app.state.container.file_store
    file_store.delete(key)

    res = client.post(
        "/api/backup/restore",
        files={"file": ("db_only.zip", db_only_buf.getvalue(), "application/zip")},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["restored_receipts"] == 1
    assert body["restored_files"] == 0
    assert body["missing_images_count"] == 1
    assert body["missing_image_folder_warning"] is True
    assert any("receipt_images/" in w for w in body["warnings"])

    rec = client.get(f"/api/receipts/{rid}").json()
    assert rec["missing_image"] is True
