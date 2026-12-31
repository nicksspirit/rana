from __future__ import annotations

import io
import json
import sqlite3
import zipfile

from rana.backup import MAX_MEMBER_BYTES, _restore_files, validate_backup_archive_members
from rana.filestore import InMemoryFileStore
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


def test_restore_rejects_zip_bomb_and_manifest_checksum_mismatch(
    app_factory,
) -> None:
    ext = ReceiptExtraction(
        raw_text="SAFEWAY\n2026-03-10\nMILK 5.00\nTOTAL 5.00",
        merchant="Safeway",
        address="100 Main St",
        receipt_date="2026-03-10",
        subtotal=5.00,
        total=5.00,
        line_items=[LineItem(name="MILK", price=5.00)],
    )
    client, _, _ = app_factory(
        providers={"ocria-nano": StubProvider(handler=lambda *_a, **_kw: ext)}
    )
    img = make_readable_image(fmt="JPEG", width=400, seed=5)
    created = client.post("/api/receipts", files={"file": ("r.jpg", img, "image/jpeg")})
    assert created.status_code == 201
    key = created.json()["image_path"]
    valid_zip = client.get("/api/backup/export").content

    # 1. Decompression bomb: > MAX_MEMBER_BYTES of zeros compresses tiny
    bomb_buf = io.BytesIO()
    with zipfile.ZipFile(bomb_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("rana.db", b"\x00" * (MAX_MEMBER_BYTES + 1024))
    bomb_res = client.post(
        "/api/backup/restore",
        files={"file": ("bomb.zip", bomb_buf.getvalue(), "application/zip")},
    )
    assert bomb_res.status_code == 400
    assert "exceeds" in bomb_res.json()["detail"].lower()

    # 2. Manifest non-dict JSON
    bad_manifest_buf = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(valid_zip), "r") as src:
        with zipfile.ZipFile(bad_manifest_buf, "w") as dst:
            for name in src.namelist():
                if name == "manifest.json":
                    dst.writestr(name, b"[]")
                else:
                    dst.writestr(name, src.read(name))
    res_arr = client.post(
        "/api/backup/restore",
        files={"file": ("arr.zip", bad_manifest_buf.getvalue(), "application/zip")},
    )
    assert res_arr.status_code == 400

    # 3. Manifest db_sha256 mismatch
    bad_db_sha_buf = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(valid_zip), "r") as src:
        with zipfile.ZipFile(bad_db_sha_buf, "w") as dst:
            for name in src.namelist():
                if name == "manifest.json":
                    m = json.loads(src.read(name))
                    m["db_sha256"] = "0" * 64
                    dst.writestr(name, json.dumps(m))
                else:
                    dst.writestr(name, src.read(name))
    res_db = client.post(
        "/api/backup/restore",
        files={"file": ("bad_db_sha.zip", bad_db_sha_buf.getvalue(), "application/zip")},
    )
    assert res_db.status_code == 400
    assert "checksum" in res_db.json()["detail"].lower()

    # 4. Manifest file_sha256s mismatch
    bad_img_sha_buf = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(valid_zip), "r") as src:
        with zipfile.ZipFile(bad_img_sha_buf, "w") as dst:
            for name in src.namelist():
                if name == "manifest.json":
                    m = json.loads(src.read(name))
                    m["file_sha256s"][key] = "f" * 64
                    dst.writestr(name, json.dumps(m))
                else:
                    dst.writestr(name, src.read(name))
    res_img = client.post(
        "/api/backup/restore",
        files={
            "file": ("bad_img_sha.zip", bad_img_sha_buf.getvalue(), "application/zip")
        },
    )
    assert res_img.status_code == 400
    assert "checksum" in res_img.json()["detail"].lower()


def test_export_reports_disappeared_image_as_retryable_conflict(app_factory) -> None:
    client, _, _ = app_factory()
    image = make_readable_image(fmt="JPEG", width=400, seed=3)
    created = client.post("/api/receipts", files={"file": ("r.jpg", image, "image/jpeg")})
    assert created.status_code == 201
    store = client.app.state.container.file_store

    def missing_image(_key: str) -> bytes:
        raise FileNotFoundError("gone")

    store.read_bytes = missing_image
    response = client.get("/api/backup/export")

    assert response.status_code == 409
    assert "retry the export" in response.json()["detail"].lower()


def test_export_rejects_backup_over_restore_size_limit(app_factory, monkeypatch) -> None:
    from rana import backup as backup_module

    client, _, _ = app_factory()
    monkeypatch.setattr(backup_module, "MAX_MEMBER_BYTES", 1)

    response = client.get("/api/backup/export")

    assert response.status_code == 413
    assert "maximum backup member size" in response.json()["detail"].lower()


def test_restore_second_image_failure_rolls_back_existing_and_new_files() -> None:
    store = InMemoryFileStore()
    store.save("existing.jpg", b"live")
    original_save = store.save

    def fail_new_file(key: str, data: bytes) -> str:
        if key == "new.jpg":
            raise OSError("simulated disk full")
        return original_save(key, data)

    store.replace = lambda key, data: original_save(key, data)
    store.save = fail_new_file

    import pytest

    with pytest.raises(OSError, match="simulated disk full"):
        _restore_files(store, [("existing.jpg", b"backup"), ("new.jpg", b"added")])

    assert store.read_bytes("existing.jpg") == b"live"
    assert not store.exists("new.jpg")


def test_restore_image_write_failure_preserves_live_database_and_image(app_factory) -> None:
    ext = ReceiptExtraction(
        raw_text="SAFEWAY\\n2026-03-10\\nMILK 5.00\\nTOTAL 5.00",
        merchant="Safeway",
        address="100 Main St",
        receipt_date="2026-03-10",
        subtotal=5.00,
        total=5.00,
        line_items=[LineItem(name="MILK", price=5.00)],
    )
    client, _, _ = app_factory(
        providers={"ocria-nano": StubProvider(handler=lambda *_a, **_kw: ext)}
    )
    image = make_readable_image(fmt="JPEG", width=400, seed=8)
    created = client.post("/api/receipts", files={"file": ("r.jpg", image, "image/jpeg")})
    rid = created.json()["id"]
    key = created.json()["image_path"]
    backup = client.get("/api/backup/export").content
    newer = client.post("/api/receipts", files={"file": ("new.jpg", make_readable_image(fmt="JPEG", width=400, seed=9), "image/jpeg")})
    newer_id = newer.json()["id"]
    store = client.app.state.container.file_store
    store.delete(key)
    current_image = b"live image bytes"
    store.save(key, current_image)
    original_replace = store.replace

    def fail_restore_replace(save_key: str, data: bytes) -> str:
        if save_key == key:
            raise OSError("simulated disk full")
        return original_replace(save_key, data)

    store.replace = fail_restore_replace

    # Act
    import pytest

    with pytest.raises(OSError, match="simulated disk full"):
        client.post(
            "/api/backup/restore",
            files={"file": ("backup.zip", backup, "application/zip")},
        )

    # Assert
    assert client.get(f"/api/receipts/{rid}").status_code == 200
    assert client.get(f"/api/receipts/{newer_id}").status_code == 200
    assert store.read_bytes(key) == current_image


def test_restore_overwrites_corrupted_image_and_migrates_older_db(
    app_factory, tmp_path
) -> None:
    ext = ReceiptExtraction(
        raw_text="SAFEWAY\n2026-03-10\nMILK 5.00\nTOTAL 5.00",
        merchant="Safeway",
        address="100 Main St",
        receipt_date="2026-03-10",
        subtotal=5.00,
        total=5.00,
        line_items=[LineItem(name="MILK", price=5.00)],
    )
    client, _, _ = app_factory(
        providers={"ocria-nano": StubProvider(handler=lambda *_a, **_kw: ext)}
    )
    img = make_readable_image(fmt="JPEG", width=400, seed=6)
    created = client.post("/api/receipts", files={"file": ("r.jpg", img, "image/jpeg")})
    assert created.status_code == 201
    rid = created.json()["id"]
    key = created.json()["image_path"]
    valid_zip = client.get("/api/backup/export").content

    # Corrupt existing image on disk/store
    file_store = client.app.state.container.file_store
    file_store.delete(key)
    file_store.save(key, b"corrupted-truncated-bytes")
    assert file_store.read_bytes(key) == b"corrupted-truncated-bytes"

    rest = client.post(
        "/api/backup/restore",
        files={"file": ("valid.zip", valid_zip, "application/zip")},
    )
    assert rest.status_code == 200
    assert file_store.read_bytes(key) == img
    assert client.get(f"/api/receipts/{rid}/image").content == img

    # Restore an older-schema DB missing newer columns (e.g. missing_image)
    old_db = tmp_path / "old_rana.db"
    with zipfile.ZipFile(io.BytesIO(valid_zip), "r") as src_zf:
        old_db.write_bytes(src_zf.read("rana.db"))
    conn = sqlite3.connect(str(old_db))
    conn.execute("ALTER TABLE receipts DROP COLUMN missing_image")
    conn.commit()
    conn.close()

    old_zip_buf = io.BytesIO()
    with zipfile.ZipFile(old_zip_buf, "w") as zf:
        zf.writestr("rana.db", old_db.read_bytes())
        zf.writestr(f"receipt_images/{key}", img)

    old_rest = client.post(
        "/api/backup/restore",
        files={"file": ("old.zip", old_zip_buf.getvalue(), "application/zip")},
    )
    assert old_rest.status_code == 200
    assert old_rest.json()["restored_receipts"] == 1
    migrated = client.get("/api/receipts/1")
    assert migrated.status_code == 200
    assert migrated.json()["missing_image"] is False
