from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest

from rana.config import Settings
from rana.filestore import (
    InMemoryFileStore,
    LocalFileStore,
    S3FileStore,
    build_file_store,
    clean_key,
    make_storage_key,
)
from rana.storage import ReceiptRepository


class _FakeS3Error(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.response = {"Error": {"Code": code}}


class _FakeBody:
    def __init__(self, data: bytes) -> None:
        self._data = data

    def read(self) -> bytes:
        return self._data


class _FakeS3Client:
    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}

    def put_object(self, *, Bucket: str, Key: str, Body: bytes) -> dict[str, Any]:
        self.objects[(Bucket, Key)] = bytes(Body)
        return {"ETag": "fake"}

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        if (Bucket, Key) not in self.objects:
            raise _FakeS3Error("NoSuchKey")
        return {"Body": _FakeBody(self.objects[(Bucket, Key)])}

    def delete_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        self.objects.pop((Bucket, Key), None)
        return {}

    def head_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        if (Bucket, Key) not in self.objects:
            raise _FakeS3Error("404")
        return {"ContentLength": len(self.objects[(Bucket, Key)])}

    def list_objects_v2(
        self,
        *,
        Bucket: str,
        Prefix: str = "",
        ContinuationToken: str | None = None,
    ) -> dict[str, Any]:
        matching = sorted(
            k for (b, k) in self.objects if b == Bucket and k.startswith(Prefix)
        )
        if ContinuationToken is None and len(matching) > 1:
            return {
                "Contents": [{"Key": matching[0]}],
                "IsTruncated": True,
                "NextContinuationToken": "page-2",
            }
        start = 1 if ContinuationToken == "page-2" else 0
        return {
            "Contents": [{"Key": k} for k in matching[start:]],
            "IsTruncated": False,
        }


def test_clean_key_and_make_storage_key_block_traversal() -> None:
    assert make_storage_key("abc123", ".JPG") == "abc123.jpg"
    assert clean_key("abc123.png") == "abc123.png"
    for bad in ("", "../etc/passwd", "sub/key.png", "sub\\key.png", ".hidden"):
        with pytest.raises(ValueError):
            clean_key(bad)


def test_local_file_store_round_trip(tmp_path: Path) -> None:
    root = tmp_path / "store"
    store = LocalFileStore(root)
    assert not root.exists()
    assert store.list_keys() == ()

    key = store.save("a1.png", b"png-bytes")
    assert key == "a1.png"
    assert store.exists("a1.png") is True
    assert store.read_bytes("a1.png") == b"png-bytes"
    assert store.list_keys() == ("a1.png",)

    store.delete("a1.png")
    assert store.exists("a1.png") is False
    with pytest.raises(FileNotFoundError):
        store.read_bytes("a1.png")


def test_in_memory_file_store_round_trip() -> None:
    store = InMemoryFileStore({"seed.jpg": b"jpg-bytes"})
    assert store.exists("seed.jpg") is True
    assert store.read_bytes("seed.jpg") == b"jpg-bytes"
    store.save("second.pdf", b"%PDF-1.4")
    assert store.list_keys() == ("second.pdf", "seed.jpg")
    store.delete("seed.jpg")
    with pytest.raises(FileNotFoundError):
        store.read_bytes("seed.jpg")


def test_s3_file_store_with_fake_client_and_not_found() -> None:
    client = _FakeS3Client()
    store = S3FileStore(bucket="rana-test", prefix="receipts", client=client)

    store.save("item1.jpg", b"hello")
    store.save("item2.pdf", b"%PDF-1.4")
    assert store.exists("item1.jpg") is True
    assert store.exists("missing.jpg") is False
    assert store.read_bytes("item1.jpg") == b"hello"
    assert store.list_keys() == ("item1.jpg", "item2.pdf")

    store.delete("item1.jpg")
    assert store.exists("item1.jpg") is False
    with pytest.raises(FileNotFoundError):
        store.read_bytes("item1.jpg")


def test_build_file_store_strategy_selection(tmp_path: Path) -> None:
    local = build_file_store(
        Settings(image_dir=tmp_path / "imgs", storage_backend="local")
    )
    assert isinstance(local, LocalFileStore)

    s3 = build_file_store(
        Settings(
            storage_backend="s3",
            s3_bucket="my-bucket",
            s3_prefix="media/",
            s3_endpoint_url="http://localhost:9000",
            s3_region="us-east-1",
        )
    )
    assert isinstance(s3, S3FileStore)
    assert s3.bucket == "my-bucket"
    assert s3.prefix == "media/"

    with pytest.raises(ValueError):
        build_file_store(Settings(storage_backend="s3", s3_bucket=None))


def test_m1_to_m2_sqlite_migration_preserves_existing_data_and_zero_blobs(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "legacy_m1.db"
    with sqlite3.connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE receipts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                status TEXT NOT NULL,
                unreadable_reason TEXT,
                image_path TEXT NOT NULL,
                image_size_bytes INTEGER NOT NULL,
                image_sha256 TEXT NOT NULL UNIQUE,
                mime_type TEXT NOT NULL,
                provider TEXT NOT NULL,
                fallback_from TEXT,
                enrichment_error TEXT,
                merchant TEXT,
                address TEXT,
                receipt_date TEXT,
                subtotal REAL,
                tax REAL,
                fees REAL,
                total REAL,
                card_last4 TEXT,
                raw_text TEXT NOT NULL,
                chunks_total INTEGER NOT NULL DEFAULT 1,
                chunks_succeeded INTEGER NOT NULL DEFAULT 1,
                chunks_failed INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE line_items (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                receipt_id INTEGER NOT NULL REFERENCES receipts(id) ON DELETE CASCADE,
                position INTEGER NOT NULL,
                name TEXT NOT NULL,
                price REAL,
                quantity REAL,
                unit TEXT,
                raw_line TEXT,
                chunk_index INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE receipt_chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                receipt_id INTEGER NOT NULL REFERENCES receipts(id) ON DELETE CASCADE,
                chunk_index INTEGER NOT NULL,
                y_start INTEGER NOT NULL,
                y_end INTEGER NOT NULL,
                status TEXT NOT NULL,
                error TEXT,
                raw_text TEXT NOT NULL,
                item_count INTEGER NOT NULL DEFAULT 0,
                extracted_total REAL
            );
            INSERT INTO receipts (
                id, status, image_path, image_size_bytes, image_sha256, mime_type,
                provider, merchant, total, raw_text, created_at, updated_at
            ) VALUES (
                1, 'ok', 'abc.jpg', 1024, 'abc', 'image/jpeg',
                'ocria-nano', 'LEGACY MARKET', 19.99, 'LEGACY MARKET\nTOTAL 19.99',
                '2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00'
            );
            INSERT INTO line_items (receipt_id, position, name, price)
            VALUES (1, 0, 'ORGANIC MILK', 5.49);
            """
        )

    repo = ReceiptRepository(db_path)
    repo.initialize()
    # Idempotent second call
    repo.initialize()

    migrated = repo.get(1)
    assert migrated is not None
    assert migrated.merchant == "LEGACY MARKET"
    assert migrated.total == 19.99
    assert len(migrated.line_items) == 1
    assert migrated.line_items[0].name == "ORGANIC MILK"

    with sqlite3.connect(db_path) as conn:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        assert {
            "receipts",
            "line_items",
            "receipt_chunks",
            "batch_jobs",
            "batch_items",
            "canonical_variants",
            "store_aliases",
            "suggested_aliases",
            "receipt_backlog",
        } <= tables

        rec_row = conn.execute("SELECT ocr_total FROM receipts WHERE id = 1").fetchone()
        assert rec_row == (19.99,)
        item_row = conn.execute(
            "SELECT ocr_name, ocr_price FROM line_items WHERE receipt_id = 1"
        ).fetchone()
        assert item_row == ("ORGANIC MILK", 5.49)

        for tbl in tables:
            for col in conn.execute(f"PRAGMA table_info({tbl})").fetchall():
                assert "BLOB" not in str(col[2]).upper()
