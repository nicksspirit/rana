from __future__ import annotations

import hashlib
import io
import os
import sqlite3
import tempfile
import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

from rana.schemas import ChunkRecord, LineItem, ReceiptExtraction, ReceiptOut, ReceiptStatus


class UnsupportedMediaError(Exception):
    """Raised when uploaded bytes are not a valid JPEG or PNG image."""


_ALLOWED_FORMATS = {
    "JPEG": ("image/jpeg", "jpg"),
    "PNG": ("image/png", "png"),
}


def validate_image_bytes(
    data: bytes,
    filename: str | None = None,
    content_type: str | None = None,
) -> tuple[str, str]:
    """Validate magic bytes and Pillow decode strictly for JPEG and PNG."""
    if not data:
        raise UnsupportedMediaError("Empty file; only JPEG and PNG images are supported.")

    is_jpeg_magic = data[:3] == b"\xff\xd8\xff"
    is_png_magic = data[:8] == b"\x89PNG\r\n\x1a\n"
    if not (is_jpeg_magic or is_png_magic):
        raise UnsupportedMediaError("Unsupported file signature; only JPEG and PNG images are allowed.")

    try:
        with Image.open(io.BytesIO(data)) as img:
            fmt = img.format
            img.verify()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise UnsupportedMediaError(f"Corrupt or unreadable image: {exc}") from exc

    if fmt not in _ALLOWED_FORMATS:
        raise UnsupportedMediaError(f"Unsupported image format {fmt!r}; only JPEG and PNG are allowed.")

    expected_mime, ext = _ALLOWED_FORMATS[fmt]
    if content_type and content_type.lower() not in {expected_mime, "image/jpg"}:
        if content_type.lower() not in {"application/octet-stream"}:
            raise UnsupportedMediaError(f"Content-Type {content_type!r} does not match {expected_mime}.")

    return expected_mime, ext


def compute_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class ImageStore:
    """Atomic filesystem store for original receipt images."""

    def __init__(self, image_dir: Path) -> None:
        self.image_dir = image_dir

    def save(self, sha256: str, ext: str, data: bytes) -> str:
        key = f"{sha256}.{ext}"
        dest = self.image_dir / key
        if dest.exists():
            return key
        self.image_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(prefix=f".{sha256[:8]}_", dir=self.image_dir)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, dest)
        except Exception:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise
        return key

    def resolve(self, image_path: str) -> Path:
        return self.image_dir / Path(image_path).name


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS receipts (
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

CREATE TABLE IF NOT EXISTS line_items (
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

CREATE TABLE IF NOT EXISTS receipt_chunks (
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

CREATE INDEX IF NOT EXISTS idx_line_items_receipt_id ON line_items(receipt_id, position);
CREATE INDEX IF NOT EXISTS idx_receipt_chunks_receipt_id ON receipt_chunks(receipt_id, chunk_index);
"""


def summarize_chunk_counts(chunks: Sequence[ChunkRecord], status: ReceiptStatus) -> tuple[int, int, int]:
    chunks_total = len(chunks) if chunks else 1
    chunks_succeeded = sum(1 for c in chunks if c.status == "ok") if chunks else (0 if status == "unreadable" else 1)
    chunks_failed = sum(1 for c in chunks if c.status == "failed") if chunks else 0
    return chunks_total, chunks_succeeded, chunks_failed


def _row_to_receipt_out(
    row: Mapping[str, Any],
    item_rows: Sequence[Mapping[str, Any]],
    chunk_rows: Sequence[Mapping[str, Any]],
    *,
    duplicate: bool = False,
) -> ReceiptOut:
    rid = int(row["id"])
    return ReceiptOut(
        id=rid,
        status=row["status"],
        unreadable_reason=row["unreadable_reason"],
        duplicate=duplicate,
        image_path=row["image_path"],
        image_size_bytes=row["image_size_bytes"],
        image_sha256=row["image_sha256"],
        image_url=f"/api/receipts/{rid}/image",
        mime_type=row["mime_type"],
        provider=row["provider"],
        fallback_from=row["fallback_from"],
        enrichment_error=row["enrichment_error"],
        merchant=row["merchant"],
        address=row["address"],
        receipt_date=row["receipt_date"],
        subtotal=row["subtotal"],
        tax=row["tax"],
        fees=row["fees"],
        total=row["total"],
        card_last4=row["card_last4"],
        raw_text=row["raw_text"],
        line_items=[
            LineItem(
                name=r["name"],
                price=r["price"],
                quantity=r["quantity"],
                unit=r["unit"],
                raw_line=r["raw_line"],
                chunk_index=r["chunk_index"],
            )
            for r in item_rows
        ],
        chunks_total=row["chunks_total"],
        chunks_succeeded=row["chunks_succeeded"],
        chunks_failed=row["chunks_failed"],
        chunks=[
            ChunkRecord(
                chunk_index=r["chunk_index"],
                y_start=r["y_start"],
                y_end=r["y_end"],
                status=r["status"],
                error=r["error"],
                raw_text=r["raw_text"],
                item_count=r["item_count"],
                extracted_total=r["extracted_total"],
            )
            for r in chunk_rows
        ],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


class ReceiptRepository:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._initialized = False
        self._init_lock = threading.Lock()

    def initialize(self) -> None:
        if self._initialized:
            return
        with self._init_lock:
            if self._initialized:
                return
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(self.db_path, timeout=30.0)) as conn:
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.executescript(_SCHEMA_SQL)
            self._initialized = True

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self.initialize()
        with closing(sqlite3.connect(self.db_path, timeout=30.0)) as conn:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys=ON;")
            with conn:
                yield conn

    def _build_receipt_out(self, conn: sqlite3.Connection, row: sqlite3.Row, *, duplicate: bool = False) -> ReceiptOut:
        rid = int(row["id"])
        item_rows = conn.execute(
            "SELECT name, price, quantity, unit, raw_line, chunk_index FROM line_items WHERE receipt_id = ? ORDER BY position ASC",
            (rid,),
        ).fetchall()
        chunk_rows = conn.execute(
            "SELECT chunk_index, y_start, y_end, status, error, raw_text, item_count, extracted_total "
            "FROM receipt_chunks WHERE receipt_id = ? ORDER BY chunk_index ASC",
            (rid,),
        ).fetchall()
        return _row_to_receipt_out(row, item_rows, chunk_rows, duplicate=duplicate)

    def _insert_children(
        self,
        conn: sqlite3.Connection,
        receipt_id: int,
        items: Sequence[LineItem],
        chunks: Sequence[ChunkRecord],
    ) -> None:
        conn.executemany(
            "INSERT INTO line_items (receipt_id, position, name, price, quantity, unit, raw_line, chunk_index) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (receipt_id, idx, it.name, it.price, it.quantity, it.unit, it.raw_line, it.chunk_index)
                for idx, it in enumerate(items)
            ],
        )
        conn.executemany(
            "INSERT INTO receipt_chunks (receipt_id, chunk_index, y_start, y_end, status, error, raw_text, item_count, extracted_total) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    receipt_id,
                    ch.chunk_index,
                    ch.y_start,
                    ch.y_end,
                    ch.status,
                    ch.error,
                    ch.raw_text,
                    ch.item_count,
                    ch.extracted_total,
                )
                for ch in chunks
            ],
        )

    def find_by_sha256(self, sha256: str) -> ReceiptOut | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM receipts WHERE image_sha256 = ?", (sha256,)).fetchone()
            return self._build_receipt_out(conn, row, duplicate=True) if row else None

    def get(self, receipt_id: int) -> ReceiptOut | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM receipts WHERE id = ?", (receipt_id,)).fetchone()
            return self._build_receipt_out(conn, row) if row else None

    def list_receipts(self, limit: int = 100) -> list[ReceiptOut]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM receipts ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            if not rows:
                return []
            ids = [int(r["id"]) for r in rows]
            placeholders = ",".join("?" for _ in ids)
            item_rows = conn.execute(
                f"SELECT receipt_id, name, price, quantity, unit, raw_line, chunk_index "
                f"FROM line_items WHERE receipt_id IN ({placeholders}) ORDER BY receipt_id, position ASC",
                ids,
            ).fetchall()
            chunk_rows = conn.execute(
                f"SELECT receipt_id, chunk_index, y_start, y_end, status, error, raw_text, item_count, extracted_total "
                f"FROM receipt_chunks WHERE receipt_id IN ({placeholders}) ORDER BY receipt_id, chunk_index ASC",
                ids,
            ).fetchall()
            items_by_id: dict[int, list[sqlite3.Row]] = {rid: [] for rid in ids}
            for ir in item_rows:
                items_by_id[int(ir["receipt_id"])].append(ir)
            chunks_by_id: dict[int, list[sqlite3.Row]] = {rid: [] for rid in ids}
            for cr in chunk_rows:
                chunks_by_id[int(cr["receipt_id"])].append(cr)
            return [
                _row_to_receipt_out(r, items_by_id[int(r["id"])], chunks_by_id[int(r["id"])])
                for r in rows
            ]

    def create_receipt(
        self,
        *,
        status: ReceiptStatus,
        unreadable_reason: str | None,
        image_path: str,
        image_size_bytes: int,
        image_sha256: str,
        mime_type: str,
        provider: str,
        fallback_from: str | None,
        enrichment_error: str | None,
        extraction: ReceiptExtraction,
        chunks: Sequence[ChunkRecord],
    ) -> ReceiptOut:
        now = _utc_now()
        chunks_total, chunks_succeeded, chunks_failed = summarize_chunk_counts(chunks, status)

        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO receipts (
                    status, unreadable_reason, image_path, image_size_bytes, image_sha256, mime_type,
                    provider, fallback_from, enrichment_error, merchant, address, receipt_date,
                    subtotal, tax, fees, total, card_last4, raw_text,
                    chunks_total, chunks_succeeded, chunks_failed, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    status,
                    unreadable_reason,
                    image_path,
                    image_size_bytes,
                    image_sha256,
                    mime_type,
                    provider,
                    fallback_from,
                    enrichment_error,
                    extraction.merchant,
                    extraction.address,
                    extraction.receipt_date,
                    extraction.subtotal,
                    extraction.tax,
                    extraction.fees,
                    extraction.total,
                    extraction.card_last4,
                    extraction.raw_text,
                    chunks_total,
                    chunks_succeeded,
                    chunks_failed,
                    now,
                    now,
                ),
            )
            rid = int(cur.lastrowid)
            self._insert_children(conn, rid, extraction.line_items, chunks)
            row = conn.execute("SELECT * FROM receipts WHERE id = ?", (rid,)).fetchone()
            return self._build_receipt_out(conn, row)

    def update_receipt_retake(
        self,
        receipt_id: int,
        *,
        status: ReceiptStatus,
        unreadable_reason: str | None,
        image_path: str,
        image_size_bytes: int,
        image_sha256: str,
        mime_type: str,
        provider: str,
        fallback_from: str | None,
        enrichment_error: str | None,
        extraction: ReceiptExtraction,
        chunks: Sequence[ChunkRecord],
    ) -> ReceiptOut | None:
        now = _utc_now()
        chunks_total, chunks_succeeded, chunks_failed = summarize_chunk_counts(chunks, status)

        with self._connect() as conn:
            existing = conn.execute("SELECT id FROM receipts WHERE id = ?", (receipt_id,)).fetchone()
            if not existing:
                return None
            conn.execute(
                """
                UPDATE receipts SET
                    status = ?, unreadable_reason = ?, image_path = ?, image_size_bytes = ?,
                    image_sha256 = ?, mime_type = ?, provider = ?, fallback_from = ?,
                    enrichment_error = ?, merchant = ?, address = ?, receipt_date = ?,
                    subtotal = ?, tax = ?, fees = ?, total = ?, card_last4 = ?, raw_text = ?,
                    chunks_total = ?, chunks_succeeded = ?, chunks_failed = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    status,
                    unreadable_reason,
                    image_path,
                    image_size_bytes,
                    image_sha256,
                    mime_type,
                    provider,
                    fallback_from,
                    enrichment_error,
                    extraction.merchant,
                    extraction.address,
                    extraction.receipt_date,
                    extraction.subtotal,
                    extraction.tax,
                    extraction.fees,
                    extraction.total,
                    extraction.card_last4,
                    extraction.raw_text,
                    chunks_total,
                    chunks_succeeded,
                    chunks_failed,
                    now,
                    receipt_id,
                ),
            )
            conn.execute("DELETE FROM line_items WHERE receipt_id = ?", (receipt_id,))
            conn.execute("DELETE FROM receipt_chunks WHERE receipt_id = ?", (receipt_id,))
            self._insert_children(conn, receipt_id, extraction.line_items, chunks)
            row = conn.execute("SELECT * FROM receipts WHERE id = ?", (receipt_id,)).fetchone()
            return self._build_receipt_out(conn, row)

    def update_receipt_enrichment(
        self,
        receipt_id: int,
        *,
        status: ReceiptStatus,
        unreadable_reason: str | None,
        provider: str,
        fallback_from: str | None,
        enrichment_error: str | None,
        extraction: ReceiptExtraction,
        chunks: Sequence[ChunkRecord],
        expected_sha256: str | None = None,
    ) -> ReceiptOut | None:
        now = _utc_now()
        chunks_total, chunks_succeeded, chunks_failed = summarize_chunk_counts(chunks, status)

        with self._connect() as conn:
            where_clause = "WHERE id = ?" if expected_sha256 is None else "WHERE id = ? AND image_sha256 = ?"
            params: tuple[Any, ...] = (
                status,
                unreadable_reason,
                provider,
                fallback_from,
                enrichment_error,
                extraction.merchant,
                extraction.address,
                extraction.receipt_date,
                extraction.subtotal,
                extraction.tax,
                extraction.fees,
                extraction.total,
                extraction.card_last4,
                extraction.raw_text,
                chunks_total,
                chunks_succeeded,
                chunks_failed,
                now,
                receipt_id,
            )
            if expected_sha256 is not None:
                params = (*params, expected_sha256)
            cur = conn.execute(
                f"""
                UPDATE receipts SET
                    status = ?, unreadable_reason = ?, provider = ?, fallback_from = ?,
                    enrichment_error = ?, merchant = ?, address = ?, receipt_date = ?,
                    subtotal = ?, tax = ?, fees = ?, total = ?, card_last4 = ?, raw_text = ?,
                    chunks_total = ?, chunks_succeeded = ?, chunks_failed = ?, updated_at = ?
                {where_clause}
                """,
                params,
            )
            if cur.rowcount == 0:
                return None
            conn.execute("DELETE FROM line_items WHERE receipt_id = ?", (receipt_id,))
            conn.execute("DELETE FROM receipt_chunks WHERE receipt_id = ?", (receipt_id,))
            self._insert_children(conn, receipt_id, extraction.line_items, chunks)
            row = conn.execute("SELECT * FROM receipts WHERE id = ?", (receipt_id,)).fetchone()
            return self._build_receipt_out(conn, row)
