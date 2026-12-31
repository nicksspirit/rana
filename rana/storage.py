from __future__ import annotations

import hashlib
import io
import json
import sqlite3
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from PIL import Image, UnidentifiedImageError

from rana.currency import (
    BASE_CURRENCY,
    SEED_USD_PER_UNIT,
    detect_currency,
    format_amount,
    normalize_currency,
)
from rana.enrichment import EnrichmentJobState, derive_enrichment_badge
from rana.integrity import (
    AliasEditEvent,
    DuplicateCandidate,
    find_alias_promotion_candidate,
    lenient_address_key,
    normalize_address_key,
    normalize_date_key,
)
from rana.normalize import (
    SEED_VARIANTS,
    CatalogVariant,
    EmbeddingProvider,
    NormalizedItemResult,
    classify_store_type,
    compute_restaurant_scope_key,
    extract_pack_size,
    flatten_hierarchy,
    normalize_shorthand_key,
    normalize_store_key,
)
from rana.schemas import (
    BacklogOut,
    BatchCountsOut,
    BatchItemOut,
    BatchItemStatus,
    BatchOut,
    BatchStatus,
    CanonicalVariantOut,
    ChunkRecord,
    DuplicateStatus,
    ItemType,
    LineItem,
    LineItemPatchIn,
    ParentHierarchyOut,
    ReceiptExtraction,
    ReceiptOut,
    ReceiptPatchIn,
    ReceiptStatus,
    StoreAliasOut,
    SuggestedAliasOut,
)


class UnsupportedMediaError(Exception):
    """Raised when uploaded bytes are not a valid JPEG, PNG, or PDF file."""


class ReceiptEditConflictError(ValueError):
    """Raised when a patch targets items that no longer belong to the receipt."""


_ALLOWED_IMAGE_FORMATS = {
    "JPEG": ("image/jpeg", "jpg"),
    "PNG": ("image/png", "png"),
}

_ALLOWED_PDF_CONTENT_TYPES = frozenset(
    {"application/pdf", "application/x-pdf", "application/octet-stream"}
)


def validate_media_bytes(
    data: bytes,
    filename: str | None = None,
    content_type: str | None = None,
) -> tuple[str, str]:
    """Validate magic bytes and structure strictly for JPEG, PNG, and PDF."""
    if not data:
        raise UnsupportedMediaError(
            "Empty file; only JPEG, PNG, and PDF files are supported."
        )

    normalized_ct = (
        content_type.split(";", 1)[0].strip().lower() if content_type else None
    )

    if data[:5] == b"%PDF-":
        if normalized_ct and normalized_ct not in _ALLOWED_PDF_CONTENT_TYPES:
            raise UnsupportedMediaError(
                f"Content-Type {content_type!r} does not match application/pdf."
            )
        return "application/pdf", "pdf"

    is_jpeg_magic = data[:3] == b"\xff\xd8\xff"
    is_png_magic = data[:8] == b"\x89PNG\r\n\x1a\n"
    if not (is_jpeg_magic or is_png_magic):
        raise UnsupportedMediaError(
            "Unsupported file signature; only JPEG, PNG, and PDF files are allowed."
        )

    try:
        with Image.open(io.BytesIO(data)) as img:
            fmt = img.format
            img.verify()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise UnsupportedMediaError(f"Corrupt or unreadable image: {exc}") from exc

    if fmt not in _ALLOWED_IMAGE_FORMATS:
        raise UnsupportedMediaError(
            f"Unsupported image format {fmt!r}; only JPEG, PNG, and PDF are allowed."
        )

    expected_mime, ext = _ALLOWED_IMAGE_FORMATS[fmt]
    if normalized_ct and normalized_ct not in {expected_mime, "image/jpg"}:
        if normalized_ct not in {"application/octet-stream"}:
            raise UnsupportedMediaError(
                f"Content-Type {content_type!r} does not match {expected_mime}."
            )

    return expected_mime, ext


validate_image_bytes = validate_media_bytes


def compute_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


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
CREATE INDEX IF NOT EXISTS idx_receipt_chunks_receipt_id ON receipt_chunks(receipt_id,
chunk_index);

CREATE TABLE IF NOT EXISTS batch_jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    folder_path TEXT NOT NULL,
    provider TEXT,
    status TEXT NOT NULL,
    total_files INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS batch_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    batch_id INTEGER NOT NULL REFERENCES batch_jobs(id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    file_path TEXT NOT NULL,
    filename TEXT NOT NULL,
    status TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    receipt_id INTEGER REFERENCES receipts(id) ON DELETE SET NULL,
    reason TEXT,
    updated_at TEXT NOT NULL,
    UNIQUE(batch_id, file_path)
);

CREATE TABLE IF NOT EXISTS canonical_variants (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    canonical_name TEXT NOT NULL,
    item_type TEXT NOT NULL CHECK(item_type IN ('grocery', 'restaurant', 'other')),
    parent_category TEXT,
    subcategory TEXT,
    restaurant_scope_key TEXT,
    size_value REAL,
    size_unit TEXT,
    embedding_model TEXT,
    embedding_json TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_variants_identity
    ON canonical_variants(LOWER(canonical_name), item_type, COALESCE(restaurant_scope_key,
    ''));

CREATE TABLE IF NOT EXISTS store_aliases (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    store_key TEXT NOT NULL,
    shorthand_norm TEXT NOT NULL,
    shorthand_raw TEXT NOT NULL,
    variant_id INTEGER NOT NULL REFERENCES canonical_variants(id) ON DELETE CASCADE,
    source TEXT NOT NULL DEFAULT 'seed',
    created_at TEXT NOT NULL,
    UNIQUE(store_key, shorthand_norm)
);

CREATE TABLE IF NOT EXISTS suggested_aliases (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    store_key TEXT NOT NULL DEFAULT '*',
    shorthand_norm TEXT NOT NULL,
    shorthand_sample TEXT NOT NULL,
    suggested_name TEXT NOT NULL,
    item_type TEXT NOT NULL DEFAULT 'grocery',
    status TEXT NOT NULL DEFAULT 'pending' CHECK(status IN ('pending', 'promoted',
    'dismissed', 'declined')),
    promoted_variant_id INTEGER REFERENCES canonical_variants(id) ON DELETE SET NULL,
    variant_id INTEGER REFERENCES canonical_variants(id) ON DELETE SET NULL,
    receipt_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(store_key, shorthand_norm, suggested_name)
);

CREATE TABLE IF NOT EXISTS manual_alias_edits (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    receipt_id INTEGER NOT NULL REFERENCES receipts(id) ON DELETE CASCADE,
    store_key TEXT NOT NULL,
    raw_name TEXT NOT NULL,
    shorthand_norm TEXT NOT NULL,
    canonical_name TEXT NOT NULL,
    variant_id INTEGER REFERENCES canonical_variants(id) ON DELETE SET NULL,
    item_type TEXT NOT NULL DEFAULT 'other',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS receipt_backlog (
    receipt_id INTEGER PRIMARY KEY REFERENCES receipts(id) ON DELETE CASCADE,
    reason TEXT NOT NULL,
    review_status TEXT NOT NULL CHECK(review_status IN ('pending', 'confirmed', 'amended',
    'rejected')),
    added_at TEXT NOT NULL,
    reviewed_at TEXT
);

CREATE TABLE IF NOT EXISTS enrichment_jobs (
    receipt_id INTEGER PRIMARY KEY REFERENCES receipts(id) ON DELETE CASCADE,
    image_sha256 TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN (
        'queued', 'running', 'succeeded', 'kept_local', 'exhausted'
    )),
    trigger_reason TEXT NOT NULL,
    providers_json TEXT NOT NULL,
    provider_index INTEGER NOT NULL DEFAULT 0,
    attempts INTEGER NOT NULL DEFAULT 0,
    force INTEGER NOT NULL DEFAULT 0,
    next_run_at REAL NOT NULL DEFAULT 0.0,
    lease_expires_at REAL NOT NULL DEFAULT 0.0,
    attempt_token TEXT,
    winning_provider TEXT,
    decision_reason TEXT,
    last_error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_batch_items_batch_status ON batch_items(batch_id, status,
position);
CREATE INDEX IF NOT EXISTS idx_backlog_status ON receipt_backlog(review_status, added_at);
CREATE INDEX IF NOT EXISTS idx_enrichment_jobs_due
    ON enrichment_jobs(status, next_run_at, lease_expires_at);
"""

_OWNS_ENRICHMENT_ATTEMPT_SQL = """EXISTS (
    SELECT 1 FROM enrichment_jobs
    WHERE receipt_id = receipts.id AND status = 'running' AND attempt_token = ?
)"""

_RECEIPTS_MIGRATIONS: tuple[tuple[str, str], ...] = (
    ("ocr_confidence", "REAL"),
    ("low_confidence", "INTEGER NOT NULL DEFAULT 0"),
    ("low_confidence_reason", "TEXT"),
    ("store_type", "TEXT NOT NULL DEFAULT 'other'"),
    ("normalization_failed", "INTEGER NOT NULL DEFAULT 0"),
    ("normalization_error", "TEXT"),
    ("normalized_address", "TEXT"),
    ("dup_check_status", "TEXT NOT NULL DEFAULT 'clear'"),
    ("dup_of_receipt_id", "INTEGER REFERENCES receipts(id) ON DELETE SET NULL"),
    ("dup_skip_reason", "TEXT"),
    ("totals_mismatch", "INTEGER NOT NULL DEFAULT 0"),
    ("totals_mismatch_reason", "TEXT"),
    ("ocr_total", "REAL"),
    ("total_manually_edited", "INTEGER NOT NULL DEFAULT 0"),
    ("needs_review", "INTEGER NOT NULL DEFAULT 0"),
    ("review_reason", "TEXT"),
    ("excluded_from_stats", "INTEGER NOT NULL DEFAULT 0"),
    ("is_manual_edit", "INTEGER NOT NULL DEFAULT 0"),
    ("manual_overrides_json", "TEXT"),
    ("missing_image", "INTEGER NOT NULL DEFAULT 0"),
    ("preview_path", "TEXT"),
    ("currency", "TEXT NOT NULL DEFAULT 'USD'"),
    ("fx_usd_per_unit", "REAL NOT NULL DEFAULT 1.0"),
    (
        "subtotal_usd",
        "REAL GENERATED ALWAYS AS (ROUND(subtotal * fx_usd_per_unit, 2)) VIRTUAL",
    ),
    ("tax_usd", "REAL GENERATED ALWAYS AS (ROUND(tax * fx_usd_per_unit, 2)) VIRTUAL"),
    ("fees_usd", "REAL GENERATED ALWAYS AS (ROUND(fees * fx_usd_per_unit, 2)) VIRTUAL"),
    ("total_usd", "REAL GENERATED ALWAYS AS (ROUND(total * fx_usd_per_unit, 2)) VIRTUAL"),
)

_SUGGESTED_ALIASES_MIGRATIONS: tuple[tuple[str, str], ...] = (
    ("store_key", "TEXT NOT NULL DEFAULT '*'"),
    ("variant_id", "INTEGER REFERENCES canonical_variants(id) ON DELETE SET NULL"),
    ("receipt_count", "INTEGER NOT NULL DEFAULT 0"),
)

_LINE_ITEMS_MIGRATIONS: tuple[tuple[str, str], ...] = (
    ("list_price", "REAL"),
    ("discount", "REAL"),
    ("fx_usd_per_unit", "REAL NOT NULL DEFAULT 1.0"),
    ("price_usd", "REAL GENERATED ALWAYS AS (ROUND(price * fx_usd_per_unit, 2)) VIRTUAL"),
    ("ocr_name", "TEXT"),
    ("name_manually_edited", "INTEGER NOT NULL DEFAULT 0"),
    ("ocr_price", "REAL"),
    ("price_manually_edited", "INTEGER NOT NULL DEFAULT 0"),
    ("manually_added", "INTEGER NOT NULL DEFAULT 0"),
    ("variant_id", "INTEGER REFERENCES canonical_variants(id) ON DELETE SET NULL"),
    ("canonical_name", "TEXT"),
    ("item_type", "TEXT NOT NULL DEFAULT 'other'"),
    ("normalization_status", "TEXT NOT NULL DEFAULT 'pending'"),
    ("parent_category", "TEXT"),
    ("subcategory", "TEXT"),
    ("restaurant_scope_key", "TEXT"),
)

# Generated columns can only read their own row, so the rate is copied onto each
# receipt/line item by triggers whenever fx_rates, a receipt's currency, or a new row
# changes. The *_usd columns are VIRTUAL: computed on read, never stored.
_FX_SQL = """
CREATE TABLE IF NOT EXISTS fx_rates (
    currency TEXT PRIMARY KEY,
    usd_per_unit REAL NOT NULL CHECK (usd_per_unit > 0),
    source TEXT NOT NULL,
    fetched_at TEXT NOT NULL
);
CREATE TRIGGER IF NOT EXISTS trg_receipts_fx_insert AFTER INSERT ON receipts
BEGIN
    UPDATE receipts SET fx_usd_per_unit = CASE WHEN NEW.currency = 'USD' THEN 1.0 ELSE
        COALESCE((SELECT usd_per_unit FROM fx_rates WHERE currency = NEW.currency), 1.0)
        END
    WHERE id = NEW.id;
END;
CREATE TRIGGER IF NOT EXISTS trg_receipts_fx_currency
AFTER UPDATE OF currency ON receipts
BEGIN
    UPDATE receipts SET fx_usd_per_unit = CASE WHEN NEW.currency = 'USD' THEN 1.0 ELSE
        COALESCE((SELECT usd_per_unit FROM fx_rates WHERE currency = NEW.currency), 1.0)
        END
    WHERE id = NEW.id;
    UPDATE line_items SET fx_usd_per_unit = (
        SELECT fx_usd_per_unit FROM receipts WHERE id = NEW.id
    ) WHERE receipt_id = NEW.id;
END;
CREATE TRIGGER IF NOT EXISTS trg_line_items_fx_insert AFTER INSERT ON line_items
BEGIN
    UPDATE line_items SET fx_usd_per_unit = COALESCE(
        (SELECT fx_usd_per_unit FROM receipts WHERE id = NEW.receipt_id), 1.0)
    WHERE id = NEW.id;
END;
CREATE TRIGGER IF NOT EXISTS trg_fx_rates_insert AFTER INSERT ON fx_rates
BEGIN
    UPDATE receipts SET fx_usd_per_unit = NEW.usd_per_unit
    WHERE currency = NEW.currency AND currency <> 'USD';
    UPDATE line_items SET fx_usd_per_unit = NEW.usd_per_unit
    WHERE receipt_id IN (SELECT id FROM receipts WHERE currency = NEW.currency)
      AND NEW.currency <> 'USD';
END;
CREATE TRIGGER IF NOT EXISTS trg_fx_rates_update AFTER UPDATE OF usd_per_unit ON fx_rates
BEGIN
    UPDATE receipts SET fx_usd_per_unit = NEW.usd_per_unit
    WHERE currency = NEW.currency AND currency <> 'USD';
    UPDATE line_items SET fx_usd_per_unit = NEW.usd_per_unit
    WHERE receipt_id IN (SELECT id FROM receipts WHERE currency = NEW.currency)
      AND NEW.currency <> 'USD';
END;
"""

_APPROVED_ADDRESSES_SQL = """
CREATE TABLE IF NOT EXISTS approved_addresses (
    address_key TEXT PRIMARY KEY,
    address_text TEXT NOT NULL,
    approved_at TEXT NOT NULL
);
"""

_POST_MIGRATION_INDEXES_SQL = """
CREATE INDEX IF NOT EXISTS idx_receipts_dup_lookup ON receipts(normalized_address,
receipt_date, total);
CREATE INDEX IF NOT EXISTS idx_receipts_date_status ON receipts(receipt_date, status);
CREATE INDEX IF NOT EXISTS idx_line_items_variant ON line_items(variant_id);
CREATE INDEX IF NOT EXISTS idx_line_items_parent ON line_items(parent_category,
item_type);
"""


def _apply_additive_columns(
    conn: sqlite3.Connection,
    table: str,
    migrations: tuple[tuple[str, str], ...],
) -> None:
    existing = {row[1] for row in conn.execute(f"PRAGMA table_xinfo({table})").fetchall()}
    for col_name, col_def in migrations:
        if col_name not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {col_name} {col_def}")


def _extraction_currency(extraction: ReceiptExtraction) -> str:
    if extraction.currency:
        try:
            return normalize_currency(extraction.currency)
        except ValueError:
            pass
    return detect_currency(extraction.raw_text) or BASE_CURRENCY


def summarize_chunk_counts(
    chunks: Sequence[ChunkRecord], status: ReceiptStatus
) -> tuple[int, int, int]:
    chunks_total = len(chunks) if chunks else 1
    chunks_succeeded = (
        sum(1 for c in chunks if c.status == "ok")
        if chunks
        else (0 if status == "unreadable" else 1)
    )
    chunks_failed = sum(1 for c in chunks if c.status == "failed") if chunks else 0
    return chunks_total, chunks_succeeded, chunks_failed


_DUP_STATUS_MAP: dict[str, DuplicateStatus] = {
    "clear": "checked_clear",
    "checked_clear": "checked_clear",
    "flagged": "suspected_duplicate",
    "suspected_duplicate": "suspected_duplicate",
    "skipped": "skipped_missing_fields",
    "skipped_missing_fields": "skipped_missing_fields",
    "resolved_keep": "resolved_not_duplicate",
    "resolved_not_duplicate": "resolved_not_duplicate",
}


def _currency_fields(row: Mapping[str, Any]) -> dict[str, Any]:
    keys = row.keys()
    code = row["currency"] if "currency" in keys else BASE_CURRENCY

    def usd(name: str) -> Any:
        return row[f"{name}_usd"] if f"{name}_usd" in keys else row[name]

    return {
        "currency": code,
        "fx_usd_per_unit": row["fx_usd_per_unit"] if "fx_usd_per_unit" in keys else 1.0,
        "subtotal_usd": usd("subtotal"),
        "tax_usd": usd("tax"),
        "fees_usd": usd("fees"),
        "total_usd": usd("total"),
        "total_display": format_amount(row["total"], code),
        "total_usd_display": format_amount(usd("total"), BASE_CURRENCY),
    }


def _row_to_receipt_out(
    row: Mapping[str, Any],
    item_rows: Sequence[Mapping[str, Any]],
    chunk_rows: Sequence[Mapping[str, Any]],
    *,
    duplicate: bool = False,
    backlog_row: Mapping[str, Any] | None = None,
    enrichment_row: Mapping[str, Any] | None = None,
    address_approved: bool = False,
) -> ReceiptOut:
    rid = int(row["id"])
    raw_dup_status = str(row["dup_check_status"] or "checked_clear")
    dup_status: DuplicateStatus = _DUP_STATUS_MAP.get(raw_dup_status, "checked_clear")
    ej_source = (
        row if enrichment_row is None and "ej_status" in row.keys() else enrichment_row
    )
    enrichment_status, enrichment_label = derive_enrichment_badge(
        row["provider"], row["image_sha256"], ej_source
    )
    return ReceiptOut(
        id=rid,
        status=row["status"],
        unreadable_reason=row["unreadable_reason"],
        duplicate=duplicate,
        image_path=row["image_path"],
        preview_path=row["preview_path"],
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
        **_currency_fields(row),
        address_key=row["normalized_address"],
        address_approved=address_approved,
        card_last4=row["card_last4"],
        raw_text=row["raw_text"],
        line_items=[
            LineItem(
                id=int(r["id"]) if r["id"] is not None else None,
                position=int(r["position"] or 0),
                name=r["name"],
                ocr_name=r["ocr_name"],
                name_manually_edited=bool(r["name_manually_edited"]),
                price=r["price"],
                list_price=r["list_price"] if "list_price" in r.keys() else None,
                discount=r["discount"] if "discount" in r.keys() else None,
                price_usd=r["price_usd"] if "price_usd" in r.keys() else r["price"],
                ocr_price=r["ocr_price"],
                price_manually_edited=bool(r["price_manually_edited"]),
                manually_added=bool(r["manually_added"]),
                quantity=r["quantity"],
                unit=r["unit"],
                raw_line=r["raw_line"],
                chunk_index=r["chunk_index"],
                variant_id=int(r["variant_id"]) if r["variant_id"] is not None else None,
                canonical_name=r["canonical_name"],
                item_type=r["item_type"] or "other",
                normalization_status=r["normalization_status"] or "pending",
                parent_category=r["parent_category"],
                subcategory=r["subcategory"],
                restaurant_scope_key=r["restaurant_scope_key"],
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
        store_type=row["store_type"] or "other",
        normalization_failed=bool(row["normalization_failed"]),
        normalization_error=row["normalization_error"],
        ocr_confidence=row["ocr_confidence"],
        needs_review=bool(row["needs_review"]),
        review_reason=row["review_reason"],
        backlog_status=backlog_row["review_status"] if backlog_row else None,
        backlog_added_at=backlog_row["added_at"] if backlog_row else None,
        excluded_from_stats=bool(row["excluded_from_stats"]),
        duplicate_status=dup_status,
        duplicate_of_receipt_id=int(row["dup_of_receipt_id"])
        if row["dup_of_receipt_id"] is not None
        else None,
        duplicate_skip_reason=row["dup_skip_reason"],
        totals_mismatch=bool(row["totals_mismatch"]),
        totals_mismatch_reason=row["totals_mismatch_reason"],
        ocr_total=row["ocr_total"],
        is_manual_edit=bool(row["is_manual_edit"]),
        missing_image=bool(row["missing_image"]),
        enrichment_status=enrichment_status,
        enrichment_label=enrichment_label,
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


class ReceiptRepository:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._initialized = False
        self._init_lock = threading.Lock()

    def initialize(self, *, force: bool = False) -> None:
        if self._initialized and not force:
            return
        with self._init_lock:
            if self._initialized and not force:
                return
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(self.db_path, timeout=30.0)) as conn:
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute("PRAGMA foreign_keys=ON;")
                conn.executescript(_SCHEMA_SQL)
                with conn:
                    first_currency_run = "currency" not in {
                        row[1] for row in conn.execute("PRAGMA table_info(receipts)")
                    }
                    _apply_additive_columns(conn, "receipts", _RECEIPTS_MIGRATIONS)
                    _apply_additive_columns(conn, "line_items", _LINE_ITEMS_MIGRATIONS)
                    _apply_additive_columns(
                        conn, "enrichment_jobs", (("attempt_token", "TEXT"),)
                    )
                    _apply_additive_columns(
                        conn, "suggested_aliases", _SUGGESTED_ALIASES_MIGRATIONS
                    )
                    sa_row = conn.execute(
                        (
                            "SELECT sql FROM sqlite_master WHERE type = 'table' AND "
                            "name = 'suggested_aliases'"
                        )
                    ).fetchone()
                    if sa_row and sa_row[0] and "UNIQUE(store_key" not in sa_row[0]:
                        conn.execute(
                            (
                                "ALTER TABLE suggested_aliases RENAME TO "
                                "suggested_aliases_old"
                            )
                        )
                        conn.execute(
                            """
                            CREATE TABLE suggested_aliases (
                                id INTEGER PRIMARY KEY AUTOINCREMENT,
                                store_key TEXT NOT NULL DEFAULT '*',
                                shorthand_norm TEXT NOT NULL,
                                shorthand_sample TEXT NOT NULL,
                                suggested_name TEXT NOT NULL,
                                item_type TEXT NOT NULL DEFAULT 'grocery',
                                status TEXT NOT NULL DEFAULT 'pending' CHECK(status IN
                                ('pending', 'promoted', 'dismissed', 'declined')),
                                promoted_variant_id INTEGER REFERENCES
                                canonical_variants(id) ON DELETE SET NULL,
                                variant_id INTEGER REFERENCES canonical_variants(id) ON
                                DELETE SET NULL,
                                receipt_count INTEGER NOT NULL DEFAULT 0,
                                created_at TEXT NOT NULL,
                                updated_at TEXT NOT NULL,
                                UNIQUE(store_key, shorthand_norm, suggested_name)
                            )
                            """
                        )
                        conn.execute(
                            """
                            INSERT OR IGNORE INTO suggested_aliases (
                                id, store_key, shorthand_norm, shorthand_sample,
                                suggested_name,
                                item_type, status, promoted_variant_id, variant_id,
                                receipt_count,
                                created_at, updated_at
                            )
                            SELECT id, COALESCE(store_key, '*'), shorthand_norm,
                            shorthand_sample, suggested_name,
                                item_type, status, promoted_variant_id, variant_id,
                                COALESCE(receipt_count, 0),
                                created_at, updated_at
                            FROM suggested_aliases_old
                            """
                        )
                        conn.execute("DROP TABLE suggested_aliases_old")
                    conn.execute("DROP TABLE IF EXISTS suggested_alias_receipts")
                    idx_row = conn.execute(
                        (
                            "SELECT sql FROM sqlite_master WHERE type = 'index' AND "
                            "name = 'idx_variants_identity'"
                        )
                    ).fetchone()
                    if (
                        idx_row
                        and idx_row[0]
                        and ("item_type" not in idx_row[0] or "LOWER(" not in idx_row[0])
                    ):
                        conn.execute("DROP INDEX idx_variants_identity")
                        conn.execute(
                            "CREATE UNIQUE INDEX IF NOT EXISTS idx_variants_identity "
                            "ON canonical_variants(LOWER(canonical_name), "
                            "item_type, COALESCE(restaurant_scope_key, ''))"
                        )
                    conn.executescript(_POST_MIGRATION_INDEXES_SQL)
                    conn.executescript(_FX_SQL)
                    conn.executescript(_APPROVED_ADDRESSES_SQL)
                    conn.executemany(
                        "INSERT OR IGNORE INTO fx_rates "
                        "(currency, usd_per_unit, source, fetched_at) "
                        "VALUES (?, ?, 'seed', '1970-01-01T00:00:00+00:00')",
                        list(SEED_USD_PER_UNIT.items()),
                    )
                    if first_currency_run:
                        # One-time: pre-currency receipts all defaulted to USD.
                        for rid, raw in conn.execute(
                            "SELECT id, raw_text FROM receipts"
                        ).fetchall():
                            code = detect_currency(raw)
                            if code:
                                conn.execute(
                                    "UPDATE receipts SET currency = ? WHERE id = ?",
                                    (code, rid),
                                )
                    conn.execute(
                        (
                            "UPDATE receipts SET ocr_total = total WHERE ocr_total IS "
                            "NULL AND total IS NOT NULL"
                        )
                    )
                    conn.execute(
                        "UPDATE line_items SET ocr_name = name WHERE ocr_name IS NULL"
                    )
                    conn.execute(
                        (
                            "UPDATE line_items SET ocr_price = price WHERE ocr_price "
                            "IS NULL AND price IS NOT NULL"
                        )
                    )
            self._initialized = True

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self.initialize()
        with closing(sqlite3.connect(self.db_path, timeout=30.0)) as conn:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys=ON;")
            with conn:
                yield conn

    @contextmanager
    def _write_transaction(self) -> Iterator[sqlite3.Connection]:
        self.initialize()
        with closing(
            sqlite3.connect(self.db_path, timeout=30.0, isolation_level=None)
        ) as conn:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys=ON;")
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except BaseException:
                conn.rollback()
                raise
            else:
                conn.commit()

    def _build_receipt_out(
        self, conn: sqlite3.Connection, row: sqlite3.Row, *, duplicate: bool = False
    ) -> ReceiptOut:
        rid = int(row["id"])
        item_rows = conn.execute(
            "SELECT * FROM line_items WHERE receipt_id = ? ORDER BY position ASC",
            (rid,),
        ).fetchall()
        chunk_rows = conn.execute(
            (
                "SELECT chunk_index, y_start, y_end, status, error, raw_text, "
                "item_count, extracted_total "
                "FROM receipt_chunks WHERE receipt_id = ? ORDER BY chunk_index ASC"
            ),
            (rid,),
        ).fetchall()
        backlog_row = conn.execute(
            "SELECT review_status, added_at FROM receipt_backlog WHERE receipt_id = ?",
            (rid,),
        ).fetchone()
        enrichment_row = (
            row
            if "ej_status" in row.keys()
            else conn.execute(
                (
                    "SELECT image_sha256 AS ej_sha256, status AS ej_status, "
                    "attempts AS ej_attempts, winning_provider AS ej_winning_provider, "
                    "decision_reason AS ej_decision_reason, last_error AS ej_last_error "
                    "FROM enrichment_jobs WHERE receipt_id = ?"
                ),
                (rid,),
            ).fetchone()
        )
        return _row_to_receipt_out(
            row,
            item_rows,
            chunk_rows,
            duplicate=duplicate,
            backlog_row=backlog_row,
            enrichment_row=enrichment_row,
            address_approved=self._is_address_approved(conn, row["address"]),
        )

    def _insert_children(
        self,
        conn: sqlite3.Connection,
        receipt_id: int,
        items: Sequence[LineItem],
        chunks: Sequence[ChunkRecord],
    ) -> None:
        conn.executemany(
            (
                "INSERT INTO line_items ("
                "receipt_id, position, name, ocr_name, name_manually_edited, price, "
                "ocr_price, price_manually_edited, "
                "quantity, unit, raw_line, chunk_index, variant_id, canonical_name, "
                "item_type, normalization_status, "
                "parent_category, subcategory, restaurant_scope_key, manually_added, "
                "list_price, discount"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, "
                "?, ?)"
            ),
            [
                (
                    receipt_id,
                    idx,
                    it.name,
                    it.ocr_name if it.ocr_name or it.manually_added else it.name,
                    1 if it.name_manually_edited else 0,
                    it.price,
                    it.ocr_price
                    if it.ocr_price is not None or it.manually_added
                    else it.price,
                    1 if it.price_manually_edited else 0,
                    it.quantity,
                    it.unit,
                    it.raw_line,
                    it.chunk_index,
                    it.variant_id,
                    it.canonical_name,
                    it.item_type,
                    it.normalization_status,
                    it.parent_category,
                    it.subcategory,
                    it.restaurant_scope_key,
                    1 if it.manually_added else 0,
                    it.list_price,
                    it.discount,
                )
                for idx, it in enumerate(items)
            ],
        )
        conn.executemany(
            (
                "INSERT INTO receipt_chunks (receipt_id, chunk_index, y_start, y_end, "
                "status, error, raw_text, item_count, extracted_total) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"
            ),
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
            row = conn.execute(
                "SELECT * FROM receipts WHERE image_sha256 = ?", (sha256,)
            ).fetchone()
            return self._build_receipt_out(conn, row, duplicate=True) if row else None

    def get(self, receipt_id: int) -> ReceiptOut | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM receipts WHERE id = ?", (receipt_id,)
            ).fetchone()
            return self._build_receipt_out(conn, row) if row else None

    def list_receipts(self, limit: int = 100) -> list[ReceiptOut]:
        with self._connect() as conn:
            rows = conn.execute(
                (
                    "SELECT r.*, ej.image_sha256 AS ej_sha256, ej.status AS ej_status, "
                    "ej.attempts AS ej_attempts, "
                    "ej.winning_provider AS ej_winning_provider, "
                    "ej.decision_reason AS ej_decision_reason, "
                    "ej.last_error AS ej_last_error "
                    "FROM receipts r "
                    "LEFT JOIN enrichment_jobs ej ON ej.receipt_id = r.id "
                    "ORDER BY r.id DESC LIMIT ?"
                ),
                (limit,),
            ).fetchall()
            if not rows:
                return []
            ids = [int(r["id"]) for r in rows]
            placeholders = ",".join("?" for _ in ids)
            item_rows = conn.execute(
                (
                    f"SELECT * FROM line_items WHERE receipt_id IN "
                    f"({placeholders}) ORDER BY receipt_id, position ASC"
                ),
                ids,
            ).fetchall()
            chunk_rows = conn.execute(
                (
                    "SELECT receipt_id, chunk_index, y_start, y_end, status, "
                    "error, raw_text, item_count, extracted_total "
                    f"FROM receipt_chunks WHERE receipt_id IN ({placeholders}) "
                    "ORDER BY receipt_id, chunk_index ASC"
                ),
                ids,
            ).fetchall()
            items_by_id: dict[int, list[sqlite3.Row]] = {rid: [] for rid in ids}
            for ir in item_rows:
                items_by_id[int(ir["receipt_id"])].append(ir)
            chunks_by_id: dict[int, list[sqlite3.Row]] = {rid: [] for rid in ids}
            for cr in chunk_rows:
                chunks_by_id[int(cr["receipt_id"])].append(cr)
            return [
                _row_to_receipt_out(
                    r, items_by_id[int(r["id"])], chunks_by_id[int(r["id"])]
                )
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
        preview_path: str | None = None,
    ) -> ReceiptOut:
        now = _utc_now()
        chunks_total, chunks_succeeded, chunks_failed = summarize_chunk_counts(
            chunks, status
        )

        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO receipts (
                    status, unreadable_reason, image_path, image_size_bytes, image_sha256,
                    mime_type,
                    provider, fallback_from, enrichment_error, merchant, address,
                    receipt_date,
                    subtotal, tax, fees, total, ocr_total, card_last4, raw_text,
                    chunks_total, chunks_succeeded, chunks_failed, created_at, updated_at,
                    currency, preview_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?)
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
                    extraction.total,
                    extraction.card_last4,
                    extraction.raw_text,
                    chunks_total,
                    chunks_succeeded,
                    chunks_failed,
                    now,
                    now,
                    _extraction_currency(extraction),
                    preview_path,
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
        ocr_total: float | None = None,
        preview_path: str | None = None,
    ) -> ReceiptOut | None:
        now = _utc_now()
        chunks_total, chunks_succeeded, chunks_failed = summarize_chunk_counts(
            chunks, status
        )
        effective_ocr_total = ocr_total if ocr_total is not None else extraction.total

        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id FROM receipts WHERE id = ?", (receipt_id,)
            ).fetchone()
            if not existing:
                return None
            conn.execute(
                """
                UPDATE receipts SET
                    status = ?, unreadable_reason = ?, image_path = ?, image_size_bytes =
                    ?,
                    image_sha256 = ?, mime_type = ?, provider = ?, fallback_from = ?,
                    enrichment_error = ?, merchant = ?, address = ?, receipt_date = ?,
                    subtotal = ?, tax = ?, fees = ?, total = ?, ocr_total = ?, card_last4
                    = ?, raw_text = ?,
                    chunks_total = ?, chunks_succeeded = ?, chunks_failed = ?,
                    dup_check_status = 'checked_clear', dup_of_receipt_id = NULL,
                    dup_skip_reason = NULL,
                    preview_path = ?, updated_at = ?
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
                    effective_ocr_total,
                    extraction.card_last4,
                    extraction.raw_text,
                    chunks_total,
                    chunks_succeeded,
                    chunks_failed,
                    preview_path,
                    now,
                    receipt_id,
                ),
            )
            conn.execute("DELETE FROM line_items WHERE receipt_id = ?", (receipt_id,))
            conn.execute("DELETE FROM receipt_chunks WHERE receipt_id = ?", (receipt_id,))
            conn.execute(
                "DELETE FROM enrichment_jobs WHERE receipt_id = ? AND image_sha256 != ?",
                (receipt_id, image_sha256),
            )
            self._insert_children(conn, receipt_id, extraction.line_items, chunks)
            row = conn.execute(
                "SELECT * FROM receipts WHERE id = ?", (receipt_id,)
            ).fetchone()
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
        expected_receipt: ReceiptOut | None = None,
        expected_attempt: str | None = None,
        ocr_total: float | None = None,
    ) -> ReceiptOut | None:
        now = _utc_now()
        chunks_total, chunks_succeeded, chunks_failed = summarize_chunk_counts(
            chunks, status
        )
        effective_ocr_total = ocr_total if ocr_total is not None else extraction.total

        # A write lock must cover the comparison and the replacement of child rows.
        connect = (
            self._write_transaction if expected_receipt is not None else self._connect
        )
        with connect() as conn:
            if expected_receipt is not None:
                row = conn.execute(
                    "SELECT * FROM receipts WHERE id = ?", (receipt_id,)
                ).fetchone()
                if row is None or self._build_receipt_out(conn, row) != expected_receipt:
                    return None
            conditions = ["id = ?"]
            if expected_sha256 is not None:
                conditions.append("image_sha256 = ?")
            if expected_attempt is not None:
                conditions.append(_OWNS_ENRICHMENT_ATTEMPT_SQL)
            where_clause = "WHERE " + " AND ".join(conditions)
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
                effective_ocr_total,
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
            if expected_attempt is not None:
                params = (*params, expected_attempt)
            cur = conn.execute(
                f"""
                UPDATE receipts SET
                    status = ?, unreadable_reason = ?, provider = ?, fallback_from = ?,
                    enrichment_error = ?, merchant = ?, address = ?, receipt_date = ?,
                    subtotal = ?, tax = ?, fees = ?, total = ?, ocr_total = ?, card_last4
                    = ?, raw_text = ?,
                    chunks_total = ?, chunks_succeeded = ?, chunks_failed = ?, updated_at
                    = ?
                {where_clause}
                """,
                params,
            )
            if cur.rowcount == 0:
                return None
            conn.execute("DELETE FROM line_items WHERE receipt_id = ?", (receipt_id,))
            conn.execute("DELETE FROM receipt_chunks WHERE receipt_id = ?", (receipt_id,))
            self._insert_children(conn, receipt_id, extraction.line_items, chunks)
            row = conn.execute(
                "SELECT * FROM receipts WHERE id = ?", (receipt_id,)
            ).fetchone()
            return self._build_receipt_out(conn, row)

    def create_batch(
        self,
        *,
        folder_path: str,
        provider: str | None,
        files: Sequence[tuple[str, str]],
    ) -> BatchOut:
        now = _utc_now()
        initial_status: BatchStatus = "queued" if files else "completed"
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO batch_jobs (folder_path, provider, status, total_files,
                created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (folder_path, provider, initial_status, len(files), now, now),
            )
            batch_id = int(cur.lastrowid)
            conn.executemany(
                """
                INSERT INTO batch_items (batch_id, position, file_path, filename, status,
                attempts, updated_at)
                VALUES (?, ?, ?, ?, 'pending', 0, ?)
                """,
                [(batch_id, idx, fp, fn, now) for idx, (fp, fn) in enumerate(files)],
            )
            row = conn.execute(
                "SELECT * FROM batch_jobs WHERE id = ?", (batch_id,)
            ).fetchone()
            item_rows = conn.execute(
                "SELECT * FROM batch_items WHERE batch_id = ? ORDER BY position ASC",
                (batch_id,),
            ).fetchall()
            return _row_to_batch_out(row, item_rows)

    def get_batch(self, batch_id: int) -> BatchOut | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM batch_jobs WHERE id = ?", (batch_id,)
            ).fetchone()
            if row is None:
                return None
            item_rows = conn.execute(
                "SELECT * FROM batch_items WHERE batch_id = ? ORDER BY position ASC",
                (batch_id,),
            ).fetchall()
            return _row_to_batch_out(row, item_rows)

    def list_batches(self, limit: int = 50) -> list[BatchOut]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM batch_jobs ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            if not rows:
                return []
            ids = [int(r["id"]) for r in rows]
            placeholders = ",".join("?" for _ in ids)
            item_rows = conn.execute(
                (
                    f"SELECT * FROM batch_items WHERE batch_id IN "
                    f"({placeholders}) ORDER BY batch_id, position ASC"
                ),
                ids,
            ).fetchall()
            items_by_batch: dict[int, list[sqlite3.Row]] = {bid: [] for bid in ids}
            for ir in item_rows:
                items_by_batch[int(ir["batch_id"])].append(ir)
            return [_row_to_batch_out(r, items_by_batch[int(r["id"])]) for r in rows]

    def reset_interrupted_batch_items(self) -> list[int]:
        """Reset 'processing' items to 'pending' and return batch IDs with work."""
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                (
                    "UPDATE batch_items SET status = 'pending', updated_at = ? WHERE "
                    "status = 'processing'"
                ),
                (now,),
            )
            rows = conn.execute(
                (
                    "SELECT DISTINCT batch_id FROM batch_items WHERE status = "
                    "'pending' ORDER BY batch_id ASC"
                )
            ).fetchall()
            batch_ids = [int(r["batch_id"]) for r in rows]
            for bid in batch_ids:
                conn.execute(
                    (
                        "UPDATE batch_jobs SET status = 'queued', updated_at = ? WHERE "
                        "id = ?"
                    ),
                    (now, bid),
                )
            dangling = conn.execute(
                """
                SELECT id FROM batch_jobs
                WHERE status IN ('queued', 'running')
                  AND id NOT IN (SELECT DISTINCT batch_id FROM batch_items WHERE status IN
                  ('pending', 'processing'))
                """
            ).fetchall()
            for r in dangling:
                self._finalize_batch_status_conn(conn, int(r["id"]), now)
            return batch_ids

    def mark_batch_resumed(self, batch_id: int) -> BatchOut | None:
        now = _utc_now()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM batch_jobs WHERE id = ?", (batch_id,)
            ).fetchone()
            if row is None:
                return None
            conn.execute(
                (
                    "UPDATE batch_items SET status = 'pending', updated_at = ? WHERE "
                    "batch_id = ? AND status = 'processing'"
                ),
                (now, batch_id),
            )
            pending_count = conn.execute(
                (
                    "SELECT COUNT(*) FROM batch_items WHERE batch_id = ? AND status = "
                    "'pending'"
                ),
                (batch_id,),
            ).fetchone()[0]
            if pending_count > 0:
                conn.execute(
                    (
                        "UPDATE batch_jobs SET status = 'queued', updated_at = ? WHERE "
                        "id = ?"
                    ),
                    (now, batch_id),
                )
            elif row["status"] in {"queued", "running"}:
                self._finalize_batch_status_conn(conn, batch_id, now)
            row = conn.execute(
                "SELECT * FROM batch_jobs WHERE id = ?", (batch_id,)
            ).fetchone()
            item_rows = conn.execute(
                "SELECT * FROM batch_items WHERE batch_id = ? ORDER BY position ASC",
                (batch_id,),
            ).fetchall()
            return _row_to_batch_out(row, item_rows)

    def claim_next_pending_batch_item(self, batch_id: int) -> BatchItemOut | None:
        now = _utc_now()
        with self._connect() as conn:
            row = conn.execute(
                (
                    "SELECT * FROM batch_items WHERE batch_id = ? AND status = "
                    "'pending' ORDER BY position ASC LIMIT 1"
                ),
                (batch_id,),
            ).fetchone()
            if row is None:
                return None
            item_id = int(row["id"])
            cur = conn.execute(
                (
                    "UPDATE batch_items SET status = 'processing', updated_at = ? "
                    "WHERE id = ? AND status = 'pending'"
                ),
                (now, item_id),
            )
            if cur.rowcount == 0:
                return None
            conn.execute(
                "UPDATE batch_jobs SET status = 'running', updated_at = ? WHERE id = ?",
                (now, batch_id),
            )
            updated = conn.execute(
                "SELECT * FROM batch_items WHERE id = ?", (item_id,)
            ).fetchone()
            return _row_to_batch_item(updated)

    def requeue_batch_item(
        self, item_id: int, *, attempts: int, reason: str | None = None
    ) -> None:
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                (
                    "UPDATE batch_items SET status = 'pending', attempts = ?, reason = "
                    "?, updated_at = ? WHERE id = ?"
                ),
                (attempts, reason, now, item_id),
            )

    def update_batch_item(
        self,
        item_id: int,
        *,
        status: BatchItemStatus,
        attempts: int,
        receipt_id: int | None = None,
        reason: str | None = None,
    ) -> None:
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE batch_items
                SET status = ?, attempts = ?, receipt_id = ?, reason = ?, updated_at = ?
                WHERE id = ?
                """,
                (status, attempts, receipt_id, reason, now, item_id),
            )

    def _finalize_batch_status_conn(
        self, conn: sqlite3.Connection, batch_id: int, now: str
    ) -> BatchStatus:
        item_rows = conn.execute(
            "SELECT status FROM batch_items WHERE batch_id = ?",
            (batch_id,),
        ).fetchall()
        counts = _summarize_batch_counts(item_rows)
        if counts.pending > 0:
            status: BatchStatus = "running"
        elif counts.failed > 0 and counts.succeeded == 0 and counts.duplicates == 0:
            status = "failed"
        elif counts.failed > 0 or counts.unreadable > 0:
            status = "completed_with_errors"
        else:
            status = "completed"
        conn.execute(
            "UPDATE batch_jobs SET status = ?, updated_at = ? WHERE id = ?",
            (status, now, batch_id),
        )
        return status

    def finalize_batch_status(self, batch_id: int) -> BatchStatus:
        now = _utc_now()
        with self._connect() as conn:
            return self._finalize_batch_status_conn(conn, batch_id, now)

    # --- M3: Semantic Normalization, Canonical Variants & Store Aliases ---

    def seed_default_variants(self, embedder: EmbeddingProvider) -> None:
        now = _utc_now()
        with self._connect() as conn:
            existing_rows = conn.execute(
                (
                    "SELECT LOWER(canonical_name) AS lname, item_type FROM "
                    "canonical_variants WHERE restaurant_scope_key IS NULL"
                )
            ).fetchall()
            existing_keys = {
                (str(r["lname"]), str(r["item_type"])) for r in existing_rows
            }

        missing = [
            spec
            for spec in SEED_VARIANTS
            if (spec.canonical_name.lower(), spec.item_type) not in existing_keys
        ]
        if not missing:
            return

        vecs = embedder.embed([spec.canonical_name for spec in missing])
        with self._connect() as conn:
            for spec, vec in zip(missing, vecs):
                parent, sub = flatten_hierarchy((spec.parent_category, spec.subcategory))
                conn.execute(
                    """
                    INSERT OR IGNORE INTO canonical_variants (
                        canonical_name, item_type, parent_category, subcategory,
                        restaurant_scope_key, size_value, size_unit, embedding_model,
                        embedding_json, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, NULL, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        spec.canonical_name,
                        spec.item_type,
                        parent,
                        sub,
                        spec.size_value,
                        spec.size_unit,
                        embedder.model_name,
                        json.dumps(list(vec)),
                        now,
                        now,
                    ),
                )
                row = conn.execute(
                    """
                    SELECT id FROM canonical_variants
                    WHERE LOWER(canonical_name) = LOWER(?) AND item_type = ? AND
                    restaurant_scope_key IS NULL
                    """,
                    (spec.canonical_name, spec.item_type),
                ).fetchone()
                if row is None:
                    continue
                vid = int(row["id"])
                for alias_raw in spec.aliases:
                    shorthand_norm = normalize_shorthand_key(alias_raw)
                    if not shorthand_norm:
                        continue
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO store_aliases (
                            store_key, shorthand_norm, shorthand_raw, variant_id, source,
                            created_at
                        ) VALUES (?, ?, ?, ?, 'seed', ?)
                        """,
                        ("*", shorthand_norm, alias_raw, vid, now),
                    )

    def list_catalog_variants(self) -> list[CatalogVariant]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM canonical_variants ORDER BY id ASC"
            ).fetchall()
            out: list[CatalogVariant] = []
            for r in rows:
                emb_raw = r["embedding_json"]
                emb = tuple(float(x) for x in json.loads(emb_raw)) if emb_raw else ()
                out.append(
                    CatalogVariant(
                        id=int(r["id"]),
                        canonical_name=r["canonical_name"],
                        item_type=r["item_type"],
                        parent_category=r["parent_category"],
                        subcategory=r["subcategory"],
                        restaurant_scope_key=r["restaurant_scope_key"],
                        size_value=r["size_value"],
                        size_unit=r["size_unit"],
                        embedding=emb,
                    )
                )
            return out

    def list_canonical_variants(
        self,
        *,
        item_type: ItemType | None = None,
        parent_category: str | None = None,
    ) -> list[CanonicalVariantOut]:
        clauses: list[str] = []
        params: list[Any] = []
        if item_type is not None:
            clauses.append("item_type = ?")
            params.append(item_type)
        if parent_category is not None:
            clauses.append("LOWER(parent_category) = LOWER(?)")
            params.append(parent_category)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connect() as conn:
            rows = conn.execute(
                (
                    f"SELECT * FROM canonical_variants {where} ORDER BY "
                    f"parent_category ASC, canonical_name ASC"
                ),
                params,
            ).fetchall()
            return [_row_to_variant_out(r) for r in rows]

    def get_or_create_canonical_variant(
        self,
        *,
        canonical_name: str,
        item_type: ItemType,
        parent_category: str | None,
        subcategory: str | None,
        restaurant_scope_key: str | None,
        size_value: float | None,
        size_unit: str | None,
        embedder: EmbeddingProvider,
    ) -> CanonicalVariantOut:
        clean_name = canonical_name.strip()
        if not clean_name:
            raise ValueError("canonical_name cannot be empty")
        if item_type == "restaurant":
            scope = (restaurant_scope_key or "").strip()
            if not scope:
                raise ValueError(
                    "restaurant_scope_key is required for restaurant variants"
                )
        else:
            scope = None
        if size_value is None and size_unit is None:
            size_value, size_unit = extract_pack_size(clean_name)
        parent, sub = flatten_hierarchy((parent_category, subcategory))
        now = _utc_now()
        with self._connect() as conn:
            existing = conn.execute(
                """
                SELECT * FROM canonical_variants
                WHERE LOWER(canonical_name) = LOWER(?) AND item_type = ? AND
                COALESCE(restaurant_scope_key, '') = COALESCE(?, '')
                """,
                (clean_name, item_type, scope),
            ).fetchone()
            if existing is not None:
                return _row_to_variant_out(existing)

        vec = embedder.embed([clean_name])[0]
        emb_json = json.dumps(list(vec))
        with self._connect() as conn:
            try:
                cur = conn.execute(
                    """
                    INSERT INTO canonical_variants (
                        canonical_name, item_type, parent_category, subcategory,
                        restaurant_scope_key, size_value, size_unit, embedding_model,
                        embedding_json, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        clean_name,
                        item_type,
                        parent,
                        sub,
                        scope,
                        size_value,
                        size_unit,
                        embedder.model_name,
                        emb_json,
                        now,
                        now,
                    ),
                )
                row = conn.execute(
                    "SELECT * FROM canonical_variants WHERE id = ?",
                    (int(cur.lastrowid),),
                ).fetchone()
                return _row_to_variant_out(row)
            except sqlite3.IntegrityError:
                existing = conn.execute(
                    """
                    SELECT * FROM canonical_variants
                    WHERE LOWER(canonical_name) = LOWER(?) AND item_type = ? AND
                    COALESCE(restaurant_scope_key, '') = COALESCE(?, '')
                    """,
                    (clean_name, item_type, scope),
                ).fetchone()
                if existing is None:
                    raise
                return _row_to_variant_out(existing)

    def list_parent_hierarchies(
        self, *, item_type: ItemType | None = None
    ) -> list[ParentHierarchyOut]:
        variants = self.list_canonical_variants(item_type=item_type)
        grouped: dict[tuple[str, ItemType], list[CanonicalVariantOut]] = {}
        for v in variants:
            parent = v.parent_category or "Uncategorized"
            grouped.setdefault((parent, v.item_type), []).append(v)
        out: list[ParentHierarchyOut] = []
        for (parent, itype), group in sorted(
            grouped.items(), key=lambda kv: (kv[0][0].lower(), kv[0][1])
        ):
            subs = sorted({v.subcategory for v in group if v.subcategory})
            out.append(
                ParentHierarchyOut(
                    parent_category=parent,
                    item_type=itype,
                    subcategories=subs,
                    variants=group,
                )
            )
        return out

    def get_store_alias_map(self, store_key: str) -> dict[tuple[str, str], int]:
        with self._connect() as conn:
            rows = conn.execute(
                (
                    "SELECT store_key, shorthand_norm, variant_id FROM store_aliases "
                    "WHERE store_key IN (?, '*')"
                ),
                (store_key,),
            ).fetchall()
            # Store-specific alias takes precedence over global '*' seed alias
            mapping: dict[tuple[str, str], int] = {}
            for r in rows:
                if r["store_key"] == "*":
                    mapping[(store_key, r["shorthand_norm"])] = int(r["variant_id"])
            for r in rows:
                if r["store_key"] != "*":
                    mapping[(r["store_key"], r["shorthand_norm"])] = int(r["variant_id"])
            return mapping

    def list_store_aliases(self) -> list[StoreAliasOut]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT a.*, v.canonical_name, v.item_type, v.parent_category,
                v.subcategory, v.restaurant_scope_key
                FROM store_aliases a
                JOIN canonical_variants v ON v.id = a.variant_id
                ORDER BY a.id DESC
                """
            ).fetchall()
            return [_row_to_store_alias_out(r) for r in rows]

    def upsert_store_alias(
        self,
        *,
        store_key: str,
        shorthand_raw: str,
        variant_id: int,
        source: str = "manual",
        item_type: ItemType = "other",
    ) -> StoreAliasOut:
        norm_store_key = normalize_store_key(store_key, item_type=item_type)
        shorthand_norm = normalize_shorthand_key(shorthand_raw)
        if not shorthand_norm:
            raise ValueError("shorthand_raw must contain searchable text")
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO store_aliases (store_key, shorthand_norm, shorthand_raw,
                variant_id, source, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(store_key, shorthand_norm)
                DO UPDATE SET shorthand_raw = excluded.shorthand_raw, variant_id =
                excluded.variant_id, source = excluded.source
                """,
                (
                    norm_store_key,
                    shorthand_norm,
                    shorthand_raw.strip(),
                    variant_id,
                    source,
                    now,
                ),
            )
            row = conn.execute(
                """
                SELECT a.*, v.canonical_name, v.item_type, v.parent_category,
                v.subcategory, v.restaurant_scope_key
                FROM store_aliases a
                JOIN canonical_variants v ON v.id = a.variant_id
                WHERE a.store_key = ? AND a.shorthand_norm = ?
                """,
                (norm_store_key, shorthand_norm),
            ).fetchone()
            return _row_to_store_alias_out(row)

    def delete_store_alias(self, alias_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM store_aliases WHERE id = ?", (alias_id,))
            return cur.rowcount > 0

    def apply_receipt_normalization(
        self,
        receipt_id: int,
        *,
        store_type: ItemType,
        normalization_failed: bool,
        normalization_error: str | None,
        item_updates: Sequence[tuple[int, NormalizedItemResult]],
        expected_receipt: ReceiptOut | None = None,
    ) -> ReceiptOut | None:
        now = _utc_now()
        connect = (
            self._write_transaction if expected_receipt is not None else self._connect
        )
        with connect() as conn:
            row = conn.execute(
                "SELECT * FROM receipts WHERE id = ?", (receipt_id,)
            ).fetchone()
            if row is None or (
                expected_receipt is not None
                and self._build_receipt_out(conn, row) != expected_receipt
            ):
                return None
            conn.execute(
                """
                UPDATE receipts
                SET store_type = ?, normalization_failed = ?, normalization_error = ?,
                updated_at = ?
                WHERE id = ?
                """,
                (
                    store_type,
                    1 if normalization_failed else 0,
                    normalization_error,
                    now,
                    receipt_id,
                ),
            )
            for item_id, res in item_updates:
                conn.execute(
                    """
                    UPDATE line_items
                    SET variant_id = ?, canonical_name = ?, item_type = ?,
                    normalization_status = ?,
                        parent_category = ?, subcategory = ?, restaurant_scope_key = ?
                    WHERE id = ? AND receipt_id = ?
                    """,
                    (
                        res.variant_id,
                        res.canonical_name,
                        res.item_type,
                        res.normalization_status,
                        res.parent_category,
                        res.subcategory,
                        res.restaurant_scope_key,
                        item_id,
                        receipt_id,
                    ),
                )
            updated = conn.execute(
                "SELECT * FROM receipts WHERE id = ?", (receipt_id,)
            ).fetchone()
            return self._build_receipt_out(conn, updated)

    # --- M4: Data Integrity, Sticky Manual Edits, Backlog & Missing Images ---

    def list_duplicate_candidates(self) -> list[DuplicateCandidate]:
        with self._connect() as conn:
            rows = conn.execute(
                (
                    "SELECT id, address, normalized_address, receipt_date, total FROM "
                    "receipts"
                )
            ).fetchall()
            approved = self._approved_keys(conn)
            return [
                DuplicateCandidate(
                    id=int(r["id"]),
                    address_key=r["normalized_address"]
                    or normalize_address_key(r["address"], approved),
                    date_key=normalize_date_key(r["receipt_date"]),
                    total=r["total"],
                )
                for r in rows
            ]

    def apply_receipt_integrity(
        self,
        receipt_id: int,
        *,
        ocr_confidence: float | None,
        normalized_address: str | None,
        duplicate_status: DuplicateStatus,
        duplicate_of_receipt_id: int | None,
        duplicate_skip_reason: str | None,
        totals_mismatch: bool,
        totals_mismatch_reason: str | None,
        needs_review: bool,
        review_reason: str | None,
        excluded_from_stats: bool,
        missing_image: bool | None = None,
        ocr_reran: bool = False,
        expected_receipt: ReceiptOut | None = None,
    ) -> ReceiptOut | None:
        now = _utc_now()
        connect = (
            self._write_transaction if expected_receipt is not None else self._connect
        )
        with connect() as conn:
            row = conn.execute(
                "SELECT * FROM receipts WHERE id = ?", (receipt_id,)
            ).fetchone()
            if row is None or (
                expected_receipt is not None
                and self._build_receipt_out(conn, row) != expected_receipt
            ):
                return None
            # Preserve explicit user resolution of a suspected duplicate
            current_dup_status = _DUP_STATUS_MAP.get(
                str(row["dup_check_status"] or ""), "checked_clear"
            )
            if (
                current_dup_status == "resolved_not_duplicate"
                and duplicate_status == "suspected_duplicate"
            ):
                duplicate_status = "resolved_not_duplicate"
                duplicate_of_receipt_id = None

            backlog_row = conn.execute(
                "SELECT review_status, reason FROM receipt_backlog WHERE receipt_id = ?",
                (receipt_id,),
            ).fetchone()
            existing_backlog_status = (
                str(backlog_row["review_status"]) if backlog_row else None
            )

            if existing_backlog_status == "rejected":
                needs_review = True
                excluded_from_stats = True
                review_reason = review_reason or str(backlog_row["reason"] or "rejected")
            elif not ocr_reran and existing_backlog_status in {"confirmed", "amended"}:
                needs_review = False
                review_reason = None
                excluded_from_stats = False

            miss_val = (
                (1 if missing_image else 0)
                if missing_image is not None
                else int(row["missing_image"] or 0)
            )
            conn.execute(
                """
                UPDATE receipts SET
                    ocr_confidence = ?,
                    normalized_address = ?,
                    dup_check_status = ?,
                    dup_of_receipt_id = ?,
                    dup_skip_reason = ?,
                    totals_mismatch = ?,
                    totals_mismatch_reason = ?,
                    needs_review = ?,
                    review_reason = ?,
                    excluded_from_stats = ?,
                    missing_image = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    ocr_confidence,
                    normalized_address,
                    duplicate_status,
                    duplicate_of_receipt_id,
                    duplicate_skip_reason,
                    1 if totals_mismatch else 0,
                    totals_mismatch_reason,
                    1 if needs_review else 0,
                    review_reason,
                    1 if excluded_from_stats else 0,
                    miss_val,
                    now,
                    receipt_id,
                ),
            )
            if existing_backlog_status == "rejected":
                if review_reason:
                    conn.execute(
                        "UPDATE receipt_backlog SET reason = ? WHERE receipt_id = ?",
                        (review_reason, receipt_id),
                    )
            elif needs_review and review_reason:
                conn.execute(
                    """
                    INSERT INTO receipt_backlog (receipt_id, reason, review_status,
                    added_at)
                    VALUES (?, ?, 'pending', ?)
                    ON CONFLICT(receipt_id) DO UPDATE SET
                        reason = excluded.reason,
                        review_status = 'pending',
                        reviewed_at = NULL
                    """,
                    (receipt_id, review_reason, now),
                )
            else:
                conn.execute(
                    (
                        "UPDATE receipt_backlog SET review_status = 'confirmed', "
                        "reviewed_at = ? WHERE receipt_id = ? AND review_status = "
                        "'pending'"
                    ),
                    (now, receipt_id),
                )
            updated = conn.execute(
                "SELECT * FROM receipts WHERE id = ?", (receipt_id,)
            ).fetchone()
            return self._build_receipt_out(conn, updated)

    def get_manual_overrides(
        self, receipt_id: int
    ) -> tuple[dict[str, Any], list[LineItem]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT manual_overrides_json FROM receipts WHERE id = ?",
                (receipt_id,),
            ).fetchone()
            if row is None:
                return {}, []
            raw_json = row["manual_overrides_json"]
            fields = json.loads(raw_json) if raw_json else {}
            item_rows = conn.execute(
                "SELECT * FROM line_items WHERE receipt_id = ? ORDER BY position ASC",
                (receipt_id,),
            ).fetchall()
            items = [
                LineItem(
                    id=int(r["id"]),
                    position=int(r["position"] or 0),
                    name=r["name"],
                    ocr_name=r["ocr_name"],
                    name_manually_edited=bool(r["name_manually_edited"]),
                    price=r["price"],
                    list_price=r["list_price"],
                    discount=r["discount"],
                    ocr_price=r["ocr_price"],
                    price_manually_edited=bool(r["price_manually_edited"]),
                    manually_added=bool(r["manually_added"]),
                    quantity=r["quantity"],
                    unit=r["unit"],
                    raw_line=r["raw_line"],
                    chunk_index=r["chunk_index"],
                    variant_id=int(r["variant_id"])
                    if r["variant_id"] is not None
                    else None,
                    canonical_name=r["canonical_name"],
                    item_type=r["item_type"] or "other",
                    normalization_status=r["normalization_status"] or "pending",
                    parent_category=r["parent_category"],
                    subcategory=r["subcategory"],
                    restaurant_scope_key=r["restaurant_scope_key"],
                )
                for r in item_rows
            ]
            return fields, items

    def fold_nested_items(self) -> list[int]:
        """Fold stored "Final Price" rows into the item above them. Idempotent."""
        from rana.nested import FINAL_NAMES, collapse_nested_items

        marks = ",".join("?" for _ in FINAL_NAMES)
        changed: list[int] = []
        with self._write_transaction() as conn:
            rows = conn.execute(
                "SELECT DISTINCT r.* FROM receipts r JOIN line_items li "
                f"ON li.receipt_id = r.id WHERE LOWER(TRIM(li.name)) IN ({marks})",
                tuple(FINAL_NAMES),
            ).fetchall()
            for row in rows:
                receipt = self._build_receipt_out(conn, row)
                folded = collapse_nested_items(receipt.line_items, receipt.raw_text)
                if len(folded) == len(receipt.line_items):
                    continue
                keep = {it.id for it in folded}
                for old in receipt.line_items:
                    if old.id not in keep:
                        conn.execute("DELETE FROM line_items WHERE id = ?", (old.id,))
                for pos, it in enumerate(folded):
                    conn.execute(
                        "UPDATE line_items SET position = ?, price = ?, ocr_price = ?, "
                        "list_price = ?, discount = ? WHERE id = ?",
                        (pos, it.price, it.ocr_price, it.list_price, it.discount, it.id),
                    )
                changed.append(receipt.id)
        return changed

    @staticmethod
    def _approved_keys(conn: sqlite3.Connection) -> frozenset[str]:
        return frozenset(
            r[0] for r in conn.execute("SELECT address_key FROM approved_addresses")
        )

    def approved_address_keys(self) -> frozenset[str]:
        with self._connect() as conn:
            return self._approved_keys(conn)

    @staticmethod
    def _is_address_approved(conn: sqlite3.Connection, address: str | None) -> bool:
        key = lenient_address_key(address)
        if key is None:
            return False
        return (
            conn.execute(
                "SELECT 1 FROM approved_addresses WHERE address_key = ?", (key,)
            ).fetchone()
            is not None
        )

    def approve_address(self, address: str) -> str:
        key = lenient_address_key(address)
        if key is None:
            raise ValueError("Address is empty")
        with self._write_transaction() as conn:
            conn.execute(
                "INSERT INTO approved_addresses (address_key, address_text, approved_at) "
                "VALUES (?, ?, ?) ON CONFLICT(address_key) DO NOTHING",
                (key, address.strip(), _utc_now()),
            )
        return key

    def revoke_address(self, address: str) -> str | None:
        key = lenient_address_key(address)
        if key is None:
            return None
        with self._write_transaction() as conn:
            conn.execute("DELETE FROM approved_addresses WHERE address_key = ?", (key,))
        return key

    def receipt_ids_for_address_key(self, key: str) -> list[int]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, address FROM receipts WHERE address IS NOT NULL"
            ).fetchall()
        return [int(r["id"]) for r in rows if lenient_address_key(r["address"]) == key]

    def fx_currencies(self) -> list[str]:
        from money.currency import Currency

        return list(Currency.__members__)

    def fx_newest_fetch(self) -> datetime | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT MAX(fetched_at) AS t FROM fx_rates WHERE source <> 'seed'"
            ).fetchone()
        return datetime.fromisoformat(row["t"]) if row and row["t"] else None

    def upsert_fx_rates(self, usd_per_unit: Mapping[str, float], *, source: str) -> None:
        now = _utc_now()
        with self._write_transaction() as conn:
            conn.executemany(
                "INSERT INTO fx_rates (currency, usd_per_unit, source, fetched_at) "
                "VALUES (?, ?, ?, ?) ON CONFLICT(currency) DO UPDATE SET "
                "usd_per_unit = excluded.usd_per_unit, source = excluded.source, "
                "fetched_at = excluded.fetched_at",
                [(c, r, source, now) for c, r in usd_per_unit.items()],
            )

    def patch_receipt(
        self,
        receipt_id: int,
        patch: ReceiptPatchIn,
        *,
        embedder: EmbeddingProvider | None = None,
    ) -> ReceiptOut | None:
        del embedder
        existing = self.get(receipt_id)
        if existing is None:
            return None

        store_type = classify_store_type(
            patch.merchant if "merchant" in patch.model_fields_set else existing.merchant,
            existing.raw_text,
        )
        merchant_val = (
            patch.merchant if "merchant" in patch.model_fields_set else existing.merchant
        )
        address_val = (
            patch.address if "address" in patch.model_fields_set else existing.address
        )
        store_key = (
            compute_restaurant_scope_key(merchant_val, address_val)
            if store_type == "restaurant"
            else normalize_store_key(merchant_val or "unknown", item_type=store_type)
        )
        scope_key = store_key if store_type == "restaurant" else None

        now = _utc_now()
        with self._write_transaction() as conn:
            row = conn.execute(
                "SELECT * FROM receipts WHERE id = ?", (receipt_id,)
            ).fetchone()
            if row is None:
                return None
            existing_overrides = (
                json.loads(row["manual_overrides_json"])
                if row["manual_overrides_json"]
                else {}
            )
            header_fields = (
                "merchant",
                "address",
                "receipt_date",
                "subtotal",
                "tax",
                "fees",
                "total",
                "card_last4",
            )
            any_changed = False
            for field in header_fields:
                if field in patch.model_fields_set:
                    new_val = getattr(patch, field)
                    if new_val != row[field]:
                        existing_overrides[field] = new_val
                        any_changed = True

            total_manually_edited = int(row["total_manually_edited"] or 0)
            if "total" in patch.model_fields_set and patch.total != row["total"]:
                total_manually_edited = 1

            is_manual_edit = 1 if (any_changed or int(row["is_manual_edit"] or 0)) else 0
            conn.execute(
                """
                UPDATE receipts SET
                    merchant = ?,
                    address = ?,
                    receipt_date = ?,
                    subtotal = ?,
                    tax = ?,
                    fees = ?,
                    total = ?,
                    card_last4 = ?,
                    total_manually_edited = ?,
                    is_manual_edit = ?,
                    manual_overrides_json = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    existing_overrides.get("merchant", row["merchant"]),
                    existing_overrides.get("address", row["address"]),
                    existing_overrides.get("receipt_date", row["receipt_date"]),
                    existing_overrides.get("subtotal", row["subtotal"]),
                    existing_overrides.get("tax", row["tax"]),
                    existing_overrides.get("fees", row["fees"]),
                    existing_overrides.get("total", row["total"]),
                    existing_overrides.get("card_last4", row["card_last4"]),
                    total_manually_edited,
                    is_manual_edit,
                    json.dumps(existing_overrides),
                    now,
                    receipt_id,
                ),
            )

            if "currency" in patch.model_fields_set:
                conn.execute(
                    "UPDATE receipts SET currency = ? WHERE id = ?",
                    (normalize_currency(patch.currency), receipt_id),
                )

            if patch.line_items:
                for ip in patch.line_items:
                    if ip.added or ip.removed:
                        self._add_or_remove_item(
                            conn, receipt_id, ip, existing_overrides, store_type
                        )
                        conn.execute(
                            "UPDATE receipts SET is_manual_edit = 1, updated_at = ?, "
                            "manual_overrides_json = ? WHERE id = ?",
                            (now, json.dumps(existing_overrides), receipt_id),
                        )
                        continue
                    target = None
                    if ip.id is not None:
                        target = conn.execute(
                            "SELECT * FROM line_items WHERE id = ? AND receipt_id = ?",
                            (ip.id, receipt_id),
                        ).fetchone()
                    elif ip.position is not None:
                        target = conn.execute(
                            (
                                "SELECT * FROM line_items WHERE receipt_id = ? AND "
                                "position = ?"
                            ),
                            (receipt_id, ip.position),
                        ).fetchone()
                    if target is None:
                        if ip.id is not None:
                            raise ReceiptEditConflictError(
                                "Receipt items changed; reload before saving edits"
                            )
                        continue

                    supplied_name = (
                        ip.name
                        if "name" in ip.model_fields_set and ip.name is not None
                        else target["name"]
                    )
                    name_changed = supplied_name != target["name"]
                    supplied_canon = (
                        ip.canonical_name.strip()
                        if "canonical_name" in ip.model_fields_set
                        and ip.canonical_name
                        and ip.canonical_name.strip()
                        else None
                    )
                    canon_changed = (
                        supplied_canon is not None
                        and supplied_canon != target["canonical_name"]
                    )
                    name_edited = (
                        1
                        if (
                            name_changed
                            or canon_changed
                            or int(target["name_manually_edited"] or 0)
                        )
                        else 0
                    )

                    supplied_price = (
                        ip.price if "price" in ip.model_fields_set else target["price"]
                    )
                    price_changed = (
                        "price" in ip.model_fields_set
                        and supplied_price != target["price"]
                    )
                    price_edited = (
                        1
                        if (price_changed or int(target["price_manually_edited"] or 0))
                        else 0
                    )

                    if not (name_changed or price_changed or canon_changed):
                        continue

                    conn.execute(
                        "UPDATE receipts SET is_manual_edit = 1, updated_at = ? "
                        "WHERE id = ?",
                        (now, receipt_id),
                    )
                    effective_canon = supplied_canon or (
                        supplied_name if name_changed else target["canonical_name"]
                    )
                    raw_for_alias = target["ocr_name"] or target["name"]

                    if supplied_canon is not None or (
                        name_changed and supplied_name != raw_for_alias
                    ):
                        p_cat = (
                            ip.parent_category
                            if "parent_category" in ip.model_fields_set
                            else target["parent_category"]
                        )
                        sub_cat = (
                            ip.subcategory
                            if "subcategory" in ip.model_fields_set
                            else target["subcategory"]
                        )
                        p_cat, sub_cat = flatten_hierarchy(
                            [x for x in (p_cat, sub_cat) if x]
                        )
                        conn.execute(
                            """
                            UPDATE line_items SET
                                name = ?, name_manually_edited = ?,
                                price = ?, price_manually_edited = ?,
                                canonical_name = ?,
                                item_type = ?, normalization_status = 'matched',
                                parent_category = ?, subcategory = ?, restaurant_scope_key
                                = ?
                            WHERE id = ?
                            """,
                            (
                                supplied_name,
                                name_edited,
                                supplied_price,
                                price_edited,
                                effective_canon,
                                store_type,
                                p_cat,
                                sub_cat,
                                scope_key,
                                int(target["id"]),
                            ),
                        )
                        shorthand_norm = normalize_shorthand_key(raw_for_alias)
                        if shorthand_norm and effective_canon:
                            conn.execute(
                                """
                                INSERT INTO manual_alias_edits (
                                    receipt_id, store_key, raw_name, shorthand_norm,
                                    canonical_name, variant_id, item_type, created_at
                                ) VALUES (?, ?, ?, ?, ?, NULL, ?, ?)
                                """,
                                (
                                    receipt_id,
                                    store_key,
                                    raw_for_alias,
                                    shorthand_norm,
                                    effective_canon,
                                    store_type,
                                    now,
                                ),
                            )
                    else:
                        conn.execute(
                            """
                            UPDATE line_items SET
                                name = ?, name_manually_edited = ?,
                                price = ?, price_manually_edited = ?
                            WHERE id = ?
                            """,
                            (
                                supplied_name,
                                name_edited,
                                supplied_price,
                                price_edited,
                                int(target["id"]),
                            ),
                        )

            updated = conn.execute(
                "SELECT * FROM receipts WHERE id = ?", (receipt_id,)
            ).fetchone()
            return self._build_receipt_out(conn, updated)

    def _add_or_remove_item(
        self,
        conn: sqlite3.Connection,
        receipt_id: int,
        patch: LineItemPatchIn,
        overrides: dict[str, Any],
        store_type: str,
    ) -> None:
        """Apply a hand-added or removed row, remembering removals for later scans."""
        removed: list[dict[str, Any]] = overrides.setdefault("removed_items", [])
        if patch.removed:
            row = conn.execute(
                "SELECT * FROM line_items WHERE id = ? AND receipt_id = ?",
                (patch.id, receipt_id),
            ).fetchone()
            if row is None:
                raise ReceiptEditConflictError(
                    "Receipt items changed; reload before saving edits"
                )
            removed.append(
                {
                    "name": row["name"],
                    "ocr_name": row["ocr_name"],
                    "price": row["price"],
                    "ocr_price": row["ocr_price"],
                }
            )
            conn.execute("DELETE FROM line_items WHERE id = ?", (patch.id,))
            return
        name = (patch.name or "").strip()
        removed[:] = [
            r for r in removed if (r["name"], r["price"]) != (name, patch.price)
        ]
        conn.execute(
            "INSERT INTO line_items (receipt_id, position, name, price, item_type, "
            "price_manually_edited, manually_added) SELECT ?, "
            "COALESCE(MAX(position), -1) + 1, ?, ?, ?, 1, 1 FROM line_items "
            "WHERE receipt_id = ?",
            (receipt_id, name, patch.price, store_type, receipt_id),
        )

    def delete_receipt(self, receipt_id: int) -> tuple[str, ...]:
        with self._write_transaction() as conn:
            row = conn.execute(
                "SELECT image_path, preview_path FROM receipts WHERE id = ?",
                (receipt_id,),
            ).fetchone()
            if row is None:
                return ()
            conn.execute(
                (
                    "UPDATE receipts SET dup_of_receipt_id = NULL WHERE "
                    "dup_of_receipt_id = ?"
                ),
                (receipt_id,),
            )
            conn.execute("DELETE FROM receipts WHERE id = ?", (receipt_id,))
            return tuple(path for path in row if path is not None)

    def has_media_reference(self, path: str) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM receipts WHERE image_path = ? OR preview_path = ? LIMIT 1",
                (path, path),
            ).fetchone()
            return row is not None

    def resolve_duplicate_keep_both(self, receipt_id: int) -> ReceiptOut | None:
        now = _utc_now()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM receipts WHERE id = ?", (receipt_id,)
            ).fetchone()
            if row is None:
                return None
            conn.execute(
                """
                UPDATE receipts SET
                    dup_check_status = 'resolved_not_duplicate',
                    dup_of_receipt_id = NULL,
                    dup_skip_reason = NULL,
                    updated_at = ?
                WHERE id = ?
                """,
                (now, receipt_id),
            )
            updated = conn.execute(
                "SELECT * FROM receipts WHERE id = ?", (receipt_id,)
            ).fetchone()
            return self._build_receipt_out(conn, updated)

    def list_backlog(
        self,
        *,
        reason: str | None = None,
        review_status: str | None = None,
    ) -> BacklogOut:
        with self._connect() as conn:
            all_rows = conn.execute(
                """
                SELECT r.*, b.review_status AS b_review_status, b.added_at AS b_added_at
                FROM receipts r
                LEFT JOIN receipt_backlog b ON b.receipt_id = r.id
                WHERE r.needs_review = 1 OR b.review_status = 'rejected'
                ORDER BY r.id DESC
                """
            ).fetchall()
            counts: dict[str, int] = {}
            filtered_rows: list[sqlite3.Row] = []
            for r in all_rows:
                b_status = str(r["b_review_status"] or "pending")
                r_reason = str(r["review_reason"] or "unknown")
                if b_status == "pending":
                    counts[r_reason] = counts.get(r_reason, 0) + 1
                if reason is not None and r_reason != reason:
                    continue
                if review_status is not None and b_status != review_status:
                    continue
                filtered_rows.append(r)

            items: list[ReceiptOut] = [
                self._build_receipt_out(conn, r) for r in filtered_rows
            ]
            return BacklogOut(items=items, total=len(items), counts_by_reason=counts)

    def approve_backlog_receipt(self, receipt_id: int) -> ReceiptOut | None:
        now = _utc_now()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM receipts WHERE id = ?", (receipt_id,)
            ).fetchone()
            if row is None:
                return None
            new_status = "amended" if int(row["is_manual_edit"] or 0) else "confirmed"
            conn.execute(
                """
                UPDATE receipts SET
                    needs_review = 0,
                    review_reason = NULL,
                    excluded_from_stats = 0,
                    updated_at = ?
                WHERE id = ?
                """,
                (now, receipt_id),
            )
            conn.execute(
                """
                INSERT INTO receipt_backlog (receipt_id, reason, review_status, added_at,
                reviewed_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(receipt_id) DO UPDATE SET
                    review_status = excluded.review_status,
                    reviewed_at = excluded.reviewed_at
                """,
                (receipt_id, str(row["review_reason"] or "manual"), new_status, now, now),
            )
            updated = conn.execute(
                "SELECT * FROM receipts WHERE id = ?", (receipt_id,)
            ).fetchone()
            return self._build_receipt_out(conn, updated)

    def reject_backlog_receipt(self, receipt_id: int) -> ReceiptOut | None:
        now = _utc_now()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM receipts WHERE id = ?", (receipt_id,)
            ).fetchone()
            if row is None:
                return None
            reason = str(row["review_reason"] or "rejected")
            conn.execute(
                """
                UPDATE receipts SET
                    needs_review = 1,
                    review_reason = ?,
                    excluded_from_stats = 1,
                    updated_at = ?
                WHERE id = ?
                """,
                (reason, now, receipt_id),
            )
            conn.execute(
                """
                INSERT INTO receipt_backlog (receipt_id, reason, review_status, added_at,
                reviewed_at)
                VALUES (?, ?, 'rejected', ?, ?)
                ON CONFLICT(receipt_id) DO UPDATE SET
                    review_status = 'rejected',
                    reviewed_at = excluded.reviewed_at
                """,
                (receipt_id, reason, now, now),
            )
            updated = conn.execute(
                "SELECT * FROM receipts WHERE id = ?", (receipt_id,)
            ).fetchone()
            return self._build_receipt_out(conn, updated)

    def reopen_backlog_receipt(self, receipt_id: int) -> ReceiptOut | None:
        now = _utc_now()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM receipts WHERE id = ?", (receipt_id,)
            ).fetchone()
            if row is None:
                return None
            reason = str(row["review_reason"] or "low_confidence")
            conn.execute(
                """
                UPDATE receipts SET
                    needs_review = 1,
                    review_reason = ?,
                    excluded_from_stats = 1,
                    updated_at = ?
                WHERE id = ?
                """,
                (reason, now, receipt_id),
            )
            conn.execute(
                """
                INSERT INTO receipt_backlog (receipt_id, reason, review_status, added_at,
                reviewed_at)
                VALUES (?, ?, 'pending', ?, NULL)
                ON CONFLICT(receipt_id) DO UPDATE SET
                    review_status = 'pending',
                    reviewed_at = NULL
                """,
                (receipt_id, reason, now),
            )
            updated = conn.execute(
                "SELECT * FROM receipts WHERE id = ?", (receipt_id,)
            ).fetchone()
            return self._build_receipt_out(conn, updated)

    def flag_missing_image(
        self,
        receipt_id: int,
        missing: bool = True,
        *,
        expected_attempt: str | None = None,
    ) -> ReceiptOut | None:
        now = _utc_now()
        where = "id = ?"
        params: tuple[Any, ...] = (int(missing), now, receipt_id)
        if expected_attempt is not None:
            where += " AND " + _OWNS_ENRICHMENT_ATTEMPT_SQL
            params = (*params, expected_attempt)
        with self._connect() as conn:
            cur = conn.execute(
                f"UPDATE receipts SET missing_image = ?, updated_at = ? WHERE {where}",
                params,
            )
            if cur.rowcount == 0:
                return None
            updated = conn.execute(
                "SELECT * FROM receipts WHERE id = ?", (receipt_id,)
            ).fetchone()
            return self._build_receipt_out(conn, updated)

    def list_all_receipt_image_paths(self) -> list[tuple[int, str, bool]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, image_path, missing_image FROM receipts ORDER BY id ASC"
            ).fetchall()
            return [
                (int(r["id"]), str(r["image_path"]), bool(r["missing_image"]))
                for r in rows
            ]

    def refresh_suggested_aliases(self) -> list[SuggestedAliasOut]:
        now = _utc_now()
        with self._connect() as conn:
            edit_rows = conn.execute(
                "SELECT * FROM manual_alias_edits ORDER BY id ASC"
            ).fetchall()
            alias_rows = conn.execute(
                "SELECT store_key, shorthand_norm FROM store_aliases"
            ).fetchall()
            dismissed_rows = conn.execute(
                (
                    "SELECT store_key, shorthand_norm FROM suggested_aliases WHERE "
                    "status IN ('dismissed', 'declined', 'promoted')"
                )
            ).fetchall()

            events = [
                AliasEditEvent(
                    receipt_id=int(r["receipt_id"]),
                    store_key=str(r["store_key"]),
                    raw_name=str(r["raw_name"]),
                    shorthand_norm=str(r["shorthand_norm"]),
                    canonical_name=str(r["canonical_name"]),
                    variant_id=int(r["variant_id"])
                    if r["variant_id"] is not None
                    else None,
                    item_type=r["item_type"] or "other",
                )
                for r in edit_rows
            ]
            existing_aliases = frozenset(
                (str(r["store_key"]), str(r["shorthand_norm"])) for r in alias_rows
            )
            dismissed = frozenset(
                (str(r["store_key"]), str(r["shorthand_norm"])) for r in dismissed_rows
            )

            candidates = find_alias_promotion_candidate(
                events,
                existing_aliases=existing_aliases,
                dismissed=dismissed,
                threshold=3,
            )
            active_keys = {
                (cand.store_key, cand.shorthand_norm, cand.canonical_name)
                for cand in candidates
            }
            pending_rows = conn.execute(
                (
                    "SELECT id, store_key, shorthand_norm, suggested_name FROM "
                    "suggested_aliases WHERE status = 'pending'"
                )
            ).fetchall()
            stale_ids = [
                int(r["id"])
                for r in pending_rows
                if (
                    str(r["store_key"] or "*"),
                    str(r["shorthand_norm"]),
                    str(r["suggested_name"]),
                )
                not in active_keys
            ]
            if stale_ids:
                placeholders = ",".join("?" for _ in stale_ids)
                conn.execute(
                    f"DELETE FROM suggested_aliases WHERE id IN ({placeholders})",
                    tuple(stale_ids),
                )

            for cand in candidates:
                conn.execute(
                    """
                    INSERT INTO suggested_aliases (
                        store_key, shorthand_norm, shorthand_sample, suggested_name,
                        item_type, status, promoted_variant_id, variant_id, receipt_count,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, 'pending', ?, ?, ?, ?, ?)
                    ON CONFLICT(store_key, shorthand_norm, suggested_name) DO UPDATE SET
                        shorthand_sample = excluded.shorthand_sample,
                        variant_id = excluded.variant_id,
                        receipt_count = excluded.receipt_count,
                        updated_at = excluded.updated_at
                    """,
                    (
                        cand.store_key,
                        cand.shorthand_norm,
                        cand.shorthand_sample,
                        cand.canonical_name,
                        cand.item_type,
                        cand.variant_id,
                        cand.variant_id,
                        len(cand.receipt_ids),
                        now,
                        now,
                    ),
                )
            return self._list_suggested_aliases_conn(conn)

    def _list_suggested_aliases_conn(
        self, conn: sqlite3.Connection
    ) -> list[SuggestedAliasOut]:
        rows = conn.execute(
            "SELECT * FROM suggested_aliases WHERE status = 'pending' ORDER BY id DESC"
        ).fetchall()
        return [
            SuggestedAliasOut(
                id=int(r["id"]),
                store_key=str(r["store_key"] or "*"),
                shorthand_norm=str(r["shorthand_norm"]),
                shorthand_sample=str(r["shorthand_sample"]),
                canonical_name=str(r["suggested_name"]),
                item_type=r["item_type"] or "other",
                variant_id=int(r["variant_id"]) if r["variant_id"] is not None else None,
                status="pending",
                receipt_count=int(r["receipt_count"] or 0),
                created_at=str(r["created_at"]),
            )
            for r in rows
        ]

    def list_suggested_aliases(self) -> list[SuggestedAliasOut]:
        return self.refresh_suggested_aliases()

    def promote_suggested_alias(
        self,
        suggestion_id: int,
        *,
        embedder: EmbeddingProvider,
    ) -> StoreAliasOut | None:
        now = _utc_now()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM suggested_aliases WHERE id = ? AND status = 'pending'",
                (suggestion_id,),
            ).fetchone()
            if row is None:
                return None
            store_key = str(row["store_key"] or "*")
            shorthand_sample = str(row["shorthand_sample"])
            suggested_name = str(row["suggested_name"]).strip()
            item_type: ItemType = row["item_type"] or "other"
            variant_id = int(row["variant_id"]) if row["variant_id"] is not None else None
            scope = store_key if item_type == "restaurant" else None

        vec = embedder.embed([suggested_name])[0] if variant_id is None else None
        emb_json = json.dumps(list(vec)) if vec is not None else None
        size_value, size_unit = extract_pack_size(suggested_name)
        norm_store_key = normalize_store_key(store_key, item_type=item_type)
        shorthand_norm = normalize_shorthand_key(shorthand_sample)
        if not shorthand_norm:
            raise ValueError("shorthand_raw must contain searchable text")

        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM suggested_aliases WHERE id = ? AND status = 'pending'",
                (suggestion_id,),
            ).fetchone()
            if row is None:
                return None

            if variant_id is None:
                existing_var = conn.execute(
                    """
                    SELECT id FROM canonical_variants
                    WHERE LOWER(canonical_name) = LOWER(?) AND item_type = ? AND
                    COALESCE(restaurant_scope_key, '') = COALESCE(?, '')
                    """,
                    (suggested_name, item_type, scope),
                ).fetchone()
                if existing_var is not None:
                    variant_id = int(existing_var["id"])
                else:
                    cur = conn.execute(
                        """
                        INSERT INTO canonical_variants (
                            canonical_name, item_type, parent_category, subcategory,
                            restaurant_scope_key, size_value, size_unit, embedding_model,
                            embedding_json, created_at, updated_at
                        ) VALUES (?, ?, NULL, NULL, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            suggested_name,
                            item_type,
                            scope,
                            size_value,
                            size_unit,
                            embedder.model_name,
                            emb_json,
                            now,
                            now,
                        ),
                    )
                    variant_id = int(cur.lastrowid)

            conn.execute(
                """
                INSERT INTO store_aliases (store_key, shorthand_norm, shorthand_raw,
                variant_id, source, created_at)
                VALUES (?, ?, ?, ?, 'promoted', ?)
                ON CONFLICT(store_key, shorthand_norm)
                DO UPDATE SET shorthand_raw = excluded.shorthand_raw, variant_id =
                excluded.variant_id, source = excluded.source
                """,
                (
                    norm_store_key,
                    shorthand_norm,
                    shorthand_sample.strip(),
                    variant_id,
                    now,
                ),
            )
            conn.execute(
                """
                UPDATE suggested_aliases
                SET status = 'promoted', promoted_variant_id = ?, variant_id = ?,
                updated_at = ?
                WHERE id = ? AND status = 'pending'
                """,
                (variant_id, variant_id, now, suggestion_id),
            )
            alias_row = conn.execute(
                """
                SELECT a.*, v.canonical_name, v.item_type, v.parent_category,
                v.subcategory, v.restaurant_scope_key
                FROM store_aliases a
                JOIN canonical_variants v ON v.id = a.variant_id
                WHERE a.store_key = ? AND a.shorthand_norm = ?
                """,
                (norm_store_key, shorthand_norm),
            ).fetchone()
            return _row_to_store_alias_out(alias_row)

    def dismiss_suggested_alias(self, suggestion_id: int) -> bool:
        now = _utc_now()
        with self._connect() as conn:
            cur = conn.execute(
                (
                    "UPDATE suggested_aliases SET status = 'dismissed', updated_at = ? "
                    "WHERE id = ?"
                ),
                (now, suggestion_id),
            )
            return cur.rowcount > 0

    def enqueue_enrichment_job_on_conn(
        self,
        conn: sqlite3.Connection,
        receipt_id: int,
        image_sha256: str,
        *,
        trigger_reason: str,
        providers: Sequence[str],
        force: bool = False,
        now_epoch: float | None = None,
    ) -> bool:
        current = conn.execute(
            """
            SELECT r.image_sha256, r.needs_review, r.missing_image, b.review_status,
                   j.image_sha256 AS job_sha, j.status AS job_status
            FROM receipts r
            LEFT JOIN receipt_backlog b ON b.receipt_id = r.id
            LEFT JOIN enrichment_jobs j ON j.receipt_id = r.id
            WHERE r.id = ?
            """,
            (receipt_id,),
        ).fetchone()
        if current is None or current["image_sha256"] != image_sha256:
            return False
        if force and (
            not current["needs_review"]
            or current["missing_image"]
            or current["review_status"] != "pending"
        ):
            return False
        if current["job_sha"] == image_sha256 and (
            not force or current["job_status"] in ("queued", "running")
        ):
            return False

        now_iso = _utc_now()
        run_at = time.time() if now_epoch is None else now_epoch
        providers_json = json.dumps(list(providers))
        conn.execute(
            """
            INSERT INTO enrichment_jobs (
                receipt_id, image_sha256, status, trigger_reason, providers_json,
                provider_index, attempts, force, next_run_at, lease_expires_at,
                winning_provider, decision_reason, last_error, created_at, updated_at
            ) VALUES (?, ?, 'queued', ?, ?, 0, 0, ?, ?, 0.0, NULL, NULL, NULL, ?, ?)
            ON CONFLICT(receipt_id) DO UPDATE SET
                image_sha256 = excluded.image_sha256,
                status = 'queued',
                trigger_reason = excluded.trigger_reason,
                providers_json = excluded.providers_json,
                provider_index = 0,
                attempts = 0,
                force = excluded.force,
                next_run_at = excluded.next_run_at,
                lease_expires_at = 0.0,
                attempt_token = NULL,
                winning_provider = NULL,
                decision_reason = NULL,
                last_error = NULL,
                updated_at = excluded.updated_at
            """,
            (
                receipt_id,
                image_sha256,
                trigger_reason,
                providers_json,
                1 if force else 0,
                run_at,
                now_iso,
                now_iso,
            ),
        )
        return True

    def enqueue_enrichment_job(
        self,
        receipt_id: int,
        image_sha256: str,
        *,
        trigger_reason: str,
        providers: Sequence[str],
        force: bool = False,
        now_epoch: float | None = None,
    ) -> bool:
        with self._write_transaction() as conn:
            return self.enqueue_enrichment_job_on_conn(
                conn,
                receipt_id,
                image_sha256,
                trigger_reason=trigger_reason,
                providers=providers,
                force=force,
                now_epoch=now_epoch,
            )

    def reset_interrupted_enrichment_jobs(self) -> int:
        now_iso = _utc_now()
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE enrichment_jobs
                SET status = 'queued', lease_expires_at = 0.0, attempt_token = NULL,
                    updated_at = ?
                WHERE status = 'running'
                """,
                (now_iso,),
            )
            return cur.rowcount

    def claim_due_enrichment_job(
        self, now_epoch: float, lease_s: float
    ) -> EnrichmentJobState | None:
        now_iso = _utc_now()
        with self._write_transaction() as conn:
            row = conn.execute(
                """
                SELECT * FROM enrichment_jobs
                WHERE (status = 'queued' AND next_run_at <= ?)
                   OR (
                       status = 'running'
                       AND lease_expires_at > 0
                       AND lease_expires_at <= ?
                   )
                ORDER BY next_run_at ASC, receipt_id ASC
                LIMIT 1
                """,
                (now_epoch, now_epoch),
            ).fetchone()
            if row is None:
                return None
            if row["status"] == "running":
                cur = conn.execute(
                    """
                    UPDATE enrichment_jobs
                    SET status = 'running', lease_expires_at = ?, updated_at = ?,
                        attempt_token = lower(hex(randomblob(16)))
                    WHERE receipt_id = ?
                      AND image_sha256 = ?
                      AND status = 'running'
                      AND lease_expires_at = ?
                    """,
                    (
                        now_epoch + lease_s,
                        now_iso,
                        row["receipt_id"],
                        row["image_sha256"],
                        row["lease_expires_at"],
                    ),
                )
            else:
                cur = conn.execute(
                    """
                    UPDATE enrichment_jobs
                    SET status = 'running', lease_expires_at = ?, updated_at = ?,
                        attempt_token = lower(hex(randomblob(16)))
                    WHERE receipt_id = ? AND image_sha256 = ? AND status = ?
                    """,
                    (
                        now_epoch + lease_s,
                        now_iso,
                        row["receipt_id"],
                        row["image_sha256"],
                        row["status"],
                    ),
                )
            if cur.rowcount == 0:
                return None
            updated = conn.execute(
                "SELECT * FROM enrichment_jobs WHERE receipt_id = ?",
                (row["receipt_id"],),
            ).fetchone()
            return _row_to_enrichment_job_state(updated) if updated else None

    def enter_enrichment_attempt(
        self,
        receipt_id: int,
        *,
        expected_sha256: str,
        lease_s: float,
    ) -> EnrichmentJobState | None:
        now_epoch = time.time()
        now_iso = _utc_now()
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE enrichment_jobs
                SET status = 'running', lease_expires_at = ?, updated_at = ?,
                    attempt_token = lower(hex(randomblob(16)))
                WHERE receipt_id = ?
                  AND image_sha256 = ?
                  AND status IN ('queued', 'running')
                """,
                (now_epoch + lease_s, now_iso, receipt_id, expected_sha256),
            )
            if cur.rowcount == 0:
                return None
            row = conn.execute(
                "SELECT * FROM enrichment_jobs WHERE receipt_id = ?",
                (receipt_id,),
            ).fetchone()
            return _row_to_enrichment_job_state(row) if row else None

    def next_enrichment_due_epoch(self) -> float | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT MIN(
                    CASE WHEN status = 'queued' THEN next_run_at ELSE lease_expires_at END
                ) AS next_due
                FROM enrichment_jobs
                WHERE status = 'queued'
                   OR (status = 'running' AND lease_expires_at > 0)
                """
            ).fetchone()
            if row is None or row["next_due"] is None:
                return None
            return float(row["next_due"])

    def update_enrichment_provider_index(
        self, job: EnrichmentJobState, provider_index: int
    ) -> bool:
        now_iso = _utc_now()
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE enrichment_jobs
                SET provider_index = ?, updated_at = ?
                WHERE receipt_id = ? AND image_sha256 = ?
                  AND status = 'running' AND attempt_token = ?
                """,
                (
                    provider_index,
                    now_iso,
                    job.receipt_id,
                    job.image_sha256,
                    job.attempt_token,
                ),
            )
            return cur.rowcount > 0

    def reschedule_enrichment_job(
        self,
        job: EnrichmentJobState,
        *,
        provider_index: int,
        attempts: int,
        next_run_at: float,
        last_error: str,
        winning_provider: str | None = None,
    ) -> bool:
        now_iso = _utc_now()
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE enrichment_jobs
                SET status = 'queued',
                    provider_index = ?,
                    attempts = ?,
                    next_run_at = ?,
                    lease_expires_at = 0.0,
                    attempt_token = NULL,
                    winning_provider = COALESCE(?, winning_provider),
                    last_error = ?,
                    updated_at = ?
                WHERE receipt_id = ? AND image_sha256 = ?
                  AND status = 'running' AND attempt_token = ?
                """,
                (
                    provider_index,
                    attempts,
                    next_run_at,
                    winning_provider,
                    last_error,
                    now_iso,
                    job.receipt_id,
                    job.image_sha256,
                    job.attempt_token,
                ),
            )
            return cur.rowcount > 0

    def finish_enrichment_job(
        self,
        receipt_id: int,
        expected_sha256: str,
        *,
        status: Literal["succeeded", "kept_local", "exhausted"],
        winning_provider: str | None = None,
        decision_reason: str | None = None,
        last_error: str | None = None,
        attempts: int | None = None,
        expected_attempt: str | None = None,
    ) -> bool:
        now_iso = _utc_now()
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE enrichment_jobs
                SET status = ?,
                    lease_expires_at = 0.0,
                    attempt_token = NULL,
                    winning_provider = COALESCE(?, winning_provider),
                    decision_reason = ?,
                    last_error = ?,
                    attempts = COALESCE(?, attempts),
                    updated_at = ?
                WHERE receipt_id = ? AND image_sha256 = ?
                  AND (? IS NULL OR (status = 'running' AND attempt_token = ?))
                """,
                (
                    status,
                    winning_provider,
                    decision_reason,
                    last_error,
                    attempts,
                    now_iso,
                    receipt_id,
                    expected_sha256,
                    expected_attempt,
                    expected_attempt,
                ),
            )
            return cur.rowcount > 0

    def list_recoverable_enrichment_jobs(self) -> list[tuple[int, str, float]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT receipt_id, image_sha256, next_run_at
                FROM enrichment_jobs
                WHERE status IN ('queued', 'running')
                ORDER BY next_run_at ASC, receipt_id ASC
                """
            ).fetchall()
            return [
                (
                    int(r["receipt_id"]),
                    str(r["image_sha256"]),
                    float(r["next_run_at"]),
                )
                for r in rows
            ]


def _row_to_enrichment_job_state(row: Mapping[str, Any]) -> EnrichmentJobState:
    return EnrichmentJobState(
        receipt_id=int(row["receipt_id"]),
        image_sha256=str(row["image_sha256"]),
        status=str(row["status"]),
        trigger_reason=str(row["trigger_reason"]),
        providers=tuple(json.loads(row["providers_json"] or "[]")),
        provider_index=int(row["provider_index"] or 0),
        attempts=int(row["attempts"] or 0),
        force=bool(row["force"]),
        next_run_at=float(row["next_run_at"] or 0.0),
        attempt_token=str(row["attempt_token"]),
        winning_provider=row["winning_provider"],
        decision_reason=row["decision_reason"],
        last_error=row["last_error"],
    )


def _row_to_batch_item(row: Mapping[str, Any]) -> BatchItemOut:
    return BatchItemOut(
        id=int(row["id"]),
        batch_id=int(row["batch_id"]),
        position=int(row["position"]),
        file_path=row["file_path"],
        filename=row["filename"],
        status=row["status"],
        attempts=int(row["attempts"]),
        receipt_id=int(row["receipt_id"]) if row["receipt_id"] is not None else None,
        reason=row["reason"],
        updated_at=row["updated_at"],
    )


def _summarize_batch_counts(item_rows: Sequence[Mapping[str, Any]]) -> BatchCountsOut:
    succeeded = sum(1 for r in item_rows if r["status"] == "completed")
    duplicates = sum(1 for r in item_rows if r["status"] == "duplicate")
    skipped = sum(1 for r in item_rows if r["status"] == "skipped")
    unreadable = sum(1 for r in item_rows if r["status"] == "unreadable")
    failed = sum(1 for r in item_rows if r["status"] == "failed")
    pending = sum(1 for r in item_rows if r["status"] in {"pending", "processing"})
    total = len(item_rows)
    processed = succeeded + duplicates + skipped + unreadable + failed
    return BatchCountsOut(
        total=total,
        processed=processed,
        succeeded=succeeded,
        duplicates=duplicates,
        skipped=skipped,
        unreadable=unreadable,
        failed=failed,
        pending=pending,
    )


def _row_to_batch_out(
    row: Mapping[str, Any], item_rows: Sequence[Mapping[str, Any]]
) -> BatchOut:
    items = [_row_to_batch_item(r) for r in item_rows]
    counts = _summarize_batch_counts(item_rows)
    return BatchOut(
        id=int(row["id"]),
        folder_path=row["folder_path"],
        provider=row["provider"],
        status=row["status"],
        counts=counts,
        items=items,
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _row_to_variant_out(row: Mapping[str, Any]) -> CanonicalVariantOut:
    return CanonicalVariantOut(
        id=int(row["id"]),
        canonical_name=row["canonical_name"],
        item_type=row["item_type"],
        parent_category=row["parent_category"],
        subcategory=row["subcategory"],
        restaurant_scope_key=row["restaurant_scope_key"],
        size_value=row["size_value"],
        size_unit=row["size_unit"],
        embedding_model=row["embedding_model"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _row_to_store_alias_out(row: Mapping[str, Any]) -> StoreAliasOut:
    return StoreAliasOut(
        id=int(row["id"]),
        store_key=row["store_key"],
        shorthand_norm=row["shorthand_norm"],
        shorthand_raw=row["shorthand_raw"],
        variant_id=int(row["variant_id"]),
        canonical_name=row["canonical_name"],
        item_type=row["item_type"],
        parent_category=row["parent_category"],
        subcategory=row["subcategory"],
        restaurant_scope_key=row["restaurant_scope_key"],
        source=row["source"],
        created_at=row["created_at"],
    )
