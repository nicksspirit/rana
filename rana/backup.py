from __future__ import annotations

import hashlib
import io
import json
import sqlite3
import tempfile
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from rana.filestore import FileStore, clean_key
from rana.storage import ReceiptRepository


class BackupValidationError(ValueError):
    """Raised when a backup archive fails structural or SQLite integrity checks."""


@dataclass(frozen=True)
class RestoreResult:
    restored_receipts: int
    restored_files: int
    missing_images_count: int
    missing_image_folder_warning: bool
    warnings: tuple[str, ...]


def _is_unsafe_archive_member(name: str) -> bool:
    if not name or name.startswith("/") or name.startswith("\\"):
        return True
    normalized = name.replace("\\", "/")
    parts = [p for p in normalized.split("/") if p]
    if not parts:
        return True
    if any(part == ".." for part in parts):
        return True
    if ":" in parts[0]:
        return True
    return False


def validate_backup_archive_members(
    names: Sequence[str],
) -> tuple[bool, list[str], str | None]:
    """Validate zip member paths, presence of rana.db, and receipt_images/ folder."""
    warnings: list[str] = []
    if not names:
        return False, warnings, "Backup archive is empty"

    for member in names:
        if _is_unsafe_archive_member(member):
            return False, warnings, f"Unsafe archive member path: {member!r}"

    normalized = [n.replace("\\", "/") for n in names]
    if "rana.db" not in normalized:
        return False, warnings, "Backup archive is missing required rana.db"

    has_image_folder = any(
        n == "receipt_images/" or n.startswith("receipt_images/") for n in normalized
    )
    if not has_image_folder:
        warnings.append(
            "Backup archive does not contain receipt_images/ folder; "
            "receipt records were restored without image files."
        )
    return True, warnings, None


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def create_paired_backup(db_path: Path, file_store: FileStore) -> bytes:
    """Create a paired .zip backup containing a consistent SQLite snapshot and images."""
    if not db_path.exists():
        raise FileNotFoundError(f"Database file not found: {db_path}")

    with tempfile.TemporaryDirectory(prefix="rana-backup-") as tmpdir:
        snap_path = Path(tmpdir) / "rana.db"
        src_conn = sqlite3.connect(str(db_path))
        dst_conn = sqlite3.connect(str(snap_path))
        try:
            src_conn.backup(dst_conn)
        finally:
            dst_conn.close()
            src_conn.close()

        db_bytes = snap_path.read_bytes()

    db_sha256 = _sha256_bytes(db_bytes)
    keys = sorted(file_store.list_keys())
    file_sha256s: dict[str, str] = {}
    image_blobs: dict[str, bytes] = {}
    for key in keys:
        blob = file_store.read_bytes(key)
        image_blobs[key] = blob
        file_sha256s[key] = _sha256_bytes(blob)

    manifest = {
        "format_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "db_sha256": db_sha256,
        "image_count": len(keys),
        "file_sha256s": file_sha256s,
    }

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("rana.db", db_bytes)
        zf.writestr("manifest.json", json.dumps(manifest, indent=2, sort_keys=True))
        zf.writestr("receipt_images/", b"")
        for key, blob in image_blobs.items():
            zf.writestr(f"receipt_images/{key}", blob)
    return buf.getvalue()


def _validate_sqlite_snapshot(snap_path: Path) -> None:
    try:
        conn = sqlite3.connect(str(snap_path))
    except sqlite3.Error as exc:
        raise BackupValidationError(f"Invalid SQLite database: {exc}") from exc
    try:
        row = conn.execute("PRAGMA quick_check").fetchone()
        if not row or str(row[0]).lower() != "ok":
            raise BackupValidationError("SQLite integrity check failed")
        tbl = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='receipts'"
        ).fetchone()
        if tbl is None:
            raise BackupValidationError("Backup database is missing 'receipts' table")
    except sqlite3.Error as exc:
        raise BackupValidationError(f"Corrupt SQLite database: {exc}") from exc
    finally:
        conn.close()


def restore_paired_backup(
    zip_bytes: bytes,
    db_path: Path,
    file_store: FileStore,
    repo: ReceiptRepository,
) -> RestoreResult:
    """Validate and atomically restore SQLite DB and FileStore images from zip."""
    if not zip_bytes:
        raise BackupValidationError("Backup file is empty")

    try:
        zf = zipfile.ZipFile(io.BytesIO(zip_bytes), mode="r")
    except zipfile.BadZipFile as exc:
        raise BackupValidationError("Invalid or corrupt ZIP archive") from exc

    with zf:
        names = zf.namelist()
        valid, warnings, err = validate_backup_archive_members(names)
        if not valid:
            raise BackupValidationError(err or "Invalid backup archive")

        if "manifest.json" in names:
            try:
                json.loads(zf.read("manifest.json").decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise BackupValidationError(f"Invalid manifest.json: {exc}") from exc

        db_bytes = zf.read("rana.db")
        if not db_bytes:
            raise BackupValidationError("Backup rana.db is empty")

        image_entries: list[tuple[str, bytes]] = []
        for member in names:
            norm = member.replace("\\", "/")
            if not norm.startswith("receipt_images/") or norm.endswith("/"):
                continue
            rel = norm[len("receipt_images/") :]
            try:
                key = clean_key(rel)
            except ValueError as exc:
                raise BackupValidationError(f"Invalid image key {rel!r}: {exc}") from exc
            image_entries.append((key, zf.read(member)))

        with tempfile.TemporaryDirectory(prefix="rana-restore-") as tmpdir:
            tmp_db = Path(tmpdir) / "rana.db"
            tmp_db.write_bytes(db_bytes)
            _validate_sqlite_snapshot(tmp_db)

            # Atomic SQLite restore via Connection.backup into live db_path
            db_path.parent.mkdir(parents=True, exist_ok=True)
            src_conn = sqlite3.connect(str(tmp_db))
            dst_conn = sqlite3.connect(str(db_path))
            try:
                src_conn.backup(dst_conn)
            finally:
                dst_conn.close()
                src_conn.close()

    # Restore image files into FileStore
    restored_files = 0
    for key, blob in image_entries:
        file_store.save(key, blob)
        restored_files += 1

    # Ensure schema migrations and verify image presence for all restored receipts
    repo.initialize()
    existing_keys = set(file_store.list_keys())
    refs = repo.list_all_receipt_image_paths()
    missing_images_count = 0
    for rid, image_path, currently_missing in refs:
        is_missing = image_path not in existing_keys
        if is_missing != currently_missing:
            repo.flag_missing_image(rid, missing=is_missing)
        if is_missing:
            missing_images_count += 1

    missing_folder_warning = any("receipt_images/" in w for w in warnings)
    if missing_images_count > 0 and not missing_folder_warning:
        warnings.append(
            f"{missing_images_count} restored receipt(s) are missing their image files."
        )

    return RestoreResult(
        restored_receipts=len(refs),
        restored_files=restored_files,
        missing_images_count=missing_images_count,
        missing_image_folder_warning=missing_folder_warning,
        warnings=tuple(warnings),
    )
