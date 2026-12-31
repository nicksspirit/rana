from __future__ import annotations

import hashlib
import io
import json
import sqlite3
import tempfile
import threading
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from rana.filestore import FileStore, clean_key
from rana.storage import ReceiptRepository

MAX_BACKUP_ENTRIES = 10_000
MAX_MEMBER_BYTES = 100 * 1024 * 1024
MAX_TOTAL_UNCOMPRESSED_BYTES = 512 * 1024 * 1024
MAX_BACKUP_ARCHIVE_BYTES = 512 * 1024 * 1024

_SQLITE_TIMEOUT_S = 30.0
_RESTORE_LOCK = threading.Lock()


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


def _read_zip_member_bounded(
    zf: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    *,
    remaining_budget: int,
) -> bytes:
    """Read a zip member with strict per-member and total uncompressed byte caps."""
    if info.file_size > MAX_MEMBER_BYTES:
        raise BackupValidationError(
            f"Backup member {info.filename!r} exceeds maximum member size "
            f"({MAX_MEMBER_BYTES} bytes)"
        )
    if info.file_size > remaining_budget:
        raise BackupValidationError(
            "Backup archive exceeds maximum total uncompressed size "
            f"({MAX_TOTAL_UNCOMPRESSED_BYTES} bytes)"
        )
    cap = min(MAX_MEMBER_BYTES, remaining_budget)
    with zf.open(info, "r") as stream:
        data = stream.read(cap + 1)
    if len(data) > MAX_MEMBER_BYTES:
        raise BackupValidationError(
            f"Backup member {info.filename!r} exceeds maximum member size "
            f"({MAX_MEMBER_BYTES} bytes)"
        )
    if len(data) > remaining_budget:
        raise BackupValidationError(
            "Backup archive exceeds maximum total uncompressed size "
            f"({MAX_TOTAL_UNCOMPRESSED_BYTES} bytes)"
        )
    return data


def create_paired_backup(db_path: Path, file_store: FileStore) -> bytes:
    """Create a paired .zip backup containing a consistent SQLite snapshot and images."""
    if not db_path.exists():
        raise FileNotFoundError(f"Database file not found: {db_path}")

    with tempfile.TemporaryDirectory(prefix="rana-backup-") as tmpdir:
        snap_path = Path(tmpdir) / "rana.db"
        src_conn = sqlite3.connect(str(db_path), timeout=_SQLITE_TIMEOUT_S)
        dst_conn = sqlite3.connect(str(snap_path), timeout=_SQLITE_TIMEOUT_S)
        try:
            src_conn.backup(dst_conn)
        finally:
            dst_conn.close()
            src_conn.close()

        db_bytes = snap_path.read_bytes()

    if len(db_bytes) > MAX_MEMBER_BYTES:
        raise BackupValidationError(
            f"Database exceeds maximum backup member size ({MAX_MEMBER_BYTES} bytes)"
        )
    total_uncompressed_bytes = len(db_bytes)
    db_sha256 = _sha256_bytes(db_bytes)
    keys = sorted(file_store.list_keys())
    if len(keys) + 3 > MAX_BACKUP_ENTRIES:
        raise BackupValidationError(
            f"Backup exceeds maximum entry count ({MAX_BACKUP_ENTRIES})"
        )
    file_sha256s: dict[str, str] = {}

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("rana.db", db_bytes)
        zf.writestr("receipt_images/", b"")
        for key in keys:
            try:
                blob = file_store.read_bytes(key)
            except FileNotFoundError as exc:
                raise FileNotFoundError(
                    f"Image {key!r} disappeared during backup export; retry the export"
                ) from exc
            if len(blob) > MAX_MEMBER_BYTES:
                raise BackupValidationError(
                    f"Image {key!r} exceeds maximum backup member size ({MAX_MEMBER_BYTES} bytes)"
                )
            if total_uncompressed_bytes + len(blob) > MAX_TOTAL_UNCOMPRESSED_BYTES:
                raise BackupValidationError(
                    f"Backup exceeds maximum total uncompressed size ({MAX_TOTAL_UNCOMPRESSED_BYTES} bytes)"
                )
            total_uncompressed_bytes += len(blob)
            file_sha256s[key] = _sha256_bytes(blob)
            zf.writestr(f"receipt_images/{key}", blob)

        manifest = {
            "format_version": 1,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "db_sha256": db_sha256,
            "image_count": len(file_sha256s),
            "file_sha256s": file_sha256s,
        }
        manifest_bytes = json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8")
        if len(manifest_bytes) > MAX_MEMBER_BYTES:
            raise BackupValidationError(
                f"Manifest exceeds maximum backup member size ({MAX_MEMBER_BYTES} bytes)"
            )
        if total_uncompressed_bytes + len(manifest_bytes) > MAX_TOTAL_UNCOMPRESSED_BYTES:
            raise BackupValidationError(
                f"Backup exceeds maximum total uncompressed size ({MAX_TOTAL_UNCOMPRESSED_BYTES} bytes)"
            )
        zf.writestr("manifest.json", manifest_bytes)
    archive_bytes = buf.getvalue()
    if len(archive_bytes) > MAX_BACKUP_ARCHIVE_BYTES:
        raise BackupValidationError(
            f"Backup archive exceeds maximum allowed size ({MAX_BACKUP_ARCHIVE_BYTES} bytes)"
        )
    return archive_bytes


def _validate_sqlite_snapshot(snap_path: Path) -> None:
    try:
        conn = sqlite3.connect(str(snap_path), timeout=_SQLITE_TIMEOUT_S)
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


def _verify_manifest(
    manifest_raw: bytes,
    db_bytes: bytes,
    image_entries: Sequence[tuple[str, bytes]],
) -> None:
    try:
        manifest = json.loads(manifest_raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BackupValidationError(f"Invalid manifest.json: {exc}") from exc

    if not isinstance(manifest, dict):
        raise BackupValidationError("Invalid manifest.json: expected JSON object")

    expected_db_sha = manifest.get("db_sha256")
    if expected_db_sha is not None:
        if (
            not isinstance(expected_db_sha, str)
            or _sha256_bytes(db_bytes) != expected_db_sha
        ):
            raise BackupValidationError("Backup rana.db checksum mismatch")

    file_sha256s = manifest.get("file_sha256s")
    if file_sha256s is not None:
        if not isinstance(file_sha256s, dict):
            raise BackupValidationError(
                "Invalid manifest.json: file_sha256s must be an object"
            )
        for key, blob in image_entries:
            if key in file_sha256s and _sha256_bytes(blob) != file_sha256s[key]:
                raise BackupValidationError(f"Backup image checksum mismatch for {key}")


def _rollback_files(
    file_store: FileStore, previous: dict[str, bytes | None]
) -> None:
    errors: list[tuple[str, Exception]] = []
    for key, old_blob in reversed(tuple(previous.items())):
        try:
            if old_blob is None:
                file_store.delete(key)
            else:
                file_store.replace(key, old_blob)
        except Exception as exc:
            errors.append((key, exc))
    if errors:
        details = ", ".join(f"{key}: {exc}" for key, exc in errors)
        raise OSError(f"Could not roll back restored image(s): {details}") from errors[0][1]


def _restore_files(
    file_store: FileStore, image_entries: Sequence[tuple[str, bytes]]
) -> dict[str, bytes | None]:
    previous: dict[str, bytes | None] = {}
    try:
        for key, blob in image_entries:
            if file_store.exists(key):
                existing = file_store.read_bytes(key)
                if existing == blob:
                    continue
                previous[key] = existing
                file_store.replace(key, blob)
            else:
                previous[key] = None
                file_store.save(key, blob)
    except Exception:
        _rollback_files(file_store, previous)
        raise
    return previous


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

    with _RESTORE_LOCK:
        with zf:
            infos = zf.infolist()
            if len(infos) > MAX_BACKUP_ENTRIES:
                raise BackupValidationError(
                    f"Backup archive exceeds maximum entry count ({MAX_BACKUP_ENTRIES})"
                )
            names = [info.filename for info in infos]
            valid, warnings, err = validate_backup_archive_members(names)
            if not valid:
                raise BackupValidationError(err or "Invalid backup archive")

            info_by_norm = {info.filename.replace("\\", "/"): info for info in infos}
            remaining_budget = MAX_TOTAL_UNCOMPRESSED_BYTES

            db_info = info_by_norm["rana.db"]
            db_bytes = _read_zip_member_bounded(
                zf, db_info, remaining_budget=remaining_budget
            )
            remaining_budget -= len(db_bytes)
            if not db_bytes:
                raise BackupValidationError("Backup rana.db is empty")

            manifest_bytes: bytes | None = None
            if "manifest.json" in info_by_norm:
                manifest_bytes = _read_zip_member_bounded(
                    zf,
                    info_by_norm["manifest.json"],
                    remaining_budget=remaining_budget,
                )
                remaining_budget -= len(manifest_bytes)

            image_entries: list[tuple[str, bytes]] = []
            for info in infos:
                norm = info.filename.replace("\\", "/")
                if not norm.startswith("receipt_images/") or norm.endswith("/"):
                    continue
                rel = norm[len("receipt_images/") :]
                try:
                    key = clean_key(rel)
                except ValueError as exc:
                    raise BackupValidationError(
                        f"Invalid image key {rel!r}: {exc}"
                    ) from exc
                blob = _read_zip_member_bounded(
                    zf, info, remaining_budget=remaining_budget
                )
                remaining_budget -= len(blob)
                image_entries.append((key, blob))

            if manifest_bytes is not None:
                _verify_manifest(manifest_bytes, db_bytes, image_entries)

            with tempfile.TemporaryDirectory(prefix="rana-restore-") as tmpdir:
                tmp_db = Path(tmpdir) / "rana.db"
                tmp_db.write_bytes(db_bytes)
                _validate_sqlite_snapshot(tmp_db)
                try:
                    ReceiptRepository(tmp_db).initialize(force=True)
                except sqlite3.Error as exc:
                    raise BackupValidationError(
                        f"Backup database migration failed: {exc}"
                    ) from exc

                # Restore images first, but keep their prior state until the DB commits.
                previous_images = _restore_files(file_store, image_entries)

                db_path.parent.mkdir(parents=True, exist_ok=True)
                live_db = Path(tmpdir) / "live-rana.db"
                live_conn = sqlite3.connect(str(db_path), timeout=_SQLITE_TIMEOUT_S)
                snapshot_conn = sqlite3.connect(str(live_db), timeout=_SQLITE_TIMEOUT_S)
                try:
                    live_conn.backup(snapshot_conn)
                finally:
                    snapshot_conn.close()
                    live_conn.close()
                src_conn = sqlite3.connect(str(tmp_db), timeout=_SQLITE_TIMEOUT_S)
                dst_conn = sqlite3.connect(str(db_path), timeout=_SQLITE_TIMEOUT_S)
                try:
                    # Leases in a backup cannot authorize a worker on the restored DB.
                    with src_conn:
                        src_conn.execute(
                            "UPDATE enrichment_jobs SET attempt_token = NULL"
                        )
                    src_conn.backup(dst_conn)
                except Exception:
                    dst_conn.close()
                    dst_conn = sqlite3.connect(str(db_path), timeout=_SQLITE_TIMEOUT_S)
                    original_conn = sqlite3.connect(str(live_db), timeout=_SQLITE_TIMEOUT_S)
                    try:
                        original_conn.backup(dst_conn)
                    finally:
                        original_conn.close()
                    _rollback_files(file_store, previous_images)
                    raise
                finally:
                    dst_conn.close()
                    src_conn.close()

        restored_files = len(image_entries)

        # Force re-initialize so WAL mode and schema migrations are guaranteed
        repo.initialize(force=True)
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
