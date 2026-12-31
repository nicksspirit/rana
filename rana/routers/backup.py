from __future__ import annotations

import sqlite3
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, File, HTTPException, Response, UploadFile
from fastapi.concurrency import run_in_threadpool

from rana.backup import (
    MAX_BACKUP_ARCHIVE_BYTES,
    BackupValidationError,
    create_paired_backup,
    restore_paired_backup,
)
from rana.config import Settings
from rana.deps import get_enrichment_worker, get_file_store, get_repo, get_settings
from rana.enrichment import EnrichmentWorker
from rana.filestore import FileStore
from rana.storage import ReceiptRepository

router = APIRouter()

_MAX_BACKUP_BYTES = MAX_BACKUP_ARCHIVE_BYTES


async def _export_impl(
    settings: Settings,
    file_store: FileStore,
) -> Response:
    try:
        zip_bytes = await run_in_threadpool(
            create_paired_backup,
            settings.db_path,
            file_store,
        )
    except BackupValidationError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return Response(
        content=zip_bytes,
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="rana-backup-{stamp}.zip"'
        },
    )


@router.get("/api/backup/export")
async def export_backup_get(
    settings: Settings = Depends(get_settings),
    file_store: FileStore = Depends(get_file_store),
) -> Response:
    return await _export_impl(settings, file_store)


@router.post("/api/backup/export")
async def export_backup_post(
    settings: Settings = Depends(get_settings),
    file_store: FileStore = Depends(get_file_store),
) -> Response:
    return await _export_impl(settings, file_store)


@router.post("/api/backup/restore")
async def restore_backup(
    file: UploadFile = File(...),
    settings: Settings = Depends(get_settings),
    file_store: FileStore = Depends(get_file_store),
    repo: ReceiptRepository = Depends(get_repo),
    enrichment_worker: EnrichmentWorker = Depends(get_enrichment_worker),
) -> dict[str, object]:
    zip_bytes = await file.read(_MAX_BACKUP_BYTES + 1)
    if len(zip_bytes) > _MAX_BACKUP_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Backup archive exceeds maximum allowed size",
        )
    try:
        res = await run_in_threadpool(
            restore_paired_backup,
            zip_bytes,
            settings.db_path,
            file_store,
            repo,
        )
    except BackupValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except sqlite3.OperationalError as exc:
        raise HTTPException(
            status_code=409,
            detail=f"Database is locked or busy; retry restore: {exc}",
        ) from exc

    await run_in_threadpool(enrichment_worker.on_database_restored)

    return {
        "restored_receipts": res.restored_receipts,
        "restored_files": res.restored_files,
        "missing_images_count": res.missing_images_count,
        "missing_image_folder_warning": res.missing_image_folder_warning,
        "warnings": list(res.warnings),
    }
