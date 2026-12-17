from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from rana.batch import BatchFolderError, BatchRunner
from rana.deps import get_batch_runner, get_repo
from rana.schemas import BatchCreateIn, BatchOut
from rana.storage import ReceiptRepository

router = APIRouter()


@router.post("/api/batches", response_model=BatchOut, status_code=201)
def create_batch(
    payload: BatchCreateIn,
    runner: BatchRunner = Depends(get_batch_runner),
) -> BatchOut:
    try:
        return runner.start_batch(payload.folder_path, provider=payload.provider)
    except BatchFolderError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/api/batches")
def list_batches(
    repo: ReceiptRepository = Depends(get_repo),
) -> dict[str, object]:
    batches = repo.list_batches()
    return {"batches": batches, "total": len(batches)}


@router.get("/api/batches/{batch_id}", response_model=BatchOut)
def get_batch(
    batch_id: int,
    repo: ReceiptRepository = Depends(get_repo),
) -> BatchOut:
    batch = repo.get_batch(batch_id)
    if batch is None:
        raise HTTPException(status_code=404, detail=f"Batch {batch_id} not found")
    return batch


@router.post("/api/batches/{batch_id}/resume", response_model=BatchOut)
def resume_batch(
    batch_id: int,
    runner: BatchRunner = Depends(get_batch_runner),
) -> BatchOut:
    batch = runner.resume_batch(batch_id)
    if batch is None:
        raise HTTPException(status_code=404, detail=f"Batch {batch_id} not found")
    return batch
