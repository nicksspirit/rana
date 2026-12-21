from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request

from rana.batch import BatchFolderError, BatchRunner
from rana.deps import get_batch_runner, get_repo
from rana.schemas import BatchCreateIn, BatchOut
from rana.storage import ReceiptRepository

_LOOPBACK_HOSTS = {"127.0.0.1", "::1", "::ffff:127.0.0.1"}
# A browser sends Origin and a proxy sends forwarding headers; the CLI sends neither.
_INDIRECT_HEADERS = ("origin", "forwarded", "x-forwarded-for", "x-real-ip")


def _require_local_cli(request: Request) -> None:
    """Folder imports read the server's disk, so only a local command may ask."""
    host = request.client.host if request.client else None
    if host not in _LOOPBACK_HOSTS or any(
        h in request.headers for h in _INDIRECT_HEADERS
    ):
        raise HTTPException(
            status_code=403,
            detail="Folder import only works from python -m rana.cli on the server",
        )


router = APIRouter(dependencies=[Depends(_require_local_cli)])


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
