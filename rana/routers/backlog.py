from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from starlette.concurrency import run_in_threadpool

from rana.deps import get_pipeline, get_repo
from rana.pipeline import ReceiptNotFoundError, ReceiptPipeline
from rana.schemas import BacklogOut, ReceiptOut
from rana.storage import ReceiptRepository

router = APIRouter()


@router.get("/api/backlog", response_model=BacklogOut)
def list_backlog(
    reason: str | None = Query(default=None),
    review_status: str | None = Query(default=None),
    repo: ReceiptRepository = Depends(get_repo),
) -> BacklogOut:
    return repo.list_backlog(reason=reason, review_status=review_status)


@router.post("/api/backlog/{receipt_id}/approve", response_model=ReceiptOut)
async def approve_backlog_receipt(
    receipt_id: int,
    repo: ReceiptRepository = Depends(get_repo),
    pipe: ReceiptPipeline = Depends(get_pipeline),
) -> ReceiptOut:
    updated = repo.approve_backlog_receipt(receipt_id)
    if updated is None:
        raise HTTPException(status_code=404, detail=f"Receipt {receipt_id} not found")
    return await run_in_threadpool(pipe.reprocess_saved, receipt_id)


@router.post("/api/backlog/{receipt_id}/reject", response_model=ReceiptOut)
def reject_backlog_receipt(
    receipt_id: int,
    repo: ReceiptRepository = Depends(get_repo),
) -> ReceiptOut:
    updated = repo.reject_backlog_receipt(receipt_id)
    if updated is None:
        raise HTTPException(status_code=404, detail=f"Receipt {receipt_id} not found")
    return updated


@router.post("/api/backlog/{receipt_id}/reopen", response_model=ReceiptOut)
def reopen_backlog_receipt(
    receipt_id: int,
    repo: ReceiptRepository = Depends(get_repo),
) -> ReceiptOut:
    updated = repo.reopen_backlog_receipt(receipt_id)
    if updated is None:
        raise HTTPException(status_code=404, detail=f"Receipt {receipt_id} not found")
    return updated


@router.post("/api/backlog/{receipt_id}/reprocess-cloud", status_code=202)
async def reprocess_backlog_with_cloud(
    receipt_id: int, pipe: ReceiptPipeline = Depends(get_pipeline)
) -> ReceiptOut:
    try:
        return await run_in_threadpool(pipe.queue_backlog_enrichment, receipt_id)
    except ReceiptNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/api/backlog/{receipt_id}/reprocess", response_model=ReceiptOut)
async def reprocess_backlog_receipt(
    receipt_id: int,
    provider: str | None = None,
    re_ocr: bool = Query(default=False),
    pipe: ReceiptPipeline = Depends(get_pipeline),
) -> ReceiptOut:
    try:
        if re_ocr:
            return await run_in_threadpool(pipe.enrich, receipt_id, provider=provider)
        return await run_in_threadpool(pipe.reprocess_saved, receipt_id)
    except ReceiptNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
