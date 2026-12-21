from __future__ import annotations

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse, Response
from starlette.concurrency import run_in_threadpool

from rana.deps import get_pipeline, get_registry
from rana.pipeline import (
    DuplicateReceiptError,
    ReceiptNotFoundError,
    ReceiptPipeline,
    UnreadablePreviewError,
)
from rana.providers import ProviderRegistry
from rana.schemas import (
    DuplicateResolutionIn,
    ImageCheckOut,
    ReceiptHighlightsOut,
    ReceiptOut,
    ReceiptPatchIn,
    ReceiptStatus,
)
from rana.storage import ReceiptEditConflictError, UnsupportedMediaError

MAX_UPLOAD_BYTES = 25 * 1024 * 1024

router = APIRouter()


async def _read_optional_cropped(
    cropped_file: UploadFile | None,
) -> tuple[bytes | None, str | None, str | None]:
    if cropped_file is None:
        return None, None, None
    cropped_data = await cropped_file.read(MAX_UPLOAD_BYTES + 1)
    if not cropped_data or len(cropped_data) > MAX_UPLOAD_BYTES:
        return None, None, None
    return cropped_data, cropped_file.filename, cropped_file.content_type


@router.get("/api/receipts")
def list_receipts(
    status: ReceiptStatus | None = None,
    pipe: ReceiptPipeline = Depends(get_pipeline),
) -> dict[str, object]:
    receipts = pipe.repo.list_receipts()
    if status is not None:
        receipts = [r for r in receipts if r.status == status]
    return {"receipts": receipts, "total": len(receipts)}


@router.post("/api/receipts", response_model=ReceiptOut)
async def upload_receipt(
    file: UploadFile = File(...),
    cropped_file: UploadFile | None = File(default=None),
    provider: str | None = None,
    pipe: ReceiptPipeline = Depends(get_pipeline),
) -> JSONResponse:
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File too large (max 25 MB)")
    cropped_data, cropped_name, cropped_type = await _read_optional_cropped(cropped_file)
    try:
        receipt, created = await run_in_threadpool(
            pipe.ingest,
            data,
            filename=file.filename,
            content_type=file.content_type,
            provider=provider,
            cropped_bytes=cropped_data,
            cropped_filename=cropped_name,
            cropped_content_type=cropped_type,
        )
    except UnsupportedMediaError as exc:
        raise HTTPException(status_code=415, detail=str(exc)) from exc
    return JSONResponse(
        content=receipt.model_dump(mode="json"),
        status_code=201 if created else 200,
    )


@router.post("/api/receipts/check-images", response_model=ImageCheckOut)
def check_receipt_images(
    pipe: ReceiptPipeline = Depends(get_pipeline),
) -> ImageCheckOut:
    return pipe.check_all_images()


@router.post("/api/receipts/renormalize")
async def renormalize_all_receipts(
    pipe: ReceiptPipeline = Depends(get_pipeline),
) -> dict[str, int]:
    receipts = pipe.repo.list_receipts()
    processed = 0
    categorized_items = 0
    unknown_items = 0
    for r in receipts:
        updated = await run_in_threadpool(pipe.reprocess_saved, r.id)
        processed += 1
        for item in updated.line_items:
            if item.normalization_status == "matched":
                categorized_items += 1
            elif item.normalization_status == "unknown":
                unknown_items += 1
    return {
        "processed": processed,
        "categorized_items": categorized_items,
        "unknown_items": unknown_items,
    }


@router.get("/api/receipts/{receipt_id}", response_model=ReceiptOut)
def get_receipt(
    receipt_id: int,
    pipe: ReceiptPipeline = Depends(get_pipeline),
) -> ReceiptOut:
    receipt = pipe.repo.get(receipt_id)
    if receipt is None:
        raise HTTPException(status_code=404, detail=f"Receipt {receipt_id} not found")
    return receipt


@router.get("/api/receipts/{receipt_id}/image")
def get_receipt_image(
    receipt_id: int,
    pipe: ReceiptPipeline = Depends(get_pipeline),
) -> Response:
    try:
        receipt, data = pipe.read_media(receipt_id)
    except ReceiptNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return Response(
        content=data,
        media_type=receipt.mime_type,
        headers={"Cache-Control": "no-cache"},
    )


@router.get("/api/receipts/{receipt_id}/preview")
def get_receipt_preview(
    receipt_id: int,
    pipe: ReceiptPipeline = Depends(get_pipeline),
) -> Response:
    try:
        data, media_type = pipe.get_preview(receipt_id)
    except ReceiptNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except UnreadablePreviewError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return Response(
        content=data,
        media_type=media_type,
        headers={"Cache-Control": "no-cache"},
    )


@router.post("/api/receipts/{receipt_id}/retake", response_model=ReceiptOut)
async def retake_receipt(
    receipt_id: int,
    file: UploadFile = File(...),
    cropped_file: UploadFile | None = File(default=None),
    provider: str | None = None,
    pipe: ReceiptPipeline = Depends(get_pipeline),
) -> ReceiptOut:
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File too large (max 25 MB)")
    cropped_data, cropped_name, cropped_type = await _read_optional_cropped(cropped_file)
    try:
        return await run_in_threadpool(
            pipe.retake,
            receipt_id,
            data,
            filename=file.filename,
            content_type=file.content_type,
            provider=provider,
            cropped_bytes=cropped_data,
            cropped_filename=cropped_name,
            cropped_content_type=cropped_type,
        )
    except ReceiptNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except UnsupportedMediaError as exc:
        raise HTTPException(status_code=415, detail=str(exc)) from exc
    except DuplicateReceiptError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/api/receipts/{receipt_id}/enrich", response_model=ReceiptOut)
async def enrich_receipt(
    receipt_id: int,
    provider: str | None = None,
    pipe: ReceiptPipeline = Depends(get_pipeline),
    reg: ProviderRegistry = Depends(get_registry),
) -> ReceiptOut:
    target = provider or reg.default_provider_name
    try:
        return await run_in_threadpool(pipe.enrich, receipt_id, provider=target)
    except ReceiptNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/api/receipts/{receipt_id}/reprocess", response_model=ReceiptOut)
async def reprocess_receipt(
    receipt_id: int,
    provider: str | None = None,
    pipe: ReceiptPipeline = Depends(get_pipeline),
) -> ReceiptOut:
    try:
        return await run_in_threadpool(pipe.enrich, receipt_id, provider=provider)
    except ReceiptNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.patch("/api/receipts/{receipt_id}", response_model=ReceiptOut)
def patch_receipt(
    receipt_id: int,
    payload: ReceiptPatchIn,
    pipe: ReceiptPipeline = Depends(get_pipeline),
) -> ReceiptOut:
    try:
        return pipe.patch_receipt(receipt_id, payload)
    except ReceiptNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ReceiptEditConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.put("/api/receipts/{receipt_id}/address-approval", response_model=ReceiptOut)
async def approve_receipt_address(
    receipt_id: int, pipe: ReceiptPipeline = Depends(get_pipeline)
) -> ReceiptOut:
    return await _set_address_approval(pipe, receipt_id, approved=True)


@router.delete("/api/receipts/{receipt_id}/address-approval", response_model=ReceiptOut)
async def revoke_receipt_address(
    receipt_id: int, pipe: ReceiptPipeline = Depends(get_pipeline)
) -> ReceiptOut:
    return await _set_address_approval(pipe, receipt_id, approved=False)


async def _set_address_approval(
    pipe: ReceiptPipeline, receipt_id: int, *, approved: bool
) -> ReceiptOut:
    try:
        return await run_in_threadpool(
            pipe.set_address_approval, receipt_id, approved=approved
        )
    except ReceiptNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.delete("/api/receipts/{receipt_id}")
def delete_receipt(
    receipt_id: int,
    pipe: ReceiptPipeline = Depends(get_pipeline),
) -> dict[str, object]:
    deleted = pipe.delete_receipt(receipt_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Receipt {receipt_id} not found")
    return {"deleted": True, "id": receipt_id}


@router.post("/api/receipts/{receipt_id}/duplicate-resolution")
def resolve_duplicate_receipt(
    receipt_id: int,
    payload: DuplicateResolutionIn,
    pipe: ReceiptPipeline = Depends(get_pipeline),
) -> dict[str, object]:
    try:
        return pipe.resolve_duplicate(receipt_id, payload.action)
    except ReceiptNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/api/receipts/{receipt_id}/reattach", response_model=ReceiptOut)
async def reattach_receipt_file(
    receipt_id: int,
    file: UploadFile = File(...),
    provider: str | None = None,
    pipe: ReceiptPipeline = Depends(get_pipeline),
) -> ReceiptOut:
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File too large (max 25 MB)")
    try:
        return await run_in_threadpool(
            pipe.reattach,
            receipt_id,
            data,
            filename=file.filename,
            content_type=file.content_type,
            provider=provider,
        )
    except ReceiptNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except UnsupportedMediaError as exc:
        raise HTTPException(status_code=415, detail=str(exc)) from exc
    except DuplicateReceiptError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/api/receipts/{receipt_id}/highlights", response_model=ReceiptHighlightsOut)
async def get_receipt_highlights(
    receipt_id: int,
    pipe: ReceiptPipeline = Depends(get_pipeline),
) -> ReceiptHighlightsOut:
    try:
        return await run_in_threadpool(pipe.get_highlights, receipt_id)
    except ReceiptNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
