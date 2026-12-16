from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

MAX_UPLOAD_BYTES = 25 * 1024 * 1024

from rana.config import Settings, load_settings
from rana.pipeline import DuplicateReceiptError, ReceiptNotFoundError, ReceiptPipeline
from rana.providers import ProviderRegistry
from rana.schemas import ReceiptOut, ReceiptStatus
from rana.storage import ImageStore, ReceiptRepository, UnsupportedMediaError


def create_app(
    settings: Settings | None = None,
    pipeline: ReceiptPipeline | None = None,
    registry: ProviderRegistry | None = None,
) -> FastAPI:
    cfg = settings or load_settings()
    reg = registry or (pipeline.registry if pipeline is not None else ProviderRegistry.from_settings(cfg))
    pipe = pipeline or ReceiptPipeline(
        cfg,
        ImageStore(cfg.image_dir),
        ReceiptRepository(cfg.db_path),
        reg,
    )

    app = FastAPI(title="Rana", version="0.1.0")

    @app.get("/api/health")
    def health() -> dict[str, object]:
        return {
            "status": "ok",
            "default_provider": reg.default_provider_name,
            "offline_ready": True,
        }

    @app.get("/api/providers")
    def list_providers() -> dict[str, object]:
        return {"providers": reg.list_statuses()}

    @app.get("/api/receipts")
    def list_receipts(status: ReceiptStatus | None = None) -> dict[str, object]:
        receipts = pipe.repo.list_receipts()
        if status is not None:
            receipts = [r for r in receipts if r.status == status]
        return {"receipts": receipts, "total": len(receipts)}

    @app.post("/api/receipts", response_model=ReceiptOut)
    async def upload_receipt(
        file: UploadFile = File(...),
        provider: str | None = None,
    ) -> JSONResponse:
        data = await file.read()
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="File too large (max 25 MB)")
        try:
            receipt, created = await run_in_threadpool(
                pipe.ingest,
                data,
                filename=file.filename,
                content_type=file.content_type,
                provider=provider,
            )
        except UnsupportedMediaError as exc:
            raise HTTPException(status_code=415, detail=str(exc)) from exc
        return JSONResponse(
            content=receipt.model_dump(mode="json"),
            status_code=201 if created else 200,
        )

    @app.get("/api/receipts/{receipt_id}", response_model=ReceiptOut)
    def get_receipt(receipt_id: int) -> ReceiptOut:
        receipt = pipe.repo.get(receipt_id)
        if receipt is None:
            raise HTTPException(status_code=404, detail=f"Receipt {receipt_id} not found")
        return receipt

    @app.get("/api/receipts/{receipt_id}/image")
    def get_receipt_image(receipt_id: int) -> FileResponse:
        receipt = pipe.repo.get(receipt_id)
        if receipt is None:
            raise HTTPException(status_code=404, detail=f"Receipt {receipt_id} not found")
        img_path = pipe.image_store.resolve(receipt.image_path)
        if not img_path.is_file():
            raise HTTPException(status_code=404, detail="Receipt image file not found")
        return FileResponse(
            path=img_path,
            media_type=receipt.mime_type,
            headers={"Cache-Control": "no-cache"},
        )

    @app.post("/api/receipts/{receipt_id}/retake", response_model=ReceiptOut)
    async def retake_receipt(
        receipt_id: int,
        file: UploadFile = File(...),
        provider: str | None = None,
    ) -> ReceiptOut:
        data = await file.read()
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="File too large (max 25 MB)")
        try:
            return await run_in_threadpool(
                pipe.retake,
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

    @app.post("/api/receipts/{receipt_id}/enrich", response_model=ReceiptOut)
    def enrich_receipt(receipt_id: int, provider: str | None = None) -> ReceiptOut:
        target = provider or reg.default_provider_name
        try:
            return pipe.enrich(receipt_id, provider=target)
        except ReceiptNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    static_dir = Path(__file__).resolve().parent / "static"
    if static_dir.is_dir():

        @app.get("/", include_in_schema=False)
        def pwa_index() -> FileResponse:
            index_file = static_dir / "index.html"
            if not index_file.is_file():
                raise HTTPException(status_code=404, detail="index.html not found")
            return FileResponse(index_file, media_type="text/html")

        @app.get("/manifest.webmanifest", include_in_schema=False)
        def pwa_manifest() -> FileResponse:
            manifest_file = static_dir / "manifest.webmanifest"
            if not manifest_file.is_file():
                raise HTTPException(status_code=404, detail="manifest.webmanifest not found")
            return FileResponse(manifest_file, media_type="application/manifest+json")

        @app.get("/sw.js", include_in_schema=False)
        def pwa_sw() -> FileResponse:
            sw_file = static_dir / "sw.js"
            if not sw_file.is_file():
                raise HTTPException(status_code=404, detail="sw.js not found")
            return FileResponse(
                sw_file,
                media_type="application/javascript",
                headers={"Cache-Control": "no-cache", "Service-Worker-Allowed": "/"},
            )

        app.mount("/static", StaticFiles(directory=static_dir), name="static")

    return app


app = create_app()
