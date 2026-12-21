from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse

from rana.deps import get_registry
from rana.providers import ProviderRegistry

router = APIRouter()

_STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


@router.get("/api/health")
def health(reg: ProviderRegistry = Depends(get_registry)) -> dict[str, object]:
    return {
        "status": "ok",
        "default_provider": reg.default_provider_name,
        "offline_ready": True,
    }


@router.get("/api/providers")
def list_providers(reg: ProviderRegistry = Depends(get_registry)) -> dict[str, object]:
    return {"providers": reg.list_statuses()}


@router.get("/", include_in_schema=False)
def pwa_index() -> FileResponse:
    index_file = _STATIC_DIR / "index.html"
    if not index_file.is_file():
        raise HTTPException(status_code=404, detail="index.html not found")
    return FileResponse(index_file, media_type="text/html")


@router.get("/manifest.webmanifest", include_in_schema=False)
def pwa_manifest() -> FileResponse:
    manifest_file = _STATIC_DIR / "manifest.webmanifest"
    if not manifest_file.is_file():
        raise HTTPException(status_code=404, detail="manifest.webmanifest not found")
    return FileResponse(manifest_file, media_type="application/manifest+json")


@router.get("/sw.js", include_in_schema=False)
def pwa_sw() -> FileResponse:
    sw_file = _STATIC_DIR / "sw.js"
    if not sw_file.is_file():
        raise HTTPException(status_code=404, detail="sw.js not found")
    return FileResponse(
        sw_file,
        media_type="application/javascript",
        headers={"Cache-Control": "no-cache", "Service-Worker-Allowed": "/"},
    )
