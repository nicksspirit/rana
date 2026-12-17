from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from rana.batch import BatchRunner
from rana.config import Settings, load_settings
from rana.deps import AppContainer
from rana.filestore import FileStore, build_file_store
from rana.pipeline import ReceiptPipeline
from rana.providers import ProviderRegistry
from rana.routers import aliases, backlog, backup, batches, dashboard, receipts, system
from rana.storage import ReceiptRepository


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    container: AppContainer = app.state.container
    container.repo.initialize()
    container.repo.seed_default_variants(container.pipeline.embedder)
    container.batch_runner.resume_incomplete()
    try:
        yield
    finally:
        container.batch_runner.shutdown()


def create_app(
    settings: Settings | None = None,
    pipeline: ReceiptPipeline | None = None,
    registry: ProviderRegistry | None = None,
    file_store: FileStore | None = None,
    batch_runner: BatchRunner | None = None,
) -> FastAPI:
    cfg = settings or load_settings()
    reg = registry or (
        pipeline.registry if pipeline is not None else ProviderRegistry.from_settings(cfg)
    )
    store = file_store or (
        pipeline.file_store if pipeline is not None else build_file_store(cfg)
    )
    repo = pipeline.repo if pipeline is not None else ReceiptRepository(cfg.db_path)
    pipe = pipeline or ReceiptPipeline(cfg, store, repo, reg)
    runner = batch_runner or BatchRunner(repo, pipe, batch_root_dir=cfg.batch_root_dir)

    app = FastAPI(title="Rana", version="0.1.0", lifespan=lifespan)
    app.state.container = AppContainer(
        settings=cfg,
        file_store=store,
        repo=repo,
        registry=reg,
        pipeline=pipe,
        batch_runner=runner,
    )

    app.include_router(system.router)
    app.include_router(receipts.router)
    app.include_router(backlog.router)
    app.include_router(batches.router)
    app.include_router(aliases.router)
    app.include_router(dashboard.router)
    app.include_router(backup.router)

    static_dir = Path(__file__).resolve().parent / "static"
    if static_dir.is_dir():
        app.mount("/static", StaticFiles(directory=static_dir), name="static")

    return app
