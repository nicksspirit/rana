from __future__ import annotations

import asyncio
import sqlite3
import threading
import time
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager, closing
from typing import TYPE_CHECKING, Any, Literal

from fastapi.concurrency import run_in_threadpool

from rana.config import Settings
from rana.enrichment import execute_enrichment_attempt
from rana.providers import ProviderRegistry

if TYPE_CHECKING:
    from rana.pipeline import ReceiptPipeline
    from rana.storage import ReceiptRepository


class TinyJobsEnrichmentWorker:
    queue_backend_name: Literal["sqlite", "tinyjobs"] = "tinyjobs"

    def __init__(
        self,
        settings: Settings,
        repo: ReceiptRepository,
        pipeline: ReceiptPipeline,
        registry: ProviderRegistry,
    ) -> None:
        from tinyjobs import Retry, TinyJobs

        self.settings = settings
        self.repo = repo
        self.pipeline = pipeline
        self.registry = registry
        self._retry_cls = Retry
        self._tinyjobs_cls = TinyJobs
        self._init_tinyjobs()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop_async_event: asyncio.Event | None = None

    def _init_tinyjobs(self) -> None:
        self._tj = self._tinyjobs_cls(
            f"sqlite:///{self.repo.db_path.resolve()}",
            prefix="rana_tj",
            busy_timeout=30.0,
        )

        @self._tj.task(
            name="rana.enrich_receipt",
            max_attempts=self.settings.enrichment_max_attempts + 5,
            retry_jitter=False,
        )
        def _run_job(receipt_id: int, expected_sha256: str) -> None:
            self._handle_claimed_job(receipt_id, expected_sha256)

        self._task: Any = _run_job

    def _ensure_open_tj(self) -> None:
        if getattr(self._tj, "_closed", False):
            self._init_tinyjobs()

    def _handle_claimed_job(self, receipt_id: int, expected_sha256: str) -> None:
        job_state = self.repo.enter_enrichment_attempt(
            receipt_id,
            expected_sha256=expected_sha256,
            lease_s=self.settings.enrichment_lease_s,
        )
        if job_state is None:
            return
        outcome = execute_enrichment_attempt(
            job_state,
            settings=self.settings,
            repo=self.repo,
            pipeline=self.pipeline,
            registry=self.registry,
        )
        if outcome.kind == "retry_transient":
            raise self._retry_cls(in_=outcome.retry_delay_s)

    def _reconcile_startup_jobs(self) -> None:
        self.repo.initialize()
        backend = getattr(self._tj, "_backend", None)
        if backend is not None:
            backend._ready = False
            backend._setup_sync()
        recoverable = self.repo.list_recoverable_enrichment_jobs()
        if not recoverable:
            return
        now = time.time()
        with closing(
            sqlite3.connect(self.repo.db_path, timeout=30.0, isolation_level=None)
        ) as conn:
            conn.execute("PRAGMA foreign_keys=ON;")
            conn.execute("BEGIN IMMEDIATE;")
            try:
                for receipt_id, sha256, next_run_at in recoverable:
                    delay = max(0.0, next_run_at - now)
                    self._task.with_options(
                        tx=conn,
                        key=f"enrich:{receipt_id}:{sha256}",
                        delay=delay,
                    ).enqueue(receipt_id, sha256)
                conn.execute("COMMIT;")
            except BaseException:
                conn.execute("ROLLBACK;")
                raise

    def enqueue(
        self,
        receipt_id: int,
        image_sha256: str,
        *,
        trigger_reason: str,
        providers: Sequence[str],
        force: bool = False,
    ) -> bool:
        self.repo.initialize()
        self._ensure_open_tj()
        with closing(
            sqlite3.connect(self.repo.db_path, timeout=30.0, isolation_level=None)
        ) as conn:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys=ON;")
            conn.execute("BEGIN IMMEDIATE;")
            try:
                accepted = self.repo.enqueue_enrichment_job_on_conn(
                    conn,
                    receipt_id,
                    image_sha256,
                    trigger_reason=trigger_reason,
                    providers=providers,
                    force=force,
                )
                if accepted:
                    dedup_key = (
                        f"enrich:{receipt_id}:{image_sha256}:force:{time.time_ns()}"
                        if force
                        else f"enrich:{receipt_id}:{image_sha256}"
                    )
                    self._task.with_options(tx=conn, key=dedup_key).enqueue(
                        receipt_id, image_sha256
                    )
                conn.execute("COMMIT;")
                return accepted
            except BaseException:
                conn.execute("ROLLBACK;")
                raise

    def on_database_restored(self) -> None:
        self._reconcile_startup_jobs()

    @asynccontextmanager
    async def lifespan_context(self) -> AsyncIterator[None]:
        self._ensure_open_tj()
        await run_in_threadpool(self._reconcile_startup_jobs)
        async with self._tj.serve(
            worker=True,
            concurrency=1,
            lease_seconds=self.settings.enrichment_lease_s,
            reap_interval=min(15.0, self.settings.enrichment_lease_s / 2),
            poll_maximum=0.5,
            shutdown_timeout=5.0,
        ):
            yield

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            ready = threading.Event()
            startup_error: list[BaseException] = []

            def _runner() -> None:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                stop_event = asyncio.Event()
                self._loop = loop
                self._stop_async_event = stop_event

                async def _serve_until_stopped() -> None:
                    try:
                        async with self.lifespan_context():
                            ready.set()
                            await stop_event.wait()
                    except BaseException as exc:
                        startup_error.append(exc)
                        ready.set()

                try:
                    loop.run_until_complete(_serve_until_stopped())
                finally:
                    loop.close()
                    self._loop = None
                    self._stop_async_event = None

            self._thread = threading.Thread(
                target=_runner,
                name="rana-tinyjobs-worker",
                daemon=True,
            )
            self._thread.start()
        ready.wait()
        if startup_error:
            raise startup_error[0]

    def stop(self, timeout_s: float = 5.0) -> None:
        with self._lock:
            loop = self._loop
            stop_event = self._stop_async_event
            thread = self._thread
        if loop is not None and stop_event is not None and not loop.is_closed():
            loop.call_soon_threadsafe(stop_event.set)
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout_s)
        with self._lock:
            if self._thread is not None and not self._thread.is_alive():
                self._thread = None
