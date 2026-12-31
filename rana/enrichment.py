from __future__ import annotations

import logging
import math
import socket
import threading
import time
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol

import httpx
from fastapi.concurrency import run_in_threadpool

from rana.config import LOCAL_PROVIDER_NAME, EnrichmentMode, Settings
from rana.integrity import (
    apply_sticky_edits,
    compute_ocr_confidence,
    evaluate_totals_mismatch,
)
from rana.providers import ProviderRegistry, ProviderTimeoutError
from rana.quality import assess_extraction_readability
from rana.sanitize import sanitize_extraction
from rana.schemas import (
    ChunkRecord,
    EnrichmentBadgeStatus,
    ReceiptExtraction,
    ReceiptOut,
    ReceiptStatus,
)

if TYPE_CHECKING:
    from rana.pipeline import ReceiptPipeline
    from rana.storage import ReceiptRepository

_LOGGER = logging.getLogger(__name__)
_FINALIZED_BACKLOG_STATUSES = frozenset({"confirmed", "amended", "rejected"})
_TRANSIENT_HTTP_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})


@dataclass(frozen=True)
class EnrichmentPlan:
    should_enqueue: bool
    stage: Literal["none", "vision_ocr", "item_semantic"]
    reason: str
    providers: tuple[str, ...] = ()


@dataclass(frozen=True)
class ExtractionSnapshot:
    readable: bool
    total: float | None
    priced_count: int
    known_count: int
    totals_mismatch: bool
    mismatch_delta: float
    confidence: float

    @property
    def reconciled(self) -> bool:
        return (
            self.readable
            and self.total is not None
            and self.priced_count > 0
            and not self.totals_mismatch
        )


@dataclass(frozen=True)
class EnrichmentJobState:
    receipt_id: int
    image_sha256: str
    status: str
    trigger_reason: str
    providers: tuple[str, ...]
    provider_index: int
    attempts: int
    force: bool
    next_run_at: float
    attempt_token: str
    winning_provider: str | None = None
    decision_reason: str | None = None
    last_error: str | None = None


@dataclass(frozen=True)
class AttemptOutcome:
    kind: Literal[
        "succeeded",
        "kept_local",
        "retry_transient",
        "exhausted",
        "aborted_stale",
    ]
    winning_provider: str | None = None
    decision_reason: str | None = None
    retry_delay_s: float = 0.0
    provider_index: int = 0
    attempts: int = 0
    last_error: str | None = None


class EnrichmentWorker(Protocol):
    @property
    def queue_backend_name(self) -> Literal["sqlite", "tinyjobs"]: ...

    def start(self) -> None: ...

    def stop(self, timeout_s: float = 5.0) -> None: ...

    def lifespan_context(self) -> AbstractAsyncContextManager[None]: ...

    def enqueue(
        self,
        receipt_id: int,
        image_sha256: str,
        *,
        trigger_reason: str,
        providers: Sequence[str],
        force: bool = False,
    ) -> bool: ...

    def on_database_restored(self) -> None: ...


def plan_enrichment_stage(
    receipt: ReceiptOut,
    *,
    mode: EnrichmentMode,
    configured_providers: Sequence[str],
    is_pixel_defect: bool = False,
) -> EnrichmentPlan:
    if mode == "off":
        return EnrichmentPlan(False, "none", "mode_off")
    if not configured_providers:
        return EnrichmentPlan(False, "none", "no_configured_providers")
    if receipt.missing_image:
        return EnrichmentPlan(False, "none", "missing_image")
    if receipt.provider != LOCAL_PROVIDER_NAME:
        return EnrichmentPlan(False, "none", "non_local_provider")
    if receipt.backlog_status in _FINALIZED_BACKLOG_STATUSES:
        return EnrichmentPlan(False, "none", "human_backlog_finalized")
    if is_pixel_defect:
        return EnrichmentPlan(False, "none", "pixel_defect_rejected")

    providers = tuple(configured_providers)
    if mode == "always":
        return EnrichmentPlan(True, "vision_ocr", "always_mode", providers)

    priced_count = sum(1 for it in receipt.line_items if it.price is not None)
    if receipt.status in {"unreadable", "partial"}:
        return EnrichmentPlan(True, "vision_ocr", "ocr_unreadable_or_partial", providers)
    if receipt.total is None:
        return EnrichmentPlan(True, "vision_ocr", "missing_total", providers)
    if receipt.totals_mismatch:
        return EnrichmentPlan(True, "vision_ocr", "totals_mismatch", providers)
    if priced_count == 0:
        return EnrichmentPlan(True, "vision_ocr", "no_priced_items", providers)
    if (receipt.ocr_confidence or 0.0) < 0.75:
        return EnrichmentPlan(True, "vision_ocr", "low_confidence", providers)

    total_items = len(receipt.line_items)
    if total_items > 0:
        unknown_count = sum(
            1 for it in receipt.line_items if it.normalization_status == "unknown"
        )
        if (unknown_count / total_items) >= 0.5:
            return EnrichmentPlan(False, "item_semantic", "unknown_shorthand")

    return EnrichmentPlan(False, "none", "local_reconciled")


def should_accept_enrichment(
    before: ExtractionSnapshot, after: ExtractionSnapshot
) -> tuple[bool, str]:
    if before.readable and not after.readable:
        return False, "regressed_readability"
    if before.total is not None and after.total is None:
        return False, "lost_total"
    if before.priced_count > 0 and after.priced_count == 0:
        return False, "lost_priced_items"
    if before.reconciled and not after.reconciled:
        return False, "broke_reconciliation"

    if not before.readable and after.readable:
        return True, "rescued_unreadable"
    if before.total is None and after.total is not None:
        return True, "recovered_total"
    if not before.reconciled and after.reconciled:
        return True, "resolved_totals_mismatch"
    if (
        before.totals_mismatch
        and after.totals_mismatch
        and (after.mismatch_delta + 0.05 < before.mismatch_delta)
        and (after.priced_count >= math.ceil(before.priced_count * 0.5))
    ):
        return True, "reduced_mismatch_delta"

    after_score = (after.priced_count, round(after.confidence, 2), after.known_count)
    before_score = (before.priced_count, round(before.confidence, 2), before.known_count)
    if before.reconciled == after.reconciled and after_score > before_score:
        return True, "higher_extraction_completeness"

    return False, "no_quality_gain"


def is_transient_network_error(exc: BaseException) -> bool:
    if isinstance(
        exc,
        (
            ProviderTimeoutError,
            TimeoutError,
            ConnectionError,
            socket.gaierror,
            httpx.TransportError,
        ),
    ):
        return True
    status_code = getattr(exc, "status_code", None)
    if status_code is None:
        response = getattr(exc, "response", None)
        status_code = getattr(response, "status_code", None)
    return status_code in _TRANSIENT_HTTP_STATUS_CODES


def compute_backoff_seconds(
    attempt: int, *, base_s: float = 5.0, max_s: float = 300.0
) -> float:
    return min(max_s, base_s * (2 ** max(0, attempt - 1)))


def _row_val(row: Mapping[str, Any], key: str) -> Any:
    return row[key] if key in row.keys() else None


def derive_enrichment_badge(
    receipt_provider: str,
    receipt_sha256: str,
    job: Mapping[str, Any] | None,
) -> tuple[EnrichmentBadgeStatus, str]:
    if job is None or _row_val(job, "ej_sha256") != receipt_sha256:
        if receipt_provider != LOCAL_PROVIDER_NAME:
            return "enriched", f"Enriched via {receipt_provider}"
        return "local_ok", "Local OK"

    status = _row_val(job, "ej_status")
    attempts = int(_row_val(job, "ej_attempts") or 0)
    last_error = _row_val(job, "ej_last_error")
    match status:
        case "queued":
            if attempts > 0 and last_error:
                return "deferred_offline", "Queued (offline — retrying)"
            return "queued", "Queued for enrichment"
        case "running":
            return "enriching", "Enriching…"
        case "succeeded":
            winning = _row_val(job, "ej_winning_provider") or receipt_provider
            return "enriched", f"Enriched via {winning}"
        case "exhausted":
            return "kept_local", "Local kept (offline)"
        case "kept_local":
            return "kept_local", "Local kept (cloud result not used)"
        case _:
            return "local_ok", "Local OK"


def _compute_mismatch_delta(
    extraction: ReceiptExtraction, totals_mismatch: bool
) -> float:
    if not totals_mismatch or extraction.total is None:
        return 0.0
    res = evaluate_totals_mismatch(
        extraction.line_items,
        extraction.subtotal,
        extraction.tax,
        extraction.fees,
        extraction.total,
    )
    if res.computed_sum is None:
        return 0.0
    return abs(float(extraction.total) - float(res.computed_sum))


def _snapshot_from_receipt(
    receipt: ReceiptOut, *, include_normalization: bool = True
) -> ExtractionSnapshot:
    ext = receipt.to_extraction()
    priced = sum(1 for it in receipt.line_items if it.price is not None)
    known = (
        sum(1 for it in receipt.line_items if it.normalization_status == "matched")
        if include_normalization
        else 0
    )
    confidence = (
        (receipt.ocr_confidence or 0.0)
        if include_normalization
        else compute_ocr_confidence(ext, receipt.status, include_normalization=False)
    )
    return ExtractionSnapshot(
        readable=receipt.status != "unreadable",
        total=receipt.total,
        priced_count=priced,
        known_count=known,
        totals_mismatch=receipt.totals_mismatch,
        mismatch_delta=_compute_mismatch_delta(ext, receipt.totals_mismatch),
        confidence=confidence,
    )


def _snapshot_from_extraction(
    extraction: ReceiptExtraction,
    *,
    readable: bool,
    confidence: float,
    totals_mismatch: bool,
    mismatch_delta: float,
    include_normalization: bool = True,
) -> ExtractionSnapshot:
    priced = sum(1 for it in extraction.line_items if it.price is not None)
    known = (
        sum(1 for it in extraction.line_items if it.normalization_status == "matched")
        if include_normalization
        else 0
    )
    return ExtractionSnapshot(
        readable=readable,
        total=extraction.total,
        priced_count=priced,
        known_count=known,
        totals_mismatch=totals_mismatch,
        mismatch_delta=mismatch_delta,
        confidence=confidence,
    )


def _finish_attempt(
    repo: ReceiptRepository,
    job: EnrichmentJobState,
    status: Literal["succeeded", "kept_local", "exhausted"],
    decision_reason: str,
    *,
    attempts: int | None = None,
    winning_provider: str | None = None,
    last_error: str | None = None,
) -> AttemptOutcome:
    if not repo.finish_enrichment_job(
        job.receipt_id,
        job.image_sha256,
        status=status,
        decision_reason=decision_reason,
        attempts=attempts,
        winning_provider=winning_provider,
        last_error=last_error,
        expected_attempt=job.attempt_token,
    ):
        return AttemptOutcome(kind="aborted_stale")
    return AttemptOutcome(
        kind=status,
        decision_reason=decision_reason,
        attempts=job.attempts if attempts is None else attempts,
        winning_provider=winning_provider,
        last_error=last_error,
    )


def _retry_attempt(
    repo: ReceiptRepository,
    job: EnrichmentJobState,
    settings: Settings,
    *,
    provider_index: int,
    attempts: int,
    last_error: str,
    winning_provider: str | None = None,
) -> AttemptOutcome:
    delay_s = compute_backoff_seconds(
        attempts,
        base_s=settings.enrichment_backoff_base_s,
        max_s=settings.enrichment_backoff_max_s,
    )
    if not repo.reschedule_enrichment_job(
        job,
        provider_index=provider_index,
        attempts=attempts,
        next_run_at=time.time() + delay_s,
        last_error=last_error,
        winning_provider=winning_provider,
    ):
        return AttemptOutcome(kind="aborted_stale")
    return AttemptOutcome(
        kind="retry_transient",
        retry_delay_s=delay_s,
        provider_index=provider_index,
        attempts=attempts,
        last_error=last_error,
    )


def _commit_enrichment_candidate(
    job: EnrichmentJobState,
    *,
    candidate: tuple[str, ReceiptExtraction, str, float | None],
    repo: ReceiptRepository,
    pipeline: ReceiptPipeline,
    expected_receipt: ReceiptOut,
) -> Literal["committed", "aborted_stale", "finalized"]:
    latest = repo.get(job.receipt_id)
    if latest is None or latest.image_sha256 != job.image_sha256:
        return "aborted_stale"
    if latest.backlog_status in _FINALIZED_BACKLOG_STATUSES:
        return "finalized"
    win_prov, win_ext, _, win_raw_total = candidate
    chunk = ChunkRecord(
        chunk_index=0,
        y_start=0,
        y_end=0,
        status="ok",
        raw_text=win_ext.raw_text,
        item_count=len(win_ext.line_items),
        extracted_total=win_ext.total,
    )
    updated = repo.update_receipt_enrichment(
        job.receipt_id,
        status="ok" if win_ext.readable else "unreadable",
        unreadable_reason=None if win_ext.readable else "unreadable",
        provider=win_prov,
        fallback_from=None,
        enrichment_error=None,
        extraction=win_ext,
        chunks=(chunk,),
        expected_sha256=job.image_sha256,
        expected_receipt=expected_receipt,
        expected_attempt=job.attempt_token,
        ocr_total=win_raw_total,
    )
    if updated is None:
        return "aborted_stale"
    pipeline._normalize_saved_receipt(updated, ocr_reran=True, guard_snapshot=True)
    return "committed"


def execute_enrichment_attempt(
    job: EnrichmentJobState,
    *,
    settings: Settings,
    repo: ReceiptRepository,
    pipeline: ReceiptPipeline,
    registry: ProviderRegistry,
) -> AttemptOutcome:
    existing = repo.get(job.receipt_id)
    if existing is None or existing.image_sha256 != job.image_sha256:
        return AttemptOutcome(kind="aborted_stale")
    if existing.backlog_status in _FINALIZED_BACKLOG_STATUSES:
        return _finish_attempt(repo, job, "kept_local", "human_backlog_finalized")

    try:
        media_bytes = pipeline.file_store.read_bytes(existing.image_path)
    except (FileNotFoundError, OSError):
        repo.flag_missing_image(job.receipt_id, expected_attempt=job.attempt_token)
        return _finish_attempt(repo, job, "kept_local", "missing_image")

    attempts = job.attempts
    last_error = job.last_error
    try:
        if existing.mime_type == "application/pdf":
            work_bytes, work_mime = media_bytes, "application/pdf"
        else:
            work_bytes, work_mime = pipeline.prepare_cloud_image(
                media_bytes, existing.mime_type
            )

        before = _snapshot_from_receipt(existing, include_normalization=False)
        best_candidate: tuple[str, ReceiptExtraction, str, float | None] | None = None

        for idx in range(job.provider_index, len(job.providers)):
            prov_name = job.providers[idx]
            if not repo.update_enrichment_provider_index(job, idx):
                return AttemptOutcome(kind="aborted_stale")
            try:
                raw_ext = registry.extract_direct(
                    prov_name,
                    work_bytes,
                    work_mime,
                    timeout_s=settings.provider_timeout_s,
                )
            except Exception as exc:
                err_msg = str(exc)[:240] or exc.__class__.__name__
                last_error = err_msg
                if is_transient_network_error(exc):
                    attempts += 1
                    if attempts >= settings.enrichment_max_attempts:
                        if best_candidate is not None:
                            break
                        if job.winning_provider is not None:
                            return _finish_attempt(
                                repo,
                                job,
                                "succeeded",
                                "partial_tier_succeeded",
                                winning_provider=job.winning_provider,
                                last_error=err_msg,
                                attempts=attempts,
                            )
                        return _finish_attempt(
                            repo,
                            job,
                            "exhausted",
                            "max_attempts_exhausted",
                            last_error=err_msg,
                            attempts=attempts,
                        )
                    committed_winner: str | None = None
                    if best_candidate is not None:
                        commit_res = _commit_enrichment_candidate(
                            job,
                            candidate=best_candidate,
                            repo=repo,
                            pipeline=pipeline,
                            expected_receipt=existing,
                        )
                        if commit_res == "aborted_stale":
                            return _finish_attempt(
                                repo, job, "kept_local", "receipt_changed"
                            )
                        if commit_res == "finalized":
                            return _finish_attempt(
                                repo, job, "kept_local", "human_backlog_finalized"
                            )
                        committed_winner = best_candidate[0]
                    return _retry_attempt(
                        repo,
                        job,
                        settings,
                        provider_index=idx,
                        attempts=attempts,
                        last_error=err_msg,
                        winning_provider=committed_winner,
                    )
                continue

            sanitized = sanitize_extraction(raw_ext)
            readable, _ = assess_extraction_readability(sanitized, sanitized.raw_text)
            manual_fields, manual_items = repo.get_manual_overrides(job.receipt_id)
            sticky_ext = apply_sticky_edits(sanitized, manual_fields, manual_items)
            totals_res = evaluate_totals_mismatch(
                sticky_ext.line_items,
                sticky_ext.subtotal,
                sticky_ext.tax,
                sticky_ext.fees,
                sticky_ext.total,
            )
            mismatch_delta = (
                abs(float(sticky_ext.total) - float(totals_res.computed_sum))
                if (sticky_ext.total is not None and totals_res.computed_sum is not None)
                else 0.0
            )
            status_after: ReceiptStatus = "ok" if readable else "unreadable"
            conf_after = compute_ocr_confidence(
                sticky_ext, status_after, include_normalization=False
            )
            after = _snapshot_from_extraction(
                sticky_ext,
                readable=readable,
                confidence=conf_after,
                totals_mismatch=totals_res.mismatch,
                mismatch_delta=mismatch_delta,
                include_normalization=False,
            )
            accepted, reason = should_accept_enrichment(before, after)
            if accepted:
                best_candidate = (prov_name, sticky_ext, reason, sanitized.total)
                before = after
                if after.reconciled or idx == len(job.providers) - 1:
                    break

        if best_candidate is not None:
            commit_res = _commit_enrichment_candidate(
                job,
                candidate=best_candidate,
                repo=repo,
                pipeline=pipeline,
                expected_receipt=existing,
            )
            if commit_res == "aborted_stale":
                return _finish_attempt(repo, job, "kept_local", "receipt_changed")
            if commit_res == "finalized":
                return _finish_attempt(repo, job, "kept_local", "human_backlog_finalized")
            win_prov, _, win_reason, _ = best_candidate
            return _finish_attempt(
                repo,
                job,
                "succeeded",
                win_reason,
                winning_provider=win_prov,
                attempts=attempts,
            )

        latest = repo.get(job.receipt_id)
        if latest is None or latest.image_sha256 != job.image_sha256:
            return AttemptOutcome(kind="aborted_stale")
        if latest.backlog_status in _FINALIZED_BACKLOG_STATUSES:
            return _finish_attempt(repo, job, "kept_local", "human_backlog_finalized")
        if job.winning_provider is not None:
            return _finish_attempt(
                repo,
                job,
                "succeeded",
                "partial_tier_succeeded",
                winning_provider=job.winning_provider,
                last_error=last_error,
                attempts=attempts,
            )
        return _finish_attempt(
            repo,
            job,
            "kept_local",
            "no_quality_gain",
            last_error=last_error,
            attempts=attempts,
        )
    except Exception as exc:
        err_msg = str(exc)[:240] or exc.__class__.__name__
        attempts += 1
        if attempts >= settings.enrichment_max_attempts:
            if job.winning_provider is not None:
                return _finish_attempt(
                    repo,
                    job,
                    "succeeded",
                    "partial_tier_succeeded",
                    winning_provider=job.winning_provider,
                    last_error=err_msg,
                    attempts=attempts,
                )
            return _finish_attempt(
                repo,
                job,
                "exhausted",
                "internal_error",
                last_error=err_msg,
                attempts=attempts,
            )
        return _retry_attempt(
            repo,
            job,
            settings,
            provider_index=job.provider_index,
            attempts=attempts,
            last_error=err_msg,
        )


class SqliteEnrichmentWorker:
    # shortcut: single-process SQLite worker; upgrade to external broker only if scaling
    # multi-process beyond fold3.
    queue_backend_name: Literal["sqlite", "tinyjobs"] = "sqlite"

    def __init__(
        self,
        settings: Settings,
        repo: ReceiptRepository,
        pipeline: ReceiptPipeline,
        registry: ProviderRegistry,
    ) -> None:
        self.settings = settings
        self.repo = repo
        self.pipeline = pipeline
        self.registry = registry
        self._cond = threading.Condition()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._dirty = False

    def _ensure_worker_locked(self) -> None:
        self._stop_event.clear()
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(
            target=self._run_loop,
            name="rana-enrichment-worker",
            daemon=True,
        )
        self._thread.start()

    def start(self) -> None:
        self.repo.initialize()
        self.repo.reset_interrupted_enrichment_jobs()
        with self._cond:
            self._dirty = True
            self._ensure_worker_locked()
            self._cond.notify_all()

    def stop(self, timeout_s: float = 5.0) -> None:
        with self._cond:
            self._stop_event.set()
            self._cond.notify_all()
            thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout_s)
        with self._cond:
            if self._thread is not None and not self._thread.is_alive():
                self._thread = None

    @asynccontextmanager
    async def lifespan_context(self) -> AsyncIterator[None]:
        self.start()
        try:
            yield
        finally:
            await run_in_threadpool(self.stop, 5.0)

    def enqueue(
        self,
        receipt_id: int,
        image_sha256: str,
        *,
        trigger_reason: str,
        providers: Sequence[str],
        force: bool = False,
    ) -> bool:
        enqueued = self.repo.enqueue_enrichment_job(
            receipt_id,
            image_sha256,
            trigger_reason=trigger_reason,
            providers=providers,
            force=force,
        )
        if enqueued:
            with self._cond:
                self._dirty = True
                self._cond.notify_all()
        return enqueued

    def on_database_restored(self) -> None:
        self.repo.reset_interrupted_enrichment_jobs()
        with self._cond:
            self._dirty = True
            self._cond.notify_all()

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            claimed = self.repo.claim_due_enrichment_job(
                now_epoch=time.time(),
                lease_s=self.settings.enrichment_lease_s,
            )
            if claimed is not None:
                try:
                    execute_enrichment_attempt(
                        claimed,
                        settings=self.settings,
                        repo=self.repo,
                        pipeline=self.pipeline,
                        registry=self.registry,
                    )
                except Exception:
                    _LOGGER.exception(
                        "Unhandled error in SqliteEnrichmentWorker for receipt %s",
                        claimed.receipt_id,
                    )
                continue

            next_due = self.repo.next_enrichment_due_epoch()
            with self._cond:
                if self._stop_event.is_set():
                    break
                if self._dirty:
                    self._dirty = False
                    continue
                if next_due is None:
                    self._cond.wait()
                else:
                    wait_s = max(0.005, next_due - time.time())
                    self._cond.wait(timeout=wait_s)
                self._dirty = False


def build_enrichment_worker(
    settings: Settings,
    repo: ReceiptRepository,
    pipeline: ReceiptPipeline,
    registry: ProviderRegistry,
) -> EnrichmentWorker:
    match settings.enrichment_queue:
        case "sqlite":
            return SqliteEnrichmentWorker(settings, repo, pipeline, registry)
        case "tinyjobs":
            from rana.enrichment_tinyjobs import TinyJobsEnrichmentWorker

            return TinyJobsEnrichmentWorker(settings, repo, pipeline, registry)
        case _:
            raise ValueError(f"Unknown enrichment queue: {settings.enrichment_queue!r}")
