from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import json
import os
import resource
import signal
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Sequence
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import httpx
import uvicorn
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# ---------------------------------------------------------------------------
# Deterministic Fixtures & Protocol Fake Providers (Zero Mocks)
# ---------------------------------------------------------------------------


def make_bench_image(seed: int, *, width: int = 120, height: int = 160) -> bytes:
    """Create a tiny valid high-contrast PNG receipt image deterministically."""
    img = Image.new("RGB", (width, height), (252, 252, 252))
    draw = ImageDraw.Draw(img)
    y = 12
    idx = 0
    while y < height - 16:
        bar_w = width - 44 - ((idx + seed) % 4) * 8
        draw.rectangle([10, y, 10 + max(30, bar_w), y + 5], fill=(15, 15, 15))
        draw.rectangle([width - 30, y, width - 8, y + 5], fill=(20, 20, 20))
        y += 16
        idx += 1
    draw.rectangle(
        [2 + (seed % 7), 2, 7 + (seed % 7), 7],
        fill=(10 + (seed % 30), 10, 10),
    )
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _mismatched_extraction(label: str = "WINCO") -> Any:
    from rana.schemas import LineItem, ReceiptExtraction

    return ReceiptExtraction(
        raw_text=f"{label}\n100 Main St\n2026-03-15\nMILK 8.00\nTOTAL 20.00",
        merchant=label,
        address="100 Main St",
        receipt_date="2026-03-15",
        total=20.00,
        line_items=[LineItem(name="MILK", price=8.00, raw_line="MILK 8.00")],
    )


def _reconciled_extraction(merchant: str = "WinCo") -> Any:
    from rana.schemas import LineItem, ReceiptExtraction

    return ReceiptExtraction(
        raw_text=(
            f"{merchant}\n100 Main St\n2026-03-15\nMILK 8.00\nBREAD 12.00\nTOTAL 20.00"
        ),
        merchant=merchant,
        address="100 Main St",
        receipt_date="2026-03-15",
        total=20.00,
        line_items=[
            LineItem(name="MILK", price=8.00, raw_line="MILK 8.00"),
            LineItem(name="BREAD", price=12.00, raw_line="BREAD 12.00"),
        ],
    )


class BenchLocalProvider:
    name = "ocria-nano"
    kind: Literal["local", "cloud"] = "local"

    def __init__(self, *, reconciled: bool = False) -> None:
        self._reconciled = reconciled

    def status(self) -> tuple[bool, str]:
        return True, "ready"

    def extract(
        self, image_bytes: bytes, mime_type: str, *, timeout_s: float = 30.0
    ) -> Any:
        if self._reconciled:
            return _reconciled_extraction("WinCo")
        return _mismatched_extraction("WinCo")


@dataclass
class BenchCloudProvider:
    name: str = "ollama-cloud"
    kind: Literal["local", "cloud"] = "cloud"
    delay_s: float = 0.008
    seed: int = 20261217
    delay_fn: Callable[[str, int], float] | None = None
    failure_fn: Callable[[str, int], Exception | None] | None = None
    merchant_fn: Callable[[str, int], str] | None = None
    on_enter_fn: Callable[[str, int], None] | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock)
    calls_by_sha: dict[str, int] = field(default_factory=dict)
    total_calls: int = 0

    def status(self) -> tuple[bool, str]:
        return True, "configured"

    def extract(
        self, image_bytes: bytes, mime_type: str, *, timeout_s: float = 30.0
    ) -> Any:
        sha = hashlib.sha256(image_bytes).hexdigest()
        with self._lock:
            self.total_calls += 1
            attempt = self.calls_by_sha.get(sha, 0) + 1
            self.calls_by_sha[sha] = attempt

        if self.on_enter_fn is not None:
            self.on_enter_fn(sha, attempt)

        delay = self.delay_fn(sha, attempt) if self.delay_fn else self.delay_s
        if delay > 0:
            time.sleep(delay)

        if self.failure_fn is not None:
            exc = self.failure_fn(sha, attempt)
            if exc is not None:
                raise exc

        merchant = self.merchant_fn(sha, attempt) if self.merchant_fn else "WinCo"
        return _reconciled_extraction(merchant)


# ---------------------------------------------------------------------------
# Helpers: Percentile, DB Queries, Setup, Busy Detection
# ---------------------------------------------------------------------------


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return round(ordered[lo] * (1.0 - frac) + ordered[hi] * frac, 3)


def _is_sqlite_busy(exc: BaseException) -> bool:
    if isinstance(exc, sqlite3.OperationalError):
        msg = str(exc).lower()
        return "locked" in msg or "busy" in msg
    return False


def _build_env(
    db_dir: Path,
    *,
    backend: Literal["sqlite", "tinyjobs"],
    cloud_provider: Any,
    enrichment_mode: Literal["off", "auto", "always"] = "auto",
    enrichment_max_attempts: int = 5,
    enrichment_backoff_base_s: float = 0.05,
    enrichment_backoff_max_s: float = 0.25,
    enrichment_lease_s: float = 60.0,
    local_reconciled: bool = False,
    providers_order: tuple[str, ...] = ("ollama-cloud",),
) -> tuple[Any, Any, Any, Any, Any, Any]:
    from rana.config import Settings
    from rana.enrichment import build_enrichment_worker
    from rana.filestore import LocalFileStore
    from rana.pipeline import ReceiptPipeline
    from rana.providers import ProviderRegistry
    from rana.storage import ReceiptRepository

    settings = Settings(
        db_path=db_dir / "rana.db",
        image_dir=db_dir / "receipt_images",
        enrichment_queue=backend,
        enrichment_mode=enrichment_mode,
        enrichment_providers=providers_order,
        enrichment_max_attempts=enrichment_max_attempts,
        enrichment_backoff_base_s=enrichment_backoff_base_s,
        enrichment_backoff_max_s=enrichment_backoff_max_s,
        enrichment_lease_s=enrichment_lease_s,
    )
    registry = ProviderRegistry(
        {
            "ocria-nano": BenchLocalProvider(reconciled=local_reconciled),
            "ollama-cloud": cloud_provider,
            "mistral-ocr": BenchCloudProvider(name="mistral-ocr", delay_s=0.005),
        }
    )
    repo = ReceiptRepository(settings.db_path)
    repo.initialize()
    store = LocalFileStore(settings.image_dir)
    pipe = ReceiptPipeline(settings, store, repo, registry)
    repo.seed_default_variants(pipe.embedder)
    worker = build_enrichment_worker(settings, repo, pipe, registry)
    pipe.enrichment_worker = worker
    return settings, repo, store, pipe, registry, worker


def _seed_mismatched_receipts(
    pipe: Any,
    count: int,
    *,
    seed_offset: int = 0,
    auto_enqueue: bool = False,
) -> list[Any]:
    saved_worker = pipe.enrichment_worker
    if not auto_enqueue:
        pipe.enrichment_worker = None
    receipts: list[Any] = []
    try:
        for i in range(count):
            img = make_bench_image(seed_offset + i)
            receipt, _ = pipe.ingest(
                img,
                filename=f"r_{seed_offset + i}.png",
                content_type="image/png",
            )
            receipts.append(receipt)
    finally:
        pipe.enrichment_worker = saved_worker
    return receipts


def _wait_until(
    predicate: Callable[[], bool],
    *,
    timeout_s: float = 30.0,
    poll_s: float = 0.015,
) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(poll_s)
    return predicate()


def _count_receipts_by_enrichment_status(repo: Any) -> dict[str, int]:
    counts: dict[str, int] = {}
    for r in repo.list_receipts(limit=500):
        key = str(r.enrichment_status)
        counts[key] = counts.get(key, 0) + 1
    return counts


def _query_enrichment_jobs(db_path: Path) -> list[dict[str, Any]]:
    with closing(sqlite3.connect(db_path, timeout=30.0)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT receipt_id, image_sha256, status, attempts, winning_provider, "
            "decision_reason FROM enrichment_jobs ORDER BY receipt_id"
        ).fetchall()
        return [dict(row) for row in rows]


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _read_rss_kb() -> int:
    statm = Path("/proc/self/statm")
    if statm.exists():
        parts = statm.read_text(encoding="utf-8").strip().split()
        if len(parts) >= 2:
            page_kb = os.sysconf("SC_PAGE_SIZE") // 1024
            return int(parts[1]) * page_kb
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


# ---------------------------------------------------------------------------
# Scenario 1: Burst Enqueue + Concurrent API Read/Write Contention
# ---------------------------------------------------------------------------


def run_scenario_1(backend: Literal["sqlite", "tinyjobs"], seed: int) -> dict[str, Any]:
    from rana.schemas import ReceiptPatchIn

    with tempfile.TemporaryDirectory(prefix=f"rana_s1_{backend}_") as tmp:
        db_dir = Path(tmp)
        cloud = BenchCloudProvider(delay_s=0.008, seed=seed)
        settings, repo, _store, pipe, _reg, worker = _build_env(
            db_dir, backend=backend, cloud_provider=cloud
        )
        receipts = _seed_mismatched_receipts(pipe, 100, seed_offset=1000)

        enqueue_ms: list[float] = []
        read_ms: list[float] = []
        write_ms: list[float] = []
        busy_errors = 0
        other_errors = 0
        err_lock = threading.Lock()
        stop_bg = threading.Event()
        start_barrier = threading.Barrier(5)

        def record_err(exc: BaseException) -> None:
            nonlocal busy_errors, other_errors
            with err_lock:
                if _is_sqlite_busy(exc):
                    busy_errors += 1
                else:
                    other_errors += 1

        def enqueuer() -> None:
            start_barrier.wait(timeout=10.0)
            for r in receipts:
                t0 = time.perf_counter()
                try:
                    worker.enqueue(
                        r.id,
                        r.image_sha256,
                        trigger_reason="totals_mismatch",
                        providers=settings.enrichment_providers,
                    )
                except BaseException as exc:
                    record_err(exc)
                enqueue_ms.append((time.perf_counter() - t0) * 1000.0)

        def reader() -> None:
            start_barrier.wait(timeout=10.0)
            while not stop_bg.is_set():
                t0 = time.perf_counter()
                try:
                    repo.list_receipts(limit=50)
                except BaseException as exc:
                    record_err(exc)
                read_ms.append((time.perf_counter() - t0) * 1000.0)
                time.sleep(0.002)

        def writer(offset: int) -> None:
            start_barrier.wait(timeout=10.0)
            idx = offset
            while not stop_bg.is_set():
                rid = receipts[idx % len(receipts)].id
                t0 = time.perf_counter()
                try:
                    pipe.patch_receipt(rid, ReceiptPatchIn(address=f"100 Main #{idx}"))
                except BaseException as exc:
                    record_err(exc)
                write_ms.append((time.perf_counter() - t0) * 1000.0)
                idx += 2
                time.sleep(0.004)

        worker.start()
        t_start = time.perf_counter()
        threads = [
            threading.Thread(target=enqueuer, daemon=True),
            threading.Thread(target=reader, daemon=True),
            threading.Thread(target=reader, daemon=True),
            threading.Thread(target=writer, args=(0,), daemon=True),
            threading.Thread(target=writer, args=(1,), daemon=True),
        ]
        try:
            for t in threads:
                t.start()
            settled = _wait_until(
                lambda: (
                    _count_receipts_by_enrichment_status(repo).get("enriched", 0) == 100
                ),
                timeout_s=120.0,
            )
            drain_s = time.perf_counter() - t_start
        finally:
            stop_bg.set()
            for t in threads:
                t.join(timeout=5.0)
            worker.stop(timeout_s=5.0)

        completed = _count_receipts_by_enrichment_status(repo).get("enriched", 0)
        dup_commits = sum(max(0, c - 1) for c in cloud.calls_by_sha.values())
        return {
            "sqlite_busy_errors": busy_errors,
            "other_errors": other_errors,
            "enqueue_p50_ms": _percentile(enqueue_ms, 50),
            "enqueue_p95_ms": _percentile(enqueue_ms, 95),
            "enqueue_p99_ms": _percentile(enqueue_ms, 99),
            "fg_read_p95_ms": _percentile(read_ms, 95),
            "fg_write_p95_ms": _percentile(write_ms, 95),
            "drain_s": round(drain_s, 3),
            "throughput_jobs_per_s": round(completed / max(drain_s, 0.001), 2),
            "completion_pct": round((completed / 100.0) * 100.0, 2),
            "duplicate_commits": dup_commits,
            "settled": settled,
        }


# ---------------------------------------------------------------------------
# Scenario 2: Flaky Network Backoff Storm
# ---------------------------------------------------------------------------


def run_scenario_2(backend: Literal["sqlite", "tinyjobs"], seed: int) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix=f"rana_s2_{backend}_") as tmp:
        db_dir = Path(tmp)
        sha_to_idx: dict[str, int] = {}

        def failure_fn(sha: str, attempt: int) -> Exception | None:
            idx = sha_to_idx[sha]
            if idx < 20:
                return None
            if idx < 32:
                return ConnectionError("offline") if attempt == 1 else None
            if idx < 38:
                return TimeoutError("gateway timeout") if attempt <= 2 else None
            return ConnectionError("persistent offline")

        cloud = BenchCloudProvider(delay_s=0.004, seed=seed, failure_fn=failure_fn)
        settings, repo, _store, pipe, _reg, worker = _build_env(
            db_dir,
            backend=backend,
            cloud_provider=cloud,
            enrichment_max_attempts=6,
            enrichment_backoff_base_s=0.05,
            enrichment_backoff_max_s=0.25,
        )
        receipts = _seed_mismatched_receipts(pipe, 40, seed_offset=2000)
        for idx, r in enumerate(receipts):
            sha_to_idx[r.image_sha256] = idx

        busy_errors = 0
        worker.start()
        t_start = time.perf_counter()
        try:
            for r in receipts:
                try:
                    worker.enqueue(
                        r.id,
                        r.image_sha256,
                        trigger_reason="totals_mismatch",
                        providers=settings.enrichment_providers,
                    )
                except BaseException as exc:
                    if _is_sqlite_busy(exc):
                        busy_errors += 1
                    else:
                        raise

            def _all_settled() -> bool:
                jobs = _query_enrichment_jobs(settings.db_path)
                return len(jobs) == 40 and all(
                    j["status"] in {"succeeded", "exhausted", "kept_local"} for j in jobs
                )

            _wait_until(_all_settled, timeout_s=30.0)
            drain_s = time.perf_counter() - t_start
        finally:
            worker.stop(timeout_s=5.0)

        jobs = _query_enrichment_jobs(settings.db_path)
        succeeded = sum(1 for j in jobs if j["status"] == "succeeded")
        exhausted = sum(1 for j in jobs if j["status"] == "exhausted")
        stuck = sum(1 for j in jobs if j["status"] not in {"succeeded", "exhausted"})

        expected_calls = 20 * 1 + 12 * 2 + 6 * 3 + 2 * 6  # 74
        dup_commits = 0
        for idx, r in enumerate(receipts):
            expected_for_r = (
                1 if idx < 20 else (2 if idx < 32 else (3 if idx < 38 else 6))
            )
            actual_for_r = cloud.calls_by_sha.get(r.image_sha256, 0)
            if actual_for_r > expected_for_r:
                dup_commits += actual_for_r - expected_for_r

        return {
            "completed_pct": round(((succeeded + exhausted) / 40.0) * 100.0, 2),
            "converged_succeeded": succeeded,
            "converged_exhausted": exhausted,
            "lost_or_stuck_jobs": stuck,
            "duplicate_commits": dup_commits,
            "total_attempts": cloud.total_calls,
            "expected_attempts": expected_calls,
            "drain_s": round(drain_s, 3),
            "sqlite_busy_errors": busy_errors,
        }


# ---------------------------------------------------------------------------
# Scenario 3: Slow Tail Latency + Foreground API Responsiveness (Uvicorn + httpx)
# ---------------------------------------------------------------------------


def run_scenario_3(backend: Literal["sqlite", "tinyjobs"], seed: int) -> dict[str, Any]:
    from rana.app import create_app

    with tempfile.TemporaryDirectory(prefix=f"rana_s3_{backend}_") as tmp:
        db_dir = Path(tmp)
        slow_delays: dict[str, float] = {}

        def delay_fn(sha: str, _attempt: int) -> float:
            return slow_delays.get(sha, 0.0)

        cloud = BenchCloudProvider(delay_s=0.0, seed=seed, delay_fn=delay_fn)
        settings, repo, _store, pipe, reg, worker = _build_env(
            db_dir, backend=backend, cloud_provider=cloud
        )
        receipts = _seed_mismatched_receipts(pipe, 20, seed_offset=3000)
        for idx, r in enumerate(receipts):
            slow_delays[r.image_sha256] = 0.25 + (idx / 19.0) * 0.30
        # Foreground uploads in Scenario 3 reconcile locally so they do not
        # auto-enqueue 20 extra unawaited background jobs on shutdown.
        reg.providers["ocria-nano"].reconciled = True

        app = create_app(
            settings=settings,
            pipeline=pipe,
            registry=reg,
            enrichment_worker=worker,
        )
        port = _pick_free_port()
        config = uvicorn.Config(
            app,
            host="127.0.0.1",
            port=port,
            log_level="error",
            access_log=False,
        )
        server = uvicorn.Server(config)
        srv_thread = threading.Thread(target=server.run, daemon=True)
        srv_thread.start()

        base_url = f"http://127.0.0.1:{port}"
        get_ms: list[float] = []
        post_ms: list[float] = []
        http_errors = 0

        try:
            ready = _wait_until(lambda: bool(server.started), timeout_s=10.0, poll_s=0.02)
            if not ready:
                raise RuntimeError("uvicorn failed to start in Scenario 3")

            t_start = time.perf_counter()
            for r in receipts:
                worker.enqueue(
                    r.id,
                    r.image_sha256,
                    trigger_reason="totals_mismatch",
                    providers=settings.enrichment_providers,
                )

            async def _run_concurrent_load() -> None:
                nonlocal http_errors

                async def _worker(worker_idx: int, client: httpx.AsyncClient) -> None:
                    nonlocal http_errors
                    for i in range(10):
                        t0 = time.perf_counter()
                        resp = await client.get("/api/receipts")
                        get_ms.append((time.perf_counter() - t0) * 1000.0)
                        if resp.status_code != 200:
                            http_errors += 1

                        if (worker_idx * 10 + i) % 3 == 0:
                            img = make_bench_image(3500 + worker_idx * 10 + i)
                            t1 = time.perf_counter()
                            post_resp = await client.post(
                                "/api/receipts",
                                files={
                                    "file": (
                                        f"fg_{worker_idx}_{i}.png",
                                        img,
                                        "image/png",
                                    )
                                },
                                params={"provider": "ocria-nano"},
                            )
                            post_ms.append((time.perf_counter() - t1) * 1000.0)
                            if post_resp.status_code not in (200, 201):
                                http_errors += 1

                async with httpx.AsyncClient(base_url=base_url, timeout=10.0) as client:
                    await asyncio.gather(*(_worker(w, client) for w in range(6)))

            asyncio.run(_run_concurrent_load())

            _wait_until(
                lambda: (
                    sum(
                        1
                        for j in _query_enrichment_jobs(settings.db_path)
                        if j["receipt_id"] <= receipts[-1].id
                        and j["status"] == "succeeded"
                    )
                    == 20
                ),
                timeout_s=30.0,
            )
            drain_s = time.perf_counter() - t_start
        finally:
            server.should_exit = True
            srv_thread.join(timeout=8.0)

        completed = sum(
            1
            for j in _query_enrichment_jobs(settings.db_path)
            if j["receipt_id"] <= receipts[-1].id and j["status"] == "succeeded"
        )
        return {
            "get_p50_ms": _percentile(get_ms, 50),
            "get_p95_ms": _percentile(get_ms, 95),
            "get_p99_ms": _percentile(get_ms, 99),
            "post_p95_ms": _percentile(post_ms, 95),
            "http_errors": http_errors,
            "completed_jobs": completed,
            "drain_s": round(drain_s, 3),
        }


# ---------------------------------------------------------------------------
# Scenario 4: Idempotency, Retake SHA-256 Race & Mid-Flight Delete
# ---------------------------------------------------------------------------


def run_scenario_4(backend: Literal["sqlite", "tinyjobs"], seed: int) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix=f"rana_s4_{backend}_") as tmp:
        db_dir = Path(tmp)
        entered_events: dict[str, threading.Event] = {}
        release_events: dict[str, threading.Event] = {}
        stale_shas: set[str] = set()
        worker_errors: list[str] = []

        def on_enter(sha: str, _attempt: int) -> None:
            ev = entered_events.get(sha)
            if ev is not None:
                ev.set()
            rel = release_events.get(sha)
            if rel is not None:
                rel.wait(timeout=10.0)

        def merchant_fn(sha: str, _attempt: int) -> str:
            return "STALE_SHA_A" if sha in stale_shas else "VALID_WINCO"

        cloud = BenchCloudProvider(
            delay_s=0.015,
            seed=seed,
            on_enter_fn=on_enter,
            merchant_fn=merchant_fn,
        )
        settings, repo, _store, pipe, _reg, worker = _build_env(
            db_dir, backend=backend, cloud_provider=cloud
        )
        group_a = _seed_mismatched_receipts(pipe, 10, seed_offset=4100)
        group_b = _seed_mismatched_receipts(pipe, 10, seed_offset=4200)
        group_c = _seed_mismatched_receipts(pipe, 10, seed_offset=4300)

        worker.start()
        try:
            # 4a: 10 receipts x 5 rapid concurrent duplicate enqueues
            for r in group_a:
                barrier = threading.Barrier(5)

                def _dup_enq(rec: Any = r, bar: threading.Barrier = barrier) -> None:
                    bar.wait(timeout=5.0)
                    worker.enqueue(
                        rec.id,
                        rec.image_sha256,
                        trigger_reason="totals_mismatch",
                        providers=settings.enrichment_providers,
                    )

                ts = [threading.Thread(target=_dup_enq, daemon=True) for _ in range(5)]
                for t in ts:
                    t.start()
                for t in ts:
                    t.join(timeout=5.0)

            _wait_until(
                lambda: all(
                    (got := repo.get(r.id)) is not None
                    and got.enrichment_status == "enriched"
                    for r in group_a
                ),
                timeout_s=15.0,
            )

            # 4b: 10 receipts retaken mid-flight while old-SHA enrichment is running
            new_shas: dict[int, str] = {}
            for idx, r in enumerate(group_b):
                old_sha = r.image_sha256
                stale_shas.add(old_sha)
                entered = threading.Event()
                release = threading.Event()
                entered_events[old_sha] = entered
                release_events[old_sha] = release

                worker.enqueue(
                    r.id,
                    old_sha,
                    trigger_reason="totals_mismatch",
                    providers=settings.enrichment_providers,
                )
                if not entered.wait(timeout=10.0):
                    worker_errors.append(f"4b_enter_timeout_{r.id}")
                    release.set()
                    continue

                new_img = make_bench_image(4500 + idx)
                retaken = pipe.retake(
                    r.id,
                    new_img,
                    filename=f"retake_{idx}.png",
                    content_type="image/png",
                )
                new_shas[r.id] = retaken.image_sha256
                release.set()

            _wait_until(
                lambda: all(
                    (got := repo.get(r.id)) is not None
                    and got.image_sha256 == new_shas.get(r.id)
                    and got.enrichment_status == "enriched"
                    for r in group_b
                ),
                timeout_s=20.0,
            )

            # 4c: 10 receipts deleted mid-flight
            for r in group_c:
                sha = r.image_sha256
                entered = threading.Event()
                release = threading.Event()
                entered_events[sha] = entered
                release_events[sha] = release

                worker.enqueue(
                    r.id,
                    sha,
                    trigger_reason="totals_mismatch",
                    providers=settings.enrichment_providers,
                )
                if not entered.wait(timeout=10.0):
                    worker_errors.append(f"4c_enter_timeout_{r.id}")
                    release.set()
                    continue

                try:
                    pipe.delete_receipt(r.id)
                except BaseException as exc:
                    worker_errors.append(f"4c_delete_err_{r.id}:{exc}")
                finally:
                    release.set()

            # Verify worker stays alive by enqueueing one sentinel receipt
            sentinel = _seed_mismatched_receipts(pipe, 1, seed_offset=4900)[0]
            worker.enqueue(
                sentinel.id,
                sentinel.image_sha256,
                trigger_reason="totals_mismatch",
                providers=settings.enrichment_providers,
            )
            sentinel_ok = _wait_until(
                lambda: (
                    (got := repo.get(sentinel.id)) is not None
                    and got.enrichment_status == "enriched"
                ),
                timeout_s=10.0,
            )
            if not sentinel_ok:
                worker_errors.append("4c_sentinel_failed")
        finally:
            for ev in release_events.values():
                ev.set()
            worker.stop(timeout_s=5.0)

        dup_commits = sum(
            max(0, cloud.calls_by_sha.get(r.image_sha256, 0) - 1) for r in group_a
        )
        cas_stale_overwrites = 0
        valid_b = 0
        for r in group_b:
            got = repo.get(r.id)
            if got is None:
                continue
            if got.merchant == "STALE_SHA_A":
                cas_stale_overwrites += 1
            if (
                got.image_sha256 == new_shas.get(r.id)
                and got.enrichment_status == "enriched"
            ):
                valid_b += 1

        valid_a = sum(
            1
            for r in group_a
            if (got := repo.get(r.id)) is not None and got.enrichment_status == "enriched"
        )
        deleted_ids = {r.id for r in group_c}
        orphan_rows = sum(
            1
            for j in _query_enrichment_jobs(settings.db_path)
            if j["receipt_id"] in deleted_ids
        )

        return {
            "duplicate_commits": dup_commits,
            "cas_stale_overwrites": cas_stale_overwrites,
            "orphan_errors": len(worker_errors),
            "orphan_enrichment_rows": orphan_rows,
            "valid_completions": valid_a + valid_b,
        }


# ---------------------------------------------------------------------------
# Scenario 5: Real SIGKILL Crash & Restart Recovery
# ---------------------------------------------------------------------------


def _run_child_sigkill(
    backend: Literal["sqlite", "tinyjobs"],
    db_dir: Path,
    seed: int,
    mode: Literal["start", "recover"],
) -> None:
    attempts_log = db_dir / "attempts.jsonl"
    inflight_flag = db_dir / "inflight.flag"
    log_lock = threading.Lock()

    def on_enter(sha: str, attempt: int) -> None:
        with log_lock:
            with attempts_log.open("a", encoding="utf-8") as fh:
                fh.write(
                    json.dumps({"sha": sha, "attempt": attempt, "t": time.time()}) + "\n"
                )
            if mode == "start":
                inflight_flag.write_text(sha, encoding="utf-8")

    cloud = BenchCloudProvider(delay_s=0.35, seed=seed, on_enter_fn=on_enter)
    settings, repo, _store, _pipe, _reg, worker = _build_env(
        db_dir,
        backend=backend,
        cloud_provider=cloud,
        enrichment_lease_s=2.0,
    )
    worker.start()
    try:
        if mode == "start":
            time.sleep(30.0)
        else:
            _wait_until(
                lambda: (
                    _count_receipts_by_enrichment_status(repo).get("enriched", 0) == 12
                ),
                timeout_s=30.0,
            )
    finally:
        worker.stop(timeout_s=5.0)


def run_scenario_5(backend: Literal["sqlite", "tinyjobs"], seed: int) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix=f"rana_s5_{backend}_") as tmp:
        db_dir = Path(tmp)
        cloud = BenchCloudProvider(delay_s=0.0, seed=seed)
        settings, repo, _store, pipe, _reg, worker = _build_env(
            db_dir,
            backend=backend,
            cloud_provider=cloud,
            enrichment_lease_s=2.0,
        )
        receipts = _seed_mismatched_receipts(pipe, 12, seed_offset=5000)
        for r in receipts:
            worker.enqueue(
                r.id,
                r.image_sha256,
                trigger_reason="totals_mismatch",
                providers=settings.enrichment_providers,
            )

        inflight_flag = db_dir / "inflight.flag"
        attempts_log = db_dir / "attempts.jsonl"

        proc1 = subprocess.Popen(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--_child-sigkill",
                "--backend",
                backend,
                "--db-dir",
                str(db_dir),
                "--seed",
                str(seed),
                "--mode",
                "start",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        in_flight_at_kill = 0
        try:
            ready = _wait_until(
                lambda: (
                    inflight_flag.exists()
                    and any(
                        j["status"] == "running"
                        for j in _query_enrichment_jobs(settings.db_path)
                    )
                ),
                timeout_s=15.0,
                poll_s=0.02,
            )
            if not ready:
                raise RuntimeError(f"Child did not reach in-flight state ({backend})")
            # Let it stay briefly mid-flight, then SIGKILL
            time.sleep(0.05)
            in_flight_at_kill = sum(
                1
                for j in _query_enrichment_jobs(settings.db_path)
                if j["status"] == "running"
            )
            os.kill(proc1.pid, signal.SIGKILL)
            proc1.wait(timeout=5.0)
        finally:
            if proc1.poll() is None:
                proc1.kill()
                proc1.wait(timeout=5.0)
            if proc1.stderr is not None:
                proc1.stderr.close()

        t_kill = time.perf_counter()
        proc2 = subprocess.Popen(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--_child-sigkill",
                "--backend",
                backend,
                "--db-dir",
                str(db_dir),
                "--seed",
                str(seed),
                "--mode",
                "recover",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        try:
            proc2.wait(timeout=30.0)
        finally:
            if proc2.poll() is None:
                proc2.kill()
                proc2.wait(timeout=5.0)
            if proc2.stderr is not None:
                proc2.stderr.close()

        recovery_time_s = time.perf_counter() - t_kill
        completed = _count_receipts_by_enrichment_status(repo).get("enriched", 0)
        jobs = _query_enrichment_jobs(settings.db_path)
        stuck = sum(1 for j in jobs if j["status"] != "succeeded")

        inflight_sha = (
            inflight_flag.read_text(encoding="utf-8").strip()
            if inflight_flag.exists()
            else ""
        )
        attempts_by_sha: dict[str, int] = {}
        if attempts_log.exists():
            for line in attempts_log.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                sha = json.loads(line)["sha"]
                attempts_by_sha[sha] = attempts_by_sha.get(sha, 0) + 1
        # Only the exact SHA interrupted mid-flight by SIGKILL may run twice (c == 2).
        duplicate_commits = sum(
            1
            for sha, count in attempts_by_sha.items()
            if (sha == inflight_sha and count != 2)
            or (sha != inflight_sha and count != 1)
        )

        return {
            "recovery_mechanism": (
                "startup_reset" if backend == "sqlite" else "lease_reap"
            ),
            "total_jobs": 12,
            "in_flight_at_kill": in_flight_at_kill,
            "reclaimed_and_completed": completed,
            "lost_or_stuck_jobs": stuck,
            "recovery_time_s": round(recovery_time_s, 3),
            "duplicate_commits": duplicate_commits,
        }


# ---------------------------------------------------------------------------
# Scenario 6: Paired ZIP Backup & Restore Consistency
# ---------------------------------------------------------------------------


def run_scenario_6(backend: Literal["sqlite", "tinyjobs"], seed: int) -> dict[str, Any]:
    from rana.backup import create_paired_backup, restore_paired_backup

    with tempfile.TemporaryDirectory(prefix=f"rana_s6_{backend}_") as tmp:
        root = Path(tmp)
        src_dir = root / "src"
        dst_dir = root / "dst"
        cross_dir = root / "cross"
        src_dir.mkdir()
        dst_dir.mkdir()
        cross_dir.mkdir()

        cloud_src = BenchCloudProvider(delay_s=0.005, seed=seed)
        settings_src, repo_src, store_src, pipe_src, _reg_src, worker_src = _build_env(
            src_dir, backend=backend, cloud_provider=cloud_src
        )
        receipts = _seed_mismatched_receipts(pipe_src, 15, seed_offset=6000)
        for r in receipts:
            worker_src.enqueue(
                r.id,
                r.image_sha256,
                trigger_reason="totals_mismatch",
                providers=settings_src.enrichment_providers,
            )

        queued_before = sum(
            1
            for j in _query_enrichment_jobs(settings_src.db_path)
            if j["status"] == "queued"
        )
        zip_bytes = create_paired_backup(settings_src.db_path, store_src)

        cloud_dst = BenchCloudProvider(delay_s=0.005, seed=seed)
        settings_dst, repo_dst, store_dst, _pipe_dst, _reg_dst, worker_dst = _build_env(
            dst_dir, backend=backend, cloud_provider=cloud_dst
        )
        restore_paired_backup(zip_bytes, settings_dst.db_path, store_dst, repo_dst)
        survived_after = sum(
            1
            for j in _query_enrichment_jobs(settings_dst.db_path)
            if j["status"] == "queued"
        )

        worker_dst.on_database_restored()
        worker_dst.start()
        try:
            _wait_until(
                lambda: (
                    _count_receipts_by_enrichment_status(repo_dst).get("enriched", 0)
                    == 15
                ),
                timeout_s=20.0,
            )
        finally:
            worker_dst.stop(timeout_s=5.0)

        completed_after = _count_receipts_by_enrichment_status(repo_dst).get(
            "enriched", 0
        )
        badge_ok = all(
            r.enrichment_status == "enriched" for r in repo_dst.list_receipts(limit=50)
        )

        # Cross-backend check: restore backup under the opposite backend
        other_backend: Literal["sqlite", "tinyjobs"] = (
            "tinyjobs" if backend == "sqlite" else "sqlite"
        )
        cloud_cross = BenchCloudProvider(delay_s=0.005, seed=seed)
        settings_x, repo_x, store_x, _pipe_x, _reg_x, worker_x = _build_env(
            cross_dir, backend=other_backend, cloud_provider=cloud_cross
        )
        restore_paired_backup(zip_bytes, settings_x.db_path, store_x, repo_x)
        worker_x.on_database_restored()
        worker_x.start()
        try:
            cross_ok = _wait_until(
                lambda: (
                    _count_receipts_by_enrichment_status(repo_x).get("enriched", 0) == 15
                ),
                timeout_s=20.0,
            )
        finally:
            worker_x.stop(timeout_s=5.0)

        return {
            "zip_size_kb": round(len(zip_bytes) / 1024.0, 2),
            "queued_before_backup": queued_before,
            "survived_after_restore": survived_after,
            "completed_after_restore": completed_after,
            "badge_consistency_ok": badge_ok,
            "cross_backend_ok": cross_ok,
        }


# ---------------------------------------------------------------------------
# Scenario 7: Idle Overhead & Memory Footprint
# ---------------------------------------------------------------------------


def _run_child_idle(
    backend: Literal["sqlite", "tinyjobs"],
    db_dir: Path,
    seed: int,
) -> None:
    trace_lock = threading.Lock()
    tracking_active = False
    counts = {"reads": 0, "write_txns": 0, "dml_stmts": 0}
    orig_connect = sqlite3.connect

    def _trace_sql(sql: str) -> None:
        if not tracking_active:
            return
        head = sql.lstrip().split(None, 1)[0].upper() if sql.strip() else ""
        with trace_lock:
            if head in {"SELECT", "PRAGMA", "EXPLAIN"}:
                counts["reads"] += 1
            elif head == "BEGIN":
                counts["write_txns"] += 1
            elif head in {"INSERT", "UPDATE", "DELETE", "REPLACE"}:
                counts["dml_stmts"] += 1

    def _wrapped_connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        conn = orig_connect(*args, **kwargs)
        conn.set_trace_callback(_trace_sql)
        return conn

    sqlite3.connect = _wrapped_connect  # type: ignore[assignment]

    baseline_rss_kb = _read_rss_kb()
    cloud = BenchCloudProvider(delay_s=0.0, seed=seed)
    _settings, _repo, _store, _pipe, _reg, worker = _build_env(
        db_dir, backend=backend, cloud_provider=cloud
    )
    worker.start()
    try:
        time.sleep(0.25)
        tracking_active = True
        r0 = resource.getrusage(resource.RUSAGE_SELF)
        cpu0 = time.process_time()
        time.sleep(5.0)
        cpu1 = time.process_time()
        r1 = resource.getrusage(resource.RUSAGE_SELF)
        tracking_active = False
        idle_rss_kb = _read_rss_kb()
    finally:
        worker.stop(timeout_s=5.0)

    payload = {
        "idle_reads": counts["reads"],
        "idle_write_txns": counts["write_txns"],
        "idle_dml_stmts": counts["dml_stmts"],
        "wakeups_per_sec": round((r1.ru_nvcsw - r0.ru_nvcsw) / 5.0, 2),
        "cpu_time_ms": round((cpu1 - cpu0) * 1000.0, 2),
        "process_rss_kb": idle_rss_kb,
        "rss_delta_kb": idle_rss_kb - baseline_rss_kb,
    }
    print(json.dumps(payload), flush=True)


def run_scenario_7(backend: Literal["sqlite", "tinyjobs"], seed: int) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix=f"rana_s7_{backend}_") as tmp:
        db_dir = Path(tmp)
        proc = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--_child-idle",
                "--backend",
                backend,
                "--db-dir",
                str(db_dir),
                "--seed",
                str(seed),
            ],
            capture_output=True,
            text=True,
            timeout=25.0,
            check=True,
        )
        return dict(json.loads(proc.stdout.strip().splitlines()[-1]))


# ---------------------------------------------------------------------------
# Runner & Markdown Scorecard
# ---------------------------------------------------------------------------


_SCENARIOS: dict[
    int, tuple[str, Callable[[Literal["sqlite", "tinyjobs"], int], dict[str, Any]]]
] = {
    1: ("Burst Enqueue + Contention", run_scenario_1),
    2: ("Flaky Network Backoff Storm", run_scenario_2),
    3: ("Slow Tail + API Responsiveness", run_scenario_3),
    4: ("Idempotency, Retake & Delete", run_scenario_4),
    5: ("Real SIGKILL Crash & Recovery", run_scenario_5),
    6: ("Paired ZIP Backup & Restore", run_scenario_6),
    7: ("Idle Overhead & Memory Footprint", run_scenario_7),
}


def _check_invariants(results: dict[str, dict[int, dict[str, Any]]]) -> list[str]:
    failures: list[str] = []
    for backend, scen_map in results.items():
        if 1 in scen_map:
            s1 = scen_map[1]
            if s1["completion_pct"] != 100.0 or s1["duplicate_commits"] != 0:
                failures.append(f"{backend} S1 invariant failed: {s1}")
        if 2 in scen_map:
            s2 = scen_map[2]
            if s2["lost_or_stuck_jobs"] != 0 or s2["completed_pct"] != 100.0:
                failures.append(f"{backend} S2 invariant failed: {s2}")
        if 3 in scen_map:
            s3 = scen_map[3]
            if s3["http_errors"] != 0 or s3["completed_jobs"] != 20:
                failures.append(f"{backend} S3 invariant failed: {s3}")
        if 4 in scen_map:
            s4 = scen_map[4]
            if (
                s4["cas_stale_overwrites"] != 0
                or s4["duplicate_commits"] != 0
                or s4["orphan_enrichment_rows"] != 0
                or s4["valid_completions"] != 20
            ):
                failures.append(f"{backend} S4 invariant failed: {s4}")
        if 5 in scen_map:
            s5 = scen_map[5]
            if (
                s5["lost_or_stuck_jobs"] != 0
                or s5["reclaimed_and_completed"] != 12
                or s5["duplicate_commits"] != 0
            ):
                failures.append(f"{backend} S5 invariant failed: {s5}")
        if 6 in scen_map:
            s6 = scen_map[6]
            if (
                s6["survived_after_restore"] != 15
                or s6["completed_after_restore"] != 15
                or not s6["badge_consistency_ok"]
                or not s6["cross_backend_ok"]
            ):
                failures.append(f"{backend} S6 invariant failed: {s6}")
    return failures


def format_markdown_report(
    results: dict[str, dict[int, dict[str, Any]]],
    *,
    backends: list[Literal["sqlite", "tinyjobs"]],
    scenarios: list[int],
    seed: int,
) -> str:
    lines = [
        "# Enrichment Queue Multi-Load Reliability Benchmark",
        "",
        f"- **Seed:** `{seed}`",
        f"- **Backends:** `{', '.join(backends)}`",
        f"- **Scenarios:** `{', '.join(str(s) for s in scenarios)}`",
        "",
    ]
    for sid in scenarios:
        title, _ = _SCENARIOS[sid]
        lines.append(f"## Scenario {sid}: {title}")
        lines.append("")
        header = "| Metric | " + " | ".join(f"`{b}`" for b in backends) + " |"
        sep = "|---|" + "|".join("---:" for _ in backends) + "|"
        lines.extend([header, sep])
        keys = list(results[backends[0]][sid].keys())
        for k in keys:
            vals = " | ".join(str(results[b][sid].get(k, "—")) for b in backends)
            lines.append(f"| `{k}` | {vals} |")
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="7-scenario multi-load reliability benchmark for enrichment queues."
    )
    parser.add_argument("--backends", default="sqlite,tinyjobs")
    parser.add_argument("--scenarios", default="1,2,3,4,5,6,7")
    parser.add_argument("--seed", type=int, default=20261217)
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--md-out", type=Path, default=None)
    parser.add_argument("--_child-sigkill", action="store_true")
    parser.add_argument("--_child-idle", action="store_true")
    parser.add_argument("--backend", choices=["sqlite", "tinyjobs"], default="sqlite")
    parser.add_argument("--db-dir", type=Path, default=None)
    parser.add_argument("--mode", choices=["start", "recover"], default="start")
    args = parser.parse_args()

    if args._child_sigkill:
        assert args.db_dir is not None
        _run_child_sigkill(args.backend, args.db_dir, args.seed, args.mode)
        return 0

    if args._child_idle:
        assert args.db_dir is not None
        _run_child_idle(args.backend, args.db_dir, args.seed)
        return 0

    backends: list[Literal["sqlite", "tinyjobs"]] = [
        b.strip()  # type: ignore[misc]
        for b in args.backends.split(",")
        if b.strip() in {"sqlite", "tinyjobs"}
    ]
    scenarios = [int(s.strip()) for s in args.scenarios.split(",") if s.strip()]

    results: dict[str, dict[int, dict[str, Any]]] = {b: {} for b in backends}
    for sid in scenarios:
        title, fn = _SCENARIOS[sid]
        for backend in backends:
            print(f"[bench] Scenario {sid} ({title}) [{backend}]...", file=sys.stderr)
            results[backend][sid] = fn(backend, args.seed)

    md = format_markdown_report(
        results, backends=backends, scenarios=scenarios, seed=args.seed
    )
    print(md)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md + "\n", encoding="utf-8")

    failures = _check_invariants(results)
    if failures:
        for msg in failures:
            print(f"INVARIANT FAILURE: {msg}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
