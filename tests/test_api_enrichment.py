from __future__ import annotations

import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from rana.app import create_app
from rana.backup import create_paired_backup, restore_paired_backup
from rana.config import EnrichmentQueueBackend, Settings
from rana.enrichment import build_enrichment_worker
from rana.filestore import LocalFileStore
from rana.pipeline import ReceiptPipeline
from rana.providers import ProviderRegistry, ReceiptProvider
from rana.schemas import LineItem, ReceiptExtraction
from rana.storage import ReceiptRepository
from tests.conftest import (
    StubProvider,
    make_blank_image,
    make_readable_image,
)


def _mismatched_local_extraction() -> ReceiptExtraction:
    return ReceiptExtraction(
        raw_text="WINCO\n100 Main St\n2026-03-15\nMILK 5.00\nTOTAL 12.50",
        merchant="WinCo",
        address="100 Main St",
        receipt_date="2026-03-15",
        total=12.50,
        line_items=[LineItem(name="MILK", price=5.00, raw_line="MILK 5.00")],
    )


def _reconciled_cloud_extraction() -> ReceiptExtraction:
    return ReceiptExtraction(
        raw_text="WINCO\n100 Main St\n2026-03-15\nMILK 5.00\nBREAD 7.50\nTOTAL 12.50",
        merchant="WinCo",
        address="100 Main St",
        receipt_date="2026-03-15",
        total=12.50,
        line_items=[
            LineItem(name="MILK", price=5.00, raw_line="MILK 5.00"),
            LineItem(name="BREAD", price=7.50, raw_line="BREAD 7.50"),
        ],
    )


def _wait_for_receipt(
    client: TestClient,
    receipt_id: int,
    predicate: Callable[[dict[str, Any]], bool],
    *,
    timeout_s: float = 8.0,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last: dict[str, Any] = {}
    while time.monotonic() < deadline:
        resp = client.get(f"/api/receipts/{receipt_id}")
        assert resp.status_code == 200
        last = resp.json()
        if predicate(last):
            return last
        time.sleep(0.02)
    raise AssertionError(f"Timed out waiting for receipt {receipt_id}; last={last}")


def _build_enrichment_app(
    tmp_path: Path,
    *,
    backend: EnrichmentQueueBackend,
    providers: dict[str, ReceiptProvider],
    enrichment_mode: str = "auto",
    enrichment_max_attempts: int = 4,
    enrichment_backoff_base_s: float = 0.03,
    enrichment_backoff_max_s: float = 0.1,
    enrichment_lease_s: float = 5.0,
) -> tuple[Settings, ProviderRegistry, ReceiptRepository, LocalFileStore, Any]:
    settings = Settings(
        db_path=tmp_path / "rana.db",
        image_dir=tmp_path / "receipt_images",
        enrichment_queue=backend,
        enrichment_mode=enrichment_mode,  # type: ignore[arg-type]
        enrichment_providers=("ollama-cloud", "mistral-ocr"),
        enrichment_max_attempts=enrichment_max_attempts,
        enrichment_backoff_base_s=enrichment_backoff_base_s,
        enrichment_backoff_max_s=enrichment_backoff_max_s,
        enrichment_lease_s=enrichment_lease_s,
    )
    registry = ProviderRegistry(providers)
    repo = ReceiptRepository(settings.db_path)
    store = LocalFileStore(settings.image_dir)
    pipe = ReceiptPipeline(settings, store, repo, registry)
    app = create_app(
        settings=settings,
        pipeline=pipe,
        registry=registry,
        file_store=store,
    )
    return settings, registry, repo, store, app


@pytest.mark.parametrize("backend", ["sqlite", "tinyjobs"])
def test_auto_enqueue_and_enrich_on_totals_mismatch(
    tmp_path: Path, backend: EnrichmentQueueBackend
) -> None:
    local = StubProvider(
        name="ocria-nano", kind="local", result=_mismatched_local_extraction()
    )
    ollama = StubProvider(
        name="ollama-cloud", kind="cloud", result=_reconciled_cloud_extraction()
    )
    mistral = StubProvider(name="mistral-ocr", kind="cloud")
    _, _, _, _, app = _build_enrichment_app(
        tmp_path,
        backend=backend,
        providers={"ocria-nano": local, "ollama-cloud": ollama, "mistral-ocr": mistral},
    )

    with TestClient(app) as client:
        res = client.post(
            "/api/receipts",
            files={"file": ("r1.png", make_readable_image(seed=1), "image/png")},
        )
        assert res.status_code == 201
        rid = res.json()["id"]

        settled = _wait_for_receipt(
            client, rid, lambda r: r["enrichment_status"] == "enriched"
        )
        assert settled["provider"] == "ollama-cloud"
        assert settled["enrichment_label"] == "Enriched via ollama-cloud"
        assert settled["totals_mismatch"] is False
        assert len(settled["line_items"]) == 2
        assert len(ollama.calls) == 1
        assert len(mistral.calls) == 0


@pytest.mark.parametrize("backend", ["sqlite", "tinyjobs"])
@pytest.mark.parametrize(
    ("approve_in_flight", "expected_status", "expected_provider"),
    [(False, "enriched", "ollama-cloud"), (True, "kept_local", "ocria-nano")],
    ids=["enriched", "approved"],
)
def test_backlog_cloud_reprocess_is_explicit_and_deduplicated(
    tmp_path: Path,
    backend: EnrichmentQueueBackend,
    approve_in_flight: bool,
    expected_status: str,
    expected_provider: str,
) -> None:
    # Arrange: no automatic cloud processing; pause the explicit cloud attempt.
    started = threading.Event()
    release = threading.Event()

    def cloud_handler(_image: bytes, _mime: str, _timeout: float) -> ReceiptExtraction:
        started.set()
        if not release.wait(timeout=5):
            raise RuntimeError("test did not release the cloud provider")
        return _reconciled_cloud_extraction()

    cloud = StubProvider(name="ollama-cloud", kind="cloud", handler=cloud_handler)
    _, _, _, _, app = _build_enrichment_app(
        tmp_path,
        backend=backend,
        enrichment_mode="off",
        providers={
            "ocria-nano": StubProvider(
                name="ocria-nano", kind="local", result=_mismatched_local_extraction()
            ),
            "ollama-cloud": cloud,
        },
    )
    with TestClient(app) as client:
        uploaded = client.post(
            "/api/receipts",
            files={"file": ("r.png", make_readable_image(seed=2), "image/png")},
        ).json()
        url = f"/api/backlog/{uploaded['id']}"
        rechecked = client.post(f"{url}/reprocess")
        assert rechecked.json()["enrichment_status"] == "local_ok"
        assert not started.is_set()

        # Act: queue explicit enrichment and submit again while the provider is busy.
        try:
            first = client.post(f"{url}/reprocess-cloud")
            assert started.wait(timeout=5)
            duplicate = client.post(f"{url}/reprocess-cloud")
            if approve_in_flight:
                assert client.post(f"{url}/approve").status_code == 200
        finally:
            release.set()
        settled = _wait_for_receipt(
            client, uploaded["id"], lambda r: r["enrichment_status"] == expected_status
        )

    # Assert
    assert first.status_code == duplicate.status_code == 202
    assert duplicate.json()["enrichment_status"] == "enriching"
    assert len(cloud.calls) == 1
    assert settled["provider"] == expected_provider
    assert settled["image_sha256"] == uploaded["image_sha256"]


def test_backlog_cloud_reprocess_requires_configured_cloud_provider(
    tmp_path: Path,
) -> None:
    # Arrange
    _, _, _, _, app = _build_enrichment_app(
        tmp_path,
        backend="sqlite",
        enrichment_mode="off",
        providers={
            "ocria-nano": StubProvider(
                name="ocria-nano", kind="local", result=_mismatched_local_extraction()
            )
        },
    )
    with TestClient(app) as client:
        uploaded = client.post(
            "/api/receipts",
            files={"file": ("r.png", make_readable_image(seed=5), "image/png")},
        ).json()

        # Act
        result = client.post(f"/api/backlog/{uploaded['id']}/reprocess-cloud")

    # Assert
    assert result.status_code == 409
    assert result.json()["detail"] == "No cloud enrichment provider is configured"


@pytest.mark.parametrize("backend", ["sqlite", "tinyjobs"])
def test_explicit_cloud_provider_and_pixel_defect_skip_stage2(
    tmp_path: Path, backend: EnrichmentQueueBackend
) -> None:
    local = StubProvider(
        name="ocria-nano", kind="local", result=_mismatched_local_extraction()
    )
    ollama = StubProvider(
        name="ollama-cloud", kind="cloud", result=_reconciled_cloud_extraction()
    )
    _, _, repo, _, app = _build_enrichment_app(
        tmp_path,
        backend=backend,
        providers={"ocria-nano": local, "ollama-cloud": ollama},
    )

    with TestClient(app) as client:
        # 1) Explicit ?provider=ollama-cloud runs synchronously without Stage 2 enqueue
        res_explicit = client.post(
            "/api/receipts?provider=ollama-cloud",
            files={"file": ("r1.png", make_readable_image(seed=2), "image/png")},
        )
        assert res_explicit.status_code == 201
        assert res_explicit.json()["provider"] == "ollama-cloud"

        # 2) Blank pixel-defect image is rejected pre-OCR and never queued
        res_blank = client.post(
            "/api/receipts",
            files={"file": ("blank.png", make_blank_image(), "image/png")},
        )
        assert res_blank.status_code == 201
        blank_body = res_blank.json()
        assert blank_body["status"] == "unreadable"
        assert blank_body["enrichment_status"] == "local_ok"
        assert repo.list_recoverable_enrichment_jobs() == []


@pytest.mark.parametrize("backend", ["sqlite", "tinyjobs"])
def test_tier_escalation_to_mistral_ocr(
    tmp_path: Path, backend: EnrichmentQueueBackend
) -> None:
    local = StubProvider(
        name="ocria-nano", kind="local", result=_mismatched_local_extraction()
    )
    ollama = StubProvider(
        name="ollama-cloud",
        kind="cloud",
        error=ValueError("schema validation failed"),
    )
    mistral = StubProvider(
        name="mistral-ocr", kind="cloud", result=_reconciled_cloud_extraction()
    )
    _, _, _, _, app = _build_enrichment_app(
        tmp_path,
        backend=backend,
        providers={"ocria-nano": local, "ollama-cloud": ollama, "mistral-ocr": mistral},
    )

    with TestClient(app) as client:
        res = client.post(
            "/api/receipts",
            files={"file": ("r1.png", make_readable_image(seed=3), "image/png")},
        )
        assert res.status_code == 201
        rid = res.json()["id"]

        settled = _wait_for_receipt(
            client, rid, lambda r: r["enrichment_status"] == "enriched"
        )
        assert settled["provider"] == "mistral-ocr"
        assert settled["enrichment_label"] == "Enriched via mistral-ocr"
        assert len(ollama.calls) == 1
        assert len(mistral.calls) == 1


@pytest.mark.parametrize("backend", ["sqlite", "tinyjobs"])
def test_transient_network_error_backoff_recovery(
    tmp_path: Path, backend: EnrichmentQueueBackend
) -> None:
    local = StubProvider(
        name="ocria-nano", kind="local", result=_mismatched_local_extraction()
    )
    attempts = 0

    def _flaky_handler(_img: bytes, _mime: str, _timeout: float) -> ReceiptExtraction:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise ConnectionError("offline")
        return _reconciled_cloud_extraction()

    ollama = StubProvider(name="ollama-cloud", kind="cloud", handler=_flaky_handler)
    _, _, _, _, app = _build_enrichment_app(
        tmp_path,
        backend=backend,
        providers={"ocria-nano": local, "ollama-cloud": ollama},
    )

    with TestClient(app) as client:
        res = client.post(
            "/api/receipts",
            files={"file": ("r1.png", make_readable_image(seed=4), "image/png")},
        )
        assert res.status_code == 201
        rid = res.json()["id"]

        settled = _wait_for_receipt(
            client, rid, lambda r: r["enrichment_status"] == "enriched"
        )
        assert settled["provider"] == "ollama-cloud"
        assert attempts == 2


@pytest.mark.parametrize("backend", ["sqlite", "tinyjobs"])
@pytest.mark.parametrize(
    ("edit_during_cloud", "expected"),
    [
        (False, ("enriched", "ollama-cloud", "MILK", 5.0, False, False, 2)),
        (True, ("kept_local", "ocria-nano", "New milk", 6.25, True, True, 1)),
    ],
    ids=["retry", "human-edit"],
)
def test_partial_enrichment_respects_same_image_edits(
    tmp_path: Path,
    backend: EnrichmentQueueBackend,
    edit_during_cloud: bool,
    expected: tuple[str, str, str, float, bool, bool, int],
) -> None:
    # Arrange: the first cloud result improves the item sum but does not reconcile.
    partial = _reconciled_cloud_extraction().model_copy(update={"total": 14.0})
    in_second_provider = threading.Event()
    release_second_provider = threading.Event()
    second_calls = 0

    def second_provider(_img: bytes, _mime: str, _timeout: float) -> ReceiptExtraction:
        nonlocal second_calls
        second_calls += 1
        if second_calls == 1:
            in_second_provider.set()
            if not release_second_provider.wait(timeout=5):
                raise RuntimeError("test did not release cloud provider")
            raise ConnectionError("offline")
        return partial

    _, _, _, _, app = _build_enrichment_app(
        tmp_path,
        backend=backend,
        providers={
            "ocria-nano": StubProvider(
                name="ocria-nano", kind="local", result=_mismatched_local_extraction()
            ),
            "ollama-cloud": StubProvider(
                name="ollama-cloud", kind="cloud", result=partial
            ),
            "mistral-ocr": StubProvider(
                name="mistral-ocr", kind="cloud", handler=second_provider
            ),
        },
    )
    with TestClient(app) as client:
        uploaded = client.post(
            "/api/receipts",
            files={"file": ("partial.png", make_readable_image(seed=109), "image/png")},
        )
        assert uploaded.status_code == 201
        captured = uploaded.json()
        rid = captured["id"]
        item_id = captured["line_items"][0]["id"]

        # Act: let the paused second provider fail transiently after the optional edit.
        try:
            assert in_second_provider.wait(timeout=5)
            if edit_during_cloud:
                patched = client.patch(
                    f"/api/receipts/{rid}",
                    json={
                        "line_items": [{"id": item_id, "name": "New milk", "price": 6.25}]
                    },
                )
                assert patched.status_code == 200
        finally:
            release_second_provider.set()
        settled = _wait_for_receipt(
            client, rid, lambda r: r["enrichment_status"] in {"kept_local", "enriched"}
        )

    # Assert: an obsolete candidate is dropped; otherwise the partial win survives.
    assert settled["image_sha256"] == captured["image_sha256"]
    item = settled["line_items"][0]
    assert (
        settled["enrichment_status"],
        settled["provider"],
        item["name"],
        item["price"],
        item["name_manually_edited"],
        item["price_manually_edited"],
        second_calls,
    ) == expected


@pytest.mark.parametrize("backend", ["sqlite", "tinyjobs"])
def test_retake_sha256_cas_abort_and_requeue(
    tmp_path: Path, backend: EnrichmentQueueBackend
) -> None:
    local = StubProvider(
        name="ocria-nano", kind="local", result=_mismatched_local_extraction()
    )
    in_flight = threading.Event()
    release_first = threading.Event()
    img_a = make_readable_image(seed=10)
    img_b = make_readable_image(seed=11)
    call_num = 0

    def _cloud_handler(_img: bytes, _mime: str, _timeout: float) -> ReceiptExtraction:
        nonlocal call_num
        call_num += 1
        if call_num == 1:
            in_flight.set()
            release_first.wait(timeout=5.0)
            return ReceiptExtraction(
                raw_text="OLD READ\nMILK 5.00\nBREAD 7.50\nTOTAL 12.50",
                merchant="StaleOldMerchant",
                total=12.50,
                line_items=[
                    LineItem(name="MILK", price=5.00),
                    LineItem(name="BREAD", price=7.50),
                ],
            )
        return ReceiptExtraction(
            raw_text="NEW READ\nMILK 5.00\nBREAD 7.50\nTOTAL 12.50",
            merchant="FreshNewMerchant",
            total=12.50,
            line_items=[
                LineItem(name="MILK", price=5.00),
                LineItem(name="BREAD", price=7.50),
            ],
        )

    ollama = StubProvider(name="ollama-cloud", kind="cloud", handler=_cloud_handler)
    _, _, _, _, app = _build_enrichment_app(
        tmp_path,
        backend=backend,
        providers={"ocria-nano": local, "ollama-cloud": ollama},
    )

    with TestClient(app) as client:
        r1 = client.post(
            "/api/receipts", files={"file": ("a.png", img_a, "image/png")}
        ).json()
        rid = r1["id"]
        assert in_flight.wait(timeout=5.0)

        retake_resp = client.post(
            f"/api/receipts/{rid}/retake",
            files={"file": ("b.png", img_b, "image/png")},
        )
        assert retake_resp.status_code == 200
        sha_b = retake_resp.json()["image_sha256"]
        assert sha_b != r1["image_sha256"]

        release_first.set()

        settled = _wait_for_receipt(
            client,
            rid,
            lambda r: r["image_sha256"] == sha_b and r["enrichment_status"] == "enriched",
        )
        assert settled["merchant"] == "FreshNewMerchant"


@pytest.mark.parametrize("backend", ["sqlite", "tinyjobs"])
def test_backlog_finality_protects_confirmed_receipt(
    tmp_path: Path, backend: EnrichmentQueueBackend
) -> None:
    local = StubProvider(
        name="ocria-nano", kind="local", result=_mismatched_local_extraction()
    )
    in_flight = threading.Event()
    release_cloud = threading.Event()

    def _slow_cloud(_img: bytes, _mime: str, _timeout: float) -> ReceiptExtraction:
        in_flight.set()
        release_cloud.wait(timeout=5.0)
        return _reconciled_cloud_extraction()

    ollama = StubProvider(name="ollama-cloud", kind="cloud", handler=_slow_cloud)
    _, _, _, _, app = _build_enrichment_app(
        tmp_path,
        backend=backend,
        providers={"ocria-nano": local, "ollama-cloud": ollama},
    )

    with TestClient(app) as client:
        r1 = client.post(
            "/api/receipts",
            files={"file": ("r1.png", make_readable_image(seed=20), "image/png")},
        ).json()
        rid = r1["id"]
        assert in_flight.wait(timeout=5.0)

        approve = client.post(f"/api/backlog/{rid}/approve")
        assert approve.status_code == 200
        release_cloud.set()

        settled = _wait_for_receipt(
            client, rid, lambda r: r["enrichment_status"] == "kept_local"
        )
        assert settled["provider"] == "ocria-nano"
        assert settled["backlog_status"] == "confirmed"


@pytest.mark.parametrize("backend", ["sqlite", "tinyjobs"])
def test_midflight_delete_leaves_no_orphan_rows(
    tmp_path: Path, backend: EnrichmentQueueBackend
) -> None:
    local = StubProvider(
        name="ocria-nano", kind="local", result=_mismatched_local_extraction()
    )
    in_flight = threading.Event()
    release_cloud = threading.Event()

    def _slow_cloud(_img: bytes, _mime: str, _timeout: float) -> ReceiptExtraction:
        in_flight.set()
        release_cloud.wait(timeout=5.0)
        return _reconciled_cloud_extraction()

    ollama = StubProvider(name="ollama-cloud", kind="cloud", handler=_slow_cloud)
    _, _, repo, _, app = _build_enrichment_app(
        tmp_path,
        backend=backend,
        providers={"ocria-nano": local, "ollama-cloud": ollama},
    )

    with TestClient(app) as client:
        r1 = client.post(
            "/api/receipts",
            files={"file": ("r1.png", make_readable_image(seed=30), "image/png")},
        ).json()
        rid = r1["id"]
        assert in_flight.wait(timeout=5.0)

        del_resp = client.delete(f"/api/receipts/{rid}")
        assert del_resp.status_code == 200
        release_cloud.set()

        time.sleep(0.15)
        assert repo.get(rid) is None
        assert repo.list_recoverable_enrichment_jobs() == []


@pytest.mark.parametrize("backend", ["sqlite", "tinyjobs"])
def test_paired_backup_restore_recovers_queued_enrichment(
    tmp_path: Path, backend: EnrichmentQueueBackend
) -> None:
    src_dir = tmp_path / "src"
    dst_dir = tmp_path / "dst"
    local = StubProvider(
        name="ocria-nano", kind="local", result=_mismatched_local_extraction()
    )
    ollama = StubProvider(
        name="ollama-cloud", kind="cloud", result=_reconciled_cloud_extraction()
    )

    # Seed and enqueue on src with worker unstarted
    src_settings, src_reg, src_repo, src_store, _ = _build_enrichment_app(
        src_dir,
        backend=backend,
        providers={"ocria-nano": local, "ollama-cloud": ollama},
    )
    src_repo.initialize()
    src_pipe = ReceiptPipeline(src_settings, src_store, src_repo, src_reg)
    src_worker = build_enrichment_worker(src_settings, src_repo, src_pipe, src_reg)
    src_pipe.enrichment_worker = src_worker
    created, _ = src_pipe.ingest(make_readable_image(seed=40), filename="r1.png")
    assert created.enrichment_status == "queued"

    zip_bytes = create_paired_backup(src_settings.db_path, src_store)

    # Restore into dst and start worker via TestClient
    dst_settings, dst_reg, dst_repo, dst_store, dst_app = _build_enrichment_app(
        dst_dir,
        backend=backend,
        providers={"ocria-nano": local, "ollama-cloud": ollama},
    )
    dst_repo.initialize()
    restore_paired_backup(zip_bytes, dst_settings.db_path, dst_store, dst_repo)

    with TestClient(dst_app) as client:
        settled = _wait_for_receipt(
            client, created.id, lambda r: r["enrichment_status"] == "enriched"
        )
        assert settled["provider"] == "ollama-cloud"


def test_highlights_byte_cache_seam(tmp_path: Path) -> None:
    class _InMemoryByteCache:
        def __init__(self) -> None:
            self.store: dict[str, bytes] = {}

        def get(self, key: str) -> bytes | None:
            return self.store.get(key)

        def set(self, key: str, value: bytes, *, ttl_s: int | None = None) -> None:
            self.store[key] = value

    highlight_calls = 0

    def _hl_handler(_img: bytes) -> tuple[int, int, list[dict[str, Any]]]:
        nonlocal highlight_calls
        highlight_calls += 1
        return 400, 600, [{"x": 10, "y": 10, "w": 80, "h": 20, "text": "MILK"}]

    local = StubProvider(name="ocria-nano", kind="local", highlights_handler=_hl_handler)
    settings = Settings(
        db_path=tmp_path / "rana.db",
        image_dir=tmp_path / "receipt_images",
    )
    store = LocalFileStore(settings.image_dir)
    repo = ReceiptRepository(settings.db_path)
    repo.initialize()
    reg = ProviderRegistry({"ocria-nano": local})
    cache = _InMemoryByteCache()
    pipe = ReceiptPipeline(settings, store, repo, reg, cache=cache)

    rec, _ = pipe.ingest(make_readable_image(seed=50), filename="hl.png")
    first = pipe.get_highlights(rec.id)
    second = pipe.get_highlights(rec.id)
    assert highlight_calls == 1
    assert len(first.boxes) == 1
    assert len(second.boxes) == 1


def _get_job(repo: ReceiptRepository, receipt_id: int) -> dict[str, Any] | None:
    with repo._connect() as conn:
        row = conn.execute(
            "SELECT * FROM enrichment_jobs WHERE receipt_id = ?",
            (receipt_id,),
        ).fetchone()
        return dict(row) if row is not None else None


@pytest.mark.parametrize("backend", ["sqlite", "tinyjobs"])
def test_identical_local_and_cloud_unknown_items_stay_kept_local(
    tmp_path: Path, backend: EnrichmentQueueBackend
) -> None:
    ext = ReceiptExtraction(
        raw_text="STORE\n2026-03-15\nMYSTERY WIDGET 5.00\nTOTAL 5.00",
        merchant="Store",
        receipt_date="2026-03-15",
        total=5.00,
        line_items=[LineItem(name="MYSTERY WIDGET", price=5.00)],
    )
    local = StubProvider(name="ocria-nano", kind="local", result=ext)
    cloud = StubProvider(name="ollama-cloud", kind="cloud", result=ext)
    _, _, repo, _, app = _build_enrichment_app(
        tmp_path,
        backend=backend,
        providers={"ocria-nano": local, "ollama-cloud": cloud},
        enrichment_mode="always",
    )
    with TestClient(app) as client:
        res = client.post(
            "/api/receipts",
            files={"file": ("u.png", make_readable_image(seed=60), "image/png")},
        )
        assert res.status_code == 201
        rid = res.json()["id"]
        # Wait for job to settle; must stay kept_local because extraction is identical
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            job = _get_job(repo, rid)
            if job is not None and job["status"] == "kept_local":
                break
            time.sleep(0.05)
        job = _get_job(repo, rid)
        assert job is not None
        assert job["status"] == "kept_local"
        assert job["decision_reason"] == "no_quality_gain"


def test_sqlite_lease_expiry_reclaim_without_startup_reset(tmp_path: Path) -> None:
    local = StubProvider(
        name="ocria-nano", kind="local", result=_mismatched_local_extraction()
    )
    cloud = StubProvider(
        name="ollama-cloud", kind="cloud", result=_reconciled_cloud_extraction()
    )
    settings, reg, repo, store, _ = _build_enrichment_app(
        tmp_path,
        backend="sqlite",
        providers={"ocria-nano": local, "ollama-cloud": cloud},
        enrichment_lease_s=0.3,
    )
    repo.initialize()
    pipe = ReceiptPipeline(settings, store, repo, reg)
    rec, _ = pipe.ingest(make_readable_image(seed=61), filename="lease.png")
    repo.enqueue_enrichment_job(
        rec.id,
        rec.image_sha256,
        trigger_reason="unreconciled_local",
        providers=["ollama-cloud"],
    )
    # Simulate lease expiry without a startup reset or a sleep.
    now = time.time()
    claimed = repo.claim_due_enrichment_job(now_epoch=now, lease_s=0.1)
    assert claimed is not None
    reclaimed = repo.claim_due_enrichment_job(now_epoch=now + 1.0, lease_s=2.0)

    assert reclaimed is not None
    assert reclaimed.receipt_id == rec.id
    assert reclaimed.status == "running"
    assert reclaimed.attempt_token != claimed.attempt_token
    assert not repo.update_enrichment_provider_index(claimed, 1)
    assert repo.update_enrichment_provider_index(reclaimed, 1)


def test_paired_restore_invalidates_in_flight_attempt_token(tmp_path: Path) -> None:
    # Arrange
    settings, reg, repo, store, _ = _build_enrichment_app(
        tmp_path,
        backend="sqlite",
        providers={
            "ocria-nano": StubProvider(
                name="ocria-nano", kind="local", result=_mismatched_local_extraction()
            ),
        },
    )
    pipe = ReceiptPipeline(settings, store, repo, reg)
    receipt, _ = pipe.ingest(make_readable_image(seed=73), filename="restore.png")
    assert repo.enqueue_enrichment_job(
        receipt.id,
        receipt.image_sha256,
        trigger_reason="restore_test",
        providers=("ollama-cloud",),
    )
    claimed = repo.claim_due_enrichment_job(now_epoch=time.time(), lease_s=30)
    assert claimed is not None
    backup = create_paired_backup(settings.db_path, store)

    # Act
    restore_paired_backup(backup, settings.db_path, store, repo)

    # Assert
    assert not repo.update_enrichment_provider_index(claimed, 1)
    assert len(repo.list_recoverable_enrichment_jobs()) == 1


def test_next_enrichment_due_epoch_ignores_zero_lease_running_row(
    tmp_path: Path,
) -> None:
    repo = ReceiptRepository(tmp_path / "rana.db")
    repo.initialize()
    store = LocalFileStore(tmp_path / "receipt_images")
    reg = ProviderRegistry(
        {
            "ocria-nano": StubProvider(
                name="ocria-nano",
                kind="local",
                result=_mismatched_local_extraction(),
            )
        }
    )
    pipe = ReceiptPipeline(
        Settings(db_path=tmp_path / "rana.db", image_dir=tmp_path / "receipt_images"),
        store,
        repo,
        reg,
    )
    rec, _ = pipe.ingest(make_readable_image(seed=62), filename="due.png")
    repo.enqueue_enrichment_job(
        rec.id,
        rec.image_sha256,
        trigger_reason="test",
        providers=["ollama-cloud"],
    )
    with repo._write_transaction() as conn:
        conn.execute(
            "UPDATE enrichment_jobs SET status = 'running', lease_expires_at = 0.0 "
            "WHERE receipt_id = ?",
            (rec.id,),
        )
    assert repo.next_enrichment_due_epoch() is None


def test_tier0_win_preserved_when_tier1_hits_transient_error(tmp_path: Path) -> None:
    from rana.enrichment import execute_enrichment_attempt

    local = StubProvider(
        name="ocria-nano",
        kind="local",
        result=ReceiptExtraction(
            raw_text="STORE\nTOTAL 12.50",
            merchant="Store",
            total=12.50,
            line_items=[],
        ),
    )
    # Tier 0 improves (adds 1 item), still not reconciled (5.00 != 12.50)
    tier0 = StubProvider(
        name="ollama-cloud",
        kind="cloud",
        result=_mismatched_local_extraction(),
    )
    # Tier 1 raises transient TimeoutError
    tier1 = StubProvider(
        name="mistral-ocr",
        kind="cloud",
        error=TimeoutError("tier1 offline"),
    )
    settings, reg, repo, store, _ = _build_enrichment_app(
        tmp_path,
        backend="sqlite",
        providers={"ocria-nano": local, "ollama-cloud": tier0, "mistral-ocr": tier1},
        enrichment_max_attempts=2,
        enrichment_backoff_base_s=0.0,
    )
    repo.initialize()
    pipe = ReceiptPipeline(settings, store, repo, reg)
    rec, _ = pipe.ingest(make_readable_image(seed=63), filename="tier0.png")
    repo.enqueue_enrichment_job(
        rec.id,
        rec.image_sha256,
        trigger_reason="unreconciled_local",
        providers=["ollama-cloud", "mistral-ocr"],
    )
    job1 = repo.claim_due_enrichment_job(now_epoch=time.time(), lease_s=5.0)
    assert job1 is not None
    outcome1 = execute_enrichment_attempt(
        job1, settings=settings, repo=repo, pipeline=pipe, registry=reg
    )
    assert outcome1.kind == "retry_transient"
    # Tier 0 win must already be committed on the receipt
    mid = repo.get(rec.id)
    assert mid is not None
    assert mid.provider == "ollama-cloud"

    # Attempt 2: Tier 1 times out and exhausts max_attempts -> resolves to succeeded!
    job2 = repo.claim_due_enrichment_job(now_epoch=time.time() + 1.0, lease_s=5.0)
    assert job2 is not None
    outcome2 = execute_enrichment_attempt(
        job2, settings=settings, repo=repo, pipeline=pipe, registry=reg
    )
    assert outcome2.kind == "succeeded"
    assert outcome2.winning_provider == "ollama-cloud"
    final_job = _get_job(repo, rec.id)
    assert final_job is not None
    assert final_job["status"] == "succeeded"


def test_unexpected_error_in_attempt_exhausts_cleanly(tmp_path: Path) -> None:
    from rana.enrichment import execute_enrichment_attempt

    local = StubProvider(
        name="ocria-nano", kind="local", result=_mismatched_local_extraction()
    )
    settings, reg, repo, store, _ = _build_enrichment_app(
        tmp_path,
        backend="sqlite",
        providers={"ocria-nano": local},
        enrichment_max_attempts=1,
    )
    repo.initialize()
    pipe = ReceiptPipeline(settings, store, repo, reg)
    rec, _ = pipe.ingest(make_readable_image(seed=64), filename="err.png")

    def _boom(_img: bytes, _mime: str) -> tuple[bytes, str]:
        raise RuntimeError("corrupt image header")

    pipe.prepare_cloud_image = _boom  # type: ignore[method-assign]
    repo.enqueue_enrichment_job(
        rec.id,
        rec.image_sha256,
        trigger_reason="unreconciled_local",
        providers=["ollama-cloud"],
    )
    job = repo.claim_due_enrichment_job(now_epoch=time.time(), lease_s=5.0)
    assert job is not None
    outcome = execute_enrichment_attempt(
        job, settings=settings, repo=repo, pipeline=pipe, registry=reg
    )
    assert outcome.kind == "exhausted"
    assert outcome.decision_reason == "internal_error"
    final_job = _get_job(repo, rec.id)
    assert final_job is not None
    assert final_job["status"] == "exhausted"


def test_tinyjobs_hot_restore_of_zero_job_sqlite_backup(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    dst_dir = tmp_path / "dst"
    local = StubProvider(
        name="ocria-nano", kind="local", result=_reconciled_cloud_extraction()
    )
    cloud = StubProvider(
        name="ollama-cloud", kind="cloud", result=_reconciled_cloud_extraction()
    )
    src_settings, src_reg, src_repo, src_store, _ = _build_enrichment_app(
        src_dir,
        backend="sqlite",
        providers={"ocria-nano": local, "ollama-cloud": cloud},
    )
    src_repo.initialize()
    src_pipe = ReceiptPipeline(src_settings, src_store, src_repo, src_reg)
    # 1 reconciled receipt -> 0 pending enrichment jobs, no rana_tj_* tables
    src_pipe.ingest(make_readable_image(seed=65), filename="r_ok.png")
    zip_bytes = create_paired_backup(src_settings.db_path, src_store)

    _, _, dst_repo, _, dst_app = _build_enrichment_app(
        dst_dir,
        backend="tinyjobs",
        providers={"ocria-nano": local, "ollama-cloud": cloud},
    )
    with TestClient(dst_app) as client:
        resp = client.post(
            "/api/backup/restore",
            files={"file": ("backup.zip", zip_bytes, "application/zip")},
        )
        assert resp.status_code == 200
        # Verify rana_tj_jobs table was reinstalled on the live DB
        with dst_repo._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='rana_tj_jobs'"
            ).fetchone()
            assert row is not None


@pytest.mark.parametrize("backend", ["sqlite", "tinyjobs"])
def test_stale_edit_item_id_rejects_entire_patch(
    tmp_path: Path, backend: EnrichmentQueueBackend
) -> None:
    # Arrange
    _, _, _, _, app = _build_enrichment_app(
        tmp_path,
        backend=backend,
        enrichment_mode="off",
        providers={
            "ocria-nano": StubProvider(
                name="ocria-nano", kind="local", result=_mismatched_local_extraction()
            ),
            "mistral-ocr": StubProvider(
                name="mistral-ocr", kind="cloud", result=_reconciled_cloud_extraction()
            ),
        },
    )
    with TestClient(app) as client:
        saved = client.post(
            "/api/receipts",
            files={"file": ("edit.png", make_readable_image(seed=71), "image/png")},
        ).json()
        url = f"/api/receipts/{saved['id']}"
        stale_id = saved["line_items"][0]["id"]
        current = client.post(f"{url}/reprocess?provider=mistral-ocr")
        assert current.status_code == 200
        current_id = current.json()["line_items"][0]["id"]
        assert stale_id != current_id

        # Act
        patch = client.patch(
            url,
            json={
                "merchant": "Not saved",
                "line_items": [
                    {"id": current_id, "price": 7.00},
                    {"id": stale_id, "position": 0, "price": 6.25},
                ],
            },
        )
        persisted = client.get(url).json()

    # Assert
    assert patch.status_code == 409
    assert "Receipt items changed" in patch.json()["detail"]
    assert persisted["merchant"] == "WinCo"
    assert persisted["is_manual_edit"] is False
    assert persisted["line_items"][0]["price"] == 5.00
    assert persisted["line_items"][0]["price_manually_edited"] is False


@pytest.mark.parametrize("backend", ["sqlite", "tinyjobs"])
def test_obsolete_worker_does_not_retry_a_sync_completed_job(
    tmp_path: Path, backend: EnrichmentQueueBackend
) -> None:
    # Arrange
    started = threading.Event()
    release = threading.Event()

    def transient_cloud(_img: bytes, _mime: str, _timeout: float) -> ReceiptExtraction:
        started.set()
        assert release.wait(timeout=5)
        raise ConnectionError("transient failure from obsolete attempt")

    ollama = StubProvider(name="ollama-cloud", kind="cloud", handler=transient_cloud)
    _, _, repo, _, app = _build_enrichment_app(
        tmp_path,
        backend=backend,
        providers={
            "ocria-nano": StubProvider(
                name="ocria-nano", kind="local", result=_mismatched_local_extraction()
            ),
            "ollama-cloud": ollama,
            "mistral-ocr": StubProvider(
                name="mistral-ocr", kind="cloud", result=_reconciled_cloud_extraction()
            ),
        },
    )
    with TestClient(app) as client:
        saved = client.post(
            "/api/receipts",
            files={"file": ("stale.png", make_readable_image(seed=72), "image/png")},
        ).json()
        rid = saved["id"]

        # Act: complete a synchronous reprocess before the old attempt returns.
        try:
            assert started.wait(timeout=5)
            updated = client.post(f"/api/receipts/{rid}/reprocess?provider=mistral-ocr")
            assert updated.status_code == 200
        finally:
            release.set()
    job = _get_job(repo, rid)
    receipt = repo.get(rid)

    # Assert: the driver has shut down after handling the obsolete attempt.
    assert job is not None
    assert job["status"] == "succeeded"
    assert job["decision_reason"] == "manual_sync_enrich"
    assert receipt is not None
    assert receipt.enrichment_status == "enriched"
    assert receipt.provider == "mistral-ocr"
    assert len(ollama.calls) == 1


def test_sync_enrich_marks_active_job_succeeded(tmp_path: Path) -> None:
    local = StubProvider(
        name="ocria-nano", kind="local", result=_mismatched_local_extraction()
    )
    cloud = StubProvider(
        name="ollama-cloud", kind="cloud", result=_reconciled_cloud_extraction()
    )
    _, _, repo, _, app = _build_enrichment_app(
        tmp_path,
        backend="sqlite",
        providers={"ocria-nano": local, "ollama-cloud": cloud},
        enrichment_mode="off",
    )
    with TestClient(app) as client:
        up = client.post(
            "/api/receipts",
            files={"file": ("sync.png", make_readable_image(seed=66), "image/png")},
        )
        assert up.status_code == 201
        rid = up.json()["id"]
        sha = up.json()["image_sha256"]
        repo.enqueue_enrichment_job(
            rid, sha, trigger_reason="queued", providers=["ollama-cloud"]
        )
        res = client.post(f"/api/receipts/{rid}/enrich?provider=ollama-cloud")
        assert res.status_code == 200
        job = _get_job(repo, rid)
        assert job is not None
        assert job["status"] == "succeeded"
        assert job["decision_reason"] == "manual_sync_enrich"


@pytest.mark.parametrize("backend", ["sqlite", "tinyjobs"])
def test_worker_restart_after_stop(
    tmp_path: Path, backend: EnrichmentQueueBackend
) -> None:
    local = StubProvider(
        name="ocria-nano", kind="local", result=_mismatched_local_extraction()
    )
    cloud = StubProvider(
        name="ollama-cloud", kind="cloud", result=_reconciled_cloud_extraction()
    )
    _, _, _, _, app = _build_enrichment_app(
        tmp_path,
        backend=backend,
        providers={"ocria-nano": local, "ollama-cloud": cloud},
    )
    with TestClient(app):
        pass
    # Second lifespan cycle must start cleanly without AppClosedError
    with TestClient(app) as client:
        res = client.get("/api/receipts")
        assert res.status_code == 200
