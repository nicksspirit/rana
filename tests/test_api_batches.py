from __future__ import annotations

import time
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rana.app import create_app
from rana.config import Settings
from rana.providers import ProviderRegistry
from rana.schemas import ReceiptExtraction
from rana.storage import ReceiptRepository
from tests.conftest import (
    StubProvider,
    default_extraction,
    make_blank_image,
    make_readable_image,
)


def _wait_for_batch(client: TestClient, batch_id: int, timeout_s: float = 15.0) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        res = client.get(f"/api/batches/{batch_id}")
        assert res.status_code == 200
        body = res.json()
        if body["status"] not in {"queued", "running"}:
            return body
        time.sleep(0.05)
    raise AssertionError(f"Batch {batch_id} did not settle within {timeout_s}s")


def test_folder_batch_intake_shared_queue_duplicates_and_skips(
    app_factory, tmp_path: Path
) -> None:
    # Arrange: pre-ingest one receipt so batch detects duplicate against existing DB
    existing_img = make_readable_image(fmt="PNG", seed=1)
    folder = tmp_path / "batch_inbox"
    folder.mkdir()
    (folder / "existing.png").write_bytes(existing_img)
    fresh_img = make_readable_image(fmt="JPEG", seed=2)
    (folder / "fresh.jpg").write_bytes(fresh_img)
    (folder / "fresh_copy.jpg").write_bytes(fresh_img)  # in-batch duplicate
    (folder / "notes.txt").write_text("not a receipt", encoding="utf-8")
    (folder / ".DS_Store").write_bytes(b"\x00\x00\x00\x01")
    macosx = folder / "__MACOSX"
    macosx.mkdir()
    (macosx / "._fresh.jpg").write_bytes(b"\x00\x05\x16\x07appledouble")

    def _handler(data: bytes, mime: str, _timeout: float) -> ReceiptExtraction:
        if mime == "application/pdf":
            return ReceiptExtraction(
                raw_text="random non receipt text here", readable=True
            )
        return default_extraction(merchant="BATCH GROCER", total=14.25)

    (folder / "stray_non_receipt.pdf").write_bytes(b"%PDF-1.4\n%stray")

    client, _, _ = app_factory(providers={"ocria-nano": StubProvider(handler=_handler)})
    pre = client.post(
        "/api/receipts", files={"file": ("existing.png", existing_img, "image/png")}
    )
    assert pre.status_code == 201
    existing_id = pre.json()["id"]

    # Act
    start = client.post("/api/batches", json={"folder_path": str(folder)})
    assert start.status_code == 201
    batch_id = start.json()["id"]
    done = _wait_for_batch(client, batch_id)

    # Assert: .DS_Store and __MACOSX/._* were ignored
    assert done["status"] == "completed"
    counts = done["counts"]
    assert counts["total"] == 5
    assert counts["processed"] == 5
    assert counts["succeeded"] == 1
    assert counts["duplicates"] == 2
    assert counts["skipped"] == 2
    assert counts["failed"] == 0

    by_name = {it["filename"]: it for it in done["items"]}
    assert by_name["fresh.jpg"]["status"] == "completed"
    assert by_name["fresh_copy.jpg"]["status"] == "duplicate"
    assert by_name["existing.png"]["status"] == "duplicate"
    assert by_name["existing.png"]["receipt_id"] == existing_id
    assert by_name["notes.txt"]["status"] == "skipped"
    assert by_name["notes.txt"]["reason"]
    assert by_name["stray_non_receipt.pdf"]["status"] == "skipped"
    assert by_name["stray_non_receipt.pdf"]["receipt_id"] is not None

    listing = client.get("/api/batches")
    assert listing.status_code == 200
    assert listing.json()["total"] == 1


def test_invalid_batch_folder_returns_400(app_factory, tmp_path: Path) -> None:
    client, _, _ = app_factory()
    res = client.post(
        "/api/batches", json={"folder_path": str(tmp_path / "does_not_exist")}
    )
    assert res.status_code == 400


def test_batch_failure_isolation_single_crash_retry_vs_no_bad_photo_retry(
    app_factory, tmp_path: Path
) -> None:
    # Arrange
    folder = tmp_path / "retry_inbox"
    folder.mkdir()
    blank_img = make_blank_image(fmt="PNG")
    flaky_img = make_readable_image(fmt="PNG", seed=11)
    always_crash_img = make_readable_image(fmt="PNG", seed=12)
    good_img = make_readable_image(fmt="PNG", seed=13)

    (folder / "01_blank.png").write_bytes(blank_img)
    (folder / "02_flaky.png").write_bytes(flaky_img)
    (folder / "03_crash.png").write_bytes(always_crash_img)
    (folder / "04_good.png").write_bytes(good_img)

    seen_sizes: dict[int, int] = {}

    def _handler(data: bytes, _mime: str, _timeout: float) -> ReceiptExtraction:
        seen_sizes[len(data)] = seen_sizes.get(len(data), 0) + 1
        if len(data) == len(flaky_img) and seen_sizes[len(data)] == 1:
            raise RuntimeError("transient OCR hiccup")
        if len(data) == len(always_crash_img):
            raise RuntimeError("persistent provider outage")
        return default_extraction(merchant="ISOLATED MARKET", total=9.99)

    client, _, _ = app_factory(providers={"ocria-nano": StubProvider(handler=_handler)})

    # Act
    start = client.post("/api/batches", json={"folder_path": str(folder)})
    assert start.status_code == 201
    done = _wait_for_batch(client, start.json()["id"])

    # Assert
    assert done["status"] == "completed_with_errors"
    by_name = {it["filename"]: it for it in done["items"]}

    # Bad/blank photo: deterministic unreadable, 0 retries (attempts == 1)
    assert by_name["01_blank.png"]["status"] == "unreadable"
    assert by_name["01_blank.png"]["attempts"] == 1
    assert by_name["01_blank.png"]["receipt_id"] is not None

    # Flaky item: 1 automatic retry -> succeeded on attempt 2
    assert by_name["02_flaky.png"]["status"] == "completed"
    assert by_name["02_flaky.png"]["attempts"] == 2

    # Persistent crash: retried once then marked failed (attempts == 2) without halting
    # 04_good
    assert by_name["03_crash.png"]["status"] == "failed"
    assert by_name["03_crash.png"]["attempts"] == 2
    assert "persistent provider outage" in (by_name["03_crash.png"]["reason"] or "")

    # Remaining item completed cleanly
    assert by_name["04_good.png"]["status"] == "completed"
    assert by_name["04_good.png"]["attempts"] == 1


def test_mid_batch_crash_resume_is_idempotent(tmp_path: Path) -> None:
    # Arrange: create a batch with 3 files, simulate 1 completed + 1 interrupted
    # 'processing' + 1 'pending'
    folder = tmp_path / "resume_inbox"
    folder.mkdir()
    img1 = make_readable_image(fmt="PNG", seed=21)
    img2 = make_readable_image(fmt="PNG", seed=22)
    img3 = make_readable_image(fmt="PNG", seed=23)
    f1 = folder / "01_done.png"
    f2 = folder / "02_interrupted.png"
    f3 = folder / "03_pending.png"
    f1.write_bytes(img1)
    f2.write_bytes(img2)
    f3.write_bytes(img3)

    db_path = tmp_path / "rana.db"
    repo = ReceiptRepository(db_path)
    repo.initialize()
    existing_rec = repo.create_receipt(
        status="ok",
        unreadable_reason=None,
        image_path="already.png",
        image_size_bytes=len(img1),
        image_sha256="already-sha",
        mime_type="image/png",
        provider="ocria-nano",
        fallback_from=None,
        enrichment_error=None,
        extraction=default_extraction(merchant="ALREADY DONE", total=5.0),
        chunks=(),
    )
    batch = repo.create_batch(
        folder_path=str(folder),
        provider=None,
        files=[(str(f1), f1.name), (str(f2), f2.name), (str(f3), f3.name)],
    )
    item_by_name = {it.filename: it for it in batch.items}
    repo.update_batch_item(
        item_by_name["01_done.png"].id,
        status="completed",
        attempts=1,
        receipt_id=existing_rec.id,
    )
    # Simulate mid-flight crash on item 2
    claimed = repo.claim_next_pending_batch_item(batch.id)
    assert claimed is not None and claimed.filename == "02_interrupted.png"

    stub = StubProvider()
    settings = Settings(db_path=db_path, image_dir=tmp_path / "receipt_images")
    registry = ProviderRegistry({"ocria-nano": stub})
    app = create_app(settings=settings, registry=registry)

    # Act: startup lifespan automatically resets 'processing' -> 'pending' and resumes!
    with TestClient(app, client=("127.0.0.1", 50000)) as client:
        done = _wait_for_batch(client, batch.id)
        receipts = client.get("/api/receipts").json()["receipts"]

        # Assert: only 2 items were OCR'd (01_done was NOT re-processed)
        assert done["status"] == "completed"
        assert done["counts"]["succeeded"] == 3
        assert len(stub.calls) == 2
        assert len(receipts) == 3

        # Explicit resume on completed batch is a safe no-op
        resumed = client.post(f"/api/batches/{batch.id}/resume")
        assert resumed.status_code == 200
        assert len(stub.calls) == 2


def test_batch_folder_root_confinement_and_symlink_skip(
    app_factory, tmp_path: Path
) -> None:
    allowed_root = tmp_path / "allowed"
    allowed_root.mkdir()
    inside = allowed_root / "inbox"
    inside.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.jpg").write_bytes(make_readable_image())
    (inside / "ok.jpg").write_bytes(make_readable_image())
    try:
        (inside / "link.jpg").symlink_to(outside / "secret.jpg")
    except OSError:
        pass

    client, _, _ = app_factory(batch_root_dir=allowed_root)

    rejected = client.post("/api/batches", json={"folder_path": str(outside)})
    assert rejected.status_code == 400

    accepted = client.post("/api/batches", json={"folder_path": str(inside)})
    assert accepted.status_code == 201
    done = _wait_for_batch(client, accepted.json()["id"])
    assert done["counts"]["total"] == 1
    assert done["counts"]["succeeded"] == 1


def test_real_two_file_pdf_and_jpg_batch_smoke(
    app_factory, real_ocria_provider, tmp_path: Path
) -> None:
    zip_path = (
        Path(__file__).resolve().parent.parent / "data" / "more_sample_reciepts.zip"
    )
    if not zip_path.is_file():
        pytest.skip("more_sample_reciepts.zip not available")

    folder = tmp_path / "real_batch"
    folder.mkdir()
    with zipfile.ZipFile(zip_path) as zf:
        clean_names = [
            n
            for n in sorted(zf.namelist())
            if "__MACOSX" not in n
            and not Path(n).name.startswith("._")
            and not n.endswith("/")
        ]
        pdfs = sorted(
            (n for n in clean_names if n.lower().endswith(".pdf")),
            key=lambda n: zf.getinfo(n).file_size,
        )[:1]
        jpgs = sorted(
            (n for n in clean_names if n.lower().endswith(".jpg")),
            key=lambda n: zf.getinfo(n).file_size,
        )[:1]
        assert len(pdfs) == 1 and len(jpgs) == 1
        for name in [*pdfs, *jpgs]:
            (folder / Path(name).name).write_bytes(zf.read(name))

    client, _, _ = app_factory(providers={"ocria-nano": real_ocria_provider})
    start = client.post("/api/batches", json={"folder_path": str(folder)})
    assert start.status_code == 201

    done = _wait_for_batch(client, start.json()["id"], timeout_s=240.0)
    assert done["counts"]["total"] == 2
    assert done["counts"]["processed"] == 2
    assert done["counts"]["failed"] == 0
    assert done["counts"]["succeeded"] == 2
