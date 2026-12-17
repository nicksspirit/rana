from __future__ import annotations

import logging
import os
import stat
import threading
from pathlib import Path
from typing import Literal

from rana.pipeline import ReceiptPipeline
from rana.quality import NON_RECEIPT_REASON
from rana.schemas import BatchItemOut, BatchItemStatus, BatchOut, ReceiptOut
from rana.storage import ReceiptRepository, UnsupportedMediaError

_IGNORED_FILENAMES = frozenset({".DS_Store", "Thumbs.db", "desktop.ini"})
_BLOCKED_SYSTEM_DIRS = frozenset(
    {
        Path("/"),
        Path("/etc"),
        Path("/proc"),
        Path("/sys"),
        Path("/dev"),
        Path("/boot"),
        Path("/root"),
    }
)


class BatchFolderError(ValueError):
    """Raised when a batch folder path does not exist or is not a directory."""


def is_ignored_batch_entry(name: str) -> bool:
    return (
        not name
        or name == "__MACOSX"
        or name.startswith(".")
        or name.startswith("._")
        or name in _IGNORED_FILENAMES
    )


def discover_batch_files(folder_path: Path) -> tuple[tuple[str, str], ...]:
    """Deterministically discover files in a folder, ignoring OS metadata and __MACOSX."""
    if not folder_path.exists() or not folder_path.is_dir():
        raise BatchFolderError(
            f"Batch folder does not exist or is not a directory: {folder_path}"
        )

    discovered: list[tuple[str, str]] = []
    for root, dirnames, filenames in os.walk(folder_path, followlinks=False):
        dirnames[:] = sorted(
            d
            for d in dirnames
            if not is_ignored_batch_entry(d) and not (Path(root) / d).is_symlink()
        )
        for fname in sorted(filenames):
            if is_ignored_batch_entry(fname):
                continue
            full_path = Path(root) / fname
            if full_path.is_symlink() or not full_path.is_file():
                continue
            discovered.append((str(full_path), fname))
    discovered.sort(key=lambda pair: pair[0])
    return tuple(discovered)


def classify_batch_outcome(
    receipt: ReceiptOut, created: bool
) -> tuple[BatchItemStatus, str | None]:
    """Classify a pipeline result into a deterministic batch item status."""
    if not created:
        return "duplicate", f"Duplicate of receipt #{receipt.id}"
    if receipt.status == "unreadable":
        reason = receipt.unreadable_reason or "Unreadable receipt media"
        if NON_RECEIPT_REASON in reason:
            return "skipped", reason
        return "unreadable", reason
    return "completed", None


def plan_crash_outcome(attempt: int) -> Literal["retry", "fail"]:
    """Allow exactly one automatic retry for transient processing crashes."""
    return "retry" if attempt < 2 else "fail"


class BatchRunner:
    """Background worker managing resumable local-folder batch ingestion."""

    def __init__(
        self,
        repo: ReceiptRepository,
        pipeline: ReceiptPipeline,
        *,
        max_upload_bytes: int = 25 * 1024 * 1024,
        batch_root_dir: Path | None = None,
    ) -> None:
        self.repo = repo
        self.pipeline = pipeline
        self.max_upload_bytes = max_upload_bytes
        self.batch_root_dir = batch_root_dir
        self._cond = threading.Condition()
        self._pending_batches: list[int] = []
        self._active_batch_id: int | None = None
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None

    def _ensure_worker_locked(self) -> None:
        if self._worker is None or not self._worker.is_alive():
            self._stop_event.clear()
            self._worker = threading.Thread(
                target=self._run_loop, name="rana-batch-worker", daemon=True
            )
            self._worker.start()

    def enqueue(self, batch_id: int) -> None:
        with self._cond:
            if batch_id not in self._pending_batches:
                self._pending_batches.append(batch_id)
            self._ensure_worker_locked()
            self._cond.notify_all()

    def start_batch(self, folder_path: str, *, provider: str | None = None) -> BatchOut:
        try:
            target = Path(folder_path).expanduser().resolve(strict=True)
        except OSError as exc:
            raise BatchFolderError(
                f"Batch folder does not exist or is not accessible: {folder_path}"
            ) from exc
        if not target.is_dir():
            raise BatchFolderError(f"Batch folder is not a directory: {folder_path}")
        if self.batch_root_dir is not None:
            try:
                allowed_root = self.batch_root_dir.expanduser().resolve(strict=True)
            except OSError as exc:
                raise BatchFolderError(
                    (
                        f"Configured batch root directory is not accessible: "
                        f"{self.batch_root_dir}"
                    )
                ) from exc
            if not target.is_relative_to(allowed_root):
                raise BatchFolderError(f"Batch folder must be inside {allowed_root}")
        elif target in _BLOCKED_SYSTEM_DIRS:
            raise BatchFolderError(f"Refusing to scan system directory: {target}")
        files = discover_batch_files(target)
        batch = self.repo.create_batch(
            folder_path=str(target), provider=provider, files=files
        )
        if batch.counts.pending > 0:
            self.enqueue(batch.id)
        return batch

    def resume_incomplete(self) -> list[int]:
        batch_ids = self.repo.reset_interrupted_batch_items()
        for bid in batch_ids:
            self.enqueue(bid)
        return batch_ids

    def resume_batch(self, batch_id: int) -> BatchOut | None:
        with self._cond:
            if batch_id == self._active_batch_id or batch_id in self._pending_batches:
                return self.repo.get_batch(batch_id)
        batch = self.repo.mark_batch_resumed(batch_id)
        if batch is None:
            return None
        if batch.counts.pending > 0:
            self.enqueue(batch_id)
        return batch

    def shutdown(self, timeout: float = 5.0) -> None:
        with self._cond:
            self._stop_event.set()
            self._cond.notify_all()
            worker = self._worker
        if worker is not None and worker.is_alive():
            worker.join(timeout=timeout)

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            with self._cond:
                while not self._pending_batches and not self._stop_event.is_set():
                    self._cond.wait(timeout=0.5)
                if self._stop_event.is_set():
                    return
                batch_id = self._pending_batches.pop(0)
                self._active_batch_id = batch_id
            try:
                self._process_batch(batch_id)
            except Exception:
                logging.exception("Unexpected error processing batch %s", batch_id)
            finally:
                with self._cond:
                    self._active_batch_id = None

    def _process_batch(self, batch_id: int) -> None:
        batch = self.repo.get_batch(batch_id)
        if batch is None:
            return
        while not self._stop_event.is_set():
            item = self.repo.claim_next_pending_batch_item(batch_id)
            if item is None:
                break
            self._process_one_item(item, provider=batch.provider)
        if not self._stop_event.is_set():
            self.repo.finalize_batch_status(batch_id)

    def _process_one_item(self, item: BatchItemOut, *, provider: str | None) -> None:
        attempt = item.attempts + 1
        path = Path(item.file_path)
        try:
            st = path.stat(follow_symlinks=False)
        except OSError as exc:
            self.repo.update_batch_item(
                item.id,
                status="failed",
                attempts=attempt,
                reason=f"Could not read file: {exc}",
            )
            return

        if not stat.S_ISREG(st.st_mode):
            self.repo.update_batch_item(
                item.id,
                status="skipped",
                attempts=attempt,
                reason="Not a regular file",
            )
            return

        if st.st_size > self.max_upload_bytes:
            self.repo.update_batch_item(
                item.id,
                status="skipped",
                attempts=attempt,
                reason="File too large (max 25 MB)",
            )
            return

        try:
            data = path.read_bytes()
        except OSError as exc:
            self.repo.update_batch_item(
                item.id,
                status="failed",
                attempts=attempt,
                reason=f"Could not read file: {exc}",
            )
            return

        try:
            receipt, created = self.pipeline.ingest(
                data,
                filename=item.filename,
                provider=provider,
                raise_on_transient_crash=True,
            )
        except UnsupportedMediaError as exc:
            self.repo.update_batch_item(
                item.id,
                status="skipped",
                attempts=attempt,
                reason=str(exc),
            )
            return
        except Exception as exc:
            match plan_crash_outcome(attempt):
                case "retry":
                    self.repo.requeue_batch_item(
                        item.id,
                        attempts=attempt,
                        reason=f"Transient error (retrying): {exc}",
                    )
                case "fail":
                    self.repo.update_batch_item(
                        item.id,
                        status="failed",
                        attempts=attempt,
                        reason=str(exc) or exc.__class__.__name__,
                    )
            return

        status, reason = classify_batch_outcome(receipt, created)
        self.repo.update_batch_item(
            item.id,
            status=status,
            attempts=attempt,
            receipt_id=receipt.id,
            reason=reason,
        )
