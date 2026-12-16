from __future__ import annotations

import io
import sqlite3
from dataclasses import dataclass

from PIL import Image, ImageOps

from rana.chunking import ImageChunk, dedupe_chunk_items, slice_receipt_image
from rana.config import Settings
from rana.providers import ProviderRegistry, ProviderRunResult
from rana.quality import assess_extraction_readability, assess_image_quality
from rana.sanitize import sanitize_extraction
from rana.schemas import ChunkRecord, ReceiptExtraction, ReceiptOut, ReceiptStatus
from rana.storage import (
    ImageStore,
    ReceiptRepository,
    compute_sha256,
    validate_image_bytes,
)


class ReceiptNotFoundError(LookupError):
    """Raised when a receipt ID does not exist."""


class DuplicateReceiptError(RuntimeError):
    """Raised when a retake image matches a different existing receipt."""

    def __init__(self, existing: ReceiptOut) -> None:
        super().__init__(f"Image already exists as receipt #{existing.id}")
        self.existing = existing


@dataclass(frozen=True)
class _ProcessedImage:
    status: ReceiptStatus
    unreadable_reason: str | None
    provider: str
    fallback_from: str | None
    enrichment_error: str | None
    extraction: ReceiptExtraction
    chunks: list[ChunkRecord]


_WORKING_MAX_WIDTH = 1400


def _prepare_working_image(image_bytes: bytes, mime_type: str) -> tuple[bytes, str]:
    """Normalize EXIF orientation and cap working width for fast CPU OCR."""
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            orientation = img.getexif().get(274, 1)
            work = ImageOps.exif_transpose(img)
            resized = work.width > _WORKING_MAX_WIDTH
            if resized:
                new_h = max(1, round(work.height * (_WORKING_MAX_WIDTH / work.width)))
                work = work.resize((_WORKING_MAX_WIDTH, new_h), Image.Resampling.LANCZOS)
            if orientation == 1 and not resized:
                return image_bytes, mime_type

            buf = io.BytesIO()
            if mime_type == "image/jpeg":
                if work.mode not in ("RGB", "L"):
                    work = work.convert("RGB")
                work.save(buf, format="JPEG", quality=92)
            else:
                work.save(buf, format="PNG")
            return buf.getvalue(), mime_type
    except Exception:
        return image_bytes, mime_type


class ReceiptPipeline:
    def __init__(
        self,
        settings: Settings,
        image_store: ImageStore,
        repo: ReceiptRepository,
        registry: ProviderRegistry,
    ) -> None:
        self.settings = settings
        self.image_store = image_store
        self.repo = repo
        self.registry = registry

    def _process_image(
        self,
        image_bytes: bytes,
        mime_type: str,
        provider: str | None,
    ) -> _ProcessedImage:
        effective_provider = provider or self.settings.provider
        work_bytes, work_mime = _prepare_working_image(image_bytes, mime_type)
        ok, reason = assess_image_quality(work_bytes)
        if not ok:
            return _ProcessedImage(
                status="unreadable",
                unreadable_reason=reason,
                provider=effective_provider,
                fallback_from=None,
                enrichment_error=None,
                extraction=ReceiptExtraction(readable=False),
                chunks=[],
            )

        try:
            chunks = slice_receipt_image(
                work_bytes,
                mime_type=work_mime,
                height_threshold=self.settings.long_receipt_height_px,
                aspect_threshold=self.settings.long_receipt_aspect_ratio,
                target_height=self.settings.chunk_target_height_px,
                overlap=self.settings.chunk_overlap_px,
            )
            if not chunks:
                raise ValueError("Empty chunk list")
        except Exception:
            chunks = [ImageChunk(index=0, y_start=0, y_end=0, image_bytes=work_bytes, mime_type=work_mime)]

        chunk_records: list[ChunkRecord] = []
        surviving: list[tuple[int, ReceiptExtraction]] = []
        provider_used = effective_provider
        fallback_from: str | None = None
        enrichment_error: str | None = None

        for chunk in chunks:
            try:
                run_res: ProviderRunResult = self.registry.extract_with_fallback(
                    chunk.image_bytes,
                    chunk.mime_type,
                    requested_provider=provider,
                    timeout_s=self.settings.provider_timeout_s,
                )
                provider_used = run_res.provider_used
                if run_res.fallback_from and fallback_from is None:
                    fallback_from = run_res.fallback_from
                if run_res.enrichment_error and enrichment_error is None:
                    enrichment_error = run_res.enrichment_error

                sanitized = sanitize_extraction(run_res.extraction)
                stamped_items = [
                    it.model_copy(update={"chunk_index": chunk.index})
                    for it in sanitized.line_items
                ]
                sanitized = sanitized.model_copy(update={"line_items": stamped_items})

                surviving.append((chunk.index, sanitized))
                chunk_records.append(
                    ChunkRecord(
                        chunk_index=chunk.index,
                        y_start=chunk.y_start,
                        y_end=chunk.y_end,
                        status="ok",
                        raw_text=sanitized.raw_text,
                        item_count=len(sanitized.line_items),
                        extracted_total=sanitized.total,
                    )
                )
            except Exception as exc:
                chunk_records.append(
                    ChunkRecord(
                        chunk_index=chunk.index,
                        y_start=chunk.y_start,
                        y_end=chunk.y_end,
                        status="failed",
                        error=str(exc)[:240] or exc.__class__.__name__,
                    )
                )

        chunks_total = len(chunk_records)
        chunks_succeeded = len(surviving)
        chunks_failed = chunks_total - chunks_succeeded

        if chunks_succeeded == 0:
            return _ProcessedImage(
                status="unreadable",
                unreadable_reason="All receipt chunks failed OCR",
                provider=provider_used,
                fallback_from=fallback_from,
                enrichment_error=enrichment_error,
                extraction=ReceiptExtraction(readable=False),
                chunks=chunk_records,
            )

        merged_items = dedupe_chunk_items([(idx, ext.line_items) for idx, ext in surviving])

        def _first(attr: str) -> str | None:
            return next((getattr(ext, attr) for _, ext in surviving if getattr(ext, attr)), None)

        def _last(attr: str):
            for _, ext in reversed(surviving):
                val = getattr(ext, attr)
                if val is not None:
                    return val
            return None

        # Issue #4: for multi-chunk receipts, total comes strictly from the final chunk.
        if chunks_total > 1:
            final_chunk = chunk_records[-1]
            total = final_chunk.extracted_total if final_chunk.status == "ok" else None
        else:
            total = chunk_records[0].extracted_total

        merged_raw_text = "\n\n".join(c.raw_text for c in chunk_records if c.status == "ok" and c.raw_text)
        merged = sanitize_extraction(
            ReceiptExtraction(
                raw_text=merged_raw_text,
                merchant=_first("merchant"),
                address=_first("address"),
                receipt_date=_first("receipt_date"),
                subtotal=_last("subtotal"),
                tax=_last("tax"),
                fees=_last("fees"),
                total=total,
                card_last4=_last("card_last4"),
                line_items=merged_items,
                readable=True,
            )
        )

        if chunks_failed > 0:
            status: ReceiptStatus = "partial"
            unreadable_reason = None
        else:
            readable, unreadable_reason = assess_extraction_readability(merged, merged.raw_text)
            if readable:
                status = "ok"
            else:
                status = "unreadable"
                merged = merged.model_copy(update={"readable": False})

        return _ProcessedImage(
            status=status,
            unreadable_reason=unreadable_reason,
            provider=provider_used,
            fallback_from=fallback_from,
            enrichment_error=enrichment_error,
            extraction=merged,
            chunks=chunk_records,
        )

    def ingest(
        self,
        image_bytes: bytes,
        *,
        filename: str | None = None,
        content_type: str | None = None,
        provider: str | None = None,
    ) -> tuple[ReceiptOut, bool]:
        mime_type, ext = validate_image_bytes(image_bytes, filename, content_type)
        sha256 = compute_sha256(image_bytes)
        if existing := self.repo.find_by_sha256(sha256):
            return existing, False

        image_path = self.image_store.save(sha256, ext, image_bytes)
        processed = self._process_image(image_bytes, mime_type, provider)
        try:
            created = self.repo.create_receipt(
                status=processed.status,
                unreadable_reason=processed.unreadable_reason,
                image_path=image_path,
                image_size_bytes=len(image_bytes),
                image_sha256=sha256,
                mime_type=mime_type,
                provider=processed.provider,
                fallback_from=processed.fallback_from,
                enrichment_error=processed.enrichment_error,
                extraction=processed.extraction,
                chunks=processed.chunks,
            )
        except sqlite3.IntegrityError:
            if existing := self.repo.find_by_sha256(sha256):
                return existing, False
            raise
        return created, True

    def retake(
        self,
        receipt_id: int,
        image_bytes: bytes,
        *,
        filename: str | None = None,
        content_type: str | None = None,
        provider: str | None = None,
    ) -> ReceiptOut:
        prev = self.repo.get(receipt_id)
        if prev is None:
            raise ReceiptNotFoundError(f"Receipt {receipt_id} not found")

        mime_type, ext = validate_image_bytes(image_bytes, filename, content_type)
        sha256 = compute_sha256(image_bytes)
        if (existing := self.repo.find_by_sha256(sha256)) and existing.id != receipt_id:
            raise DuplicateReceiptError(existing)

        image_path = self.image_store.save(sha256, ext, image_bytes)
        processed = self._process_image(image_bytes, mime_type, provider)
        updated = self.repo.update_receipt_retake(
            receipt_id,
            status=processed.status,
            unreadable_reason=processed.unreadable_reason,
            image_path=image_path,
            image_size_bytes=len(image_bytes),
            image_sha256=sha256,
            mime_type=mime_type,
            provider=processed.provider,
            fallback_from=processed.fallback_from,
            enrichment_error=processed.enrichment_error,
            extraction=processed.extraction,
            chunks=processed.chunks,
        )
        if updated is None:
            raise ReceiptNotFoundError(f"Receipt {receipt_id} not found")

        if prev.image_path != image_path and self.repo.find_by_sha256(prev.image_sha256) is None:
            old_file = self.image_store.resolve(prev.image_path)
            if old_file.is_file():
                old_file.unlink(missing_ok=True)
        return updated

    def enrich(self, receipt_id: int, *, provider: str) -> ReceiptOut:
        existing = self.repo.get(receipt_id)
        if existing is None:
            raise ReceiptNotFoundError(f"Receipt {receipt_id} not found")

        img_file = self.image_store.resolve(existing.image_path)
        if not img_file.is_file():
            raise ReceiptNotFoundError(f"Image file missing for receipt {receipt_id}")

        image_bytes = img_file.read_bytes()
        processed = self._process_image(image_bytes, existing.mime_type, provider)
        updated = self.repo.update_receipt_enrichment(
            receipt_id,
            status=processed.status,
            unreadable_reason=processed.unreadable_reason,
            provider=processed.provider,
            fallback_from=processed.fallback_from,
            enrichment_error=processed.enrichment_error,
            extraction=processed.extraction,
            chunks=processed.chunks,
        )
        if updated is None:
            raise ReceiptNotFoundError(f"Receipt {receipt_id} not found")
        return updated
