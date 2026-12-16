from __future__ import annotations

import io
import re
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from PIL import Image, ImageOps

from rana.chunking import ImageChunk, dedupe_chunk_items, slice_receipt_image
from rana.config import Settings
from rana.parser import _NON_TOTAL_QUALIFIER_RE
from rana.providers import ProviderRegistry, ProviderRunResult
from rana.quality import assess_extraction_readability, assess_image_quality
from rana.sanitize import find_pii_spans, sanitize_extraction, strip_pii_text
from rana.schemas import (
    ChunkRecord,
    HighlightBox,
    HighlightKind,
    ReceiptExtraction,
    ReceiptHighlightsOut,
    ReceiptOut,
    ReceiptStatus,
)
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
    chunks: tuple[ChunkRecord, ...] = ()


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


def _norm_match(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _format_money(val: float | None) -> str | None:
    if val is None:
        return None
    return f"{val:.2f}"


def _matches_line_item(norm: str, line_norm: str, receipt: ReceiptOut) -> bool:
    for item in receipt.line_items:
        item_name = _norm_match(item.name)
        if item_name and len(item_name) >= 3 and (
            item_name in line_norm or item_name in norm or (len(norm) >= 4 and norm in item_name)
        ):
            return True
        if item.raw_line:
            raw_norm = _norm_match(item.raw_line)
            if raw_norm and (raw_norm == line_norm or (len(norm) >= 4 and norm in raw_norm)):
                return True
        item_price = _format_money(item.price)
        if item_price is not None and re.fullmatch(r"\$?\s*" + re.escape(item_price) + r"\s*-?", norm):
            return True
    return False


def _classify_highlight_kind(box_text: str, line_text: str, receipt: ReceiptOut) -> HighlightKind:
    norm = _norm_match(box_text)
    if not norm:
        return "text"
    line_norm = _norm_match(line_text) or norm

    if re.search(r"sub[\s\-]*total", line_norm):
        return "text"

    total_str = _format_money(receipt.total)
    if total_str is not None:
        if re.search(r"\b(?:total|balance|amount\s+due|payment\s+amount)\b", line_norm) and not _NON_TOTAL_QUALIFIER_RE.search(
            line_norm
        ):
            return "total"
        if re.fullmatch(r"\$?\s*" + re.escape(total_str) + r"\s*-?", norm) and line_norm == norm:
            return "total"

    tax_str = _format_money(receipt.tax)
    if re.search(r"\btax\b", line_norm):
        return "tax"
    if (
        tax_str is not None
        and receipt.tax != 0.0
        and re.fullmatch(r"\$?\s*" + re.escape(tax_str) + r"\s*-?", norm)
        and line_norm == norm
    ):
        return "tax"

    if receipt.receipt_date and _norm_match(receipt.receipt_date) in norm:
        return "date"

    if receipt.address:
        addr_norm = _norm_match(receipt.address)
        addr_parts = [p.strip() for p in addr_norm.split(",") if len(p.strip()) >= 4]
        if addr_norm in norm or (len(norm) >= 5 and norm in addr_norm) or any(p in norm for p in addr_parts):
            return "address"

    if _matches_line_item(norm, line_norm, receipt):
        return "item"

    if receipt.merchant:
        m_norm = _norm_match(receipt.merchant)
        if m_norm:
            m_tokens = [t for t in re.split(r"\W+", m_norm) if len(t) >= 4]
            if (
                m_norm in line_norm
                or m_norm in norm
                or any(re.search(r"\b" + re.escape(tok) + r"\b", norm) for tok in m_tokens)
            ):
                return "merchant"

    return "text"


def build_highlight_boxes(
    raw_boxes: Sequence[Mapping[str, Any]],
    receipt: ReceiptOut,
) -> list[HighlightBox]:
    """Group OCR boxes into visual lines, strip word-split PII, and classify highlights."""
    non_empty = [r for r in raw_boxes if str(r.get("text", "")).strip()]
    multi_char = [
        r
        for r in non_empty
        if len(re.sub(r"\s+", " ", str(r.get("text", ""))).strip()) >= 3
    ]
    vertical = bool(multi_char) and (
        sum(1 for r in multi_char if float(r["h"]) > float(r["w"]) * 1.5) > len(multi_char) / 2
    )
    tol_factor = 0.6 if vertical else 0.5

    def _center(r: Mapping[str, Any]) -> float:
        return (float(r["x"]) + float(r["w"]) * 0.5) if vertical else (float(r["y"]) + float(r["h"]) * 0.5)

    def _span(r: Mapping[str, Any]) -> float:
        return float(r["w"]) if vertical else float(r["h"])

    def _within(r: Mapping[str, Any]) -> float:
        return float(r["y"]) if vertical else float(r["x"])

    sorted_raw = sorted(non_empty, key=lambda r: (_center(r), _within(r)))
    lines: list[dict[str, Any]] = []
    for raw in sorted_raw:
        center = _center(raw)
        span = _span(raw)
        placed = False
        for line in lines:
            if abs(center - line["center"]) <= max(span, line["span"]) * tol_factor:
                line["boxes"].append(raw)
                n = len(line["boxes"])
                line["center"] = (line["center"] * (n - 1) + center) / n
                line["span"] = max(line["span"], span)
                placed = True
                break
        if not placed:
            lines.append({"center": center, "span": span, "boxes": [raw]})

    boxes: list[HighlightBox] = []
    for line in lines:
        line_boxes = sorted(line["boxes"], key=_within)
        spans: list[tuple[Mapping[str, Any], int, int]] = []
        parts: list[str] = []
        cursor = 0
        for raw in line_boxes:
            token = re.sub(r"\s+", " ", str(raw.get("text", ""))).strip()
            if not token:
                continue
            if parts:
                parts.append(" ")
                cursor += 1
            start = cursor
            parts.append(token)
            cursor += len(token)
            spans.append((raw, start, cursor))

        line_text = "".join(parts)
        pii_spans = find_pii_spans(line_text)
        for raw, start, end in spans:
            if any(ps < end and pe > start for ps, pe in pii_spans):
                continue
            clean_text = strip_pii_text(str(raw.get("text", ""))).replace("\n", " ").strip()
            if not clean_text:
                continue
            boxes.append(
                HighlightBox(
                    x=max(0.0, min(1.0, float(raw["x"]))),
                    y=max(0.0, min(1.0, float(raw["y"]))),
                    w=max(0.0, min(1.0, float(raw["w"]))),
                    h=max(0.0, min(1.0, float(raw["h"]))),
                    text=clean_text,
                    confidence=raw.get("confidence"),
                    kind=_classify_highlight_kind(clean_text, line_text, receipt),
                )
            )
    return boxes


def merge_chunk_extractions(
    chunk_records: Sequence[ChunkRecord],
    surviving: Sequence[tuple[int, ReceiptExtraction]],
) -> tuple[ReceiptStatus, str | None, ReceiptExtraction]:
    chunks_total = len(chunk_records)
    chunks_succeeded = len(surviving)
    chunks_failed = chunks_total - chunks_succeeded

    if chunks_succeeded == 0:
        return "unreadable", "All receipt chunks failed OCR", ReceiptExtraction(readable=False)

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

    readable, unreadable_reason = assess_extraction_readability(merged, merged.raw_text)
    if not readable:
        return "unreadable", unreadable_reason, merged.model_copy(update={"readable": False})

    status: ReceiptStatus = "partial" if chunks_failed > 0 else "ok"
    return status, None, merged


def _resolve_optional_cropped(
    cropped_bytes: bytes | None,
    cropped_filename: str | None,
    cropped_content_type: str | None,
) -> tuple[bytes | None, str | None]:
    if not cropped_bytes:
        return None, None
    try:
        cropped_mime, _ = validate_image_bytes(cropped_bytes, cropped_filename, cropped_content_type)
        return cropped_bytes, cropped_mime
    except Exception:
        return None, None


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
        *,
        ocr_image_bytes: bytes | None = None,
        ocr_mime_type: str | None = None,
    ) -> _ProcessedImage:
        if ocr_image_bytes is not None:
            cropped_result = self._process_single_source(
                ocr_image_bytes,
                ocr_mime_type or mime_type,
                provider,
            )
            if cropped_result.status != "unreadable":
                return cropped_result
        return self._process_single_source(image_bytes, mime_type, provider)

    def _process_single_source(
        self,
        src_bytes: bytes,
        src_mime: str,
        provider: str | None,
    ) -> _ProcessedImage:
        effective_provider = provider or self.settings.provider
        work_bytes, work_mime = _prepare_working_image(src_bytes, src_mime)
        ok, reason = assess_image_quality(work_bytes)
        if not ok:
            return _ProcessedImage(
                status="unreadable",
                unreadable_reason=reason,
                provider=effective_provider,
                fallback_from=None,
                enrichment_error=None,
                extraction=ReceiptExtraction(readable=False),
                chunks=(),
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

        status, unreadable_reason, merged = merge_chunk_extractions(chunk_records, surviving)

        return _ProcessedImage(
            status=status,
            unreadable_reason=unreadable_reason,
            provider=provider_used,
            fallback_from=fallback_from,
            enrichment_error=enrichment_error,
            extraction=merged,
            chunks=tuple(chunk_records),
        )

    def ingest(
        self,
        image_bytes: bytes,
        *,
        filename: str | None = None,
        content_type: str | None = None,
        provider: str | None = None,
        cropped_bytes: bytes | None = None,
        cropped_filename: str | None = None,
        cropped_content_type: str | None = None,
    ) -> tuple[ReceiptOut, bool]:
        mime_type, ext = validate_image_bytes(image_bytes, filename, content_type)
        sha256 = compute_sha256(image_bytes)
        if existing := self.repo.find_by_sha256(sha256):
            return existing, False

        image_path = self.image_store.save(sha256, ext, image_bytes)
        ocr_bytes, ocr_mime = _resolve_optional_cropped(
            cropped_bytes, cropped_filename, cropped_content_type
        )
        processed = self._process_image(
            image_bytes,
            mime_type,
            provider,
            ocr_image_bytes=ocr_bytes,
            ocr_mime_type=ocr_mime,
        )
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
        cropped_bytes: bytes | None = None,
        cropped_filename: str | None = None,
        cropped_content_type: str | None = None,
    ) -> ReceiptOut:
        prev = self.repo.get(receipt_id)
        if prev is None:
            raise ReceiptNotFoundError(f"Receipt {receipt_id} not found")

        mime_type, ext = validate_image_bytes(image_bytes, filename, content_type)
        sha256 = compute_sha256(image_bytes)
        if (existing := self.repo.find_by_sha256(sha256)) and existing.id != receipt_id:
            raise DuplicateReceiptError(existing)

        image_path = self.image_store.save(sha256, ext, image_bytes)
        ocr_bytes, ocr_mime = _resolve_optional_cropped(
            cropped_bytes, cropped_filename, cropped_content_type
        )
        processed = self._process_image(
            image_bytes,
            mime_type,
            provider,
            ocr_image_bytes=ocr_bytes,
            ocr_mime_type=ocr_mime,
        )
        try:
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
        except sqlite3.IntegrityError as exc:
            if (existing := self.repo.find_by_sha256(sha256)) and existing.id != receipt_id:
                raise DuplicateReceiptError(existing) from exc
            raise
        if updated is None:
            raise ReceiptNotFoundError(f"Receipt {receipt_id} not found")

        if prev.image_path != image_path and self.repo.find_by_sha256(prev.image_sha256) is None:
            old_file = self.image_store.resolve(prev.image_path)
            if old_file.is_file():
                old_file.unlink(missing_ok=True)
        return updated

    def enrich(self, receipt_id: int, *, provider: str | None = None) -> ReceiptOut:
        existing = self.repo.get(receipt_id)
        if existing is None:
            raise ReceiptNotFoundError(f"Receipt {receipt_id} not found")

        img_file = self.image_store.resolve(existing.image_path)
        if not img_file.is_file():
            raise ReceiptNotFoundError(f"Image file missing for receipt {receipt_id}")

        image_bytes = img_file.read_bytes()
        processed = self._process_image(image_bytes, existing.mime_type, provider)
        if (
            processed.fallback_from is not None
            and existing.status == "ok"
            and existing.provider != processed.provider
        ):
            updated = self.repo.update_receipt_enrichment(
                receipt_id,
                status=existing.status,
                unreadable_reason=existing.unreadable_reason,
                provider=existing.provider,
                fallback_from=processed.fallback_from,
                enrichment_error=processed.enrichment_error,
                extraction=ReceiptExtraction(
                    raw_text=existing.raw_text,
                    merchant=existing.merchant,
                    address=existing.address,
                    receipt_date=existing.receipt_date,
                    subtotal=existing.subtotal,
                    tax=existing.tax,
                    fees=existing.fees,
                    total=existing.total,
                    card_last4=existing.card_last4,
                    line_items=existing.line_items,
                    readable=True,
                ),
                chunks=existing.chunks,
                expected_sha256=existing.image_sha256,
            )
        else:
            updated = self.repo.update_receipt_enrichment(
                receipt_id,
                status=processed.status,
                unreadable_reason=processed.unreadable_reason,
                provider=processed.provider,
                fallback_from=processed.fallback_from,
                enrichment_error=processed.enrichment_error,
                extraction=processed.extraction,
                chunks=processed.chunks,
                expected_sha256=existing.image_sha256,
            )
        if updated is None:
            current = self.repo.get(receipt_id)
            if current is None:
                raise ReceiptNotFoundError(f"Receipt {receipt_id} not found")
            return current
        return updated

    def get_highlights(self, receipt_id: int) -> ReceiptHighlightsOut:
        receipt = self.repo.get(receipt_id)
        if receipt is None:
            raise ReceiptNotFoundError(f"Receipt {receipt_id} not found")

        img_file = self.image_store.resolve(receipt.image_path)
        if not img_file.is_file():
            raise ReceiptNotFoundError(f"Image file missing for receipt {receipt_id}")

        image_bytes = img_file.read_bytes()
        work_bytes, _ = _prepare_working_image(image_bytes, receipt.mime_type)
        local_provider = self.registry.providers.get("ocria-nano")
        if local_provider is not None and hasattr(local_provider, "extract_highlights"):
            img_w, img_h, raw_boxes = local_provider.extract_highlights(work_bytes)
        else:
            with Image.open(io.BytesIO(work_bytes)) as img:
                img_w, img_h = img.size
            raw_boxes = []

        return ReceiptHighlightsOut(
            receipt_id=receipt.id,
            provider="ocria-nano",
            image_width=img_w,
            image_height=img_h,
            boxes=build_highlight_boxes(raw_boxes, receipt),
        )
