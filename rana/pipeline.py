from __future__ import annotations

import io
import json
import re
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Protocol

from PIL import Image, ImageOps

from rana.chunking import ImageChunk, dedupe_chunk_items, slice_receipt_image
from rana.config import LOCAL_PROVIDER_NAME, Settings
from rana.enrichment import EnrichmentWorker, plan_enrichment_stage
from rana.filestore import FileStore, make_storage_key
from rana.integrity import (
    apply_sticky_edits,
    compute_ocr_confidence,
    evaluate_duplicate_check,
    evaluate_review_routing,
    evaluate_totals_mismatch,
    normalize_address_key,
)
from rana.normalize import (
    EmbeddingProvider,
    LocalNgramEmbeddingProvider,
    NormalizedItemResult,
    classify_store_type,
    compute_restaurant_scope_key,
    normalize_line_item,
    normalize_store_key,
)
from rana.parser import _NON_TOTAL_QUALIFIER_RE
from rana.providers import ProviderRegistry, ProviderRunResult
from rana.quality import assess_extraction_readability, assess_image_quality
from rana.sanitize import find_pii_spans, sanitize_extraction, strip_pii_text
from rana.schemas import (
    ChunkRecord,
    HighlightBox,
    HighlightKind,
    ImageCheckOut,
    ReceiptExtraction,
    ReceiptHighlightsOut,
    ReceiptOut,
    ReceiptPatchIn,
    ReceiptStatus,
)
from rana.storage import (
    ReceiptRepository,
    compute_sha256,
    validate_media_bytes,
)


class ReceiptNotFoundError(LookupError):
    """Raised when a receipt ID does not exist."""


class UnreadablePreviewError(ValueError):
    """Raised when a PDF preview cannot be rendered (e.g. corrupt PDF)."""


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
    is_pixel_defect: bool = False


class ByteCache(Protocol):
    def get(self, key: str) -> bytes | None: ...

    def set(self, key: str, value: bytes, *, ttl_s: int | None = None) -> None: ...


def resolve_enrichment_result(
    existing: ReceiptOut,
    processed: _ProcessedImage,
) -> _ProcessedImage:
    """Preserve an existing good extraction when a reprocess would lose it."""
    fallback_from = processed.fallback_from
    error = processed.enrichment_error
    fell_back = fallback_from is not None and existing.provider != processed.provider
    lost_items = any(it.price is not None for it in existing.line_items) and not any(
        it.price is not None for it in processed.extraction.line_items
    )
    if lost_items:
        fallback_from = fallback_from or processed.provider
        error = error or (
            f"{processed.provider} returned no priced items; kept the previous read"
        )
    if lost_items or (fell_back and existing.status == "ok"):
        return _ProcessedImage(
            status=existing.status,
            unreadable_reason=existing.unreadable_reason,
            provider=existing.provider,
            fallback_from=fallback_from,
            enrichment_error=error,
            extraction=existing.to_extraction(),
            chunks=tuple(existing.chunks),
        )
    return processed


_WORKING_MAX_WIDTH = 1400
_CLOUD_MAX_WIDTH = 1800


def _prepare_working_image(
    image_bytes: bytes, mime_type: str, *, max_width: int = _WORKING_MAX_WIDTH
) -> tuple[bytes, str]:
    """Normalize EXIF orientation and cap working width for fast CPU OCR."""
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            orientation = img.getexif().get(274, 1)
            work = ImageOps.exif_transpose(img)
            resized = work.width > max_width
            if resized:
                new_h = max(1, round(work.height * (max_width / work.width)))
                work = work.resize((max_width, new_h), Image.Resampling.LANCZOS)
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
        if (
            item_name
            and len(item_name) >= 3
            and (
                item_name in line_norm
                or item_name in norm
                or (len(norm) >= 4 and norm in item_name)
            )
        ):
            return True
        if item.raw_line:
            raw_norm = _norm_match(item.raw_line)
            if raw_norm and (
                raw_norm == line_norm or (len(norm) >= 4 and norm in raw_norm)
            ):
                return True
        item_price = _format_money(item.price)
        if item_price is not None and re.fullmatch(
            r"\$?\s*" + re.escape(item_price) + r"\s*-?", norm
        ):
            return True
    return False


def _classify_highlight_kind(
    box_text: str, line_text: str, receipt: ReceiptOut
) -> HighlightKind:
    norm = _norm_match(box_text)
    if not norm:
        return "text"
    line_norm = _norm_match(line_text) or norm

    if re.search(r"sub[\s\-]*total", line_norm):
        return "text"

    total_str = _format_money(receipt.total)
    if total_str is not None:
        if re.search(
            r"\b(?:total|balance|amount\s+due|payment\s+amount)\b", line_norm
        ) and not _NON_TOTAL_QUALIFIER_RE.search(line_norm):
            return "total"
        if (
            re.fullmatch(r"\$?\s*" + re.escape(total_str) + r"\s*-?", norm)
            and line_norm == norm
        ):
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
        if (
            addr_norm in norm
            or (len(norm) >= 5 and norm in addr_norm)
            or any(p in norm for p in addr_parts)
        ):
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
                or any(
                    re.search(r"\b" + re.escape(tok) + r"\b", norm) for tok in m_tokens
                )
            ):
                return "merchant"

    return "text"


def build_highlight_boxes(
    raw_boxes: Sequence[Mapping[str, Any]],
    receipt: ReceiptOut,
) -> list[HighlightBox]:
    """Group OCR boxes into visual lines, strip PII, and classify highlights."""
    non_empty = [r for r in raw_boxes if str(r.get("text", "")).strip()]
    multi_char = [
        r
        for r in non_empty
        if len(re.sub(r"\s+", " ", str(r.get("text", ""))).strip()) >= 3
    ]
    vertical = bool(multi_char) and (
        sum(1 for r in multi_char if float(r["h"]) > float(r["w"]) * 1.5)
        > len(multi_char) / 2
    )
    tol_factor = 0.6 if vertical else 0.5

    def _center(r: Mapping[str, Any]) -> float:
        return (
            (float(r["x"]) + float(r["w"]) * 0.5)
            if vertical
            else (float(r["y"]) + float(r["h"]) * 0.5)
        )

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
            clean_text = (
                strip_pii_text(str(raw.get("text", ""))).replace("\n", " ").strip()
            )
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
        return (
            "unreadable",
            "All receipt chunks failed OCR",
            ReceiptExtraction(readable=False),
        )

    merged_items = dedupe_chunk_items([(idx, ext.line_items) for idx, ext in surviving])

    def _first(attr: str) -> str | None:
        return next(
            (getattr(ext, attr) for _, ext in surviving if getattr(ext, attr)), None
        )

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

    merged_raw_text = "\n\n".join(
        c.raw_text for c in chunk_records if c.status == "ok" and c.raw_text
    )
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
        return (
            "unreadable",
            unreadable_reason,
            merged.model_copy(update={"readable": False}),
        )

    status: ReceiptStatus = "partial" if chunks_failed > 0 else "ok"
    return status, None, merged


def _resolve_optional_cropped(
    cropped_bytes: bytes | None,
    cropped_filename: str | None,
    cropped_content_type: str | None,
    *,
    original_mime: str,
) -> tuple[bytes | None, str | None]:
    if not cropped_bytes or original_mime == "application/pdf":
        return None, None
    try:
        cropped_mime, _ = validate_media_bytes(
            cropped_bytes, cropped_filename, cropped_content_type
        )
        if cropped_mime == "application/pdf":
            return None, None
        return cropped_bytes, cropped_mime
    except Exception:
        return None, None


def _is_pdf_parse_error(exc: Exception) -> bool:
    if isinstance(exc, (TimeoutError, OSError, MemoryError)):
        return False
    name = exc.__class__.__name__.lower()
    mod = exc.__class__.__module__.lower()
    return "parseerror" in name or "liteparse" in mod


class ReceiptPipeline:
    def __init__(
        self,
        settings: Settings,
        file_store: FileStore,
        repo: ReceiptRepository,
        registry: ProviderRegistry,
        embedder: EmbeddingProvider | None = None,
        enrichment_worker: EnrichmentWorker | None = None,
        cache: ByteCache | None = None,
    ) -> None:
        self.settings = settings
        self.file_store = file_store
        self.repo = repo
        self.registry = registry
        self.embedder: EmbeddingProvider = embedder or LocalNgramEmbeddingProvider()
        self.enrichment_worker = enrichment_worker
        self.cache = cache

    def prepare_cloud_image(
        self, image_bytes: bytes, mime_type: str
    ) -> tuple[bytes, str]:
        return _prepare_working_image(image_bytes, mime_type, max_width=_CLOUD_MAX_WIDTH)

    def _maybe_enqueue_enrichment(
        self,
        receipt: ReceiptOut,
        *,
        requested_provider: str | None,
        is_pixel_defect: bool,
    ) -> ReceiptOut:
        if self.enrichment_worker is None:
            return receipt
        if requested_provider is not None and requested_provider != LOCAL_PROVIDER_NAME:
            return receipt
        plan = plan_enrichment_stage(
            receipt,
            mode=self.settings.enrichment_mode,
            configured_providers=self.settings.enrichment_providers,
            is_pixel_defect=is_pixel_defect,
        )
        if plan.should_enqueue and self.enrichment_worker.enqueue(
            receipt.id,
            receipt.image_sha256,
            trigger_reason=plan.reason,
            providers=plan.providers,
        ):
            return self.repo.get(receipt.id) or receipt
        return receipt

    def _normalize_saved_receipt(
        self,
        receipt: ReceiptOut,
        *,
        ocr_reran: bool = False,
        guard_snapshot: bool = False,
    ) -> ReceiptOut:
        expected = receipt if guard_snapshot else None
        store_type = classify_store_type(receipt.merchant, receipt.raw_text)
        if receipt.status == "unreadable" or not receipt.line_items:
            updated = self.repo.apply_receipt_normalization(
                receipt.id,
                store_type=store_type,
                normalization_failed=False,
                normalization_error=None,
                item_updates=(),
                expected_receipt=expected,
            )
            if guard_snapshot and updated is None:
                return receipt
            return self._evaluate_and_apply_integrity(
                updated or receipt, ocr_reran=ocr_reran, guard_snapshot=guard_snapshot
            )

        try:
            self.repo.seed_default_variants(self.embedder)
            store_key = (
                compute_restaurant_scope_key(receipt.merchant, receipt.address)
                if store_type == "restaurant"
                else normalize_store_key(
                    receipt.merchant or "unknown", item_type=store_type
                )
            )
            restaurant_scope_key = store_key if store_type == "restaurant" else None
            catalog = self.repo.list_catalog_variants()
            alias_map = self.repo.get_store_alias_map(store_key)

            updates: list[tuple[int, NormalizedItemResult]] = []
            for item in receipt.line_items:
                if item.id is None or item.name_manually_edited:
                    continue
                res = normalize_line_item(
                    item.name,
                    item_type=store_type,
                    store_key=store_key,
                    restaurant_scope_key=restaurant_scope_key,
                    catalog=catalog,
                    store_aliases=alias_map,
                    embedder=self.embedder,
                )
                if (
                    res.matched_via in ("restaurant_menu", "sized_variant")
                    and res.variant_id is None
                    and res.canonical_name is not None
                ):
                    created_var = self.repo.get_or_create_canonical_variant(
                        canonical_name=res.canonical_name,
                        item_type=res.item_type,
                        parent_category=res.parent_category,
                        subcategory=res.subcategory,
                        restaurant_scope_key=res.restaurant_scope_key,
                        size_value=res.size_value,
                        size_unit=res.size_unit,
                        embedder=self.embedder,
                    )
                    res = replace(res, variant_id=created_var.id)
                    catalog = self.repo.list_catalog_variants()
                updates.append((item.id, res))

            updated = self.repo.apply_receipt_normalization(
                receipt.id,
                store_type=store_type,
                normalization_failed=False,
                normalization_error=None,
                item_updates=updates,
                expected_receipt=expected,
            )
        except Exception as exc:
            err_msg = str(exc) or exc.__class__.__name__
            failed_updates = [
                (
                    item.id,
                    NormalizedItemResult(
                        variant_id=None,
                        canonical_name=None,
                        item_type=store_type,
                        normalization_status="failed",
                        parent_category=None,
                        subcategory=None,
                        restaurant_scope_key=None,
                        size_value=None,
                        size_unit=None,
                        confidence=0.0,
                        matched_via="error",
                    ),
                )
                for item in receipt.line_items
                if item.id is not None and not item.name_manually_edited
            ]
            updated = self.repo.apply_receipt_normalization(
                receipt.id,
                store_type=store_type,
                normalization_failed=True,
                normalization_error=err_msg,
                item_updates=failed_updates,
                expected_receipt=expected,
            )
        if guard_snapshot and updated is None:
            return receipt
        return self._evaluate_and_apply_integrity(
            updated or receipt, ocr_reran=ocr_reran, guard_snapshot=guard_snapshot
        )

    def _evaluate_and_apply_integrity(
        self,
        receipt: ReceiptOut,
        *,
        ocr_reran: bool = False,
        guard_snapshot: bool = False,
    ) -> ReceiptOut:
        candidates = self.repo.list_duplicate_candidates()
        approved = self.repo.approved_address_keys()
        dup_res = evaluate_duplicate_check(
            receipt.address,
            receipt.receipt_date,
            receipt.total,
            candidates,
            self_id=receipt.id,
            approved_address_keys=approved,
        )
        totals_res = evaluate_totals_mismatch(
            receipt.line_items,
            receipt.subtotal,
            receipt.tax,
            receipt.fees,
            receipt.total,
        )
        ocr_conf = compute_ocr_confidence(receipt.to_extraction(), receipt.status)
        missing_img = receipt.missing_image or not self.file_store.exists(
            receipt.image_path
        )
        effective_dup_status = (
            "resolved_not_duplicate"
            if receipt.duplicate_status == "resolved_not_duplicate"
            and dup_res.status == "suspected_duplicate"
            else dup_res.status
        )
        review_dec = evaluate_review_routing(
            receipt.status,
            ocr_conf,
            totals_res.mismatch,
            effective_dup_status,
            missing_img,
        )
        updated = self.repo.apply_receipt_integrity(
            receipt.id,
            ocr_confidence=ocr_conf,
            normalized_address=normalize_address_key(receipt.address, approved),
            duplicate_status=dup_res.status,
            duplicate_of_receipt_id=dup_res.duplicate_of_id,
            duplicate_skip_reason=dup_res.skip_reason,
            totals_mismatch=totals_res.mismatch,
            totals_mismatch_reason=totals_res.reason,
            needs_review=review_dec.needs_review,
            review_reason=review_dec.review_reason,
            excluded_from_stats=review_dec.excluded_from_stats,
            missing_image=missing_img,
            ocr_reran=ocr_reran,
            expected_receipt=receipt if guard_snapshot else None,
        )
        return updated or receipt

    def _process_image(
        self,
        image_bytes: bytes,
        mime_type: str,
        provider: str | None,
        *,
        ocr_image_bytes: bytes | None = None,
        ocr_mime_type: str | None = None,
        raise_on_transient_crash: bool = False,
    ) -> _ProcessedImage:
        if mime_type == "application/pdf":
            return self._process_pdf_source(
                image_bytes,
                provider,
                raise_on_transient_crash=raise_on_transient_crash,
            )
        if ocr_image_bytes is not None:
            cropped_result = self._process_single_source(
                ocr_image_bytes,
                ocr_mime_type or mime_type,
                provider,
                raise_on_transient_crash=raise_on_transient_crash,
            )
            if cropped_result.status != "unreadable":
                return cropped_result
        return self._process_single_source(
            image_bytes,
            mime_type,
            provider,
            raise_on_transient_crash=raise_on_transient_crash,
        )

    def _process_pdf_source(
        self,
        pdf_bytes: bytes,
        provider: str | None,
        *,
        raise_on_transient_crash: bool = False,
    ) -> _ProcessedImage:
        effective_provider = provider or self.settings.provider
        try:
            run_res = self.registry.extract_with_fallback(
                pdf_bytes,
                "application/pdf",
                requested_provider=provider,
                timeout_s=self.settings.provider_timeout_s,
            )
        except Exception as exc:
            if _is_pdf_parse_error(exc) or not raise_on_transient_crash:
                return _ProcessedImage(
                    status="unreadable",
                    unreadable_reason=f"Corrupt or unreadable PDF: {exc}",
                    provider=effective_provider,
                    fallback_from=None,
                    enrichment_error=None,
                    extraction=ReceiptExtraction(readable=False),
                    chunks=(),
                )
            raise

        sanitized = sanitize_extraction(run_res.extraction)
        readable, unreadable_reason = assess_extraction_readability(
            sanitized, sanitized.raw_text
        )
        if not readable:
            return _ProcessedImage(
                status="unreadable",
                unreadable_reason=unreadable_reason,
                provider=run_res.provider_used,
                fallback_from=run_res.fallback_from,
                enrichment_error=run_res.enrichment_error,
                extraction=sanitized.model_copy(update={"readable": False}),
                chunks=(),
            )

        chunk = ChunkRecord(
            chunk_index=0,
            y_start=0,
            y_end=0,
            status="ok",
            raw_text=sanitized.raw_text,
            item_count=len(sanitized.line_items),
            extracted_total=sanitized.total,
        )
        return _ProcessedImage(
            status="ok",
            unreadable_reason=None,
            provider=run_res.provider_used,
            fallback_from=run_res.fallback_from,
            enrichment_error=run_res.enrichment_error,
            extraction=sanitized,
            chunks=(chunk,),
        )

    def _process_single_source(
        self,
        src_bytes: bytes,
        src_mime: str,
        provider: str | None,
        *,
        raise_on_transient_crash: bool = False,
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
                is_pixel_defect=True,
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
            chunks = [
                ImageChunk(
                    index=0,
                    y_start=0,
                    y_end=0,
                    image_bytes=work_bytes,
                    mime_type=work_mime,
                )
            ]

        chunk_records: list[ChunkRecord] = []
        surviving: list[tuple[int, ReceiptExtraction]] = []
        provider_used = effective_provider
        fallback_from: str | None = None
        enrichment_error: str | None = None

        last_exc: Exception | None = None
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
                last_exc = exc
                chunk_records.append(
                    ChunkRecord(
                        chunk_index=chunk.index,
                        y_start=chunk.y_start,
                        y_end=chunk.y_end,
                        status="failed",
                        error=str(exc)[:240] or exc.__class__.__name__,
                    )
                )

        if not surviving and raise_on_transient_crash and last_exc is not None:
            raise last_exc

        status, unreadable_reason, merged = merge_chunk_extractions(
            chunk_records, surviving
        )

        return _ProcessedImage(
            status=status,
            unreadable_reason=unreadable_reason,
            provider=provider_used,
            fallback_from=fallback_from,
            enrichment_error=enrichment_error,
            extraction=merged,
            chunks=tuple(chunk_records),
        )

    def _save_preview(
        self, original_sha256: str, data: bytes | None, mime_type: str | None
    ) -> str | None:
        if data is None:
            return None
        ext = "png" if mime_type == "image/png" else "jpg"
        # A retake can adjust the same original without overwriting its old preview.
        key = f"{original_sha256}-{compute_sha256(data)}.preview.{ext}"
        return self.file_store.save(key, data)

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
        raise_on_transient_crash: bool = False,
    ) -> tuple[ReceiptOut, bool]:
        mime_type, ext = validate_media_bytes(image_bytes, filename, content_type)
        sha256 = compute_sha256(image_bytes)
        if existing := self.repo.find_by_sha256(sha256):
            return existing, False

        ocr_bytes, ocr_mime = _resolve_optional_cropped(
            cropped_bytes, cropped_filename, cropped_content_type, original_mime=mime_type
        )
        processed = self._process_image(
            image_bytes,
            mime_type,
            provider,
            ocr_image_bytes=ocr_bytes,
            ocr_mime_type=ocr_mime,
            raise_on_transient_crash=raise_on_transient_crash,
        )
        storage_key = make_storage_key(sha256, ext)
        image_path = self.file_store.save(storage_key, image_bytes)
        preview_path = self._save_preview(sha256, ocr_bytes, ocr_mime)
        try:
            created = self.repo.create_receipt(
                status=processed.status,
                unreadable_reason=processed.unreadable_reason,
                image_path=image_path,
                preview_path=preview_path,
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
                if preview_path and preview_path != existing.preview_path:
                    self.file_store.delete(preview_path)
                return existing, False
            raise
        final = self._normalize_saved_receipt(created)
        return (
            self._maybe_enqueue_enrichment(
                final,
                requested_provider=provider,
                is_pixel_defect=processed.is_pixel_defect,
            ),
            True,
        )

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
        preserve_preview: bool = False,
    ) -> ReceiptOut:
        prev = self.repo.get(receipt_id)
        if prev is None:
            raise ReceiptNotFoundError(f"Receipt {receipt_id} not found")

        mime_type, ext = validate_media_bytes(image_bytes, filename, content_type)
        sha256 = compute_sha256(image_bytes)
        if (existing := self.repo.find_by_sha256(sha256)) and existing.id != receipt_id:
            raise DuplicateReceiptError(existing)

        ocr_bytes, ocr_mime = _resolve_optional_cropped(
            cropped_bytes, cropped_filename, cropped_content_type, original_mime=mime_type
        )
        if preserve_preview and sha256 == prev.image_sha256 and ocr_bytes is None:
            ocr_bytes, ocr_mime = self._read_adjusted_photo(prev)
        processed = self._process_image(
            image_bytes,
            mime_type,
            provider,
            ocr_image_bytes=ocr_bytes,
            ocr_mime_type=ocr_mime,
        )
        manual_fields, manual_items = self.repo.get_manual_overrides(receipt_id)
        extraction = apply_sticky_edits(processed.extraction, manual_fields, manual_items)
        image_path = self.file_store.save(make_storage_key(sha256, ext), image_bytes)
        preview_path = self._save_preview(sha256, ocr_bytes, ocr_mime)
        try:
            updated = self.repo.update_receipt_retake(
                receipt_id,
                status=processed.status,
                unreadable_reason=processed.unreadable_reason,
                image_path=image_path,
                preview_path=preview_path,
                image_size_bytes=len(image_bytes),
                image_sha256=sha256,
                mime_type=mime_type,
                provider=processed.provider,
                fallback_from=processed.fallback_from,
                enrichment_error=processed.enrichment_error,
                extraction=extraction,
                chunks=processed.chunks,
                ocr_total=processed.extraction.total,
            )
        except sqlite3.IntegrityError as exc:
            if (
                existing := self.repo.find_by_sha256(sha256)
            ) and existing.id != receipt_id:
                raise DuplicateReceiptError(existing) from exc
            raise
        if updated is None:
            raise ReceiptNotFoundError(f"Receipt {receipt_id} not found")

        self.repo.flag_missing_image(receipt_id, False)
        for old_path in (prev.image_path, prev.preview_path):
            if (
                old_path and old_path not in (image_path, preview_path)
                and not self.repo.has_media_reference(old_path)
            ):
                self.file_store.delete(old_path)
        refreshed = self.repo.get(receipt_id) or updated
        final = self._normalize_saved_receipt(refreshed, ocr_reran=True)
        return self._maybe_enqueue_enrichment(
            final,
            requested_provider=provider,
            is_pixel_defect=processed.is_pixel_defect,
        )

    def reattach(
        self,
        receipt_id: int,
        image_bytes: bytes,
        *,
        filename: str | None = None,
        content_type: str | None = None,
        provider: str | None = None,
    ) -> ReceiptOut:
        return self.retake(
            receipt_id,
            image_bytes,
            filename=filename,
            content_type=content_type,
            provider=provider,
            preserve_preview=True,
        )

    def _receipt_for_media(self, receipt_id: int) -> ReceiptOut:
        receipt = self.repo.get(receipt_id)
        if receipt is None:
            raise ReceiptNotFoundError(f"Receipt {receipt_id} not found")
        return receipt

    def _read_original(self, receipt: ReceiptOut) -> bytes:
        try:
            return self.file_store.read_bytes(receipt.image_path)
        except FileNotFoundError as exc:
            self.repo.flag_missing_image(receipt.id, True)
            raise ReceiptNotFoundError(
                f"Media file missing for receipt {receipt.id}"
            ) from exc

    def read_media(self, receipt_id: int) -> tuple[ReceiptOut, bytes]:
        receipt = self._receipt_for_media(receipt_id)
        return receipt, self._read_original(receipt)

    def _read_adjusted_photo(
        self, receipt: ReceiptOut
    ) -> tuple[bytes | None, str | None]:
        path = receipt.preview_path
        if path is not None:
            try:
                data = self.file_store.read_bytes(path)
            except FileNotFoundError:
                pass
            else:
                return data, "image/png" if path.endswith(".png") else "image/jpeg"
        return None, None

    def _preview_source(self, receipt_id: int) -> tuple[ReceiptOut, bytes, str]:
        receipt = self._receipt_for_media(receipt_id)
        adjusted, mime_type = self._read_adjusted_photo(receipt)
        if adjusted is not None and mime_type is not None:
            return receipt, adjusted, mime_type
        return receipt, self._read_original(receipt), receipt.mime_type

    def get_preview(self, receipt_id: int) -> tuple[bytes, str]:
        _, media_bytes, mime_type = self._preview_source(receipt_id)
        if mime_type != "application/pdf":
            return media_bytes, mime_type
        local_provider = self.registry.providers.get("ocria-nano")
        if local_provider is None or not hasattr(local_provider, "render_pdf_preview"):
            raise UnreadablePreviewError("PDF preview renderer is unavailable")
        try:
            return local_provider.render_pdf_preview(media_bytes), "image/png"
        except Exception as exc:
            raise UnreadablePreviewError(f"Could not render PDF preview: {exc}") from exc

    def enrich(self, receipt_id: int, *, provider: str | None = None) -> ReceiptOut:
        existing, image_bytes = self.read_media(receipt_id)
        adjusted, adjusted_mime = self._read_adjusted_photo(existing)
        processed = self._process_image(
            image_bytes, existing.mime_type, provider,
            ocr_image_bytes=adjusted, ocr_mime_type=adjusted_mime,
        )
        target = resolve_enrichment_result(existing, processed)
        manual_fields, manual_items = self.repo.get_manual_overrides(receipt_id)
        sticky_extraction = apply_sticky_edits(
            target.extraction, manual_fields, manual_items
        )
        updated = self.repo.update_receipt_enrichment(
            receipt_id,
            status=target.status,
            unreadable_reason=target.unreadable_reason,
            provider=target.provider,
            fallback_from=target.fallback_from,
            enrichment_error=target.enrichment_error,
            extraction=sticky_extraction,
            chunks=target.chunks,
            expected_sha256=existing.image_sha256,
            ocr_total=target.extraction.total,
        )
        if updated is None:
            current = self.repo.get(receipt_id)
            if current is None:
                raise ReceiptNotFoundError(f"Receipt {receipt_id} not found")
            return current
        if target.provider != LOCAL_PROVIDER_NAME:
            self.repo.finish_enrichment_job(
                receipt_id,
                existing.image_sha256,
                status="succeeded",
                winning_provider=target.provider,
                decision_reason="manual_sync_enrich",
                last_error=None,
            )
        return self._normalize_saved_receipt(updated, ocr_reran=True)

    def queue_backlog_enrichment(self, receipt_id: int) -> ReceiptOut:
        receipt = self.repo.get(receipt_id)
        if receipt is None:
            raise ReceiptNotFoundError(f"Receipt {receipt_id} not found")
        if receipt.backlog_status != "pending" or not receipt.needs_review:
            raise ValueError(
                "Only receipts awaiting review can be reprocessed with cloud"
            )
        if receipt.missing_image:
            raise ValueError("Re-attach the original before reprocessing with cloud")
        providers = tuple(
            name
            for name in self.settings.enrichment_providers
            if (provider := self.registry.providers.get(name)) is not None
            and provider.kind == "cloud"
            and provider.status()[0]
        )
        if not providers or self.enrichment_worker is None:
            raise ValueError("No cloud enrichment provider is configured")
        queued = self.enrichment_worker.enqueue(
            receipt.id,
            receipt.image_sha256,
            trigger_reason="manual_backlog",
            providers=providers,
            force=True,
        )
        current = self.repo.get(receipt_id)
        if (
            current
            and current.image_sha256 == receipt.image_sha256
            and (
                queued
                or current.enrichment_status
                in {"queued", "enriching", "deferred_offline"}
            )
        ):
            return current
        raise ValueError("Receipt changed. Refresh the backlog before trying again")

    def fold_nested_receipts(self) -> list[int]:
        """Repair stored receipts whose list/discount/final-price blocks were split."""
        changed = self.repo.fold_nested_items()
        for rid in changed:
            receipt = self.repo.get(rid)
            if receipt is not None:
                self._evaluate_and_apply_integrity(receipt)
        return changed

    def set_address_approval(self, receipt_id: int, *, approved: bool) -> ReceiptOut:
        """Trust (or stop trusting) this receipt's address text for duplicate checks."""
        receipt = self.repo.get(receipt_id)
        if receipt is None:
            raise ReceiptNotFoundError(f"Receipt {receipt_id} not found")
        if not receipt.address or not receipt.address.strip():
            raise ValueError("Receipt has no address to approve")
        if approved:
            key = self.repo.approve_address(receipt.address)
        else:
            key = self.repo.revoke_address(receipt.address)
        # Every receipt at the same place gets re-evaluated with the new rule.
        for rid in self.repo.receipt_ids_for_address_key(key or ""):
            sibling = self.repo.get(rid)
            if sibling is not None:
                self._evaluate_and_apply_integrity(sibling)
        return self.repo.get(receipt_id) or receipt

    def reprocess_saved(self, receipt_id: int) -> ReceiptOut:
        receipt = self.repo.get(receipt_id)
        if receipt is None:
            raise ReceiptNotFoundError(f"Receipt {receipt_id} not found")
        return self._normalize_saved_receipt(receipt, ocr_reran=False)

    def patch_receipt(self, receipt_id: int, patch: ReceiptPatchIn) -> ReceiptOut:
        updated = self.repo.patch_receipt(receipt_id, patch, embedder=self.embedder)
        if updated is None:
            raise ReceiptNotFoundError(f"Receipt {receipt_id} not found")
        self.repo.refresh_suggested_aliases()
        # Adding or removing rows changes the sum, so an earlier approval is rechecked.
        rows_changed = any(it.added or it.removed for it in patch.line_items or [])
        return self._normalize_saved_receipt(updated, ocr_reran=rows_changed)

    def delete_receipt(self, receipt_id: int) -> bool:
        paths = self.repo.delete_receipt(receipt_id)
        if not paths:
            return False
        self.repo.refresh_suggested_aliases()
        for path in paths:
            if not self.repo.has_media_reference(path):
                self.file_store.delete(path)
        return True

    def resolve_duplicate(self, receipt_id: int, action: str) -> dict[str, Any]:
        if action == "delete_duplicate":
            deleted = self.delete_receipt(receipt_id)
            if not deleted:
                raise ReceiptNotFoundError(f"Receipt {receipt_id} not found")
            return {"deleted": True, "id": receipt_id}
        if action == "keep_both":
            updated = self.repo.resolve_duplicate_keep_both(receipt_id)
            if updated is None:
                raise ReceiptNotFoundError(f"Receipt {receipt_id} not found")
            final = self._evaluate_and_apply_integrity(updated)
            return final.model_dump()
        raise ValueError(f"Unsupported duplicate resolution action: {action}")

    def check_all_images(self) -> ImageCheckOut:
        rows = self.repo.list_all_receipt_image_paths()
        missing_ids: list[int] = []
        for rid, path, was_missing in rows:
            if not self.file_store.exists(path):
                self.repo.flag_missing_image(rid, True)
                missing_ids.append(rid)
            elif was_missing:
                self.repo.flag_missing_image(rid, False)
        return ImageCheckOut(
            checked=len(rows),
            missing_count=len(missing_ids),
            missing_ids=missing_ids,
        )

    def get_highlights(self, receipt_id: int) -> ReceiptHighlightsOut:
        receipt, image_bytes, mime_type = self._preview_source(receipt_id)
        cache_key = f"highlights:v1:{compute_sha256(image_bytes)}:{_WORKING_MAX_WIDTH}"
        if self.cache is not None and (cached := self.cache.get(cache_key)) is not None:
            payload = json.loads(cached.decode("utf-8"))
            return ReceiptHighlightsOut(
                receipt_id=receipt.id,
                provider="ocria-nano",
                image_width=int(payload["w"]),
                image_height=int(payload["h"]),
                boxes=build_highlight_boxes(payload["boxes"], receipt),
            )

        local_provider = self.registry.providers.get("ocria-nano")
        if mime_type == "application/pdf":
            if local_provider is not None and hasattr(
                local_provider, "extract_highlights"
            ):
                try:
                    img_w, img_h, raw_boxes = local_provider.extract_highlights(
                        image_bytes, mime_type="application/pdf"
                    )
                except Exception:
                    img_w, img_h, raw_boxes = 0, 0, []
            else:
                img_w, img_h, raw_boxes = 0, 0, []
        else:
            work_bytes, _ = _prepare_working_image(image_bytes, mime_type)
            if local_provider is not None and hasattr(
                local_provider, "extract_highlights"
            ):
                img_w, img_h, raw_boxes = local_provider.extract_highlights(work_bytes)
            else:
                with Image.open(io.BytesIO(work_bytes)) as img:
                    img_w, img_h = img.size
                raw_boxes = []

        if self.cache is not None:
            self.cache.set(
                cache_key,
                json.dumps({"w": img_w, "h": img_h, "boxes": list(raw_boxes)}).encode(
                    "utf-8"
                ),
            )

        return ReceiptHighlightsOut(
            receipt_id=receipt.id,
            provider="ocria-nano",
            image_width=img_w,
            image_height=img_h,
            boxes=build_highlight_boxes(raw_boxes, receipt),
        )
