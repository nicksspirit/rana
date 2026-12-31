from __future__ import annotations

import math
import re
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

ReceiptStatus = Literal["ok", "unreadable", "partial"]
HighlightKind = Literal["merchant", "address", "date", "item", "tax", "total", "text"]
BatchStatus = Literal["queued", "running", "completed", "completed_with_errors", "failed"]
ItemType = Literal["grocery", "restaurant", "other"]
NormalizationStatus = Literal["pending", "matched", "unknown", "failed"]
EnrichmentBadgeStatus = Literal[
    "local_ok",
    "queued",
    "enriching",
    "deferred_offline",
    "enriched",
    "kept_local",
]
DuplicateStatus = Literal[
    "checked_clear",
    "suspected_duplicate",
    "skipped_missing_fields",
    "resolved_not_duplicate",
]
BatchItemStatus = Literal[
    "pending",
    "processing",
    "completed",
    "duplicate",
    "skipped",
    "unreadable",
    "failed",
]


_AMOUNT_STR_RE = re.compile(r"^([+-]?(?:\d+(?:\.\d+)?|\.\d+))(?:\s+[A-Za-z]{1,3})?$")


def as_number(value: Any) -> float | None:
    """Parse a float from a number or currency/flag string like '$10.15 FS'."""
    match value:
        case bool() | None:
            return None
        case int() | float():
            val = float(value)
            return val if math.isfinite(val) else None
        case str():
            cleaned = value.replace("$", "").replace(",", "").strip()
            m = _AMOUNT_STR_RE.match(cleaned)
            if not m:
                return None
            val = float(m.group(1))
            return val if math.isfinite(val) else None
        case _:
            return None


def _normalize_card_last4(value: Any) -> str | None:
    if value is None:
        return None
    digits = re.sub(r"\D", "", str(value))
    if len(digits) >= 4:
        return digits[-4:]
    return None


class LineItem(BaseModel):
    id: int | None = None
    position: int = 0
    name: str
    ocr_name: str | None = None
    name_manually_edited: bool = False
    price: float | None = None
    price_usd: float | None = None
    # Nested receipts: price is the final price; list_price - discount should equal it.
    list_price: float | None = None
    discount: float | None = None
    ocr_price: float | None = None
    price_manually_edited: bool = False
    manually_added: bool = False
    quantity: float | None = None
    unit: str | None = None
    raw_line: str | None = None
    chunk_index: int = 0
    variant_id: int | None = None
    canonical_name: str | None = None
    item_type: ItemType = "other"
    normalization_status: NormalizationStatus = "pending"
    parent_category: str | None = None
    subcategory: str | None = None
    restaurant_scope_key: str | None = None


class ReceiptExtraction(BaseModel):
    raw_text: str = ""
    merchant: str | None = None
    address: str | None = None
    receipt_date: str | None = None
    subtotal: float | None = None
    tax: float | None = None
    fees: float | None = None
    total: float | None = None
    currency: str | None = None
    card_last4: str | None = None
    line_items: list[LineItem] = Field(default_factory=list)
    readable: bool = True

    @field_validator("card_last4", mode="before")
    @classmethod
    def _validate_card_last4(cls, v: Any) -> str | None:
        return _normalize_card_last4(v)

    @model_validator(mode="after")
    def _fold_nested_items(self) -> ReceiptExtraction:
        from rana.nested import collapse_nested_items

        self.line_items = collapse_nested_items(self.line_items, self.raw_text)
        return self


class ChunkRecord(BaseModel):
    chunk_index: int
    y_start: int
    y_end: int
    status: Literal["ok", "failed"]
    error: str | None = None
    raw_text: str = ""
    item_count: int = 0
    extracted_total: float | None = None


class ReceiptOut(BaseModel):
    address_key: str | None = None
    address_approved: bool = False
    currency: str = "USD"
    fx_usd_per_unit: float = 1.0
    subtotal_usd: float | None = None
    tax_usd: float | None = None
    fees_usd: float | None = None
    total_usd: float | None = None
    total_display: str | None = None
    total_usd_display: str | None = None

    id: int
    status: ReceiptStatus
    unreadable_reason: str | None = None
    duplicate: bool = False
    image_path: str
    preview_path: str | None = Field(default=None, exclude=True)
    image_size_bytes: int
    image_sha256: str
    image_url: str
    mime_type: str
    provider: str
    fallback_from: str | None = None
    enrichment_error: str | None = None
    merchant: str | None = None
    address: str | None = None
    receipt_date: str | None = None
    subtotal: float | None = None
    tax: float | None = None
    fees: float | None = None
    total: float | None = None
    card_last4: str | None = None
    raw_text: str = ""
    line_items: list[LineItem] = Field(default_factory=list)
    chunks_total: int = 1
    chunks_succeeded: int = 1
    chunks_failed: int = 0
    chunks: list[ChunkRecord] = Field(default_factory=list)
    store_type: ItemType = "other"
    normalization_failed: bool = False
    normalization_error: str | None = None
    ocr_confidence: float | None = None
    needs_review: bool = False
    review_reason: str | None = None
    backlog_status: Literal["pending", "confirmed", "amended", "rejected"] | None = None
    backlog_added_at: str | None = None
    excluded_from_stats: bool = False
    duplicate_status: DuplicateStatus = "checked_clear"
    duplicate_of_receipt_id: int | None = None
    duplicate_skip_reason: str | None = None
    totals_mismatch: bool = False
    totals_mismatch_reason: str | None = None
    ocr_total: float | None = None
    is_manual_edit: bool = False
    missing_image: bool = False
    enrichment_status: EnrichmentBadgeStatus = "local_ok"
    enrichment_label: str = "Local OK"
    created_at: str
    updated_at: str

    def to_extraction(self) -> ReceiptExtraction:
        data = {
            k: getattr(self, k) for k in ReceiptExtraction.model_fields if k != "readable"
        }
        return ReceiptExtraction(**data, readable=self.status != "unreadable")


class HighlightBox(BaseModel):
    x: float
    y: float
    w: float
    h: float
    text: str
    confidence: float | None = None
    kind: HighlightKind = "text"


class ReceiptHighlightsOut(BaseModel):
    receipt_id: int
    provider: str
    image_width: int
    image_height: int
    boxes: list[HighlightBox] = Field(default_factory=list)


class BatchCreateIn(BaseModel):
    folder_path: str
    provider: str | None = None


class BatchItemOut(BaseModel):
    id: int
    batch_id: int
    position: int
    file_path: str
    filename: str
    status: BatchItemStatus
    attempts: int = 0
    receipt_id: int | None = None
    reason: str | None = None
    updated_at: str


class BatchCountsOut(BaseModel):
    total: int = 0
    processed: int = 0
    succeeded: int = 0
    duplicates: int = 0
    skipped: int = 0
    unreadable: int = 0
    failed: int = 0
    pending: int = 0


class BatchOut(BaseModel):
    id: int
    folder_path: str
    provider: str | None = None
    status: BatchStatus
    counts: BatchCountsOut
    items: list[BatchItemOut] = Field(default_factory=list)
    created_at: str
    updated_at: str


class CanonicalVariantOut(BaseModel):
    id: int
    canonical_name: str
    item_type: ItemType
    parent_category: str | None = None
    subcategory: str | None = None
    restaurant_scope_key: str | None = None
    size_value: float | None = None
    size_unit: str | None = None
    embedding_model: str | None = None
    created_at: str
    updated_at: str


class CanonicalVariantCreateIn(BaseModel):
    canonical_name: str
    item_type: ItemType = "grocery"
    parent_category: str | None = None
    subcategory: str | None = None
    hierarchy_levels: list[str] | None = None
    restaurant_scope_key: str | None = None
    size_value: float | None = None
    size_unit: str | None = None


class StoreAliasCreateIn(BaseModel):
    store_key: str
    shorthand_raw: str
    canonical_name: str
    item_type: ItemType = "grocery"
    parent_category: str | None = None
    subcategory: str | None = None
    hierarchy_levels: list[str] | None = None
    restaurant_scope_key: str | None = None
    size_value: float | None = None
    size_unit: str | None = None


class StoreAliasOut(BaseModel):
    id: int
    store_key: str
    shorthand_norm: str
    shorthand_raw: str
    variant_id: int
    canonical_name: str
    item_type: ItemType
    parent_category: str | None = None
    subcategory: str | None = None
    restaurant_scope_key: str | None = None
    source: str
    created_at: str


class ParentHierarchyOut(BaseModel):
    parent_category: str
    item_type: ItemType
    subcategories: list[str] = Field(default_factory=list)
    variants: list[CanonicalVariantOut] = Field(default_factory=list)


class LineItemPatchIn(BaseModel):
    id: int | None = None
    position: int | None = None
    name: str | None = None
    price: float | None = None
    canonical_name: str | None = None
    parent_category: str | None = None
    subcategory: str | None = None
    added: bool = False
    removed: bool = False

    @model_validator(mode="after")
    def _added_needs_a_name(self) -> LineItemPatchIn:
        if self.added and not (self.name or "").strip():
            raise ValueError("A new item needs a name")
        return self


class ReceiptPatchIn(BaseModel):
    merchant: str | None = None
    address: str | None = None
    receipt_date: str | None = None
    subtotal: float | None = None
    tax: float | None = None
    fees: float | None = None
    total: float | None = None
    currency: str | None = None
    card_last4: str | None = None
    line_items: list[LineItemPatchIn] | None = None


class DuplicateResolutionIn(BaseModel):
    action: Literal["keep_both", "delete_duplicate"]


class BacklogOut(BaseModel):
    items: list[ReceiptOut] = Field(default_factory=list)
    total: int = 0
    counts_by_reason: dict[str, int] = Field(default_factory=dict)


class SuggestedAliasOut(BaseModel):
    id: int
    store_key: str
    shorthand_norm: str
    shorthand_sample: str
    canonical_name: str
    item_type: ItemType
    variant_id: int | None = None
    status: Literal["pending", "promoted", "dismissed"]
    receipt_count: int = 0
    created_at: str


class ImageCheckOut(BaseModel):
    checked: int
    missing_count: int
    missing_ids: list[int] = Field(default_factory=list)


def normalize_extraction_dict(data: dict[str, Any]) -> dict[str, Any]:
    """Normalize messy LLM/OCR JSON into ReceiptExtraction-compatible shape."""
    out = dict(data)
    if not out.get("receipt_date") and out.get("date"):
        out["receipt_date"] = out.pop("date")

    if not out.get("line_items"):
        for alias in ("items", "lineItems", "line items", "products"):
            if isinstance(out.get(alias), list):
                out["line_items"] = out.pop(alias)
                break

    items: list[dict[str, Any]] = []
    for item in out.get("line_items") or []:
        if not isinstance(item, dict):
            continue
        name = next(
            (
                item[k]
                for k in (
                    "name",
                    "item_name",
                    "description",
                    "item",
                    "product",
                    "title",
                    "label",
                )
                if item.get(k)
            ),
            "",
        )
        raw_price = next(
            (
                item[k]
                for k in (
                    "price",
                    "final_price",
                    "unit_price",
                    "amount",
                    "total",
                    "line_total",
                    "cost",
                )
                if k in item
            ),
            None,
        )
        qty = as_number(item.get("quantity") if "quantity" in item else item.get("qty"))
        items.append(
            {
                "name": str(name).strip(),
                "price": as_number(raw_price),
                "quantity": qty,
                "unit": str(item["unit"]).strip() if item.get("unit") else None,
                "raw_line": str(item["raw_line"])
                if item.get("raw_line") is not None
                else None,
                "chunk_index": int(item.get("chunk_index", 0) or 0),
            }
        )
    out["line_items"] = [i for i in items if i["name"]]

    for num_field in ("subtotal", "tax", "fees", "total"):
        if num_field in out:
            out[num_field] = as_number(out[num_field])

    if "card_last4" in out:
        out["card_last4"] = _normalize_card_last4(out["card_last4"])
    if out.get("raw_text") is None:
        out["raw_text"] = ""
    return out
