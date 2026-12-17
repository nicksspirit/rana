from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

from rana.schemas import ItemType, LineItem, ReceiptExtraction, ReceiptStatus

DuplicateStatus = Literal[
    "checked_clear",
    "suspected_duplicate",
    "skipped_missing_fields",
    "resolved_not_duplicate",
]

_STREET_ABBREVS: dict[str, str] = {
    "street": "st",
    "st": "st",
    "road": "rd",
    "rd": "rd",
    "boulevard": "blvd",
    "blvd": "blvd",
    "avenue": "ave",
    "ave": "ave",
    "drive": "dr",
    "dr": "dr",
    "lane": "ln",
    "ln": "ln",
    "court": "ct",
    "ct": "ct",
    "place": "pl",
    "pl": "pl",
    "parkway": "pkwy",
    "pkwy": "pkwy",
    "highway": "hwy",
    "hwy": "hwy",
    "circle": "cir",
    "cir": "cir",
    "terrace": "ter",
    "ter": "ter",
    "north": "n",
    "south": "s",
    "east": "e",
    "west": "w",
    "northeast": "ne",
    "northwest": "nw",
    "southeast": "se",
    "southwest": "sw",
}

_NON_STREET_PREFIXES = frozenset(
    {"store", "loc", "location", "unit", "branch", "ste", "suite"}
)

_DATE_FORMATS: tuple[str, ...] = (
    "%Y-%m-%d",
    "%m/%d/%Y",
    "%m/%d/%y",
    "%m-%d-%Y",
    "%m-%d-%y",
    "%Y/%m/%d",
    "%b %d %Y",
    "%B %d %Y",
    "%b %d, %Y",
    "%B %d, %Y",
)


@dataclass(frozen=True)
class DuplicateCandidate:
    id: int
    address_key: str | None
    date_key: str | None
    total: float | None


@dataclass(frozen=True)
class DuplicateCheckResult:
    status: Literal["checked_clear", "suspected_duplicate", "skipped_missing_fields"]
    duplicate_of_id: int | None = None
    skip_reason: str | None = None


@dataclass(frozen=True)
class TotalsCheckResult:
    mismatch: bool
    reason: str | None = None
    computed_sum: float | None = None


@dataclass(frozen=True)
class AliasEditEvent:
    receipt_id: int
    store_key: str
    raw_name: str
    shorthand_norm: str
    canonical_name: str
    variant_id: int | None
    item_type: ItemType


@dataclass(frozen=True)
class AliasPromotionCandidate:
    store_key: str
    shorthand_norm: str
    shorthand_sample: str
    canonical_name: str
    variant_id: int | None
    item_type: ItemType
    receipt_ids: tuple[int, ...]


@dataclass(frozen=True)
class ReviewDecision:
    needs_review: bool
    review_reason: str | None
    excluded_from_stats: bool


def normalize_address_key(address: str | None) -> str | None:
    """Normalize a physical street address; return None for store-number-only or city-only
    lines."""
    if not address or not address.strip():
        return None
    primary = address.split(",", 1)[0].strip() if "," in address else address.strip()
    cleaned = re.sub(r"[^a-z0-9\s]", " ", primary.lower())
    tokens = [t for t in cleaned.split() if t]
    if len(tokens) < 2:
        return None
    if tokens[0] in _NON_STREET_PREFIXES:
        return None
    if not re.match(r"^\d+[a-z]?$", tokens[0]):
        return None
    # Reject bare "12345" or "97205 OR" style zip/state fragments
    rest = tokens[1:]
    if (
        len(tokens) == 2
        and len(tokens[0]) == 5
        and len(tokens[1]) == 2
        and tokens[1].isalpha()
    ):
        return None
    if not any(re.search(r"[a-z]{2,}", t) for t in rest):
        return None
    norm_tokens = [_STREET_ABBREVS.get(t, t) for t in tokens]
    return " ".join(norm_tokens)


def normalize_date_key(receipt_date: str | None) -> str | None:
    if not receipt_date or not receipt_date.strip():
        return None
    raw = re.sub(r"\s+", " ", receipt_date.strip())
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(raw, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return raw.lower()


def evaluate_duplicate_check(
    address: str | None,
    receipt_date: str | None,
    total: float | None,
    existing_candidates: Sequence[DuplicateCandidate],
    *,
    self_id: int | None = None,
) -> DuplicateCheckResult:
    addr_key = normalize_address_key(address)
    date_key = normalize_date_key(receipt_date)
    missing: list[str] = []
    if addr_key is None:
        missing.append("address")
    if date_key is None:
        missing.append("date")
    if total is None:
        missing.append("total")
    if missing:
        return DuplicateCheckResult(
            status="skipped_missing_fields",
            duplicate_of_id=None,
            skip_reason=f"duplicate check skipped — {', '.join(missing)} missing",
        )

    target_total = round(float(total), 2)
    for cand in existing_candidates:
        if self_id is not None and cand.id == self_id:
            continue
        if cand.address_key is None or cand.date_key is None or cand.total is None:
            continue
        if (
            cand.address_key == addr_key
            and cand.date_key == date_key
            and round(float(cand.total), 2) == target_total
        ):
            return DuplicateCheckResult(
                status="suspected_duplicate",
                duplicate_of_id=cand.id,
                skip_reason=None,
            )
    return DuplicateCheckResult(
        status="checked_clear", duplicate_of_id=None, skip_reason=None
    )


def _extract_item_price(item: LineItem | Mapping[str, Any]) -> float | None:
    if isinstance(item, Mapping):
        val = item.get("price")
    else:
        val = item.price
    return float(val) if val is not None else None


def evaluate_totals_mismatch(
    line_items: Sequence[LineItem | Mapping[str, Any]],
    subtotal: float | None,
    tax: float | None,
    fees: float | None,
    total: float | None,
    *,
    tolerance: float = 0.05,
) -> TotalsCheckResult:
    if total is None:
        return TotalsCheckResult(
            mismatch=True,
            reason="Missing final receipt total",
            computed_sum=None,
        )

    tax_val = float(tax) if tax is not None else 0.0
    fees_val = float(fees) if fees is not None else 0.0
    priced = [p for it in line_items if (p := _extract_item_price(it)) is not None]

    if priced:
        items_sum = round(sum(priced), 2)
        computed_items_total = round(items_sum + tax_val + fees_val, 2)
        if abs(computed_items_total - float(total)) <= tolerance:
            return TotalsCheckResult(
                mismatch=False, reason=None, computed_sum=computed_items_total
            )
        if subtotal is not None:
            sub_val = float(subtotal)
            computed_sub_total = round(sub_val + tax_val + fees_val, 2)
            if (
                abs(items_sum - sub_val) <= tolerance
                and abs(computed_sub_total - float(total)) <= tolerance
            ):
                return TotalsCheckResult(
                    mismatch=False, reason=None, computed_sum=computed_sub_total
                )
        delta = abs(computed_items_total - float(total))
        return TotalsCheckResult(
            mismatch=True,
            reason=(
                f"Items + tax/fees ({computed_items_total:.2f}) differs from "
                f"total ({float(total):.2f}) by {delta:.2f}"
            ),
            computed_sum=computed_items_total,
        )

    if subtotal is not None:
        computed_sub_total = round(float(subtotal) + tax_val + fees_val, 2)
        if abs(computed_sub_total - float(total)) <= tolerance:
            return TotalsCheckResult(
                mismatch=False, reason=None, computed_sum=computed_sub_total
            )
        delta = abs(computed_sub_total - float(total))
        return TotalsCheckResult(
            mismatch=True,
            reason=(
                f"Subtotal + tax/fees ({computed_sub_total:.2f}) differs from "
                f"total ({float(total):.2f}) by {delta:.2f}"
            ),
            computed_sum=computed_sub_total,
        )

    return TotalsCheckResult(
        mismatch=False, reason=None, computed_sum=round(float(total), 2)
    )


def apply_sticky_edits(
    extracted: ReceiptExtraction,
    manual_fields: Mapping[str, Any],
    manual_items: Sequence[LineItem],
) -> ReceiptExtraction:
    """Re-apply human-edited receipt fields and manually locked line items onto fresh OCR
    output."""
    header_keys = (
        "merchant",
        "address",
        "receipt_date",
        "subtotal",
        "tax",
        "fees",
        "total",
        "card_last4",
    )
    updates: dict[str, Any] = {}
    for key in header_keys:
        if key in manual_fields:
            updates[key] = manual_fields[key]

    edited_by_pos = {
        it.position: it
        for it in manual_items
        if it.name_manually_edited or it.price_manually_edited
    }
    if edited_by_pos:
        merged_items: list[LineItem] = []
        fresh_items = list(extracted.line_items)
        max_len = max(len(fresh_items), max(edited_by_pos.keys()) + 1)
        for pos in range(max_len):
            manual_it = edited_by_pos.get(pos)
            fresh_it = fresh_items[pos] if pos < len(fresh_items) else None
            if manual_it is not None and fresh_it is not None:
                item_updates: dict[str, Any] = {
                    "name": manual_it.name
                    if manual_it.name_manually_edited
                    else fresh_it.name,
                    "ocr_name": fresh_it.name,
                    "name_manually_edited": manual_it.name_manually_edited,
                    "price": manual_it.price
                    if manual_it.price_manually_edited
                    else fresh_it.price,
                    "ocr_price": fresh_it.price,
                    "price_manually_edited": manual_it.price_manually_edited,
                }
                if manual_it.name_manually_edited:
                    item_updates.update(
                        {
                            "variant_id": manual_it.variant_id,
                            "canonical_name": manual_it.canonical_name,
                            "item_type": manual_it.item_type,
                            "normalization_status": manual_it.normalization_status,
                            "parent_category": manual_it.parent_category,
                            "subcategory": manual_it.subcategory,
                            "restaurant_scope_key": manual_it.restaurant_scope_key,
                        }
                    )
                merged_items.append(fresh_it.model_copy(update=item_updates))
            elif manual_it is not None:
                merged_items.append(manual_it.model_copy(update={"position": pos}))
            elif fresh_it is not None:
                merged_items.append(fresh_it.model_copy(update={"position": pos}))
        updates["line_items"] = merged_items

    return extracted.model_copy(update=updates)


def find_alias_promotion_candidate(
    edit_history: Sequence[AliasEditEvent],
    *,
    existing_aliases: frozenset[tuple[str, str]] = frozenset(),
    dismissed: frozenset[tuple[str, str]] = frozenset(),
    threshold: int = 3,
) -> tuple[AliasPromotionCandidate, ...]:
    grouped: dict[tuple[str, str, str], list[AliasEditEvent]] = {}
    for ev in edit_history:
        if not ev.store_key or not ev.shorthand_norm or not ev.canonical_name:
            continue
        if (ev.store_key, ev.shorthand_norm) in existing_aliases:
            continue
        if (ev.store_key, ev.shorthand_norm) in dismissed:
            continue
        key = (ev.store_key, ev.shorthand_norm, ev.canonical_name.strip().lower())
        grouped.setdefault(key, []).append(ev)

    candidates: list[AliasPromotionCandidate] = []
    for (store_key, shorthand_norm, _), events in sorted(grouped.items()):
        distinct_ids = tuple(sorted({e.receipt_id for e in events}))
        if len(distinct_ids) >= threshold:
            sample = events[-1]
            candidates.append(
                AliasPromotionCandidate(
                    store_key=store_key,
                    shorthand_norm=shorthand_norm,
                    shorthand_sample=sample.raw_name,
                    canonical_name=sample.canonical_name,
                    variant_id=sample.variant_id,
                    item_type=sample.item_type,
                    receipt_ids=distinct_ids,
                )
            )
    return tuple(candidates)


def compute_ocr_confidence(
    extraction: ReceiptExtraction,
    status: ReceiptStatus,
    *,
    box_confidences: Sequence[float] = (),
) -> float:
    if status == "unreadable":
        return 0.15
    score = 0.10 if status == "ok" else 0.0
    if extraction.merchant and extraction.merchant.strip():
        score += 0.20
    if normalize_date_key(extraction.receipt_date) is not None:
        score += 0.15
    if extraction.total is not None:
        score += 0.25
    priced = [it for it in extraction.line_items if it.price is not None]
    if priced:
        score += 0.20
    if extraction.line_items:
        known = sum(
            1 for it in extraction.line_items if it.normalization_status != "unknown"
        )
        score += 0.10 * (known / len(extraction.line_items))
    if box_confidences:
        mean_box = sum(max(0.0, min(1.0, float(c))) for c in box_confidences) / len(
            box_confidences
        )
        score = 0.7 * score + 0.3 * mean_box
    return round(min(1.0, max(0.0, score)), 4)


def evaluate_review_routing(
    status: ReceiptStatus,
    confidence: float | None,
    totals_mismatch: bool,
    duplicate_status: str,
    missing_image: bool = False,
    *,
    confidence_threshold: float = 0.75,
) -> ReviewDecision:
    if status == "unreadable":
        return ReviewDecision(
            needs_review=True, review_reason="unreadable", excluded_from_stats=True
        )
    if confidence is not None and confidence < confidence_threshold:
        return ReviewDecision(
            needs_review=True, review_reason="low_confidence", excluded_from_stats=True
        )
    if totals_mismatch:
        return ReviewDecision(
            needs_review=True, review_reason="totals_mismatch", excluded_from_stats=True
        )
    if duplicate_status == "suspected_duplicate":
        return ReviewDecision(
            needs_review=True,
            review_reason="suspected_duplicate",
            excluded_from_stats=True,
        )
    return ReviewDecision(
        needs_review=False, review_reason=None, excluded_from_stats=False
    )
