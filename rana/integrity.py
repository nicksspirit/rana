from __future__ import annotations

import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from difflib import SequenceMatcher
from typing import Any, Literal

from rana.nested import item_is_reconciled
from rana.normalize import normalize_shorthand_key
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

# Lot designators used in many countries ("Plot 1095 Umar Shuaibu Avenue", "No. 5 ...").
_LOT_DESIGNATORS = frozenset({"plot", "no", "house", "block", "blk", "shop", "lot"})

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


def lenient_address_key(address: str | None) -> str | None:
    """Key for a free-form place name ("Accra Mall") that a human approved."""
    if not address or not address.strip():
        return None
    cleaned = re.sub(r"[^a-z0-9\s]", " ", address.lower())
    tokens = [_STREET_ABBREVS.get(t, t) for t in cleaned.split() if t]
    return " ".join(tokens) or None


def normalize_address_key(
    address: str | None, approved_keys: Collection[str] = ()
) -> str | None:
    """Return the strict street key, or the lenient key if a human approved it."""
    strict = _strict_address_key(address)
    if strict is not None:
        return strict
    lenient = lenient_address_key(address)
    return lenient if lenient is not None and lenient in approved_keys else None


def _strict_address_key(address: str | None) -> str | None:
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
    street_tokens = tokens[1:] if tokens[0] in _LOT_DESIGNATORS else tokens
    if not street_tokens or not re.match(r"^\d+[a-z]?$", street_tokens[0]):
        return None
    if len(street_tokens) < 2:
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
    approved_address_keys: Collection[str] = (),
) -> DuplicateCheckResult:
    addr_key = normalize_address_key(address, approved_address_keys)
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


def _format_sum_components(base_label: str, tax_val: float, fees_val: float) -> str:
    parts = [base_label]
    if tax_val != 0.0:
        parts.append("tax")
    if fees_val != 0.0:
        parts.append("fees")
    if len(parts) == 1:
        return f"{base_label} sum"
    return " + ".join(parts)


def evaluate_totals_mismatch(
    line_items: Sequence[LineItem | Mapping[str, Any]],
    subtotal: float | None,
    tax: float | None,
    fees: float | None,
    total: float | None,
    *,
    tolerance: float = 0.05,
) -> TotalsCheckResult:
    result = _evaluate_totals(line_items, subtotal, tax, fees, total, tolerance=tolerance)
    if result.mismatch:
        return result
    for item in line_items:
        if isinstance(item, LineItem) and not item_is_reconciled(item):
            return TotalsCheckResult(
                mismatch=True,
                reason=(
                    f"Item '{item.name}': list ${item.list_price:.2f} - discounts "
                    f"${item.discount:.2f} differs from final ${item.price:.2f}"
                ),
                computed_sum=result.computed_sum,
            )
    return result


def _evaluate_totals(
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
        # Tax-inclusive receipts: items already add to the total, and the printed
        # subtotal plus tax is only a breakdown of that same amount.
        if (
            subtotal is not None
            and tax_val > 0
            and abs(items_sum + fees_val - float(total)) <= tolerance
            and abs(float(subtotal) + tax_val + fees_val - float(total)) <= tolerance
        ):
            return TotalsCheckResult(
                mismatch=False, reason=None, computed_sum=float(total)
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
        sum_label = _format_sum_components("Items", tax_val, fees_val)
        return TotalsCheckResult(
            mismatch=True,
            reason=(
                f"{sum_label} (${computed_items_total:.2f}) differs from "
                f"total (${float(total):.2f}) by ${delta:.2f}"
            ),
            computed_sum=computed_items_total,
        )

    # A matching subtotal says nothing about the items, so this always needs review.
    return TotalsCheckResult(
        mismatch=True,
        reason=f"No priced line items to check against total (${float(total):.2f})",
        computed_sum=0.0,
    )


def _same_price(left: float | None, right: float | None) -> bool:
    return left is not None and right is not None and abs(left - right) <= 0.01


def _looks_like(
    saved_names: Sequence[str | None],
    saved_prices: Sequence[float | None],
    fresh: LineItem,
) -> bool:
    """Whether a scanned line is a slightly different reading of a saved row."""
    fresh_key = normalize_shorthand_key(fresh.ocr_name or fresh.name).replace(" ", "")
    score = max(
        (
            SequenceMatcher(
                None, normalize_shorthand_key(name).replace(" ", ""), fresh_key
            ).ratio()
            for name in saved_names
            if name
        ),
        default=0.0,
    )
    same_price = any(_same_price(price, fresh.price) for price in saved_prices)
    return score >= (0.5 if same_price else 0.85)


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

    edited_items = [
        it
        for it in manual_items
        if it.name_manually_edited or it.price_manually_edited or it.manually_added
    ]
    removed_items = manual_fields.get("removed_items", [])
    if edited_items or removed_items:
        merged_header = extracted.model_copy(update=updates)
        saved_add_up = (
            any(it.price is not None for it in manual_items)
            and not evaluate_totals_mismatch(
                manual_items,
                merged_header.subtotal,
                merged_header.tax,
                merged_header.fees,
                merged_header.total,
            ).mismatch
        )
        # Once the hand-checked list adds up, a new scan has nothing to add to it.
        if saved_add_up:
            updates["line_items"] = [
                it.model_copy(update={"position": idx})
                for idx, it in enumerate(manual_items)
            ]
            return extracted.model_copy(update=updates)

        fresh_items = list(extracted.line_items)
        claimed_fresh: set[int] = set()
        matched_by_fresh_idx: dict[int, LineItem] = {}
        unmatched_manuals: list[LineItem] = []

        # Pass 1: match by normalized ocr_name, or edited name if cloud corrected it
        # (tie-break by ocr_price/price, then position).
        for manual_it in edited_items:
            keys_to_try: list[str] = []
            ocr_key = normalize_shorthand_key(manual_it.ocr_name or manual_it.name)
            if ocr_key:
                keys_to_try.append(ocr_key)
            if manual_it.name_manually_edited:
                name_key = normalize_shorthand_key(manual_it.name)
                if name_key and name_key not in keys_to_try:
                    keys_to_try.append(name_key)

            candidates: list[tuple[int, LineItem]] = []
            for key in keys_to_try:
                candidates = [
                    (idx, fresh_it)
                    for idx, fresh_it in enumerate(fresh_items)
                    if idx not in claimed_fresh
                    and normalize_shorthand_key(fresh_it.ocr_name or fresh_it.name) == key
                ]
                if candidates:
                    break

            if not candidates:
                candidates = [
                    (idx, fresh_it)
                    for idx, fresh_it in enumerate(fresh_items)
                    if idx not in claimed_fresh
                    and _looks_like(
                        (manual_it.name, manual_it.ocr_name),
                        (manual_it.price, manual_it.ocr_price),
                        fresh_it,
                    )
                ]

            if candidates:
                ref_price = (
                    manual_it.ocr_price
                    if manual_it.ocr_price is not None
                    else manual_it.price
                )

                def _rank(pair: tuple[int, LineItem]) -> tuple[int, int, int]:
                    idx, fresh_it = pair
                    price_miss = (
                        0
                        if (
                            ref_price is not None
                            and fresh_it.price is not None
                            and abs(ref_price - fresh_it.price) <= 0.01
                        )
                        else 1
                    )
                    return (price_miss, abs(idx - manual_it.position), idx)

                best_idx, _ = min(candidates, key=_rank)
                claimed_fresh.add(best_idx)
                matched_by_fresh_idx[best_idx] = manual_it
                continue
            unmatched_manuals.append(manual_it)

        # Pass 2: fallback to unclaimed positional slot, else append at tail.
        leftover_manuals: list[LineItem] = []
        for manual_it in unmatched_manuals:
            pos = manual_it.position
            if (
                not manual_it.manually_added
                and 0 <= pos < len(fresh_items)
                and pos not in claimed_fresh
            ):
                claimed_fresh.add(pos)
                matched_by_fresh_idx[pos] = manual_it
            else:
                leftover_manuals.append(manual_it)

        dropped: set[int] = set()
        for gone in removed_items:
            for idx, fresh_it in enumerate(fresh_items):
                if idx in claimed_fresh or idx in dropped:
                    continue
                if _looks_like(
                    (gone["name"], gone["ocr_name"]),
                    (gone["price"], gone["ocr_price"]),
                    fresh_it,
                ):
                    dropped.add(idx)
                    break

        merged_items: list[LineItem] = []
        for idx, fresh_it in enumerate(fresh_items):
            if idx in dropped:
                continue
            manual_it = matched_by_fresh_idx.get(idx)
            if manual_it is not None:
                item_updates: dict[str, Any] = {
                    "position": len(merged_items),
                    "manually_added": manual_it.manually_added,
                    "name": manual_it.name
                    if manual_it.name_manually_edited or manual_it.manually_added
                    else fresh_it.name,
                    "ocr_name": fresh_it.name,
                    "name_manually_edited": manual_it.name_manually_edited,
                    "price": manual_it.price
                    if manual_it.price_manually_edited
                    else fresh_it.price,
                    "ocr_price": fresh_it.price,
                    "price_manually_edited": manual_it.price_manually_edited,
                }
                if manual_it.name_manually_edited or manual_it.manually_added:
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
            else:
                merged_items.append(
                    fresh_it.model_copy(update={"position": len(merged_items)})
                )

        for manual_it in leftover_manuals:
            merged_items.append(
                manual_it.model_copy(update={"position": len(merged_items)})
            )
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
    include_normalization: bool = True,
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
    if include_normalization and extraction.line_items:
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
