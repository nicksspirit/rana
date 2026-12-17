from __future__ import annotations

import re
import statistics
from collections.abc import Sequence
from typing import Any

from rana.integrity import normalize_date_key
from rana.normalize import extract_pack_size
from rana.schemas import LineItem, ReceiptOut

# Canonical unit conversion table: unit_key -> (multiplier_to_base, base_unit)
_UNIT_CONVERSIONS: dict[str, tuple[float, str]] = {
    # Mass -> oz
    "oz": (1.0, "oz"),
    "ounce": (1.0, "oz"),
    "ounces": (1.0, "oz"),
    "lb": (16.0, "oz"),
    "lbs": (16.0, "oz"),
    "pound": (16.0, "oz"),
    "pounds": (16.0, "oz"),
    "g": (0.035274, "oz"),
    "gram": (0.035274, "oz"),
    "grams": (0.035274, "oz"),
    "kg": (35.274, "oz"),
    "kilogram": (35.274, "oz"),
    # Volume -> fl oz
    "fl oz": (1.0, "fl oz"),
    "fl_oz": (1.0, "fl oz"),
    "floz": (1.0, "fl oz"),
    "fluid oz": (1.0, "fl oz"),
    "pt": (16.0, "fl oz"),
    "pint": (16.0, "fl oz"),
    "qt": (32.0, "fl oz"),
    "quart": (32.0, "fl oz"),
    "gal": (128.0, "fl oz"),
    "gallon": (128.0, "fl oz"),
    "gallons": (128.0, "fl oz"),
    "hgal": (64.0, "fl oz"),
    "ml": (0.033814, "fl oz"),
    "l": (33.814, "fl oz"),
    "liter": (33.814, "fl oz"),
    "liters": (33.814, "fl oz"),
    # Count -> ct
    "ct": (1.0, "ct"),
    "count": (1.0, "ct"),
    "ea": (1.0, "ct"),
    "each": (1.0, "ct"),
    "pk": (1.0, "ct"),
    "pack": (1.0, "ct"),
}

_CHAIN_SUFFIX_RE = re.compile(r"(?:\s+(?:store\s*)?#\d+|\s+#\d+)\s*$", re.IGNORECASE)


def normalize_chain_name(merchant: str | None) -> str:
    if not merchant or not merchant.strip():
        return "Unknown Store"
    cleaned = re.sub(r"\s+", " ", merchant.strip())
    cleaned = _CHAIN_SUFFIX_RE.sub("", cleaned).strip()
    if not cleaned:
        return "Unknown Store"
    return cleaned.title() if cleaned.isupper() or cleaned.islower() else cleaned


def convert_to_base_unit(
    quantity: float | None,
    unit: str | None,
) -> tuple[float, str] | None:
    if quantity is None or quantity <= 0 or not unit:
        return None
    key = re.sub(r"\s+", " ", unit.strip().lower().replace(".", ""))
    spec = _UNIT_CONVERSIONS.get(key)
    if spec is None:
        return None
    factor, base_unit = spec
    return round(float(quantity) * factor, 6), base_unit


def _resolve_item_base_unit(item: LineItem) -> tuple[float, str] | None:
    qty = item.quantity
    unit = item.unit
    if unit is None:
        size_val, size_unit = extract_pack_size(item.canonical_name or item.name)
        if size_val is not None and size_unit is not None:
            qty = size_val
            unit = size_unit
    elif qty is None:
        qty = 1.0
    if qty is None:
        qty = 1.0
    return convert_to_base_unit(qty, unit)


def _is_dashboard_included(receipt: ReceiptOut) -> bool:
    if receipt.excluded_from_stats:
        return False
    return receipt.status in ("ok", "partial")


def _in_date_range(
    receipt: ReceiptOut,
    date_from: str | None,
    date_to: str | None,
) -> bool:
    if not date_from and not date_to:
        return True
    norm_date = normalize_date_key(receipt.receipt_date)
    if norm_date is None:
        return False
    norm_from = normalize_date_key(date_from) if date_from else None
    norm_to = normalize_date_key(date_to) if date_to else None
    if norm_from and norm_date < norm_from:
        return False
    if norm_to and norm_date > norm_to:
        return False
    return True


def _item_matches_query(receipt: ReceiptOut, item: LineItem, q_lower: str) -> bool:
    fields = (
        receipt.merchant,
        item.canonical_name,
        item.name,
        item.parent_category,
        item.subcategory,
    )
    return any(f and q_lower in f.lower() for f in fields)


def _receipt_matches_query(receipt: ReceiptOut, q_lower: str) -> bool:
    if receipt.merchant and q_lower in receipt.merchant.lower():
        return True
    return any(_item_matches_query(receipt, it, q_lower) for it in receipt.line_items)


def _filter_included_receipts(
    receipts: Sequence[ReceiptOut],
    *,
    q: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
) -> tuple[list[ReceiptOut], int]:
    q_clean = q.strip().lower() if q and q.strip() else None
    included: list[ReceiptOut] = []
    excluded_backlog = 0
    for r in receipts:
        if not _in_date_range(r, date_from, date_to):
            continue
        if r.excluded_from_stats:
            excluded_backlog += 1
            continue
        if not _is_dashboard_included(r):
            continue
        if q_clean and not _receipt_matches_query(r, q_clean):
            continue
        included.append(r)
    return included, excluded_backlog


def _iter_matching_items(
    receipts: Sequence[ReceiptOut],
    *,
    q: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
) -> list[tuple[ReceiptOut, LineItem]]:
    q_clean = q.strip().lower() if q and q.strip() else None
    out: list[tuple[ReceiptOut, LineItem]] = []
    for r in receipts:
        if not _is_dashboard_included(r):
            continue
        if not _in_date_range(r, date_from, date_to):
            continue
        for it in r.line_items:
            if q_clean and not _item_matches_query(r, it, q_clean):
                continue
            out.append((r, it))
    return out


def compute_dashboard_summary(
    receipts: Sequence[ReceiptOut],
    *,
    q: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
) -> dict[str, Any]:
    included, excluded_backlog_count = _filter_included_receipts(
        receipts, q=q, date_from=date_from, date_to=date_to
    )
    total_spend = round(sum(float(r.total) for r in included if r.total is not None), 2)
    receipt_count = len(included)
    average_receipt = round(total_spend / receipt_count, 2) if receipt_count else 0.0

    store_counts: dict[str, int] = {}
    store_totals: dict[str, list[float]] = {}
    partial_count = 0
    for r in included:
        if r.status == "partial":
            partial_count += 1
        chain = normalize_chain_name(r.merchant)
        store_counts[chain] = store_counts.get(chain, 0) + 1
        if r.total is not None:
            store_totals.setdefault(chain, []).append(float(r.total))

    most_expensive_store: str | None = None
    if store_totals:
        most_expensive_store = max(
            store_totals.items(),
            key=lambda kv: (sum(kv[1]) / len(kv[1]), kv[0]),
        )[0]

    return {
        "total_spend": total_spend,
        "receipt_count": receipt_count,
        "average_receipt": average_receipt,
        "store_counts": dict(sorted(store_counts.items())),
        "most_expensive_store": most_expensive_store,
        "excluded_backlog_count": excluded_backlog_count,
        "partial_count": partial_count,
    }


def compute_variant_stats(
    receipts: Sequence[ReceiptOut],
    *,
    q: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    parent: str | None = None,
) -> list[dict[str, Any]]:
    pairs = _iter_matching_items(receipts, q=q, date_from=date_from, date_to=date_to)
    parent_clean = parent.strip().lower() if parent and parent.strip() else None

    grouped: dict[
        tuple[int | None, str, str | None], list[tuple[ReceiptOut, LineItem]]
    ] = {}
    for r, it in pairs:
        if parent_clean and (it.parent_category or "").lower() != parent_clean:
            continue
        if it.price is None:
            continue
        canon = it.canonical_name or it.name
        if not canon:
            continue
        key = (it.variant_id, canon.lower(), it.restaurant_scope_key)
        grouped.setdefault(key, []).append((r, it))

    results: list[dict[str, Any]] = []
    for (_, _, _), entries in grouped.items():
        entries_sorted = sorted(
            entries,
            key=lambda pair: (
                normalize_date_key(pair[0].receipt_date) or "",
                pair[0].id,
                pair[1].position,
            ),
        )
        sample_item = entries_sorted[-1][1]
        prices = [float(it.price) for _, it in entries_sorted if it.price is not None]
        if not prices:
            continue

        unit_prices: list[float] = []
        base_units: set[str] = set()
        store_prices: dict[str, list[float]] = {}
        history: list[dict[str, Any]] = []

        for r, it in entries_sorted:
            p = float(it.price)
            chain = normalize_chain_name(r.merchant)
            conv = _resolve_item_base_unit(it)
            if conv is not None:
                base_qty, base_unit = conv
                u_price = p / base_qty
                unit_prices.append(u_price)
                base_units.add(base_unit)
                store_prices.setdefault(chain, []).append(u_price)
            else:
                store_prices.setdefault(chain, []).append(p)
            history.append(
                {
                    "date": normalize_date_key(r.receipt_date) or r.receipt_date,
                    "price": round(p, 2),
                    "store": chain,
                    "receipt_id": r.id,
                }
            )

        stores = sorted(store_prices.keys())
        most_expensive_store = (
            max(store_prices.items(), key=lambda kv: (sum(kv[1]) / len(kv[1]), kv[0]))[0]
            if store_prices
            else None
        )
        median_per_unit = (
            round(float(statistics.median(unit_prices)), 4)
            if unit_prices and len(base_units) == 1
            else None
        )
        results.append(
            {
                "variant_id": sample_item.variant_id,
                "canonical_name": sample_item.canonical_name or sample_item.name,
                "item_type": sample_item.item_type,
                "parent_category": sample_item.parent_category,
                "subcategory": sample_item.subcategory,
                "restaurant_scope_key": sample_item.restaurant_scope_key,
                "purchase_count": len(prices),
                "min_price": round(min(prices), 2),
                "max_price": round(max(prices), 2),
                "median_price": round(float(statistics.median(prices)), 2),
                "avg_price": round(sum(prices) / len(prices), 2),
                "last_price": round(prices[-1], 2),
                "median_per_unit_price": median_per_unit,
                "base_unit": next(iter(base_units)) if len(base_units) == 1 else None,
                "store_count": len(stores),
                "stores": stores,
                "most_expensive_store": most_expensive_store,
                "history": history,
            }
        )

    return sorted(
        results, key=lambda d: (-d["purchase_count"], d["canonical_name"].lower())
    )


def compute_parent_analytics(
    receipts: Sequence[ReceiptOut],
    *,
    q: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
) -> dict[str, Any]:
    pairs = _iter_matching_items(receipts, q=q, date_from=date_from, date_to=date_to)
    grouped: dict[str, list[tuple[ReceiptOut, LineItem]]] = {}
    for r, it in pairs:
        parent = it.parent_category or "Uncategorized"
        grouped.setdefault(parent, []).append((r, it))

    parents_out: list[dict[str, Any]] = []
    for parent, entries in sorted(grouped.items(), key=lambda kv: kv[0].lower()):
        # Parent spend strictly excludes receipt tax & fees: sum line-item prices only.
        line_prices = [float(it.price) for _, it in entries if it.price is not None]
        total_spend = round(sum(line_prices), 2)
        purchase_count = len(entries)

        convertible_prices: list[float] = []
        base_units: set[str] = set()
        for _, it in entries:
            if it.price is None:
                continue
            conv = _resolve_item_base_unit(it)
            if conv is not None:
                base_qty, base_unit = conv
                convertible_prices.append(float(it.price) / base_qty)
                base_units.add(base_unit)

        if convertible_prices and len(base_units) == 1:
            unit_price: float | None = round(
                sum(convertible_prices) / len(convertible_prices), 4
            )
            base_unit_val: str | None = next(iter(base_units))
            unit_status = "comparable"
        else:
            unit_price = None
            base_unit_val = None
            unit_status = "not comparable"

        parents_out.append(
            {
                "parent_category": parent,
                "purchase_count": purchase_count,
                "total_spend": total_spend,
                "unit_price": unit_price,
                "base_unit": base_unit_val,
                "unit_comparison_status": unit_status,
            }
        )

    most_bought = sorted(
        parents_out,
        key=lambda d: (
            -d["purchase_count"],
            -d["total_spend"],
            d["parent_category"].lower(),
        ),
    )
    least_bought = sorted(
        parents_out,
        key=lambda d: (
            d["purchase_count"],
            d["total_spend"],
            d["parent_category"].lower(),
        ),
    )
    return {
        "parents": parents_out,
        "most_bought": [
            {
                "parent_category": d["parent_category"],
                "purchase_count": d["purchase_count"],
                "total_spend": d["total_spend"],
            }
            for d in most_bought
        ],
        "least_bought": [
            {
                "parent_category": d["parent_category"],
                "purchase_count": d["purchase_count"],
                "total_spend": d["total_spend"],
            }
            for d in least_bought
        ],
    }


def _compute_trend(window_prices: Sequence[float]) -> str:
    if len(window_prices) < 2:
        return "flat"
    delta = window_prices[-1] - window_prices[0]
    if abs(delta) < 0.01:
        return "flat"
    return "up" if delta > 0 else "down"


def compute_grocery_predictions(
    receipts: Sequence[ReceiptOut],
    *,
    q: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    window: int = 5,
    min_buys: int = 3,
) -> dict[str, Any]:
    pairs = _iter_matching_items(receipts, q=q, date_from=date_from, date_to=date_to)
    grocery_pairs = [
        (r, it)
        for r, it in pairs
        if r.store_type == "grocery"
        and it.item_type == "grocery"
        and it.price is not None
    ]
    grocery_sorted = sorted(
        grocery_pairs,
        key=lambda pair: (
            normalize_date_key(pair[0].receipt_date) or "",
            pair[0].id,
            pair[1].position,
        ),
    )

    variant_groups: dict[tuple[int | None, str], list[tuple[ReceiptOut, LineItem]]] = {}
    parent_groups: dict[str, list[tuple[ReceiptOut, LineItem]]] = {}
    for r, it in grocery_sorted:
        canon = it.canonical_name or it.name
        if canon:
            variant_groups.setdefault((it.variant_id, canon.lower()), []).append((r, it))
        if it.parent_category:
            parent_groups.setdefault(it.parent_category, []).append((r, it))

    variant_preds: list[dict[str, Any]] = []
    for (_, _), entries in sorted(
        variant_groups.items(), key=lambda kv: kv[1][-1][1].name.lower()
    ):
        sample = entries[-1][1]
        raw_prices = [
            round(float(it.price), 2) for _, it in entries if it.price is not None
        ]
        # Use per-unit price if all convertible with same base unit, else line price
        unit_prices: list[float] = []
        base_units: set[str] = set()
        for _, it in entries:
            conv = _resolve_item_base_unit(it)
            if conv is not None and it.price is not None:
                unit_prices.append(round(float(it.price) / conv[0], 4))
                base_units.add(conv[1])
        use_unit = len(unit_prices) == len(raw_prices) and len(base_units) == 1
        series = unit_prices if use_unit else raw_prices
        recent = series[-window:]
        ready = len(series) >= min_buys
        variant_preds.append(
            {
                "level": "variant",
                "variant_id": sample.variant_id,
                "canonical_name": sample.canonical_name or sample.name,
                "parent_category": sample.parent_category,
                "base_unit": next(iter(base_units)) if use_unit else None,
                "sample_size": len(series),
                "window_prices": recent,
                "predicted_price": round(sum(recent) / len(recent), 2) if ready else None,
                "trend": _compute_trend(recent),
                "status": "ready" if ready else "insufficient_history",
            }
        )

    parent_preds: list[dict[str, Any]] = []
    for parent, entries in sorted(parent_groups.items(), key=lambda kv: kv[0].lower()):
        # Parent-level prediction uses last 5 line totals (including unconvertible buys)
        series = [round(float(it.price), 2) for _, it in entries if it.price is not None]
        recent = series[-window:]
        ready = len(series) >= min_buys
        parent_preds.append(
            {
                "level": "parent",
                "parent_category": parent,
                "sample_size": len(series),
                "window_prices": recent,
                "predicted_price": round(sum(recent) / len(recent), 2) if ready else None,
                "trend": _compute_trend(recent),
                "status": "ready" if ready else "insufficient_history",
            }
        )

    return {
        "variants": variant_preds,
        "parents": parent_preds,
    }
