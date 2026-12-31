from __future__ import annotations

import math
import re
import statistics
from collections.abc import Sequence
from typing import Any

from rana.integrity import normalize_date_key
from rana.normalize import (
    extract_pack_size,
)
from rana.normalize import (
    normalize_chain_name as _base_normalize_chain_name,
)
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

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def normalize_chain_name(merchant: str | None) -> str:
    cleaned = _base_normalize_chain_name(merchant)
    if cleaned == "unknown":
        return "Unknown Store"
    return cleaned.title() if cleaned.isupper() or cleaned.islower() else cleaned


def _iso_date_key(raw: str | None) -> str | None:
    norm = normalize_date_key(raw)
    if norm and _ISO_DATE_RE.match(norm):
        return norm
    return None


def convert_to_base_unit(
    quantity: float | None,
    unit: str | None,
) -> tuple[float, str] | None:
    if quantity is None or not math.isfinite(quantity) or quantity <= 0 or not unit:
        return None
    key = re.sub(r"\s+", " ", unit.strip().lower().replace(".", ""))
    spec = _UNIT_CONVERSIONS.get(key)
    if spec is None:
        return None
    factor, base_unit = spec
    converted = float(quantity) * factor
    return (converted, base_unit) if math.isfinite(converted) and converted > 0 else None


def variant_key(item: LineItem) -> str:
    """Stable JSON-safe identity shared by variant statistics and predictions."""
    canon = (item.canonical_name or item.name).strip().lower()
    raw_size = extract_pack_size(item.name)
    if not raw_size or raw_size[0] is None or not raw_size[1]:
        raw_size = extract_pack_size(item.canonical_name or item.name)
    normalized_size = (
        convert_to_base_unit(*raw_size)
        if raw_size[0] is not None and raw_size[1]
        else None
    )
    size = f"{normalized_size[0]:g}:{normalized_size[1]}" if normalized_size else ""
    return f"{item.variant_id or ''}|{canon}|{item.restaurant_scope_key or ''}|{size}"


def _resolve_item_base_unit(item: LineItem) -> tuple[float, str] | None:
    quantity = 1.0 if item.quantity is None else item.quantity
    measurement = convert_to_base_unit(quantity, item.unit)
    package_units = {"ea", "each", "pk", "pack"}
    if item.unit and item.unit.strip().lower() not in package_units:
        return measurement
    size = extract_pack_size(item.name)
    if size[0] is None or not size[1]:
        size = extract_pack_size(item.canonical_name or item.name)
    if size[0] is None or not size[1]:
        return measurement
    return convert_to_base_unit(quantity * size[0], size[1])


def _is_dashboard_included(receipt: ReceiptOut) -> bool:
    if receipt.excluded_from_stats:
        return False
    return receipt.status in ("ok", "partial")


def _in_date_range(
    receipt: ReceiptOut,
    date_from: str | None,
    date_to: str | None,
) -> bool:
    df = date_from.strip() if date_from else ""
    dt = date_to.strip() if date_to else ""
    if not df and not dt:
        return True
    norm_date = _iso_date_key(receipt.receipt_date)
    if norm_date is None:
        return False
    norm_from = _iso_date_key(df) if df else None
    norm_to = _iso_date_key(dt) if dt else None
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


def _as_usd(receipt: ReceiptOut) -> ReceiptOut:
    """View a receipt in USD (via the DB's generated columns) so stats never mix units."""
    if receipt.currency == "USD":
        return receipt
    return receipt.model_copy(
        update={
            "subtotal": receipt.subtotal_usd,
            "tax": receipt.tax_usd,
            "fees": receipt.fees_usd,
            "total": receipt.total_usd,
            "line_items": [
                it.model_copy(update={"price": it.price_usd}) for it in receipt.line_items
            ],
        }
    )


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
    for r in map(_as_usd, receipts):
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
    for r in map(_as_usd, receipts):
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
    totals = [float(r.total) for r in included if r.total is not None]
    average_receipt = round(sum(totals) / len(totals), 2) if totals else 0.0

    store_counts: dict[str, int] = {}
    chain_labels: dict[str, str] = {}
    partial_count = 0
    for r in included:
        if r.status == "partial":
            partial_count += 1
        chain = normalize_chain_name(r.merchant)
        chain_key = chain.lower()
        chain_labels.setdefault(chain_key, chain)
        store_counts[chain_key] = store_counts.get(chain_key, 0) + 1

    return {
        "total_spend": total_spend,
        "receipt_count": receipt_count,
        "average_receipt": average_receipt,
        "store_counts": dict(
            sorted((chain_labels[k], v) for k, v in store_counts.items())
        ),
        "excluded_backlog_count": excluded_backlog_count,
        "partial_count": partial_count,
    }


def compute_variant_stats(
    receipts: Sequence[ReceiptOut],
    *,
    q: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
) -> list[dict[str, Any]]:
    pairs = _iter_matching_items(receipts, q=q, date_from=date_from, date_to=date_to)

    grouped: dict[
        tuple[int | None, str, str | None, str], list[tuple[ReceiptOut, LineItem]]
    ] = {}
    for r, it in pairs:
        if it.price is None or float(it.price) < 0:
            continue
        canon = it.canonical_name or it.name
        if not canon:
            continue
        key = (it.variant_id, canon.lower(), it.restaurant_scope_key, variant_key(it))
        grouped.setdefault(key, []).append((r, it))

    results: list[dict[str, Any]] = []
    for (_, _, _, identity), entries in grouped.items():
        entries_sorted = sorted(
            entries,
            key=lambda pair: (
                _iso_date_key(pair[0].receipt_date) or "",
                pair[0].id,
                pair[1].position,
            ),
        )
        sample_item = entries_sorted[-1][1]
        size_value, size_unit = extract_pack_size(sample_item.name)
        if size_value is None:
            size_value, size_unit = extract_pack_size(sample_item.canonical_name or "")
        prices = [
            float(it.price)
            for _, it in entries_sorted
            if it.price is not None and float(it.price) >= 0
        ]
        if not prices:
            continue

        resolved: list[tuple[ReceiptOut, float, str, str, tuple[float, str] | None]] = []
        base_units: set[str] = set()
        chain_labels: dict[str, str] = {}
        all_convertible = True
        for r, it in entries_sorted:
            p = float(it.price)
            chain = normalize_chain_name(r.merchant)
            chain_key = chain.lower()
            chain_labels.setdefault(chain_key, chain)
            conv = _resolve_item_base_unit(it)
            if conv is not None:
                base_units.add(conv[1])
            else:
                all_convertible = False
            resolved.append((r, p, chain_key, chain, conv))

        consistent_unit = all_convertible and len(base_units) == 1
        unit_prices: list[float] = []
        store_prices: dict[str, list[float]] = {}
        history: list[dict[str, Any]] = []

        for r, p, chain_key, chain, conv in resolved:
            if conv is not None:
                u_price = p / conv[0]
                unit_prices.append(u_price)
                if consistent_unit:
                    store_prices.setdefault(chain_key, []).append(u_price)
            else:
                store_prices.setdefault(chain_key, []).append(p)
            history.append(
                {
                    "date": _iso_date_key(r.receipt_date) or r.receipt_date,
                    "price": round(p, 2),
                    "store": chain_labels[chain_key],
                    "receipt_id": r.id,
                }
            )

        stores = sorted(chain_labels.values())
        most_expensive_store = (
            chain_labels[
                max(
                    store_prices.items(),
                    key=lambda kv: (sum(kv[1]) / len(kv[1]), chain_labels[kv[0]]),
                )[0]
            ]
            if store_prices and consistent_unit
            else None
        )
        median_per_unit = (
            round(float(statistics.median(unit_prices)), 4)
            if consistent_unit and unit_prices
            else None
        )
        results.append(
            {
                "variant_id": sample_item.variant_id,
                "variant_key": identity,
                "canonical_name": sample_item.canonical_name or sample_item.name,
                "size_value": size_value,
                "size_unit": size_unit,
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
    parent_labels: dict[str, str] = {}
    for r, it in pairs:
        raw_parent = (it.parent_category or "").strip() or "Uncategorized"
        p_key = raw_parent.lower()
        parent_labels.setdefault(p_key, raw_parent)
        grouped.setdefault(p_key, []).append((r, it))

    parents_out: list[dict[str, Any]] = []
    for p_key, entries in sorted(
        grouped.items(), key=lambda kv: parent_labels[kv[0]].lower()
    ):
        parent = parent_labels[p_key]
        # Parent spend strictly excludes receipt tax & fees: sum line-item prices only.
        # Negative discount lines reduce net spend but are not purchases.
        line_prices = [float(it.price) for _, it in entries if it.price is not None]
        total_spend = round(sum(line_prices), 2)
        positive_entries = [
            (r, it) for r, it in entries if it.price is None or float(it.price) >= 0
        ]
        purchase_count = len(positive_entries)

        convertible_prices: list[float] = []
        base_units: set[str] = set()
        for _, it in positive_entries:
            conv = _resolve_item_base_unit(it)
            if conv is not None and conv[1] != "ct" and it.price is not None:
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


def _compute_trend(window_prices: Sequence[float], *, eps: float = 0.01) -> str:
    if len(window_prices) < 2:
        return "flat"
    delta = window_prices[-1] - window_prices[0]
    if abs(delta) < eps:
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
        if it.item_type == "grocery" and it.price is not None and float(it.price) >= 0
    ]
    grocery_sorted = sorted(
        grocery_pairs,
        key=lambda pair: (
            _iso_date_key(pair[0].receipt_date) or "",
            pair[0].id,
            pair[1].position,
        ),
    )

    variant_groups: dict[tuple[int | None, str], list[tuple[ReceiptOut, LineItem]]] = {}
    parent_groups: dict[str, list[tuple[ReceiptOut, LineItem]]] = {}
    parent_labels: dict[str, str] = {}
    for r, it in grocery_sorted:
        canon = it.canonical_name or it.name
        if canon:
            variant_groups.setdefault((it.variant_id, variant_key(it)), []).append((r, it))
        if it.parent_category and it.parent_category.strip():
            raw_parent = it.parent_category.strip()
            p_key = raw_parent.lower()
            parent_labels.setdefault(p_key, raw_parent)
            parent_groups.setdefault(p_key, []).append((r, it))

    variant_preds: list[dict[str, Any]] = []
    for (_, _), entries in sorted(
        variant_groups.items(), key=lambda kv: kv[1][-1][1].name.lower()
    ):
        sample = entries[-1][1]
        raw_prices = [
            round(float(it.price), 2) for _, it in entries if it.price is not None
        ]
        # Unknown or incompatible units never fall back to unsafe line-price comparisons.
        unit_prices: list[float] = []
        base_units: set[str] = set()
        recent_entries = entries[-window:]
        for _, it in recent_entries:
            conv = _resolve_item_base_unit(it)
            if conv is not None and it.price is not None:
                unit_prices.append(float(it.price) / conv[0])
                base_units.add(conv[1])
        use_unit = len(unit_prices) == len(recent_entries) and len(base_units) == 1
        series = unit_prices if use_unit else []
        recent = series
        ready = len(series) >= min_buys
        incompatible = len(raw_prices) >= min_buys and not use_unit
        decimals = 4
        trend_eps = 1e-4
        variant_preds.append(
            {
                "level": "variant",
                "variant_id": sample.variant_id,
                "variant_key": variant_key(sample),
                "canonical_name": sample.canonical_name or sample.name,
                "parent_category": sample.parent_category,
                "base_unit": next(iter(base_units)) if use_unit else None,
                "sample_size": len(series),
                "window_prices": recent,
                "predicted_price": (
                    round(sum(recent) / len(recent), decimals) if ready else None
                ),
                "trend": _compute_trend(recent, eps=trend_eps),
                "status": (
                    "ready" if ready else "not_comparable" if incompatible
                    else "insufficient_history"
                ),
            }
        )

    parent_preds: list[dict[str, Any]] = []
    for p_key, entries in sorted(
        parent_groups.items(), key=lambda kv: parent_labels[kv[0]].lower()
    ):
        parent = parent_labels[p_key]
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
                "trend": _compute_trend(recent, eps=0.01),
                "status": "ready" if ready else "insufficient_history",
            }
        )

    return {
        "variants": variant_preds,
        "parents": parent_preds,
    }
