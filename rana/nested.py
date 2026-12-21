"""Fold nested receipt blocks into one item.

Some receipts (Columbia, Nike, ...) print each purchase as a block:

    Hart Mountain Quilted Half Snap PO   $36.00
    Promotion Amount Discount            ($0.01)
    Promotion Percentage Discount (10%)  ($3.60)
    Final Price                          $32.39

Read line by line, "Final Price" becomes a second item and the receipt sums to far
more than its total. Here the block is one item: price is the final price, with the
list price and the discounts kept so list - discounts = final can be checked.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from rana.schemas import LineItem

FINAL_NAMES = frozenset({"final price", "net price", "price after discount"})
_DISCOUNT_WORDS_RE = re.compile(r"discount|promotion|coupon|savings", re.IGNORECASE)
_PAREN_AMOUNT_RE = re.compile(r"\(\s*-?\$?\s*([\d,]+\.\d{2})\s*\)\s*$")
_TOLERANCE = 0.01


def _norm(name: str | None) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", (name or "").lower()).split())


def is_final_price_row(item: LineItem) -> bool:
    return _norm(item.name) in FINAL_NAMES


def item_is_reconciled(item: LineItem) -> bool:
    """True unless a nested item's list price - discounts differs from its final price."""
    if item.list_price is None or item.discount is None or item.price is None:
        return True
    if item.price_manually_edited:
        return True
    return abs(item.list_price - item.discount - item.price) <= _TOLERANCE


def _find_line(lines: list[str], target: str | None, start: int) -> int | None:
    wanted = (target or "").strip()
    if not wanted:
        return None
    for idx in range(start, len(lines)):
        if lines[idx].strip() == wanted:
            return idx
    return None


def _listed_discounts(
    lines: list[str], parent_raw: str | None, final_raw: str | None, cursor: int
) -> tuple[float | None, int]:
    """Sum the printed discount amounts between an item line and its final price line."""
    start = _find_line(lines, parent_raw, cursor)
    if start is None:
        return None, cursor
    end = _find_line(lines, final_raw, start + 1)
    if end is None:
        return None, cursor
    total = 0.0
    for line in lines[start + 1 : end]:
        match = _PAREN_AMOUNT_RE.search(line.strip())
        if match and _DISCOUNT_WORDS_RE.search(line):
            total += float(match.group(1).replace(",", ""))
    return round(total, 2), end + 1


def collapse_nested_items(items: Sequence[LineItem], raw_text: str) -> list[LineItem]:
    if not any(is_final_price_row(it) for it in items):
        return list(items)
    lines = (raw_text or "").splitlines()
    cursor = 0
    out: list[LineItem] = []
    for item in items:
        parent = out[-1] if out else None
        if (
            is_final_price_row(item)
            and parent is not None
            and parent.list_price is None
            and parent.price is not None
            and item.price is not None
            and not is_final_price_row(parent)
        ):
            listed, cursor = _listed_discounts(
                lines, parent.raw_line, item.raw_line, cursor
            )
            discount = (
                listed if listed is not None else round(parent.price - item.price, 2)
            )
            out[-1] = parent.model_copy(
                update={
                    "list_price": parent.price,
                    "discount": discount,
                    "price": item.price,
                    "ocr_price": item.price,
                }
            )
            continue
        out.append(item)
    return out
