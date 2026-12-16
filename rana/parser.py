from __future__ import annotations

import re

from rana.schemas import LineItem, ReceiptExtraction

_AMOUNT_TOKEN = r"-?\$?(?:\d{1,3}(?:,\d{3})+\.\d{2}|\d{1,5}[.,]\d{2}|\.\d{2})\s*-?"
_TAX_FLAG_TAIL = r"(?:\s+(?!(?:AM|PM)\b)[A-Za-z]{1,2})?\s*$"
_PRICE_AT_END_RE = re.compile(
    rf"(?:^|(?<=[\s$]))({_AMOUNT_TOKEN}){_TAX_FLAG_TAIL}",
    re.IGNORECASE,
)
_TWO_PRICES_RE = re.compile(
    rf"\s+({_AMOUNT_TOKEN})\s+({_AMOUNT_TOKEN}){_TAX_FLAG_TAIL}",
    re.IGNORECASE,
)
_SKIP_ITEM_RE = re.compile(
    r"\b(?:SUB[\s\-]*TOTAL|TAX|TOTAL|BALANCE|CHANGE|CASH|TENDER|PAYMENT|"
    r"AMOUNT|CARD|DEBIT|CREDIT|VISA|MASTERCARD|AMEX|DISCOVER|SAVINGS|YOU\s+SAVED|"
    r"ITEMS|APPRVL|AUTH|MEMBER|LOYALTY|REWARDS|POINTS|ACCOUNT)\b|REF\s*#",
    re.IGNORECASE,
)
_NON_TOTAL_QUALIFIER_RE = re.compile(
    r"\b(?:SUB[\s\-]*TOTAL|SAVINGS|ITEMS|TAX|DISCOUNT|DISCOUNTS|POINTS|UNITS|QTY)\b",
    re.IGNORECASE,
)
_FEE_RE = re.compile(
    r"\b(?:DELIVERY\s+FEE|SERVICE\s+FEE|BAG\s+FEE|BOTTLE\s+DEPOSIT|CRV|ENV(?:IRONMENTAL)?\s+FEE|DEPOSIT)\b",
    re.IGNORECASE,
)
_STREET_SUFFIX_RE = re.compile(
    r"\b(?:Rd|Road|St|Street|Ave|Avenue|Blvd|Boulevard|Dr|Drive|Ln|Lane|Way|Hwy|Highway|Pkwy|Parkway|Ct|Court|Pl|Place|Cir|Circle|Ter|Terrace)\b\.?",
    re.IGNORECASE,
)
_CITY_STATE_ZIP_RE = re.compile(r"\b[A-Za-z .'-]+,\s*[A-Z]{2}\s+\d{5}(?:-\d{4})?\b")
_DATE_RE = re.compile(
    r"\b(\d{4}-\d{2}-\d{2}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|"
    r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{2,4})\b",
    re.IGNORECASE,
)
_CARD_LAST4_PATTERNS = [
    re.compile(r"(?i)card\s*(?:number|num|#|(?:no\.?))?\s*[:#]?\s*[*xX0-9\-]*(\d{4})\b"),
    re.compile(r"(?i)(?:acct|account)\s*(?:#|no\.?)?\s*[:#]?\s*[*xX]{2,}[\s\-*xX]*(\d{4})\b"),
    re.compile(r"(?i)(?:visa|mastercard|mc|amex|discover|debit|credit)\s*(?:[*xX\-]+\s*)+(\d{4})\b"),
    re.compile(r"(?i)ending\s+in\s+(\d{4})\b"),
    re.compile(r"[*xX]{4,}[\s\-]*(\d{4})\b"),
]
_KNOWN_MERCHANTS_RE = re.compile(
    r"\b(SAFEWAY|TRADER\s+JOE'?S|WHOLE\s+FOODS|FRED\s+MEYER|WINCO|COSTCO|TARGET|WALMART|"
    r"MCDONALD'?S|CHICK-FIL-A|PLATO'?S\s+CLOSET|NEW\s+SEASONS|QFC|ALBERTSONS|KROGER|CVS|WALGREENS|STARBUCKS)\b",
    re.IGNORECASE,
)
_BARE_WHOLESALE_RE = re.compile(r"^\s*WHOLESALE\s*$", re.IGNORECASE)
_COSTCO_MARKERS_RE = re.compile(
    r"\b(?:COSTCO|KIRKLAND|BOTTOM\s+OF\s+BASKET|BOB\s+COUNT|INSTANT\s+SAVINGS|KS\s+[A-Z])\b",
    re.IGNORECASE,
)
_MERCHANT_ALIASES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?:chick[\s\-]+f[il1!][l1][\s\-=]*a|welcome\s+to\s+chick-)", re.IGNORECASE), "CHICK-FIL-A"),
)
_QTY_UNIT_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(lb|oz|kg|g|ct|pk|ea)?\b\s*(?:@|x)?\s*", re.IGNORECASE)


def _parse_amount(raw: str) -> float:
    cleaned = raw.replace("$", "").strip()
    if "," in cleaned and "." in cleaned:
        cleaned = cleaned.replace(",", "")
    else:
        cleaned = cleaned.replace(",", ".")
    negative = cleaned.startswith("-") or cleaned.endswith("-")
    val = float(cleaned.strip("- "))
    return -abs(val) if negative and val != 0 else val


def _extract_merchant(lines: list[str]) -> str | None:
    for line in lines[:8]:
        m = _KNOWN_MERCHANTS_RE.search(line)
        if m:
            return m.group(1).upper()
    if any(_BARE_WHOLESALE_RE.match(ln) for ln in lines[:2]) or (
        any(_BARE_WHOLESALE_RE.match(ln) for ln in lines[:6])
        and any(_COSTCO_MARKERS_RE.search(ln) for ln in lines)
    ):
        return "COSTCO"
    for pat, canonical in _MERCHANT_ALIASES:
        if any(pat.search(ln) for ln in lines):
            return canonical
    for line in lines[:6]:
        cleaned = line.strip(" *#-=_.")
        if not cleaned or len(cleaned) < 3:
            continue
        if re.match(r"^(?:store|reg|tel|main|rx|ph|phone|fax|date|time)\b", cleaned, re.IGNORECASE):
            continue
        if _STREET_SUFFIX_RE.search(cleaned) or _DATE_RE.search(cleaned):
            continue
        if re.search(r"[A-Za-z]{2,}", cleaned) and not re.match(r"^[\d\s\-().]+$", cleaned):
            return cleaned
    return None


def _extract_address(lines: list[str]) -> str | None:
    for idx, line in enumerate(lines):
        if re.search(r"\b\d{1,6}\s+.+", line) and _STREET_SUFFIX_RE.search(line):
            addr = line.strip()
            if idx + 1 < len(lines) and _CITY_STATE_ZIP_RE.search(lines[idx + 1]):
                addr = f"{addr}, {lines[idx + 1].strip()}"
            return addr
    return None


def _extract_date(lines: list[str]) -> str | None:
    for line in lines:
        m = _DATE_RE.search(line)
        if m:
            return m.group(1)
    return None


def _extract_card_last4(text: str) -> str | None:
    for pat in _CARD_LAST4_PATTERNS:
        m = pat.search(text)
        if m:
            return m.group(1)
    return None


def parse_receipt_text(text: str, *, chunk_index: int = 0) -> ReceiptExtraction:
    """Deterministic offline parser for receipt OCR text."""
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    merchant = _extract_merchant(lines)
    address = _extract_address(lines)
    receipt_date = _extract_date(lines)
    card_last4 = _extract_card_last4(text or "")

    items: list[LineItem] = []
    subtotal: float | None = None
    tax: float | None = None
    fees_total = 0.0
    has_fees = False
    total: float | None = None
    fallback_total: float | None = None
    tender_total: float | None = None

    for raw_line in lines:
        two_m = _TWO_PRICES_RE.search(raw_line)
        if two_m:
            value = _parse_amount(two_m.group(2))
            label = raw_line[: two_m.start()].strip()
        else:
            match = _PRICE_AT_END_RE.search(raw_line)
            if not match:
                continue
            value = _parse_amount(match.group(1))
            label = raw_line[: match.start()].strip()

        upper = label.upper()
        if re.search(r"SUB[\s\-]*TOTAL", upper):
            subtotal = value
        elif re.search(r"\bTAX\b", upper):
            tax = value
        elif _FEE_RE.search(upper):
            fees_total = round(fees_total + value, 2)
            has_fees = True
        elif re.search(r"\bTOTAL\b", upper) and not _NON_TOTAL_QUALIFIER_RE.search(upper):
            # Take the LAST total line (handles multi-step totals like Sales Total -> TOTAL).
            total = value
        elif re.search(r"\b(?:BALANCE|AMOUNT\s+DUE|PAYMENT\s+AMOUNT)\b|^\s*AMOUNT\s*:?\s*$", upper):
            fallback_total = value
        elif re.match(
            r"^\s*(?:VISA|MASTERCARD|MC|AMEX|DISCOVER|DEBIT|CREDIT)(?:\s+(?:CARD|CREDIT|DEBIT))?\s*:?\s*$",
            upper,
        ):
            tender_total = value
        elif "@" in raw_line or _SKIP_ITEM_RE.search(upper) or not re.search(r"[A-Za-z]{2}", label):
            continue
        else:
            qty = None
            unit = None
            qm = _QTY_UNIT_RE.match(label)
            if qm and not re.match(r"^\d{4,}", label):
                qty = float(qm.group(1))
                unit = qm.group(2).lower() if qm.group(2) else None
                stripped_label = label[qm.end() :].strip()
                if stripped_label:
                    label = stripped_label

            # Drop trailing UPC/PLU codes while keeping grocery shorthand verbatim.
            name = re.sub(r"(\s+[\d\-]{4,}\S*)+$", "", label).strip(" .-")
            if name:
                items.append(
                    LineItem(
                        name=name,
                        price=value,
                        quantity=qty,
                        unit=unit,
                        raw_line=raw_line,
                        chunk_index=chunk_index,
                    )
                )

    final_total = total if total is not None else (fallback_total if fallback_total is not None else tender_total)
    return ReceiptExtraction.model_validate(
        {
            "raw_text": text or "",
            "merchant": merchant,
            "address": address,
            "receipt_date": receipt_date,
            "subtotal": subtotal,
            "tax": tax,
            "fees": fees_total if has_fees else None,
            "total": final_total,
            "card_last4": card_last4,
            "line_items": [it.model_dump() for it in items],
            "readable": bool(items) or final_total is not None,
        }
    )
