from __future__ import annotations

import re

from rana.schemas import LineItem, ReceiptExtraction

# Phone numbers: optional label (Main:, Rx:, Tel:, Ph:, Phone:, Fax:) + optional +1/1 +
# area code + 7 digits
_PHONE_RE = re.compile(
    r"(?i)\b(?:main|rx|tel|telephone|ph|phone|fax)[ \t]*[:#]?[ \t]*"
    r"(?:(?:\+?1[ \t.\-]?)?(?:\(\d{3}\)|\d{3})[ \t.\-]?\d{3}[ \t.\-]?\d{4}|\d{3}[ "
    r"\t.\-]\d{4})\b"
    r"|(?:\+?1[ \t.\-])?(?:\(\d{3}\)[ \t]*\d{3}[ \t.\-]\d{4}|\b\d{3}[ \t.\-]\d{3}[ "
    r"\t.\-]\d{4}\b)"
)

# Loyalty / rewards / member / club card / account numbers
_LOYALTY_LINE_RE = re.compile(
    r"(?im)^.*\b(?:loyalty|rewards|member(?:\s*ship)?|club\s*(?:card|#|id|no\.?|num|member)|"
    r"safeway\s+club|savings\s*#|points\s*#|account\s*#|acct\s*#|vip\s*#|"
    r"cust(?:omer)?\s*#|j4u|just\s+for\s+u)\b.*$"
)

# Payment card numbers (masked or long digit sequences associated with card/acct/ending)
_CARD_MASK_RE = re.compile(
    (
        r"(?i)(?:(?:\*{2,}|x{2,}|#[ \t]*[*xX])[ \t]*[\d*xX \t\-]{4,}|[*xX]{4,}|\b\d{4}[ "
        r"\t\-*xX]{1,4}\d{4}[ \t\-*xX]{1,4}\d{4}(?:[ \t\-]?\d{4})?\b)"
    )
)
_CARD_LABEL_NUM_RE = re.compile(
    (
        r"(?i)\b(card|acct|account|visa|mastercard|mc|amex|discover|debit|credit)[ "
        r"\t]*(?:#|no\.?|num(?:ber)?|ending[ \t]+in)?[ \t]*[:#]?[ \t]*[*xX\d\-]{4,}"
    )
)


# (pattern, keep_prefix_group): when set, group N is preserved (e.g. "VISA ****1234" ->
# "VISA").
_PII_RULES: tuple[tuple[re.Pattern[str], int | None], ...] = (
    (_PHONE_RE, None),
    (_LOYALTY_LINE_RE, None),
    (_CARD_LABEL_NUM_RE, 1),
    (_CARD_MASK_RE, None),
)
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")


def find_pii_spans(line_text: str) -> tuple[tuple[int, int], ...]:
    """Return (start, end) character spans of PII within a single line."""
    if not line_text:
        return ()
    spans: list[tuple[int, int]] = []
    for regex, group in _PII_RULES:
        for m in regex.finditer(line_text):
            spans.append((m.end(group) if group is not None else m.start(), m.end()))
    return tuple(spans)


def strip_pii_text(text: str) -> str:
    """Remove phone numbers, loyalty/rewards IDs, and card number strings from text."""
    if not text:
        return text
    cleaned = text
    for regex, group in _PII_RULES:
        if group is not None:
            cleaned = regex.sub(lambda m, g=group: m.group(g), cleaned)
        else:
            cleaned = regex.sub("", cleaned)

    lines = []
    for line in cleaned.splitlines():
        normalized = _MULTI_SPACE_RE.sub(" ", line).strip()
        if normalized:
            lines.append(normalized)
    return "\n".join(lines)


def _strip_inline(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = strip_pii_text(value).replace("\n", " ").strip()
    return stripped or None


def sanitize_extraction(extraction: ReceiptExtraction) -> ReceiptExtraction:
    """Return a copy of ReceiptExtraction with PII stripped from text fields.

    Preserves `card_last4` (which must be extracted before sanitization).
    """
    sanitized_items: list[LineItem] = []
    for item in extraction.line_items:
        name = _strip_inline(item.name) or ""
        raw_line = _strip_inline(item.raw_line)
        if not name:
            continue
        sanitized_items.append(
            item.model_copy(update={"name": name, "raw_line": raw_line})
        )

    return extraction.model_copy(
        update={
            "raw_text": strip_pii_text(extraction.raw_text),
            "merchant": _strip_inline(extraction.merchant),
            "address": _strip_inline(extraction.address),
            "line_items": sanitized_items,
        }
    )
