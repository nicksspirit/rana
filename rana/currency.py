"""Currency detection, conversion and display (pure; py-money does the arithmetic)."""

from __future__ import annotations

import re
from decimal import ROUND_HALF_UP, Decimal

from money.currency import Currency
from money.money import Money

BASE_CURRENCY = "USD"

# Last-resort USD-per-unit rates, seeded into fx_rates so the app works offline on
# first run. The refresher replaces them with live rates.
SEED_USD_PER_UNIT: dict[str, float] = {
    "NGN": 0.00065,
    "GHS": 0.065,
    "KES": 0.0077,
    "ZAR": 0.055,
    "EUR": 1.05,
    "GBP": 1.25,
    "CAD": 0.72,
}

_LOCALES = {"NGN": "en_NG", "GHS": "en_GH", "KES": "en_KE", "ZAR": "en_ZA"}

# Only unambiguous markers: "$" and bare "N" are deliberately not treated as signals.
_DETECTORS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("NGN", re.compile(r"₦|\bNGN\b|\bnaira\b", re.IGNORECASE)),
    ("GHS", re.compile(r"GH₵|\bGHS\b|\bcedi", re.IGNORECASE)),
    ("KES", re.compile(r"\bKSh\b|\bKES\b", re.IGNORECASE)),
    ("GBP", re.compile(r"£|\bGBP\b")),
    ("EUR", re.compile(r"€|\bEUR\b")),
)


def normalize_currency(code: str | None) -> str:
    """Return a supported ISO code, defaulting to USD; raise ValueError if unknown."""
    cleaned = (code or "").strip().upper()
    if not cleaned:
        return BASE_CURRENCY
    if cleaned not in Currency.__members__:
        raise ValueError(f"Unsupported currency: {code}")
    return cleaned


def detect_currency(raw_text: str | None) -> str | None:
    for code, pattern in _DETECTORS:
        if raw_text and pattern.search(raw_text):
            return code
    return None


def _money(amount: float | Decimal, code: str) -> Money:
    q = Decimal("0.01")
    return Money(str(Decimal(str(amount)).quantize(q, ROUND_HALF_UP)), Currency[code])


def format_amount(amount: float | None, code: str) -> str | None:
    if amount is None:
        return None
    code = code if code in Currency.__members__ else BASE_CURRENCY
    return _money(amount, code).format(_LOCALES.get(code, "en_US"))


def convert_to_usd(amount: float | None, code: str, usd_per_unit: float) -> float | None:
    """Mirror of the SQL generated columns, for code paths that don't read the DB."""
    if amount is None:
        return None
    if code == BASE_CURRENCY:
        return round(amount, 2)
    return round(amount * usd_per_unit, 2)
