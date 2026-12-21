from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from rana.schemas import LineItem, ReceiptExtraction

DistanceFn = Callable[[str, str, int], int]
LineCategory = Literal[
    "subtotal", "tax", "total", "fallback_total", "tender", "fee", "skip", "item"
]


def _stdlib_osa_distance(a: str, b: str, max_dist: int = 2) -> int:
    """Pure-Python bounded Optimal String Alignment fallback (returns max_dist + 1 above
    cutoff)."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if abs(la - lb) > max_dist:
        return max_dist + 1
    if la > lb:
        a, b, la, lb = b, a, lb, la
    prev2: list[int] = []
    prev1 = list(range(lb + 1))
    for i in range(1, la + 1):
        curr = [i] + [0] * lb
        row_min = i
        ca = a[i - 1]
        for j in range(1, lb + 1):
            cost = 0 if ca == b[j - 1] else 1
            val = min(prev1[j] + 1, curr[j - 1] + 1, prev1[j - 1] + cost)
            if i > 1 and j > 1 and ca == b[j - 2] and a[i - 2] == b[j - 1]:
                val = min(val, prev2[j - 2] + 1)
            curr[j] = val
            if val < row_min:
                row_min = val
        if row_min > max_dist:
            return max_dist + 1
        prev2, prev1 = prev1, curr
    return prev1[lb] if prev1[lb] <= max_dist else max_dist + 1


try:
    from rapidfuzz.distance import OSA as _RapidOSA

    def osa_distance(a: str, b: str, max_dist: int = 2) -> int:
        return int(_RapidOSA.distance(a, b, score_cutoff=max_dist))

except ImportError:
    osa_distance = _stdlib_osa_distance


_DELEET_MAP = str.maketrans({"0": "o", "1": "i", "5": "s"})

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
_INLINE_SUBTOTAL_TAX_RE = re.compile(
    rf"\bsub[\s\-]*total\b[:\s]*({_AMOUNT_TOKEN}).*?\btax\b[:\s]*({_AMOUNT_TOKEN})",
    re.IGNORECASE,
)

_NON_TOTAL_QUALIFIER_WORDS = (
    "subtotal",
    "savings",
    "saved",
    "items",
    "tax",
    "taxes",
    "discount",
    "discounts",
    "points",
    "pts",
    "units",
    "qty",
    "coupon",
    "coupons",
    "tender",
    "tendered",
    "change",
)
_NON_TOTAL_QUALIFIER_RE = re.compile(
    rf"\b(?:{'|'.join(_NON_TOTAL_QUALIFIER_WORDS)}|sub[\s\-]*total)\b",
    re.IGNORECASE,
)
_FUZZY_QUALIFIER_WORDS = ("savings", "discount", "discounts", "coupons", "tendered")

_TOTAL_PREFIX_WORDS = frozenset(
    {
        "sales",
        "sale",
        "order",
        "grand",
        "net",
        "final",
        "receipt",
        "invoice",
        "purchase",
        "check",
        "take",
        "out",
        "takeout",
        "carry",
        "carryout",
        "dine",
        "in",
        "drive",
        "thru",
        "eat",
        "to",
        "go",
        "balance",
        "amount",
        "merchandise",
        "usd",
        "us",
        "your",
        "pos",
        "reg",
        "register",
    }
)
_TOTAL_SUFFIX_WORDS = frozenset(
    {
        "due",
        "amount",
        "amt",
        "sale",
        "sales",
        "paid",
        "charged",
        "purchase",
        "usd",
        "owed",
        "balance",
    }
)
_EXACT_SKIP_TOKENS = frozenset(
    {
        "subtotal",
        "tax",
        "taxes",
        "total",
        "balance",
        "change",
        "cash",
        "tender",
        "tendered",
        "payment",
        "amount",
        "amt",
        "card",
        "debit",
        "credit",
        "visa",
        "mastercard",
        "amex",
        "discover",
        "savings",
        "items",
        "apprvl",
        "approval",
        "approved",
        "auth",
        "member",
        "loyalty",
        "rewards",
        "points",
        "account",
    }
)
_TENDER_CORES = frozenset(
    {
        ("visa",),
        ("mastercard",),
        ("master", "card"),
        ("mc",),
        ("amex",),
        ("american", "express"),
        ("discover",),
        ("debit",),
        ("credit",),
    }
)

_STREET_SUFFIX_RE = re.compile(
    r"\b(?:Rd|Road|St|Street|Ave|Avenue|Blvd|Boulevard|Dr|Drive|Ln|Lane|Way|Hwy|Highway|Pkwy|Parkway|Ct|Court|Pl|Place|Cir|Circle|Ter|Terrace)\b\.?",
    re.IGNORECASE,
)
_US_STATES: frozenset[str] = frozenset(
    {
        "AL",
        "AK",
        "AZ",
        "AR",
        "CA",
        "CO",
        "CT",
        "DE",
        "FL",
        "GA",
        "HI",
        "ID",
        "IL",
        "IN",
        "IA",
        "KS",
        "KY",
        "LA",
        "ME",
        "MD",
        "MA",
        "MI",
        "MN",
        "MS",
        "MO",
        "MT",
        "NE",
        "NV",
        "NH",
        "NJ",
        "NM",
        "NY",
        "NC",
        "ND",
        "OH",
        "OK",
        "OR",
        "PA",
        "RI",
        "SC",
        "SD",
        "TN",
        "TX",
        "UT",
        "VT",
        "VA",
        "WA",
        "WV",
        "WI",
        "WY",
        "DC",
        "PR",
    }
)
_CITY_STATE_ZIP_RE = re.compile(
    r"^\s*[A-Za-z][A-Za-z .'-]{1,40}?(?:,\s*|\s+)([A-Za-z]{2})\s+\d{5}(?:-\d{4})?\s*$"
)
_CITY_STATE_RE = re.compile(r"^\s*[A-Za-z][A-Za-z .'-]{1,40}?,\s*([A-Za-z]{2})\s*$")
_DIRECTIONAL_RE = re.compile(r"\b(?:N|S|E|W|NE|NW|SE|SW)\b")
_DATE_RE = re.compile(
    r"\b(\d{4}-\d{2}-\d{2}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|"
    r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{2,4})\b",
    re.IGNORECASE,
)
_CARD_LAST4_PATTERNS = (
    re.compile(r"(?i)card\s*(?:number|num|#|(?:no\.?))?\s*[:#]?\s*[*xX0-9\-]*(\d{4})\b"),
    re.compile(
        r"(?i)(?:acct|account)\s*(?:#|no\.?)?\s*[:#]?\s*[*xX]{2,}[\s\-*xX]*(\d{4})\b"
    ),
    re.compile(
        r"(?i)(?:visa|mastercard|mc|amex|discover|debit|credit)\s*(?:[*xX\-]+\s*)+(\d{4})\b"
    ),
    re.compile(r"(?i)ending\s+in\s+(\d{4})\b"),
    re.compile(r"[*xX]{4,}[\s\-]*(\d{4})\b"),
)
_BARE_WHOLESALE_RE = re.compile(r"^\s*WHOLESALE\s*$", re.IGNORECASE)
_COSTCO_MARKERS_RE = re.compile(
    r"\b(?:COSTCO|KIRKLAND|BOTTOM\s+OF\s+BASKET|BOB\s+COUNT|INSTANT\s+SAVINGS|KS\s+[A-Z])\b",
    re.IGNORECASE,
)
_QTY_UNIT_RE = re.compile(
    r"^\s*(\d+(?:\.\d+)?)\s*(lb|oz|kg|g|ct|pk|ea)?\b\s*(?:@|x)?\s*", re.IGNORECASE
)
_SPACED_DECIMAL_RE = re.compile(r"(?<!\d\.\s)(?<=\d)\.\s+(?=\d{2}\b(?!\s*\.\s*\d))")
_SUMMARY_DISCOUNT_NORMS = frozenset(
    {
        "discount",
        "discounts",
        "coupon",
        "coupons",
        "total discount",
        "total discounts",
        "total savings",
        "member savings",
        "store discount",
    }
)
_EXPLICIT_QTY_PREFIX_RE = re.compile(
    r"^\s*(\d+(?:\.\d+)?)\s*(?:(lb|oz|kg|g|ct|pk|ea)\s*(?:@|x|\*)?|(?:@|x|\*))\s*$",
    re.IGNORECASE,
)
_STANDALONE_PRICE_PREFIX_RE = re.compile(
    r"^\s*\d+(?:\.\d+)?\s*(?:lb|oz|kg|g|ct|pk|ea)?\s*(?:@|x|\*)?\s*$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class MerchantSpec:
    canonical: str
    phrases: tuple[tuple[str, ...], ...]
    max_dist: int = 0
    scan_all_lines: bool = False


_MERCHANT_SPECS: tuple[MerchantSpec, ...] = (
    MerchantSpec("SAFEWAY", (("safeway",),), max_dist=1),
    MerchantSpec("TRADER JOE'S", (("trader", "joes"), ("traderjoes",)), max_dist=1),
    MerchantSpec("WHOLE FOODS", (("whole", "foods"), ("wholefoods",)), max_dist=1),
    MerchantSpec("FRED MEYER", (("fred", "meyer"), ("fredmeyer",)), max_dist=1),
    MerchantSpec("WINCO", (("winco",),)),
    MerchantSpec("WINCO", (("winco", "foods"),), max_dist=1),
    MerchantSpec("COSTCO", (("costco",),)),
    MerchantSpec("COSTCO", (("costco", "wholesale"),), max_dist=2),
    MerchantSpec("TARGET", (("target",),), max_dist=1),
    MerchantSpec("WALMART", (("walmart",), ("wal", "mart")), max_dist=1),
    MerchantSpec("MCDONALD'S", (("mcdonalds",),), max_dist=1),
    MerchantSpec(
        "CHICK-FIL-A",
        (
            ("chick", "fil", "a"),
            ("chick", "fila"),
            ("chickfila",),
            ("welcome", "to", "chick"),
        ),
        max_dist=1,
        scan_all_lines=True,
    ),
    MerchantSpec("PLATO'S CLOSET", (("platos", "closet"),), max_dist=2),
    MerchantSpec("NEW SEASONS", (("new", "seasons"),), max_dist=1),
    MerchantSpec("QFC", (("qfc",),)),
    MerchantSpec("ALBERTSONS", (("albertsons",),), max_dist=2),
    MerchantSpec("KROGER", (("kroger",),), max_dist=1),
    MerchantSpec("CVS", (("cvs",),)),
    MerchantSpec("WALGREENS", (("walgreens",),), max_dist=2),
    MerchantSpec("STARBUCKS", (("starbucks",),), max_dist=2),
)


def _deleet_token(tok: str) -> str:
    if any(ch in tok for ch in ("0", "1", "5")) and sum(ch.isalpha() for ch in tok) >= 2:
        return tok.translate(_DELEET_MAP)
    return tok


def _normalize_label(label: str) -> tuple[tuple[str, ...], str, str]:
    cleaned = re.sub(r"['\"’]", "", label.lower())
    cleaned = re.sub(r"[^a-z0-9]+", " ", cleaned).strip()
    tokens = tuple(_deleet_token(tok) for tok in cleaned.split() if tok)
    norm = " ".join(tokens)
    compact = "".join(tokens)
    return tokens, norm, compact


def _is_total_word(token: str, dist_fn: DistanceFn = osa_distance) -> bool:
    return token == "total" or (len(token) >= 4 and dist_fn(token, "total", 1) <= 1)


def _has_non_total_qualifier(tokens: tuple[str, ...], dist_fn: DistanceFn) -> bool:
    if "sub total" in " ".join(tokens):
        return True
    if any(t in _NON_TOTAL_QUALIFIER_WORDS for t in tokens):
        return True
    if any(_is_total_word(t, dist_fn) for t in tokens):
        return any(
            len(t) >= 6 and any(dist_fn(t, q, 1) <= 1 for q in _FUZZY_QUALIFIER_WORDS)
            for t in tokens
        )
    return False


def _is_subtotal(
    tokens: tuple[str, ...], norm: str, compact: str, dist_fn: DistanceFn
) -> bool:
    if "subtotal" in tokens or "sub total" in norm:
        return True
    return len(tokens) <= 2 and len(compact) >= 6 and dist_fn(compact, "subtotal", 2) <= 2


def _is_tax(tokens: tuple[str, ...], norm: str, *, after_subtotal: bool) -> bool:
    if "tax" in tokens or "taxes" in tokens or norm == "t ax":
        return True
    if not after_subtotal:
        return False
    return norm in {"ax", "tx"} or (
        len(tokens) == 2
        and tokens[0] in {"sales", "state", "est"}
        and tokens[1] in {"ax", "tx"}
    )


def _is_fee(tokens: tuple[str, ...], norm: str, dist_fn: DistanceFn) -> bool:
    if "crv" in tokens or "deposit" in tokens:
        return True
    if any(
        p in norm
        for p in (
            "delivery fee",
            "service fee",
            "bag fee",
            "bottle deposit",
            "env fee",
            "environmental fee",
        )
    ):
        return True
    if (
        len(tokens) == 1
        and len(tokens[0]) >= 7
        and tokens[0][0] == "d"
        and dist_fn(tokens[0], "deposit", 1) <= 1
    ):
        return True
    return (
        len(tokens) == 2
        and tokens[1] == "fee"
        and any(
            tokens[0][0] == p[0] and dist_fn(tokens[0], p, 1) <= 1
            for p in ("delivery", "service", "environmental")
        )
    )


def _is_total(
    tokens: tuple[str, ...], *, after_subtotal: bool, dist_fn: DistanceFn
) -> bool:
    if _has_non_total_qualifier(tokens, dist_fn):
        return False
    if len(tokens) == 1:
        return _is_total_word(tokens[0], dist_fn)
    if (
        2 <= len(tokens) <= 3
        and _is_total_word(tokens[-1], dist_fn)
        and all(t in _TOTAL_PREFIX_WORDS for t in tokens[:-1])
    ):
        return True
    if (
        2 <= len(tokens) <= 3
        and _is_total_word(tokens[0], dist_fn)
        and all(t in _TOTAL_SUFFIX_WORDS for t in tokens[1:])
    ):
        return True
    if len(tokens) == 2 and _is_total_word(tokens[0], dist_fn):
        second = tokens[1]
        if len(second) >= 6 and any(
            second[0] == s[0] and dist_fn(second, s, 1) <= 1
            for s in ("amount", "charged", "purchase", "balance")
        ):
            return True
        if (after_subtotal or tokens[0] != "total") and dist_fn(second, "due", 2) <= 2:
            return True
    return False


def _is_fallback_total(tokens: tuple[str, ...], norm: str, dist_fn: DistanceFn) -> bool:
    if _has_non_total_qualifier(tokens, dist_fn):
        return False
    if {"account", "rewards", "loyalty"} & set(tokens):
        return False
    if (
        "balance" in tokens
        or "amount due" in norm
        or "payment amount" in norm
        or norm in {"amount", "amt", "amt due"}
    ):
        return True
    if len(tokens) == 1:
        tok = tokens[0]
        if len(tok) >= 6 and tok[0] == "b" and dist_fn(tok, "balance", 1) <= 1:
            return True
        if len(tok) >= 5 and tok[0] == "a" and dist_fn(tok, "amount", 1) <= 1:
            return True
    return False


def _is_tender(tokens: tuple[str, ...], dist_fn: DistanceFn) -> bool:
    if not tokens:
        return False
    core = (
        tokens[:-1]
        if len(tokens) >= 2
        and tokens != ("master", "card")
        and tokens[-1] in {"card", "credit", "debit"}
        else tokens
    )
    if core in _TENDER_CORES:
        return True
    if len(core) == 1:
        tok = core[0]
        if len(tok) >= 8 and dist_fn(tok, "mastercard", 2) <= 2:
            return True
        if len(tok) >= 7 and tok[0] == "d" and dist_fn(tok, "discover", 1) <= 1:
            return True
        if len(tok) >= 5 and tok[0] == "c" and dist_fn(tok, "credit", 1) <= 1:
            return True
        if len(tok) >= 5 and tok[0] == "d" and dist_fn(tok, "debit", 1) <= 1:
            return True
    return False


def _is_skip(
    tokens: tuple[str, ...], norm: str, label: str, raw_line: str, dist_fn: DistanceFn
) -> bool:
    if "@" in raw_line or not re.search(r"[A-Za-z]{2}", label):
        return True
    if re.search(r"(?i)\bref\s*#", raw_line or label):
        return True
    if "you saved" in norm or norm == "ax":
        return True
    if bool(set(tokens) & _EXACT_SKIP_TOKENS):
        return True
    return any(_is_total_word(t, dist_fn) for t in tokens)


def classify_priced_line(
    label: str,
    raw_line: str = "",
    *,
    after_subtotal: bool = False,
    value: float | None = None,
    dist_fn: DistanceFn = osa_distance,
) -> LineCategory:
    tokens, norm, compact = _normalize_label(label)
    if _is_subtotal(tokens, norm, compact, dist_fn):
        return "subtotal"
    if _is_tax(tokens, norm, after_subtotal=after_subtotal):
        return "tax"
    if _is_fee(tokens, norm, dist_fn):
        return "fee"
    if _is_total(tokens, after_subtotal=after_subtotal, dist_fn=dist_fn):
        return "total"
    if _is_fallback_total(tokens, norm, dist_fn):
        return "fallback_total"
    if _is_tender(tokens, dist_fn):
        return "tender"
    if norm in _SUMMARY_DISCOUNT_NORMS and (value is None or value >= 0):
        return "skip"
    if _is_skip(tokens, norm, label, raw_line, dist_fn):
        return "skip"
    return "item"


def _normalize_spaced_decimals(line: str) -> str:
    if re.search(r"\b\d{1,2}\.\s+\d{1,2}\.\s+\d{2,4}\b", line):
        return line
    return _SPACED_DECIMAL_RE.sub(".", line)


def _parse_amount(raw: str) -> float:
    cleaned = re.sub(r"(?<=\d)\.\s+(?=\d{2}\b)", ".", raw.replace("$", "").strip())
    if "," in cleaned and "." in cleaned:
        cleaned = cleaned.replace(",", "")
    else:
        cleaned = cleaned.replace(",", ".")
    negative = cleaned.startswith("-") or cleaned.endswith("-")
    val = float(cleaned.strip("- "))
    return -abs(val) if negative and val != 0 else val


def _is_merchant_candidate(cleaned: str) -> bool:
    if not cleaned or len(cleaned) < 3:
        return False
    if re.match(
        r"^(?:store|reg|tel|main|rx|ph|phone|fax|date|time|owner|operator|server|check|order|www|http|thank(?:s|\s+you)|welcome)\b",
        cleaned,
        re.IGNORECASE,
    ):
        return False
    if (
        _STREET_SUFFIX_RE.search(cleaned)
        or _is_city_state_line(cleaned)
        or _DATE_RE.search(cleaned)
        or _PRICE_AT_END_RE.search(cleaned)
        or re.search(r"#\s*\d+\s*$", cleaned)
    ):
        return False
    return bool(
        re.search(r"[A-Za-z]{2,}", cleaned) and not re.match(r"^[\d\s\-().]+$", cleaned)
    )


def _extract_merchant(lines: list[str], dist_fn: DistanceFn = osa_distance) -> str | None:
    tokenized_lines = [_normalize_label(ln)[0] for ln in lines]

    # Pass 1: Exact contiguous phrase match
    for spec in _MERCHANT_SPECS:
        limit = (
            len(tokenized_lines) if spec.scan_all_lines else min(8, len(tokenized_lines))
        )
        for tokens in tokenized_lines[:limit]:
            for phrase in spec.phrases:
                k = len(phrase)
                if len(tokens) >= k and any(
                    tokens[i : i + k] == phrase for i in range(len(tokens) - k + 1)
                ):
                    return spec.canonical

    # Pass 2: Costco bare WHOLESALE heuristic
    if any(_BARE_WHOLESALE_RE.match(ln) for ln in lines[:2]) or (
        any(_BARE_WHOLESALE_RE.match(ln) for ln in lines[:6])
        and any(_COSTCO_MARKERS_RE.search(ln) for ln in lines)
    ):
        return "COSTCO"

    # Pass 3: Bounded fuzzy match with first-character anchoring
    for spec in _MERCHANT_SPECS:
        if spec.max_dist <= 0:
            continue
        limit = (
            len(tokenized_lines) if spec.scan_all_lines else min(8, len(tokenized_lines))
        )
        for tokens in tokenized_lines[:limit]:
            for phrase in spec.phrases:
                k = len(phrase)
                if len(tokens) < k:
                    continue
                for i in range(len(tokens) - k + 1):
                    win = tokens[i : i + k]
                    if (
                        all(w[0] == p[0] for w, p in zip(win, phrase))
                        and all(len(w) >= max(1, len(p) - 1) for w, p in zip(win, phrase))
                        and sum(dist_fn(w, p, spec.max_dist) for w, p in zip(win, phrase))
                        <= spec.max_dist
                    ):
                        return spec.canonical

    # Pass 4: Address-anchored local store fallback (closest valid line above street
    # address)
    addr_idx: int | None = None
    for idx, ln in enumerate(lines[:10]):
        if (re.search(r"\b\d{1,6}\s+.+", ln) and _STREET_SUFFIX_RE.search(ln)) or (
            idx + 1 < len(lines)
            and _looks_like_street_line(ln)
            and _is_city_state_line(lines[idx + 1])
        ):
            addr_idx = idx
            break

    if addr_idx is not None and 1 <= addr_idx <= 9:
        for idx in range(addr_idx - 1, -1, -1):
            cleaned = lines[idx].strip(" *#-=_.")
            if _is_merchant_candidate(cleaned):
                return cleaned

    for line in lines[:6]:
        cleaned = line.strip(" *#-=_.")
        if _is_merchant_candidate(cleaned):
            return cleaned
    return None


def _is_city_state_line(line: str) -> bool:
    m = _CITY_STATE_ZIP_RE.match(line) or _CITY_STATE_RE.match(line)
    return bool(m and m.group(1).upper() in _US_STATES)


def _looks_like_street_line(line: str) -> bool:
    cleaned = line.strip()
    if not cleaned or _PRICE_AT_END_RE.search(cleaned) or _DATE_RE.search(cleaned):
        return False
    if _BARE_WHOLESALE_RE.match(cleaned):
        return False
    has_suffix = bool(_STREET_SUFFIX_RE.search(cleaned))
    has_number = bool(re.match(r"^\d{1,6}\s+[A-Za-z]", cleaned))
    has_directional = bool(_DIRECTIONAL_RE.search(cleaned) and len(cleaned.split()) >= 2)
    if not (has_suffix or has_number or has_directional):
        return False
    if not (has_suffix or has_number):
        _, norm, _ = _normalize_label(cleaned)
        if any(
            " ".join(phrase) == norm
            for spec in _MERCHANT_SPECS
            for phrase in spec.phrases
        ):
            return False
    return True


def _extract_address(lines: list[str]) -> str | None:
    # Pass 1: strict street number + street suffix
    for idx, line in enumerate(lines):
        if re.search(r"\b\d{1,6}\s+.+", line) and _STREET_SUFFIX_RE.search(line):
            addr = line.strip()
            if idx + 1 < len(lines) and _is_city_state_line(lines[idx + 1]):
                addr = f"{addr}, {lines[idx + 1].strip()}"
            return addr

    # Pass 2: City, ST [ZIP] fallback with optional preceding street/location line
    for idx, line in enumerate(lines):
        if _is_city_state_line(line):
            city_state = line.strip()
            if idx > 0 and _looks_like_street_line(lines[idx - 1]):
                return f"{lines[idx - 1].strip()}, {city_state}"
            return city_state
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


def _parse_item_line(
    label: str, value: float, raw_line: str, chunk_index: int
) -> LineItem | None:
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
    if not name:
        return None
    return LineItem(
        name=name,
        price=value,
        quantity=qty,
        unit=unit,
        raw_line=raw_line,
        chunk_index=chunk_index,
    )


def _is_pending_item_candidate(
    raw_line: str,
    *,
    merchant: str | None,
    address: str | None,
    after_subtotal: bool,
    has_total: bool,
) -> bool:
    if after_subtotal or has_total:
        return False
    if not re.search(r"[A-Za-z]{2}", raw_line):
        return False
    if classify_priced_line(raw_line, raw_line, after_subtotal=after_subtotal) != "item":
        return False
    cleaned = raw_line.strip(" *#-=_.")
    if merchant and cleaned.casefold() == merchant.casefold():
        return False
    if address and raw_line.strip() in address:
        return False
    if (
        _STREET_SUFFIX_RE.search(raw_line)
        or _is_city_state_line(raw_line)
        or _DATE_RE.search(raw_line)
    ):
        return False
    if re.match(
        r"^(?:store|reg|tel|main|rx|ph|phone|fax|date|time|owner|operator|server|check|order|www|http|thank(?:s|\s+you)|welcome)\b",
        cleaned,
        re.IGNORECASE,
    ):
        return False
    if re.search(r"\b\d{3}[\s\-.)]+\d{3}[\s\-]+\d{4}\b", raw_line):
        return False
    if re.search(
        r"\b(?:trans|trx|order|receipt|inv|invoice|auth|ref|term|lane|cashier)\b",
        cleaned,
        re.IGNORECASE,
    ):
        return False
    return True


def _is_standalone_price_prefix(label: str) -> bool:
    return not label.strip() or bool(_STANDALONE_PRICE_PREFIX_RE.fullmatch(label))


def _pair_split_item(
    pending_line: str,
    prefix_label: str,
    value: float,
    raw_line: str,
    chunk_index: int,
) -> LineItem | None:
    item = _parse_item_line(
        pending_line, value, f"{pending_line} {raw_line}", chunk_index
    )
    if item is None:
        return None
    if item.quantity is None:
        qm = _EXPLICIT_QTY_PREFIX_RE.match(prefix_label)
        if qm:
            return item.model_copy(
                update={
                    "quantity": float(qm.group(1)),
                    "unit": qm.group(2).lower() if qm.group(2) else None,
                }
            )
    return item


def _flatten_table_row(line: str) -> str:
    """Turn a markdown table row (as Mistral OCR returns) into a plain receipt line."""
    if not line.startswith("|"):
        return line
    cells = [cell.strip() for cell in line.strip("|").split("|")]
    if all(not cell.strip("-: ") for cell in cells):
        return ""
    return " ".join(cell for cell in cells if cell)


def parse_receipt_text(text: str, *, chunk_index: int = 0) -> ReceiptExtraction:
    """Deterministic offline parser for receipt OCR text."""
    flat = (_flatten_table_row(ln.strip()) for ln in (text or "").splitlines())
    lines = [ln for ln in flat if ln]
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
    pending_item_line: str | None = None

    for raw_line in lines:
        price_line = _normalize_spaced_decimals(raw_line)
        inline_m = _INLINE_SUBTOTAL_TAX_RE.search(price_line)
        if inline_m:
            if subtotal is None:
                subtotal = _parse_amount(inline_m.group(1))
            if tax is None:
                tax = _parse_amount(inline_m.group(2))
            pending_item_line = None
            continue

        two_m = _TWO_PRICES_RE.search(price_line)
        if two_m:
            value = _parse_amount(two_m.group(2))
            label = price_line[: two_m.start()].strip()
        else:
            price_m = _PRICE_AT_END_RE.search(price_line)
            if not price_m:
                pending_item_line = (
                    raw_line
                    if _is_pending_item_candidate(
                        raw_line,
                        merchant=merchant,
                        address=address,
                        after_subtotal=subtotal is not None,
                        has_total=(total is not None or fallback_total is not None),
                    )
                    else None
                )
                continue
            value = _parse_amount(price_m.group(1))
            label = price_line[: price_m.start()].strip()

        if pending_item_line is not None and _is_standalone_price_prefix(label):
            paired = _pair_split_item(
                pending_item_line, label, value, raw_line, chunk_index
            )
            pending_item_line = None
            if paired is not None:
                items.append(paired)
            continue
        pending_item_line = None

        kind = classify_priced_line(
            label, raw_line, after_subtotal=subtotal is not None, value=value
        )
        match kind:
            case "subtotal":
                subtotal = value
            case "tax":
                tax = value
            case "fee":
                fees_total = round(fees_total + value, 2)
                has_fees = True
            case "total":
                # Take the LAST total line (handles multi-step totals like Sales Total ->
                # TOTAL).
                total = value
            case "fallback_total":
                fallback_total = value
            case "tender":
                tender_total = value
            case "skip":
                continue
            case "item":
                item = _parse_item_line(label, value, raw_line, chunk_index)
                if item is not None:
                    items.append(item)

    final_total = (
        total
        if total is not None
        else (fallback_total if fallback_total is not None else tender_total)
    )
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
