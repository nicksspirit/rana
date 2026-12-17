from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

from rapidfuzz import fuzz

ItemType = Literal["grocery", "restaurant", "other"]
NormalizationStatus = Literal["pending", "matched", "unknown", "failed"]

EMBEDDING_DIM = 256
MATCH_THRESHOLD = 0.78


@runtime_checkable
class EmbeddingProvider(Protocol):
    model_name: str

    def embed(self, texts: Sequence[str]) -> tuple[tuple[float, ...], ...]: ...


@dataclass(frozen=True)
class SeedVariantSpec:
    canonical_name: str
    item_type: ItemType
    parent_category: str
    subcategory: str | None = None
    size_value: float | None = None
    size_unit: str | None = None
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class CatalogVariant:
    id: int
    canonical_name: str
    item_type: ItemType
    parent_category: str | None
    subcategory: str | None
    restaurant_scope_key: str | None
    size_value: float | None
    size_unit: str | None
    embedding: tuple[float, ...]


@dataclass(frozen=True)
class NormalizedItemResult:
    variant_id: int | None
    canonical_name: str | None
    item_type: ItemType
    normalization_status: NormalizationStatus
    parent_category: str | None
    subcategory: str | None
    restaurant_scope_key: str | None
    size_value: float | None
    size_unit: str | None
    confidence: float
    matched_via: str


_STORE_KEYWORDS: tuple[tuple[ItemType, tuple[str, ...]], ...] = (
    (
        "other",
        (
            "ace hardware",
            "home depot",
            "lowe's",
            "lowes",
            "plato's closet",
            "platos closet",
            "walgreens",
            "rite aid",
            "cvs",
            "pharmacy",
            "drugstore",
            "hardware",
            "chevron",
            "shell",
            "exxon",
            "mobil",
            "arco",
            "nike",
            "apparel",
            "clothing",
        ),
    ),
    (
        "restaurant",
        (
            "mcdonald",
            "chick-fil-a",
            "little big burger",
            "starbucks",
            "chipotle",
            "subway",
            "wendy",
            "popeyes",
            "panera",
            "burger",
            "pizza",
            "cafe",
            "coffee",
            "diner",
            "grill",
            "taqueria",
            "taco",
            "sushi",
            "thai",
            "ramen",
            "bistro",
            "kitchen",
            "pho",
            "noodle",
            "bakery",
        ),
    ),
    (
        "grocery",
        (
            "safeway",
            "winco",
            "costco",
            "trader joe",
            "new seasons",
            "whole foods",
            "fred meyer",
            "qfc",
            "albertsons",
            "kroger",
            "target",
            "walmart",
            "cam asia",
            "supermarket",
            "grocery",
            "natural grocers",
            "sprouts",
            "aldi",
            "lidl",
            "publix",
            "wegmans",
            "meijer",
            "market",
            "foods",
        ),
    ),
)

_SHORTHAND_TOKENS: dict[str, str] = {
    "org": "organic",
    "mlk": "milk",
    "whl": "whole",
    "1gal": "1-gallon",
    "hgal": "half-gallon",
    "1/2gal": "half-gallon",
    "chz": "cheese",
    "chdr": "cheddar",
    "brgr": "burger",
    "chsb": "cheeseburger",
    "chkn": "chicken",
    "ppr": "pepper",
    "grn": "green",
    "bry": "berry",
    "strawbry": "strawberries",
    "bttr": "butter",
    "ks": "kirkland signature",
    "srdgh": "sourdough",
    "brd": "bread",
    "bnna": "bananas",
    "appl": "apples",
    "ygrt": "yogurt",
    "sprg": "spring",
    "blk": "black",
    "batt": "batteries",
    "12ct": "12-count",
    "8pk": "8-pack",
    "16oz": "16-oz",
    "64oz": "64-oz",
}

_RESTAURANT_MENU_PARENTS: tuple[tuple[str, str, str | None, str], ...] = (
    ("cheeseburger", "Burger", "Cheeseburger", "cheeseburger"),
    ("chsb", "Burger", "Cheeseburger", "cheeseburger"),
    ("hamburger", "Burger", "Hamburger", "hamburger"),
    ("burger", "Burger", None, "burger"),
    ("fries", "Sides", "Fries", "fries"),
    ("latte", "Beverages", "Coffee", "latte"),
    ("coffee", "Beverages", "Coffee", "coffee"),
    ("pizza", "Pizza", None, "pizza"),
    ("taco", "Tacos", None, "taco"),
    ("burrito", "Burritos", None, "burrito"),
    ("sandwich", "Sandwiches", None, "sandwich"),
    ("salad", "Salads", None, "salad"),
)

SEED_VARIANTS: tuple[SeedVariantSpec, ...] = (
    SeedVariantSpec(
        canonical_name="1-gallon organic milk",
        item_type="grocery",
        parent_category="Milk",
        subcategory="Organic Milk",
        size_value=1.0,
        size_unit="gal",
        aliases=(
            "ORG MLK 1GAL",
            "ORG MILK 1GAL",
            "ORGANIC MILK 1GAL",
            "1-GALLON ORGANIC MILK",
        ),
    ),
    SeedVariantSpec(
        canonical_name="half-gallon organic milk",
        item_type="grocery",
        parent_category="Milk",
        subcategory="Organic Milk",
        size_value=0.5,
        size_unit="gal",
        aliases=(
            "ORG MLK HGAL",
            "ORG MLK 1/2GAL",
            "ORG MILK 1/2GAL",
            "HALF-GALLON ORGANIC MILK",
        ),
    ),
    SeedVariantSpec(
        canonical_name="1-gallon whole milk",
        item_type="grocery",
        parent_category="Milk",
        subcategory="Whole Milk",
        size_value=1.0,
        size_unit="gal",
        aliases=("WHL MLK 1GAL", "WHOLE MILK 1GAL", "1-GALLON WHOLE MILK"),
    ),
    SeedVariantSpec(
        canonical_name="half-gallon whole milk",
        item_type="grocery",
        parent_category="Milk",
        subcategory="Whole Milk",
        size_value=0.5,
        size_unit="gal",
        aliases=(
            "WHL MLK HGAL",
            "WHL MLK 1/2GAL",
            "WHOLE MILK 1/2GAL",
            "HALF-GALLON WHOLE MILK",
        ),
    ),
    SeedVariantSpec(
        canonical_name="green bell pepper",
        item_type="grocery",
        parent_category="Produce",
        subcategory="Bell Pepper",
        aliases=("PPR,BELL GRN", "BELL PEPPER GRN", "GREEN BELL PEPPER"),
    ),
    SeedVariantSpec(
        canonical_name="red bell pepper",
        item_type="grocery",
        parent_category="Produce",
        subcategory="Bell Pepper",
        aliases=("PPR,BELL RED", "BELL PEPPER RED", "RED BELL PEPPER"),
    ),
    SeedVariantSpec(
        canonical_name="blackberries",
        item_type="grocery",
        parent_category="Produce",
        subcategory="Berries",
        aliases=("BRY,BLACK", "BLACKBERRIES"),
    ),
    SeedVariantSpec(
        canonical_name="organic strawberries",
        item_type="grocery",
        parent_category="Produce",
        subcategory="Berries",
        aliases=("ORG STRAWBRY", "ORGANIC STRAWBERRIES"),
    ),
    SeedVariantSpec(
        canonical_name="organic bananas",
        item_type="grocery",
        parent_category="Produce",
        subcategory="Bananas",
        aliases=("ORG BANANAS", "ORGANIC BANANAS"),
    ),
    SeedVariantSpec(
        canonical_name="spring mix",
        item_type="grocery",
        parent_category="Produce",
        subcategory="Salad Greens",
        aliases=("SPRING MIX", "ORG SPRING MIX"),
    ),
    SeedVariantSpec(
        canonical_name="organic butter",
        item_type="grocery",
        parent_category="Dairy",
        subcategory="Butter",
        aliases=("KS ORG BTTR", "ORG BUTTER", "ORGANIC BUTTER"),
    ),
    SeedVariantSpec(
        canonical_name="organic eggs 12 ct",
        item_type="grocery",
        parent_category="Dairy",
        subcategory="Eggs",
        size_value=12.0,
        size_unit="ct",
        aliases=("ORG EGGS 12CT", "ORGANIC EGGS 12CT"),
    ),
    SeedVariantSpec(
        canonical_name="sourdough bread",
        item_type="grocery",
        parent_category="Bakery",
        subcategory="Bread",
        aliases=("SOURDOUGH BREAD", "SRDGH BRD"),
    ),
    SeedVariantSpec(
        canonical_name="cheddar cheese 16 oz",
        item_type="grocery",
        parent_category="Dairy",
        subcategory="Cheese",
        size_value=16.0,
        size_unit="oz",
        aliases=("CHDR CHZ 16OZ", "CHEDDAR CHEESE 16OZ"),
    ),
    SeedVariantSpec(
        canonical_name="aa batteries 8 pk",
        item_type="other",
        parent_category="Hardware",
        subcategory="Batteries",
        size_value=8.0,
        size_unit="pk",
        aliases=("AA BATT 8PK", "AA BATTERIES 8PK"),
    ),
)


def normalize_shorthand_key(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9/]+", " ", (text or "").lower()).strip()
    return re.sub(r"\s+", " ", cleaned)


def normalize_chain_name(merchant: str | None) -> str:
    if not merchant:
        return "unknown"
    cleaned = re.sub(r"(?:\bstore\s*)?#\s*\d+", "", merchant, flags=re.IGNORECASE)
    cleaned = re.sub(r"[^A-Za-z0-9&\s'-]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned or "unknown"


def compute_restaurant_scope_key(merchant: str | None, address: str | None) -> str:
    chain = normalize_chain_name(merchant).lower()
    if address and address.strip():
        loc = re.sub(r"[^a-z0-9]+", " ", address.lower()).strip()
        loc = re.sub(r"\s+", " ", loc)
    else:
        loc = "unknown-location"
    return f"{chain}|{loc}"


def normalize_store_key(store_key: str, *, item_type: ItemType) -> str:
    cleaned = (store_key or "").strip()
    if not cleaned:
        raise ValueError("store_key cannot be empty")
    if cleaned == "*":
        return "*"
    if item_type == "restaurant":
        if "|" in cleaned:
            chain_raw, loc_raw = cleaned.split("|", 1)
            return compute_restaurant_scope_key(chain_raw, loc_raw)
        return normalize_chain_name(cleaned).lower()
    return normalize_chain_name(cleaned).lower()


_STORE_KEYWORD_PATTERNS: tuple[tuple[ItemType, tuple[re.Pattern[str], ...]], ...] = tuple(
    (
        itype,
        tuple(re.compile(rf"\b{re.escape(kw)}\b", re.I) for kw in keywords),
    )
    for itype, keywords in _STORE_KEYWORDS
)


def classify_store_type(merchant: str | None, raw_text: str = "") -> ItemType:
    """Classify a receipt/store into grocery, restaurant, or other."""
    haystack = (merchant or "").lower().strip()
    if not haystack and raw_text:
        haystack = "\n".join(raw_text.splitlines()[:4]).lower()
    if not haystack:
        return "other"
    for item_type, patterns in _STORE_KEYWORD_PATTERNS:
        if any(pat.search(haystack) for pat in patterns):
            return item_type
    return "other"


def flatten_hierarchy(levels: Sequence[str | None]) -> tuple[str | None, str | None]:
    """Flatten any hierarchy to at most two levels: (top_parent, leaf_subcategory)."""
    cleaned = [lvl.strip() for lvl in levels if lvl and lvl.strip()]
    match len(cleaned):
        case 0:
            return None, None
        case 1:
            return cleaned[0], None
        case 2:
            return cleaned[0], cleaned[1]
        case _:
            return cleaned[0], cleaned[-1]


def parse_hierarchy_path(
    raw: str | Sequence[str | None] | None,
) -> tuple[str | None, str | None]:
    if raw is None:
        return None, None
    if isinstance(raw, str):
        parts = [p.strip() for p in re.split(r"\s*(?:>|/|::)\s*", raw) if p.strip()]
        return flatten_hierarchy(parts)
    return flatten_hierarchy(raw)


_SIZE_PATTERNS: tuple[tuple[re.Pattern[str], float | None, str], ...] = (
    (
        re.compile(r"\b(?:half[-\s]?gal(?:lons?)?|hgal|1/2\s*gal(?:lons?)?)\b", re.I),
        0.5,
        "gal",
    ),
    (re.compile(r"\b(\d+(?:\.\d+)?)\s*[-\s]?gal(?:lons?)?\b", re.I), None, "gal"),
    (re.compile(r"\b(\d+(?:\.\d+)?)\s*[-\s]?(?:quarts?|qts?)\b", re.I), None, "qt"),
    (re.compile(r"\b(\d+(?:\.\d+)?)\s*[-\s]?(?:pints?|pts?)\b", re.I), None, "pt"),
    (re.compile(r"\b(\d+(?:\.\d+)?)\s*[-\s]?fl\.?\s*oz\b", re.I), None, "fl_oz"),
    (re.compile(r"\b(\d+(?:\.\d+)?)\s*[-\s]?oz\b", re.I), None, "oz"),
    (re.compile(r"\b(\d+(?:\.\d+)?)\s*[-\s]?lbs?\b", re.I), None, "lb"),
    (re.compile(r"\b(\d+(?:\.\d+)?)\s*[-\s]?kgs?\b", re.I), None, "kg"),
    (re.compile(r"\b(\d+(?:\.\d+)?)\s*[-\s]?g\b", re.I), None, "g"),
    (re.compile(r"\b(\d+(?:\.\d+)?)\s*[-\s]?mls?\b", re.I), None, "ml"),
    (re.compile(r"\b(\d+(?:\.\d+)?)\s*[-\s]?l\b", re.I), None, "l"),
    (re.compile(r"\b(\d+)\s*[-\s]?(?:cts?|counts?)\b", re.I), None, "ct"),
    (re.compile(r"\b(\d+)\s*[-\s]?(?:pks?|packs?)\b", re.I), None, "pk"),
)


def extract_pack_size(raw_name: str) -> tuple[float | None, str | None]:
    text = raw_name or ""
    for pat, fixed_val, unit in _SIZE_PATTERNS:
        m = pat.search(text)
        if m:
            if fixed_val is not None:
                return fixed_val, unit
            return float(m.group(1)), unit
    return None, None


def expand_shorthand(raw_name: str) -> str:
    norm = normalize_shorthand_key(raw_name)
    if not norm:
        return ""
    tokens = norm.split()
    expanded: list[str] = []
    for tok in tokens:
        if tok == "black" and ("bry" in tokens or "berry" in tokens):
            expanded.append("blackberries")
        elif tok in _SHORTHAND_TOKENS:
            expanded.append(_SHORTHAND_TOKENS[tok])
        else:
            expanded.append(tok)
    return " ".join(expanded)


def _hash_feature(feature: str, dim: int) -> tuple[int, float]:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    val = int.from_bytes(digest, "little", signed=False)
    idx = val % dim
    sign = 1.0 if ((val >> 8) & 1) == 0 else -1.0
    return idx, sign


def cosine_similarity(u: Sequence[float], v: Sequence[float]) -> float:
    if not u or not v or len(u) != len(v):
        return 0.0
    return float(sum(a * b for a, b in zip(u, v)))


class LocalNgramEmbeddingProvider:
    """Pure-Python character 3-gram + word-token signed feature hasher."""

    model_name: str = "local-ngram-256"

    def __init__(self, dim: int = EMBEDDING_DIM) -> None:
        self.dim = dim

    def _embed_one(self, text: str) -> tuple[float, ...]:
        expanded = expand_shorthand(text)
        if not expanded:
            return tuple(0.0 for _ in range(self.dim))
        vec = [0.0] * self.dim
        for word in expanded.split():
            idx, sign = _hash_feature(f"w:{word}", self.dim)
            vec[idx] += sign * 2.0
            padded = f"^{word}$"
            if len(padded) >= 3:
                for i in range(len(padded) - 2):
                    idx3, sign3 = _hash_feature(f"g:{padded[i : i + 3]}", self.dim)
                    vec[idx3] += sign3
        norm = math.sqrt(sum(x * x for x in vec))
        if norm <= 0.0:
            return tuple(0.0 for _ in range(self.dim))
        return tuple(round(x / norm, 6) for x in vec)

    def embed(self, texts: Sequence[str]) -> tuple[tuple[float, ...], ...]:
        return tuple(self._embed_one(t) for t in texts)


def _sizes_compatible(
    item_size: tuple[float | None, str | None],
    variant: CatalogVariant,
) -> bool:
    ival, iunit = item_size
    if (ival is None) != (variant.size_value is None):
        return False
    if ival is None:
        return True
    if iunit != variant.size_unit:
        return False
    return abs(ival - variant.size_value) <= 1e-6


def _match_restaurant_menu(raw_name: str) -> tuple[str, str | None, str] | None:
    expanded = expand_shorthand(raw_name)
    for keyword, parent, sub, canonical in _RESTAURANT_MENU_PARENTS:
        if re.search(rf"\b{re.escape(keyword)}\b", expanded):
            p, s = flatten_hierarchy((parent, sub))
            if p is not None:
                return p, s, canonical
    return None


def normalize_line_item(
    raw_name: str,
    *,
    item_type: ItemType,
    store_key: str,
    restaurant_scope_key: str | None,
    catalog: Sequence[CatalogVariant],
    store_aliases: Mapping[tuple[str, str], int],
    embedder: EmbeddingProvider,
    threshold: float = MATCH_THRESHOLD,
) -> NormalizedItemResult:
    """Pure semantic normalization decision for a single receipt line item."""
    shorthand_norm = normalize_shorthand_key(raw_name)
    size_val, size_unit = extract_pack_size(raw_name)
    variants_by_id = {v.id: v for v in catalog}

    # 1. Exact store-specific alias lookup first
    alias_variant_id = store_aliases.get((store_key, shorthand_norm))
    if alias_variant_id is not None and alias_variant_id in variants_by_id:
        v = variants_by_id[alias_variant_id]
        if item_type != "restaurant" or v.restaurant_scope_key == restaurant_scope_key:
            return NormalizedItemResult(
                variant_id=v.id,
                canonical_name=v.canonical_name,
                item_type=v.item_type,
                normalization_status="matched",
                parent_category=v.parent_category,
                subcategory=v.subcategory,
                restaurant_scope_key=v.restaurant_scope_key,
                size_value=v.size_value if v.size_value is not None else size_val,
                size_unit=v.size_unit if v.size_unit is not None else size_unit,
                confidence=1.0,
                matched_via="store_alias",
            )

    # 2. Scope-filtered catalog matching (strict restaurant location isolation)
    if item_type == "restaurant":
        candidates = [
            v
            for v in catalog
            if v.item_type == "restaurant"
            and v.restaurant_scope_key == restaurant_scope_key
        ]
    else:
        candidates = [
            v
            for v in catalog
            if v.restaurant_scope_key is None and v.item_type == item_type
        ]

    expanded_query = expand_shorthand(raw_name)
    query_vec = embedder.embed([raw_name])[0] if candidates else ()

    best_variant: CatalogVariant | None = None
    best_score = 0.0
    for cand in candidates:
        if not _sizes_compatible((size_val, size_unit), cand):
            continue
        emb_sim = cosine_similarity(query_vec, cand.embedding) if cand.embedding else 0.0
        fuzz_sim = (
            fuzz.token_set_ratio(expanded_query, expand_shorthand(cand.canonical_name))
            / 100.0
        )
        score = max(emb_sim, 0.55 * emb_sim + 0.45 * fuzz_sim)
        if score > best_score:
            best_score = score
            best_variant = cand

    if best_variant is not None and best_score >= threshold:
        return NormalizedItemResult(
            variant_id=best_variant.id,
            canonical_name=best_variant.canonical_name,
            item_type=best_variant.item_type,
            normalization_status="matched",
            parent_category=best_variant.parent_category,
            subcategory=best_variant.subcategory,
            restaurant_scope_key=best_variant.restaurant_scope_key,
            size_value=best_variant.size_value
            if best_variant.size_value is not None
            else size_val,
            size_unit=best_variant.size_unit
            if best_variant.size_unit is not None
            else size_unit,
            confidence=round(min(1.0, best_score), 4),
            matched_via="embedding",
        )

    # 3. Recognized restaurant menu item -> needs location-scoped variant creation
    if item_type == "restaurant":
        menu_hit = _match_restaurant_menu(raw_name)
        if menu_hit is not None:
            parent, sub, canonical = menu_hit
            sized_canonical = (
                f"{size_val:g} {size_unit} {canonical}"
                if size_val is not None and size_unit is not None
                else canonical
            )
            return NormalizedItemResult(
                variant_id=None,
                canonical_name=sized_canonical,
                item_type="restaurant",
                normalization_status="matched",
                parent_category=parent,
                subcategory=sub,
                restaurant_scope_key=restaurant_scope_key,
                size_value=size_val,
                size_unit=size_unit,
                confidence=0.9,
                matched_via="restaurant_menu",
            )

    # 4. Unknown preservation: never guess or fabricate a canonical name
    return NormalizedItemResult(
        variant_id=None,
        canonical_name=None,
        item_type=item_type,
        normalization_status="unknown",
        parent_category=None,
        subcategory=None,
        restaurant_scope_key=restaurant_scope_key if item_type == "restaurant" else None,
        size_value=size_val,
        size_unit=size_unit,
        confidence=round(best_score, 4),
        matched_via="none",
    )
