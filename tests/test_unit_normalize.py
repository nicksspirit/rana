from __future__ import annotations

from rana.normalize import (
    SEED_VARIANTS,
    CatalogVariant,
    LocalNgramEmbeddingProvider,
    classify_store_type,
    compute_restaurant_scope_key,
    expand_shorthand,
    extract_pack_size,
    flatten_hierarchy,
    normalize_line_item,
    normalize_shorthand_key,
    normalize_store_key,
    parse_hierarchy_path,
)


def _build_seed_catalog(
    embedder: LocalNgramEmbeddingProvider,
) -> tuple[list[CatalogVariant], dict[tuple[str, str], int]]:
    vecs = embedder.embed([s.canonical_name for s in SEED_VARIANTS])
    catalog: list[CatalogVariant] = []
    aliases: dict[tuple[str, str], int] = {}
    for idx, (spec, vec) in enumerate(zip(SEED_VARIANTS, vecs), start=1):
        catalog.append(
            CatalogVariant(
                id=idx,
                canonical_name=spec.canonical_name,
                item_type=spec.item_type,
                parent_category=spec.parent_category,
                subcategory=spec.subcategory,
                restaurant_scope_key=None,
                size_value=spec.size_value,
                size_unit=spec.size_unit,
                embedding=vec,
            )
        )
        for alias in spec.aliases:
            aliases[("winco", normalize_shorthand_key(alias))] = idx
            aliases[("safeway", normalize_shorthand_key(alias))] = idx
    return catalog, aliases


def test_store_type_classification() -> None:
    assert classify_store_type("Safeway #1234") == "grocery"
    assert classify_store_type("WinCo Foods") == "grocery"
    assert classify_store_type("New Seasons Market") == "grocery"
    assert classify_store_type("Little Big Burger") == "restaurant"
    assert classify_store_type("McDonald's") == "restaurant"
    assert classify_store_type("Ace Hardware") == "other"
    assert classify_store_type("Walgreens Pharmacy") == "other"
    assert classify_store_type("Chevron Gas") == "other"
    assert classify_store_type("Plato's Closet") == "other"


def test_two_level_hierarchy_flattening() -> None:
    assert flatten_hierarchy([]) == (None, None)
    assert flatten_hierarchy(["Produce"]) == ("Produce", None)
    assert flatten_hierarchy(["Produce", "Bell Pepper"]) == ("Produce", "Bell Pepper")
    assert flatten_hierarchy(["Produce", "Vegetables", "Nightshades", "Bell Pepper"]) == (
        "Produce",
        "Bell Pepper",
    )
    assert parse_hierarchy_path("Produce > Vegetables > Bell Pepper") == (
        "Produce",
        "Bell Pepper",
    )


def test_pack_size_extraction_and_shorthand_expansion() -> None:
    assert extract_pack_size("ORG MLK 1GAL") == (1.0, "gal")
    assert extract_pack_size("ORG MLK HGAL") == (0.5, "gal")
    assert extract_pack_size("ORG MLK 1/2GAL") == (0.5, "gal")
    assert extract_pack_size("CHDR CHZ 16OZ") == (16.0, "oz")
    assert "organic" in expand_shorthand("ORG MLK 1GAL")
    assert "milk" in expand_shorthand("ORG MLK 1GAL")


def test_shorthand_normalization_and_size_preservation() -> None:
    embedder = LocalNgramEmbeddingProvider()
    catalog, _ = _build_seed_catalog(embedder)

    # Pure embedding/fuzzy match (empty store_aliases)
    res_1gal = normalize_line_item(
        "ORG MLK 1GAL",
        item_type="grocery",
        store_key="new seasons",
        restaurant_scope_key=None,
        catalog=catalog,
        store_aliases={},
        embedder=embedder,
    )
    assert res_1gal.normalization_status == "matched"
    assert res_1gal.canonical_name == "1-gallon organic milk"
    assert res_1gal.parent_category == "Milk"
    assert res_1gal.subcategory == "Organic Milk"

    res_hgal = normalize_line_item(
        "ORG MLK 1/2GAL",
        item_type="grocery",
        store_key="new seasons",
        restaurant_scope_key=None,
        catalog=catalog,
        store_aliases={},
        embedder=embedder,
    )
    assert res_hgal.normalization_status == "matched"
    assert res_hgal.canonical_name == "half-gallon organic milk"
    assert res_hgal.variant_id != res_1gal.variant_id

    for raw, expected_name in (
        ("PPR,BELL GRN", "green bell pepper"),
        ("BRY,BLACK", "blackberries"),
        ("ORG STRAWBRY", "organic strawberries"),
        ("WHL MLK 1GAL", "1-gallon whole milk"),
    ):
        r = normalize_line_item(
            raw,
            item_type="grocery",
            store_key="winco",
            restaurant_scope_key=None,
            catalog=catalog,
            store_aliases={},
            embedder=embedder,
        )
        assert r.normalization_status == "matched", f"Failed on {raw}: {r}"
        assert r.canonical_name == expected_name


def test_unknown_item_preservation_never_guesses() -> None:
    embedder = LocalNgramEmbeddingProvider()
    catalog, aliases = _build_seed_catalog(embedder)

    res = normalize_line_item(
        "XYZQQQ 999 SPECIAL",
        item_type="grocery",
        store_key="winco",
        restaurant_scope_key=None,
        catalog=catalog,
        store_aliases=aliases,
        embedder=embedder,
    )
    assert res.normalization_status == "unknown"
    assert res.canonical_name is None
    assert res.variant_id is None


def test_restaurant_location_isolation_vs_grocery_sharing() -> None:
    embedder = LocalNgramEmbeddingProvider()
    scope_a = compute_restaurant_scope_key("Little Big Burger", "122 NW 10th Ave")
    scope_b = compute_restaurant_scope_key("Little Big Burger", "3810 SE Hawthorne Blvd")
    assert scope_a != scope_b

    vec = embedder.embed(["cheeseburger"])[0]
    catalog = [
        CatalogVariant(
            id=101,
            canonical_name="cheeseburger",
            item_type="restaurant",
            parent_category="Burger",
            subcategory="Cheeseburger",
            restaurant_scope_key=scope_a,
            size_value=None,
            size_unit=None,
            embedding=vec,
        )
    ]

    # Location A matches its own variant 101
    hit_a = normalize_line_item(
        "CHEESEBURGER",
        item_type="restaurant",
        store_key=scope_a,
        restaurant_scope_key=scope_a,
        catalog=catalog,
        store_aliases={},
        embedder=embedder,
    )
    assert hit_a.variant_id == 101
    assert hit_a.restaurant_scope_key == scope_a

    # Location B MUST NOT reuse Location A's variant_id 101
    hit_b = normalize_line_item(
        "CHEESEBURGER",
        item_type="restaurant",
        store_key=scope_b,
        restaurant_scope_key=scope_b,
        catalog=catalog,
        store_aliases={},
        embedder=embedder,
    )
    assert hit_b.variant_id != 101
    assert hit_b.restaurant_scope_key == scope_b
    assert hit_b.parent_category == "Burger"


def test_black_without_berry_stays_unknown() -> None:
    embedder = LocalNgramEmbeddingProvider()
    catalog, aliases = _build_seed_catalog(embedder)
    for raw in ("BLACK BEANS", "BLACK PEPPER", "BLACK TEA"):
        res = normalize_line_item(
            raw,
            item_type="grocery",
            store_key="winco",
            restaurant_scope_key=None,
            catalog=catalog,
            store_aliases=aliases,
            embedder=embedder,
        )
        assert res.normalization_status == "unknown", (
            f"Expected unknown for {raw}, got {res}"
        )
        assert res.canonical_name is None


def test_size_presence_parity_and_extended_units() -> None:
    embedder = LocalNgramEmbeddingProvider()
    catalog, _ = _build_seed_catalog(embedder)

    assert extract_pack_size("ORG MLK 1QT") == (1.0, "qt")
    assert extract_pack_size("ORG MLK 2 PINTS") == (2.0, "pt")
    assert extract_pack_size("ORG MLK 2 GALLONS") == (2.0, "gal")
    assert extract_pack_size("CHKN 3 LBS") == (3.0, "lb")

    # Unsized or different-unit item MUST NOT collapse onto 1-gallon organic milk
    for raw in ("ORG MLK", "ORG MLK 1QT", "ORG MLK 2 GALLONS"):
        res = normalize_line_item(
            raw,
            item_type="grocery",
            store_key="winco",
            restaurant_scope_key=None,
            catalog=catalog,
            store_aliases={},
            embedder=embedder,
        )
        assert res.canonical_name != "1-gallon organic milk", (
            f"{raw} collapsed onto 1-gallon organic milk"
        )


def test_restaurant_menu_word_boundary_and_size_distinction() -> None:
    embedder = LocalNgramEmbeddingProvider()
    scope = compute_restaurant_scope_key("Corner Cafe", "100 Main St")

    platter = normalize_line_item(
        "CHICKEN PLATTER",
        item_type="restaurant",
        store_key=scope,
        restaurant_scope_key=scope,
        catalog=[],
        store_aliases={},
        embedder=embedder,
    )
    assert platter.normalization_status == "unknown"
    assert platter.canonical_name is None

    latte_12 = normalize_line_item(
        "12OZ LATTE",
        item_type="restaurant",
        store_key=scope,
        restaurant_scope_key=scope,
        catalog=[],
        store_aliases={},
        embedder=embedder,
    )
    latte_16 = normalize_line_item(
        "16OZ LATTE",
        item_type="restaurant",
        store_key=scope,
        restaurant_scope_key=scope,
        catalog=[],
        store_aliases={},
        embedder=embedder,
    )
    assert latte_12.canonical_name == "12 oz latte"
    assert latte_16.canonical_name == "16 oz latte"
    assert latte_12.canonical_name != latte_16.canonical_name


def test_store_type_classification_word_boundaries_and_normalize_store_key() -> None:
    assert classify_store_type("SEPHORA") == "other"
    assert classify_store_type("PHOTO LAB") == "other"
    assert classify_store_type("MOBILE PHONE") == "other"
    assert classify_store_type("MARCO'S PIZZA") == "restaurant"
    assert classify_store_type("PHO OREGON") == "restaurant"
    assert classify_store_type("ARCO AMPM") == "other"

    assert normalize_store_key("Safeway #1234", item_type="grocery") == "safeway"
    assert normalize_store_key("*", item_type="grocery") == "*"
    assert normalize_store_key(
        "Little Big Burger | 122 NW 10th Ave", item_type="restaurant"
    ) == ("little big burger|122 nw 10th ave")
