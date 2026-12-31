from __future__ import annotations

from collections.abc import Sequence

from rana.schemas import LineItem, ReceiptExtraction
from tests.conftest import StubProvider, make_readable_image


class _BrokenEmbedder:
    model_name = "broken-embedder"

    def embed(self, texts: Sequence[str]) -> tuple[tuple[float, ...], ...]:
        raise RuntimeError("Embedding service unavailable")


def test_ingest_normalizes_grocery_shorthand_and_preserves_unknowns(app_factory) -> None:
    ext = ReceiptExtraction(
        raw_text=(
            "WINCO FOODS\nPPR,BELL GRN 1.29\nORG MLK 1GAL 5.99\nORG MLK 1/2GAL "
            "3.49\nXYZQQQ 999 4.20\nTOTAL 14.97"
        ),
        merchant="WinCo Foods",
        address="1234 NE 102nd Ave",
        total=14.97,
        line_items=[
            LineItem(name="PPR,BELL GRN", price=1.29),
            LineItem(name="ORG MLK 1GAL", price=5.99),
            LineItem(name="ORG MLK 1/2GAL", price=3.49),
            LineItem(name="XYZQQQ 999", price=4.20),
        ],
    )
    client, _, _ = app_factory(providers={"ocria-nano": StubProvider(result=ext)})
    img = make_readable_image(fmt="JPEG", seed=101)

    res = client.post("/api/receipts", files={"file": ("winco.jpg", img, "image/jpeg")})
    assert res.status_code == 201
    body = res.json()
    assert body["store_type"] == "grocery"
    assert body["normalization_failed"] is False

    items = body["line_items"]
    assert items[0]["canonical_name"] == "green bell pepper"
    assert items[0]["parent_category"] == "Produce"
    assert items[0]["subcategory"] == "Bell Pepper"
    assert items[0]["normalization_status"] == "matched"

    # Different sizes remain distinct variants
    assert items[1]["canonical_name"] == "1-gallon organic milk"
    assert items[2]["canonical_name"] == "half-gallon organic milk"
    assert items[1]["variant_id"] != items[2]["variant_id"]

    # Unknown item preserved verbatim
    assert items[3]["name"] == "XYZQQQ 999"
    assert items[3]["canonical_name"] is None
    assert items[3]["normalization_status"] == "unknown"

    # Parents & variants endpoints reflect 2-level hierarchy
    parents_res = client.get("/api/items/parents?store_type=grocery")
    assert parents_res.status_code == 200
    parents = parents_res.json()["parents"]
    milk_parent = next(p for p in parents if p["parent_category"] == "Milk")
    assert "Organic Milk" in milk_parent["subcategories"]

    variants_res = client.get("/api/items/variants?parent=Milk")
    assert variants_res.status_code == 200
    assert any(
        v["canonical_name"] == "1-gallon organic milk"
        for v in variants_res.json()["variants"]
    )


def test_grocery_cross_store_sharing_vs_restaurant_location_isolation(
    app_factory,
) -> None:
    winco_ext = ReceiptExtraction(
        raw_text="WINCO\nPPR,BELL GRN 1.00\nTOTAL 1.00",
        merchant="WinCo Foods",
        address="100 Main St",
        total=1.00,
        line_items=[LineItem(name="PPR,BELL GRN", price=1.00)],
    )
    safeway_ext = ReceiptExtraction(
        raw_text="SAFEWAY\nGREEN BELL PEPPER 1.50\nTOTAL 1.50",
        merchant="Safeway",
        address="200 Oak Ave",
        total=1.50,
        line_items=[LineItem(name="GREEN BELL PEPPER", price=1.50)],
    )
    burger_a_ext = ReceiptExtraction(
        raw_text="LITTLE BIG BURGER\n122 NW 10th Ave\nCHEESEBURGER 9.50\nTOTAL 9.50",
        merchant="Little Big Burger",
        address="122 NW 10th Ave",
        total=9.50,
        line_items=[LineItem(name="CHEESEBURGER", price=9.50)],
    )
    burger_b_ext = ReceiptExtraction(
        raw_text="LITTLE BIG BURGER\n3810 SE Hawthorne\nCHEESEBURGER 9.75\nTOTAL 9.75",
        merchant="Little Big Burger",
        address="3810 SE Hawthorne",
        total=9.75,
        line_items=[LineItem(name="CHEESEBURGER", price=9.75)],
    )

    class _SeqStub(StubProvider):
        def __init__(self, results: list[ReceiptExtraction]) -> None:
            super().__init__()
            self._results = results
            self._idx = 0

        def extract(
            self, image_bytes: bytes, mime_type: str, *, timeout_s: float = 30.0
        ) -> ReceiptExtraction:
            res = self._results[self._idx]
            self._idx += 1
            return res

    client, _, _ = app_factory(
        providers={
            "ocria-nano": _SeqStub([winco_ext, safeway_ext, burger_a_ext, burger_b_ext])
        }
    )

    r1 = client.post(
        "/api/receipts",
        files={"file": ("1.jpg", make_readable_image(fmt="JPEG", seed=1), "image/jpeg")},
    ).json()
    r2 = client.post(
        "/api/receipts",
        files={"file": ("2.jpg", make_readable_image(fmt="JPEG", seed=2), "image/jpeg")},
    ).json()
    assert r1["line_items"][0]["variant_id"] == r2["line_items"][0]["variant_id"]

    b1 = client.post(
        "/api/receipts",
        files={"file": ("3.jpg", make_readable_image(fmt="JPEG", seed=3), "image/jpeg")},
    ).json()
    b2 = client.post(
        "/api/receipts",
        files={"file": ("4.jpg", make_readable_image(fmt="JPEG", seed=4), "image/jpeg")},
    ).json()
    assert b1["store_type"] == "restaurant"
    assert b2["store_type"] == "restaurant"
    assert b1["line_items"][0]["canonical_name"] == "cheeseburger"
    assert b2["line_items"][0]["canonical_name"] == "cheeseburger"
    assert b1["line_items"][0]["parent_category"] == "Burger"
    assert b1["line_items"][0]["variant_id"] != b2["line_items"][0]["variant_id"]
    assert (
        b1["line_items"][0]["restaurant_scope_key"]
        != b2["line_items"][0]["restaurant_scope_key"]
    )


def test_store_alias_crud_and_two_level_flattening(app_factory) -> None:
    ext = ReceiptExtraction(
        raw_text="SAFEWAY #1234\nTJ 4412 5.49\nTOTAL 5.49",
        merchant="Safeway #1234",
        total=5.49,
        line_items=[LineItem(name="TJ 4412", price=5.49)],
    )
    client, _, _ = app_factory(providers={"ocria-nano": StubProvider(result=ext)})

    created_alias = client.post(
        "/api/aliases",
        json={
            "store_key": "Safeway #9999",
            "shorthand_raw": "TJ 4412",
            "canonical_name": "mandarin orange chicken",
            "item_type": "grocery",
            "hierarchy_levels": ["Frozen", "Entrees", "Asian", "Chicken"],
        },
    )
    assert created_alias.status_code == 201
    alias_data = created_alias.json()
    assert alias_data["store_key"] == "safeway"
    assert alias_data["parent_category"] == "Frozen"
    assert alias_data["subcategory"] == "Chicken"

    rec = client.post(
        "/api/receipts",
        files={
            "file": ("tj.jpg", make_readable_image(fmt="JPEG", seed=11), "image/jpeg")
        },
    )
    assert rec.status_code == 201
    item = rec.json()["line_items"][0]
    assert item["canonical_name"] == "mandarin orange chicken"
    assert item["parent_category"] == "Frozen"
    assert item["subcategory"] == "Chicken"

    listed = client.get("/api/aliases")
    assert listed.status_code == 200
    assert listed.json()["total"] >= 1

    deleted = client.delete(f"/api/aliases/{alias_data['id']}")
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] is True


def test_normalization_failure_preserves_ocr_receipt_and_flags_failure(
    app_factory,
) -> None:
    ext = ReceiptExtraction(
        raw_text="SAFEWAY\nARTISAN KOMBUCHA 16OZ 3.99\nTOTAL 3.99",
        merchant="Safeway",
        total=3.99,
        line_items=[LineItem(name="ARTISAN KOMBUCHA 16OZ", price=3.99)],
    )
    client, _, _ = app_factory(providers={"ocria-nano": StubProvider(result=ext)})
    client.app.state.container.pipeline.embedder = _BrokenEmbedder()

    res = client.post(
        "/api/receipts",
        files={
            "file": ("safe.jpg", make_readable_image(fmt="JPEG", seed=22), "image/jpeg")
        },
    )
    assert res.status_code == 201
    body = res.json()
    assert body["status"] == "ok"
    assert body["merchant"] == "Safeway"
    assert body["total"] == 3.99
    assert body["normalization_failed"] is True
    assert "unavailable" in (body["normalization_error"] or "").lower()
    assert len(body["line_items"]) == 1
    assert body["line_items"][0]["name"] == "ARTISAN KOMBUCHA 16OZ"
    assert body["line_items"][0]["normalization_status"] == "failed"


def test_other_store_and_restaurant_validation_and_size_distinction_api(
    app_factory,
) -> None:
    ext_other = ReceiptExtraction(
        raw_text="SEPHORA\nLIP BALM 12.00\nTOTAL 12.00",
        merchant="Sephora",
        total=12.00,
        line_items=[LineItem(name="LIP BALM", price=12.00)],
    )
    ext_cafe = ReceiptExtraction(
        raw_text=(
            "CORNER CAFE\n12OZ LATTE 4.50\n16OZ LATTE 5.25\nCHICKEN PLATTER "
            "14.00\nTOTAL 23.75"
        ),
        merchant="Corner Cafe",
        address="100 Main St",
        total=23.75,
        line_items=[
            LineItem(name="12OZ LATTE", price=4.50),
            LineItem(name="16OZ LATTE", price=5.25),
            LineItem(name="CHICKEN PLATTER", price=14.00),
        ],
    )
    seq = [ext_other, ext_cafe]
    idx = {"i": 0}

    def _next_ext(_bytes: bytes, _mime: str, _timeout: float) -> ReceiptExtraction:
        res = seq[min(idx["i"], len(seq) - 1)]
        idx["i"] += 1
        return res

    client, _, _ = app_factory(providers={"ocria-nano": StubProvider(handler=_next_ext)})

    # Creating a custom variant BEFORE seeding should not prevent default seeds later
    bad_rest = client.post(
        "/api/aliases/variants",
        json={"canonical_name": "House Salad", "item_type": "restaurant"},
    )
    assert bad_rest.status_code == 400

    custom = client.post(
        "/api/aliases/variants",
        json={
            "canonical_name": "Custom Soap",
            "item_type": "other",
            "parent_category": "Personal Care",
        },
    )
    assert custom.status_code == 201
    variants = client.get("/api/aliases/variants").json()["variants"]
    assert len(variants) > 5

    r_other = client.post(
        "/api/receipts",
        files={
            "file": (
                "sephora.jpg",
                make_readable_image(fmt="JPEG", seed=31),
                "image/jpeg",
            )
        },
    )
    assert r_other.status_code == 201
    assert r_other.json()["store_type"] == "other"

    r_cafe = client.post(
        "/api/receipts",
        files={
            "file": ("cafe.jpg", make_readable_image(fmt="JPEG", seed=32), "image/jpeg")
        },
    )
    assert r_cafe.status_code == 201
    items = r_cafe.json()["line_items"]
    assert items[0]["canonical_name"] == "12 oz latte"
    assert items[1]["canonical_name"] == "16 oz latte"
    assert items[0]["variant_id"] != items[1]["variant_id"]
    assert items[2]["normalization_status"] == "unknown"
    assert items[2]["canonical_name"] is None


def test_renormalize_endpoint_and_sized_variant_persistence(app_factory) -> None:
    ext = ReceiptExtraction(
        raw_text="CAM ASIA SUPERMARKET\nThai Jasmine Rice-5lb 9.99\nTOTAL 9.99",
        merchant="CAM Asia Supermarket",
        address="100 Main St",
        total=9.99,
        line_items=[LineItem(name="Thai Jasmine Rice-5lb", price=9.99)],
    )
    client, _, _ = app_factory(providers={"ocria-nano": StubProvider(result=ext)})
    img = make_readable_image(fmt="JPEG", seed=404)
    created = client.post("/api/receipts", files={"file": ("cam.jpg", img, "image/jpeg")})
    assert created.status_code == 201
    item = created.json()["line_items"][0]
    assert item["canonical_name"] == "5 lb jasmine rice"
    assert item["parent_category"] == "Pantry"
    assert item["subcategory"] == "Rice & Grains"
    assert item["variant_id"] is not None

    renorm = client.post("/api/receipts/renormalize")
    assert renorm.status_code == 200
    assert renorm.json() == {
        "processed": 1,
        "categorized_items": 1,
        "unknown_items": 0,
    }
