from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query

from rana.deps import get_pipeline, get_repo
from rana.normalize import flatten_hierarchy, normalize_store_key, parse_hierarchy_path
from rana.pipeline import ReceiptPipeline
from rana.schemas import (
    CanonicalVariantCreateIn,
    CanonicalVariantOut,
    ItemType,
    ParentHierarchyOut,
    StoreAliasCreateIn,
    StoreAliasOut,
    SuggestedAliasOut,
)
from rana.storage import ReceiptRepository

router = APIRouter()


@router.get("/api/aliases")
def list_aliases(
    repo: ReceiptRepository = Depends(get_repo),
) -> dict[str, object]:
    aliases = repo.list_store_aliases()
    return {"aliases": aliases, "total": len(aliases)}


@router.post("/api/aliases", response_model=StoreAliasOut, status_code=201)
def create_alias(
    payload: StoreAliasCreateIn,
    repo: ReceiptRepository = Depends(get_repo),
    pipe: ReceiptPipeline = Depends(get_pipeline),
) -> StoreAliasOut:
    if payload.hierarchy_levels:
        parent, sub = flatten_hierarchy(payload.hierarchy_levels)
    else:
        parent, sub = parse_hierarchy_path([payload.parent_category, payload.subcategory])
    try:
        variant = repo.get_or_create_canonical_variant(
            canonical_name=payload.canonical_name,
            item_type=payload.item_type,
            parent_category=parent,
            subcategory=sub,
            restaurant_scope_key=payload.restaurant_scope_key,
            size_value=payload.size_value,
            size_unit=payload.size_unit,
            embedder=pipe.embedder,
        )
        return repo.upsert_store_alias(
            store_key=normalize_store_key(payload.store_key, item_type=payload.item_type),
            shorthand_raw=payload.shorthand_raw,
            variant_id=variant.id,
            source="manual",
            item_type=payload.item_type,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.delete("/api/aliases/{alias_id}")
def delete_alias(
    alias_id: int,
    repo: ReceiptRepository = Depends(get_repo),
) -> dict[str, object]:
    deleted = repo.delete_store_alias(alias_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Alias {alias_id} not found")
    return {"deleted": True, "id": alias_id}


@router.get("/api/items/variants")
@router.get("/api/aliases/variants")
def list_variants(
    parent: str | None = Query(default=None),
    store_type: ItemType | None = Query(default=None),
    repo: ReceiptRepository = Depends(get_repo),
    pipe: ReceiptPipeline = Depends(get_pipeline),
) -> dict[str, object]:
    repo.seed_default_variants(pipe.embedder)
    variants = repo.list_canonical_variants(item_type=store_type, parent_category=parent)
    return {"variants": variants, "total": len(variants)}


@router.post("/api/aliases/variants", response_model=CanonicalVariantOut, status_code=201)
def create_variant(
    payload: CanonicalVariantCreateIn,
    repo: ReceiptRepository = Depends(get_repo),
    pipe: ReceiptPipeline = Depends(get_pipeline),
) -> CanonicalVariantOut:
    if payload.hierarchy_levels:
        parent, sub = flatten_hierarchy(payload.hierarchy_levels)
    else:
        parent, sub = parse_hierarchy_path([payload.parent_category, payload.subcategory])
    try:
        return repo.get_or_create_canonical_variant(
            canonical_name=payload.canonical_name,
            item_type=payload.item_type,
            parent_category=parent,
            subcategory=sub,
            restaurant_scope_key=payload.restaurant_scope_key,
            size_value=payload.size_value,
            size_unit=payload.size_unit,
            embedder=pipe.embedder,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/api/items/parents")
def list_parents(
    store_type: ItemType | None = Query(default=None),
    repo: ReceiptRepository = Depends(get_repo),
    pipe: ReceiptPipeline = Depends(get_pipeline),
) -> dict[str, object]:
    repo.seed_default_variants(pipe.embedder)
    parents: list[ParentHierarchyOut] = repo.list_parent_hierarchies(item_type=store_type)
    return {"parents": parents, "total": len(parents)}


@router.get("/api/aliases/suggestions")
def list_suggested_aliases(
    repo: ReceiptRepository = Depends(get_repo),
) -> dict[str, object]:
    suggestions: list[SuggestedAliasOut] = repo.list_suggested_aliases()
    return {"suggestions": suggestions, "total": len(suggestions)}


@router.post(
    "/api/aliases/suggestions/{suggestion_id}/promote", response_model=StoreAliasOut
)
def promote_suggested_alias(
    suggestion_id: int,
    repo: ReceiptRepository = Depends(get_repo),
    pipe: ReceiptPipeline = Depends(get_pipeline),
) -> StoreAliasOut:
    alias = repo.promote_suggested_alias(suggestion_id, embedder=pipe.embedder)
    if alias is None:
        raise HTTPException(
            status_code=404, detail=f"Suggested alias {suggestion_id} not found"
        )
    return alias


@router.post("/api/aliases/suggestions/{suggestion_id}/dismiss")
def dismiss_suggested_alias(
    suggestion_id: int,
    repo: ReceiptRepository = Depends(get_repo),
) -> dict[str, object]:
    dismissed = repo.dismiss_suggested_alias(suggestion_id)
    if not dismissed:
        raise HTTPException(
            status_code=404, detail=f"Suggested alias {suggestion_id} not found"
        )
    return {"dismissed": True, "id": suggestion_id}
