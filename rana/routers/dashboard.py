from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Query

from rana.analytics import (
    compute_dashboard_summary,
    compute_grocery_predictions,
    compute_parent_analytics,
    compute_variant_stats,
)
from rana.deps import get_repo
from rana.storage import ReceiptRepository

router = APIRouter()


@router.get("/api/dashboard/summary")
def get_dashboard_summary(
    q: str | None = Query(default=None),
    date_from: str | None = Query(default=None),
    date_to: str | None = Query(default=None),
    repo: ReceiptRepository = Depends(get_repo),
) -> dict[str, Any]:
    receipts = repo.list_receipts(limit=10000)
    return compute_dashboard_summary(receipts, q=q, date_from=date_from, date_to=date_to)


@router.get("/api/dashboard/variants")
def get_dashboard_variants(
    q: str | None = Query(default=None),
    date_from: str | None = Query(default=None),
    date_to: str | None = Query(default=None),
    parent: str | None = Query(default=None),
    repo: ReceiptRepository = Depends(get_repo),
) -> dict[str, Any]:
    receipts = repo.list_receipts(limit=10000)
    variants = compute_variant_stats(
        receipts, q=q, date_from=date_from, date_to=date_to, parent=parent
    )
    return {"variants": variants, "total": len(variants)}


@router.get("/api/dashboard/parents")
def get_dashboard_parents(
    q: str | None = Query(default=None),
    date_from: str | None = Query(default=None),
    date_to: str | None = Query(default=None),
    repo: ReceiptRepository = Depends(get_repo),
) -> dict[str, Any]:
    receipts = repo.list_receipts(limit=10000)
    return compute_parent_analytics(receipts, q=q, date_from=date_from, date_to=date_to)


@router.get("/api/dashboard/predictions")
def get_dashboard_predictions(
    q: str | None = Query(default=None),
    date_from: str | None = Query(default=None),
    date_to: str | None = Query(default=None),
    repo: ReceiptRepository = Depends(get_repo),
) -> dict[str, Any]:
    receipts = repo.list_receipts(limit=10000)
    return compute_grocery_predictions(
        receipts, q=q, date_from=date_from, date_to=date_to
    )
