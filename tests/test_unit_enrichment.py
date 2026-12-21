from __future__ import annotations

import os
import socket
from contextlib import contextmanager
from typing import Iterator

import httpx
import pytest

from rana.config import parse_settings
from rana.enrichment import (
    ExtractionSnapshot,
    compute_backoff_seconds,
    derive_enrichment_badge,
    is_transient_network_error,
    plan_enrichment_stage,
    should_accept_enrichment,
)
from rana.integrity import apply_sticky_edits
from rana.providers import ProviderError, ProviderRegistry, ProviderTimeoutError
from rana.schemas import LineItem, ReceiptExtraction, ReceiptOut
from tests.conftest import StubProvider


@contextmanager
def _temp_env(overrides: dict[str, str | None]) -> Iterator[None]:
    saved = {k: os.environ.get(k) for k in overrides}
    try:
        for k, v in overrides.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _make_receipt(
    *,
    status: str = "ok",
    provider: str = "ocria-nano",
    total: float | None = 10.0,
    totals_mismatch: bool = False,
    ocr_confidence: float | None = 0.9,
    missing_image: bool = False,
    backlog_status: str | None = None,
    line_items: list[LineItem] | None = None,
) -> ReceiptOut:
    return ReceiptOut(
        id=1,
        status=status,  # type: ignore[arg-type]
        image_path="ab/test.png",
        image_size_bytes=100,
        image_sha256="sha_1",
        image_url="/api/receipts/1/image",
        mime_type="image/png",
        provider=provider,
        total=total,
        totals_mismatch=totals_mismatch,
        ocr_confidence=ocr_confidence,
        missing_image=missing_image,
        backlog_status=backlog_status,  # type: ignore[arg-type]
        line_items=line_items
        if line_items is not None
        else [
            LineItem(
                position=0,
                name="Milk",
                price=10.0,
                normalization_status="matched",
            )
        ],
        created_at="2026-01-01T00:00:00Z",
        updated_at="2026-01-01T00:00:00Z",
    )


def test_parse_settings_enrichment_defaults_and_fallbacks() -> None:
    with _temp_env(
        {
            "RANA_ENRICHMENT_QUEUE": None,
            "RANA_ENRICHMENT_MODE": None,
            "RANA_ENRICHMENT_ENABLED": None,
            "RANA_ENRICHMENT_PROVIDERS": None,
            "OLLAMA_API_KEY": None,
            "MISTRAL_API_KEY": None,
        }
    ):
        cfg = parse_settings()
        assert cfg.enrichment_queue == "sqlite"
        assert cfg.enrichment_mode == "off"
        assert cfg.enrichment_providers == ("ollama-cloud", "mistral-ocr")

    with _temp_env(
        {
            "RANA_ENRICHMENT_MODE": None,
            "RANA_ENRICHMENT_ENABLED": "true",
            "RANA_ENRICHMENT_QUEUE": "tinyjobs",
            "RANA_ENRICHMENT_PROVIDERS": "ollama-cloud, mistral-ocr, ollama-cloud",
        }
    ):
        cfg = parse_settings()
        assert cfg.enrichment_queue == "tinyjobs"
        assert cfg.enrichment_mode == "auto"
        assert cfg.enrichment_providers == ("ollama-cloud", "mistral-ocr")

    with _temp_env({"RANA_ENRICHMENT_PROVIDERS": "ocria-nano,ollama-cloud"}):
        with pytest.raises(ValueError, match="ocria-nano"):
            parse_settings()

    with _temp_env({"RANA_ENRICHMENT_QUEUE": "redis"}):
        with pytest.raises(ValueError, match="RANA_ENRICHMENT_QUEUE"):
            parse_settings()


def test_plan_enrichment_stage_guards_and_triggers() -> None:
    providers = ("ollama-cloud", "mistral-ocr")
    ok_rec = _make_receipt()

    assert not plan_enrichment_stage(
        ok_rec, mode="off", configured_providers=providers
    ).should_enqueue
    assert (
        plan_enrichment_stage(
            ok_rec, mode="always", configured_providers=providers
        ).reason
        == "always_mode"
    )
    assert (
        plan_enrichment_stage(
            _make_receipt(provider="ollama-cloud"),
            mode="auto",
            configured_providers=providers,
        ).reason
        == "non_local_provider"
    )
    assert (
        plan_enrichment_stage(
            _make_receipt(backlog_status="confirmed"),
            mode="auto",
            configured_providers=providers,
        ).reason
        == "human_backlog_finalized"
    )
    assert (
        plan_enrichment_stage(
            _make_receipt(status="unreadable"),
            mode="auto",
            configured_providers=providers,
            is_pixel_defect=True,
        ).reason
        == "pixel_defect_rejected"
    )

    # Zero-item blind spot: total present, no mismatch, but 0 priced items -> enqueue
    zero_item_rec = _make_receipt(total=12.0, totals_mismatch=False, line_items=[])
    plan_zero = plan_enrichment_stage(
        zero_item_rec, mode="auto", configured_providers=providers
    )
    assert plan_zero.should_enqueue is True
    assert plan_zero.reason == "no_priced_items"

    # High unknown shorthand ratio on reconciled receipt -> Stage 3 hook, no vision call
    shorthand_rec = _make_receipt(
        line_items=[
            LineItem(
                position=0, name="KS ORG", price=10.0, normalization_status="unknown"
            )
        ]
    )
    plan_sem = plan_enrichment_stage(
        shorthand_rec, mode="auto", configured_providers=providers
    )
    assert plan_sem.should_enqueue is False
    assert plan_sem.stage == "item_semantic"
    assert plan_sem.reason == "unknown_shorthand"


def test_should_accept_enrichment_rules() -> None:
    reconciled = ExtractionSnapshot(
        readable=True,
        total=20.0,
        priced_count=2,
        known_count=2,
        totals_mismatch=False,
        mismatch_delta=0.0,
        confidence=0.9,
    )
    broken = ExtractionSnapshot(
        readable=True,
        total=20.0,
        priced_count=1,
        known_count=1,
        totals_mismatch=True,
        mismatch_delta=10.0,
        confidence=0.6,
    )
    assert should_accept_enrichment(reconciled, broken) == (
        False,
        "broke_reconciliation",
    )
    assert should_accept_enrichment(broken, reconciled) == (
        True,
        "resolved_totals_mismatch",
    )
    reduced = ExtractionSnapshot(
        readable=True,
        total=20.0,
        priced_count=1,
        known_count=1,
        totals_mismatch=True,
        mismatch_delta=2.0,
        confidence=0.6,
    )
    assert should_accept_enrichment(broken, reduced) == (
        True,
        "reduced_mismatch_delta",
    )
    assert should_accept_enrichment(reconciled, reconciled) == (
        False,
        "no_quality_gain",
    )


def test_transient_error_classification_and_backoff() -> None:
    class _HttpErr(Exception):
        def __init__(self, status_code: int) -> None:
            self.status_code = status_code

    assert is_transient_network_error(ProviderTimeoutError("timeout")) is True
    assert is_transient_network_error(ConnectionError("offline")) is True
    assert is_transient_network_error(socket.gaierror("dns")) is True
    assert is_transient_network_error(httpx.ConnectError("refused")) is True
    assert is_transient_network_error(_HttpErr(503)) is True
    assert is_transient_network_error(_HttpErr(429)) is True
    assert is_transient_network_error(_HttpErr(401)) is False
    assert is_transient_network_error(ValueError("bad schema")) is False

    assert compute_backoff_seconds(1, base_s=5.0, max_s=300.0) == 5.0
    assert compute_backoff_seconds(2, base_s=5.0, max_s=300.0) == 10.0
    assert compute_backoff_seconds(10, base_s=5.0, max_s=300.0) == 300.0


def test_derive_enrichment_badge_states() -> None:
    assert derive_enrichment_badge("ocria-nano", "sha1", None) == (
        "local_ok",
        "Local OK",
    )
    assert derive_enrichment_badge(
        "ocria-nano",
        "sha1",
        {"ej_sha256": "sha1", "ej_status": "queued", "ej_attempts": 0},
    ) == ("queued", "Queued for enrichment")
    assert derive_enrichment_badge(
        "ocria-nano",
        "sha1",
        {
            "ej_sha256": "sha1",
            "ej_status": "queued",
            "ej_attempts": 2,
            "ej_last_error": "offline",
        },
    ) == ("deferred_offline", "Queued (offline — retrying)")
    assert derive_enrichment_badge(
        "ocria-nano",
        "sha1",
        {"ej_sha256": "sha1", "ej_status": "running"},
    ) == ("enriching", "Enriching…")
    assert derive_enrichment_badge(
        "ocria-nano",
        "sha1",
        {
            "ej_sha256": "sha1",
            "ej_status": "succeeded",
            "ej_winning_provider": "mistral-ocr",
        },
    ) == ("enriched", "Enriched via mistral-ocr")
    assert derive_enrichment_badge(
        "ocria-nano",
        "sha1",
        {"ej_sha256": "sha1", "ej_status": "exhausted"},
    ) == ("kept_local", "Local kept (offline)")
    assert derive_enrichment_badge(
        "ocria-nano",
        "sha1",
        {"ej_sha256": "sha1", "ej_status": "kept_local"},
    ) == ("kept_local", "Local kept (cloud result not used)")
    # Stale job SHA falls back to receipt provider
    assert derive_enrichment_badge(
        "ocria-nano",
        "sha2",
        {"ej_sha256": "sha1", "ej_status": "running"},
    ) == ("local_ok", "Local OK")


def test_apply_sticky_edits_ocr_name_first_alignment() -> None:
    manual_items = [
        LineItem(
            position=0,
            name="Organic Milk",
            ocr_name="ORG MLK",
            name_manually_edited=True,
            price=5.50,
            ocr_price=5.00,
            price_manually_edited=True,
            canonical_name="Whole Milk",
            normalization_status="matched",
        )
    ]
    # Fresh cloud read recovered an earlier line at position 0, shifting ORG MLK to pos 1.
    fresh = ReceiptExtraction(
        raw_text="APPLES 3.00\nORG MLK 5.00",
        merchant="Market",
        total=8.50,
        line_items=[
            LineItem(position=0, name="APPLES", price=3.00),
            LineItem(position=1, name="ORG MLK", price=5.00),
        ],
    )
    merged = apply_sticky_edits(fresh, {}, manual_items)
    assert [it.name for it in merged.line_items] == ["APPLES", "Organic Milk"]
    assert merged.line_items[0].name_manually_edited is False
    assert merged.line_items[1].name_manually_edited is True
    assert merged.line_items[1].price == 5.50
    assert merged.line_items[1].canonical_name == "Whole Milk"


def test_apply_sticky_edits_cloud_corrected_name_matches_edited_name() -> None:
    manual_items = [
        LineItem(
            position=0,
            name="Organic Milk",
            ocr_name="0RG MLK",
            name_manually_edited=True,
            price=5.50,
            ocr_price=None,
            price_manually_edited=True,
            canonical_name="Whole Milk",
            normalization_status="matched",
        )
    ]
    fresh = ReceiptExtraction(
        raw_text="APPLES 3.00\nOrganic Milk 5.50",
        merchant="Market",
        total=8.50,
        line_items=[
            LineItem(position=0, name="APPLES", price=3.00),
            LineItem(position=1, name="Organic Milk", price=5.50),
        ],
    )
    merged = apply_sticky_edits(fresh, {}, manual_items)
    assert [it.name for it in merged.line_items] == ["APPLES", "Organic Milk"]
    assert merged.line_items[0].name_manually_edited is False
    assert merged.line_items[1].name_manually_edited is True
    assert merged.line_items[1].canonical_name == "Whole Milk"


def test_compute_ocr_confidence_without_normalization() -> None:
    from rana.integrity import compute_ocr_confidence

    ext_unknown = ReceiptExtraction(
        raw_text="UNKNOWN ITEM 5.00",
        merchant="Market",
        receipt_date="2026-01-01",
        total=5.00,
        line_items=[
            LineItem(
                position=0,
                name="UNKNOWN ITEM",
                price=5.00,
                normalization_status="unknown",
            )
        ],
    )
    ext_pending = ReceiptExtraction(
        raw_text="UNKNOWN ITEM 5.00",
        merchant="Market",
        receipt_date="2026-01-01",
        total=5.00,
        line_items=[
            LineItem(
                position=0,
                name="UNKNOWN ITEM",
                price=5.00,
                normalization_status="pending",
            )
        ],
    )
    assert compute_ocr_confidence(
        ext_unknown, "ok", include_normalization=False
    ) == compute_ocr_confidence(ext_pending, "ok", include_normalization=False)


def test_provider_registry_extract_direct_no_fallback() -> None:
    reg = ProviderRegistry(
        providers={
            "ocria-nano": StubProvider(name="ocria-nano", kind="local"),
            "ollama-cloud": StubProvider(
                name="ollama-cloud", kind="cloud", error=ValueError("bad json")
            ),
        }
    )
    with pytest.raises(ValueError, match="bad json"):
        reg.extract_direct("ollama-cloud", b"img", "image/png")
    with pytest.raises(ProviderError, match="Unknown provider"):
        reg.extract_direct("nonexistent", b"img", "image/png")
