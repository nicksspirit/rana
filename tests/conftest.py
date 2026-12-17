from __future__ import annotations

import atexit
import io
import os
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFilter

# Ensure importing rana.app never creates data/rana.db or data/receipt_images/.
_BOOT_DIR = Path(tempfile.mkdtemp(prefix="rana-pytest-boot-"))
atexit.register(shutil.rmtree, _BOOT_DIR, True)
os.environ.setdefault("RANA_DB_PATH", str(_BOOT_DIR / "boot.db"))
os.environ.setdefault("RANA_IMAGE_DIR", str(_BOOT_DIR / "images"))
os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")

from rana.app import create_app  # noqa: E402
from rana.config import Settings  # noqa: E402
from rana.providers import OcriaNanoProvider, ProviderRegistry, ReceiptProvider  # noqa: E402
from rana.schemas import LineItem, ReceiptExtraction  # noqa: E402

SAMPLE_RECEIPTS_DIR = Path(__file__).resolve().parent.parent / "data" / "sample_receipts"


def _encode_image(img: Image.Image, fmt: str = "PNG") -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def make_readable_image(
    fmt: str = "PNG",
    width: int = 400,
    height: int = 600,
    *,
    seed: int = 0,
) -> bytes:
    """Generate a high-contrast synthetic receipt image that passes assess_image_quality."""
    img = Image.new("RGB", (width, height), (252, 252, 252))
    draw = ImageDraw.Draw(img)
    y = 24
    idx = 0
    while y < height - 30:
        bar_w = width - 80 - ((idx + seed) % 5) * 20
        draw.rectangle([28, y, 28 + max(80, bar_w), y + 10], fill=(15, 15, 15))
        # Right-aligned price block
        draw.rectangle([width - 70, y, width - 24, y + 10], fill=(20, 20, 20))
        y += 32
        idx += 1
    # Unique pixel marker per seed so callers can generate distinct SHA-256 bytes deterministically.
    draw.rectangle([4 + (seed % 10), 4, 12 + (seed % 10), 12], fill=(10, 10, 10))
    return _encode_image(img, fmt=fmt)


def make_tall_image(
    fmt: str = "PNG",
    width: int = 400,
    height: int = 2000,
    *,
    seed: int = 0,
) -> bytes:
    """Generate a tall readable receipt image with whitespace bands for clean slicing."""
    return make_readable_image(fmt=fmt, width=width, height=height, seed=seed)


def make_blank_image(
    fmt: str = "PNG",
    width: int = 400,
    height: int = 400,
    color: tuple[int, int, int] = (255, 255, 255),
) -> bytes:
    img = Image.new("RGB", (width, height), color)
    return _encode_image(img, fmt=fmt)


def make_dark_image(fmt: str = "PNG", width: int = 400, height: int = 400) -> bytes:
    img = Image.new("RGB", (width, height), (8, 8, 8))
    return _encode_image(img, fmt=fmt)


def make_blurred_image(fmt: str = "PNG", width: int = 400, height: int = 400) -> bytes:
    raw = make_readable_image(fmt="PNG", width=width, height=height)
    with Image.open(io.BytesIO(raw)) as img:
        blurred = img.filter(ImageFilter.GaussianBlur(radius=14))
        return _encode_image(blurred, fmt=fmt)


def default_extraction(
    *,
    merchant: str = "TEST MARKET",
    total: float | None = 12.50,
    raw_text: str = "TEST MARKET\nMILK 4.50\nBREAD 8.00\nTOTAL 12.50",
    items: list[LineItem] | None = None,
) -> ReceiptExtraction:
    return ReceiptExtraction(
        raw_text=raw_text,
        merchant=merchant,
        total=total,
        line_items=items
        if items is not None
        else [
            LineItem(name="MILK", price=4.50, raw_line="MILK 4.50"),
            LineItem(name="BREAD", price=8.00, raw_line="BREAD 8.00"),
        ],
        readable=True,
    )


@dataclass
class StubProvider:
    name: str = "ocria-nano"
    kind: Literal["local", "cloud"] = "local"
    configured: bool = True
    detail: str = "stub provider"
    result: ReceiptExtraction | None = None
    handler: Callable[[bytes, str, float], ReceiptExtraction] | None = None
    highlights_handler: Callable[[bytes], tuple[int, int, list[dict[str, Any]]]] | None = None
    error: Exception | None = None
    delay_s: float = 0.0
    calls: list[dict[str, Any]] = field(default_factory=list)

    def status(self) -> tuple[bool, str]:
        return self.configured, self.detail

    def extract(self, image_bytes: bytes, mime_type: str, *, timeout_s: float = 30.0) -> ReceiptExtraction:
        self.calls.append({"size": len(image_bytes), "mime_type": mime_type, "timeout_s": timeout_s})
        if self.delay_s > 0:
            time.sleep(self.delay_s)
        if self.error is not None:
            raise self.error
        if self.handler is not None:
            return self.handler(image_bytes, mime_type, timeout_s)
        if self.result is not None:
            return self.result
        return default_extraction()

    def extract_highlights(self, image_bytes: bytes) -> tuple[int, int, list[dict[str, Any]]]:
        if self.highlights_handler is not None:
            return self.highlights_handler(image_bytes)
        with Image.open(io.BytesIO(image_bytes)) as img:
            w, h = img.size
        return w, h, []


@pytest.fixture(scope="session")
def real_ocria_provider() -> OcriaNanoProvider:
    return OcriaNanoProvider()


@pytest.fixture
def app_factory(tmp_path: Path):
    def _build(
        *,
        providers: dict[str, ReceiptProvider] | None = None,
        default_provider: str = "ocria-nano",
        enrichment_enabled: bool = False,
        provider_timeout_s: float = 30.0,
        long_receipt_height_px: int = 1700,
        long_receipt_aspect_ratio: float = 2.3,
        chunk_target_height_px: int = 950,
        chunk_overlap_px: int = 140,
    ) -> tuple[TestClient, Settings, ProviderRegistry]:
        settings = Settings(
            db_path=tmp_path / "rana.db",
            image_dir=tmp_path / "receipt_images",
            provider=default_provider,
            enrichment_enabled=enrichment_enabled,
            provider_timeout_s=provider_timeout_s,
            long_receipt_height_px=long_receipt_height_px,
            long_receipt_aspect_ratio=long_receipt_aspect_ratio,
            chunk_target_height_px=chunk_target_height_px,
            chunk_overlap_px=chunk_overlap_px,
        )
        registry = ProviderRegistry(
            providers or {"ocria-nano": StubProvider()},
            default_provider_name=default_provider,
            enrichment_enabled=enrichment_enabled,
            default_timeout_s=provider_timeout_s,
        )
        app = create_app(settings=settings, registry=registry)
        return TestClient(app), settings, registry

    return _build
