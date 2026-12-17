from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    db_path: Path = Path("data/rana.db")
    image_dir: Path = Path("data/receipt_images")
    provider: str = "ocria-nano"
    enrichment_enabled: bool = False
    provider_timeout_s: float = 30.0
    long_receipt_height_px: int = 1700
    long_receipt_aspect_ratio: float = 2.2
    chunk_target_height_px: int = 950
    chunk_overlap_px: int = 140
    ollama_cloud_model: str = "deepseek-v4.1-flash"
    mistral_ocr_model: str = "mistral-ocr-latest"
    pydantic_ai_model: str | None = None


def load_settings() -> Settings:
    load_dotenv(override=False)
    return Settings(
        db_path=Path(os.getenv("RANA_DB_PATH", "data/rana.db")),
        image_dir=Path(os.getenv("RANA_IMAGE_DIR", "data/receipt_images")),
        provider=os.getenv("RANA_PROVIDER", "ocria-nano"),
        enrichment_enabled=_env_bool("RANA_ENRICHMENT_ENABLED", False),
        provider_timeout_s=float(os.getenv("RANA_PROVIDER_TIMEOUT_S", "30.0")),
        long_receipt_height_px=int(os.getenv("RANA_LONG_RECEIPT_PX", "1700")),
        long_receipt_aspect_ratio=float(os.getenv("RANA_LONG_RECEIPT_RATIO", "2.2")),
        chunk_target_height_px=int(os.getenv("RANA_CHUNK_TARGET_HEIGHT_PX", "950")),
        chunk_overlap_px=int(os.getenv("RANA_CHUNK_OVERLAP_PX", "140")),
        ollama_cloud_model=os.getenv("OLLAMA_CLOUD_MODEL", "deepseek-v4.1-flash"),
        mistral_ocr_model=os.getenv("MISTRAL_OCR_MODEL", "mistral-ocr-latest"),
        pydantic_ai_model=os.getenv("RANA_PYDANTIC_AI_MODEL") or None,
    )
