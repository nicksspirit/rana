from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

LOCAL_PROVIDER_NAME = "ocria-nano"


@dataclass(frozen=True)
class Settings:
    db_path: Path = Path("data/rana.db")
    image_dir: Path = Path("data/receipt_images")
    batch_root_dir: Path | None = None
    storage_backend: Literal["local", "s3"] = "local"
    s3_bucket: str | None = None
    s3_prefix: str = "receipt_images/"
    s3_endpoint_url: str | None = None
    s3_region: str | None = None
    provider: str = LOCAL_PROVIDER_NAME
    enrichment_enabled: bool = False
    provider_timeout_s: float = 30.0
    long_receipt_height_px: int = 1700
    long_receipt_aspect_ratio: float = 2.2
    chunk_target_height_px: int = 950
    chunk_overlap_px: int = 140
    ollama_cloud_model: str = "deepseek-v4.1-flash"
    mistral_ocr_model: str = "mistral-ocr-latest"
    gemini_model: str = "google:gemini-2.5-flash"
    claude_model: str = "anthropic:claude-haiku-4-5"
    pydantic_ai_model: str | None = None


_DEFAULTS = Settings()


def _env_bool(env: Mapping[str, str], name: str, default: bool) -> bool:
    raw = env.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_str(env: Mapping[str, str], name: str, default: str) -> str:
    raw = env.get(name)
    if raw is None:
        return default
    stripped = raw.strip()
    return stripped if stripped else default


def _env_opt_str(env: Mapping[str, str], name: str, default: str | None) -> str | None:
    raw = env.get(name)
    if raw is None:
        return default
    stripped = raw.strip()
    return stripped if stripped else None


def parse_settings(env: Mapping[str, str]) -> Settings:
    raw_pai = env.get("RANA_PYDANTIC_AI_MODEL")
    pydantic_ai_model = (raw_pai.strip() or None) if raw_pai is not None else _DEFAULTS.pydantic_ai_model
    raw_batch_root = _env_opt_str(env, "RANA_BATCH_ROOT_DIR", None)
    batch_root_dir = Path(raw_batch_root) if raw_batch_root is not None else _DEFAULTS.batch_root_dir
    raw_backend = _env_str(env, "RANA_STORAGE_BACKEND", _DEFAULTS.storage_backend).lower()
    storage_backend: Literal["local", "s3"] = "s3" if raw_backend == "s3" else "local"
    return Settings(
        db_path=Path(_env_str(env, "RANA_DB_PATH", str(_DEFAULTS.db_path))),
        image_dir=Path(_env_str(env, "RANA_IMAGE_DIR", str(_DEFAULTS.image_dir))),
        batch_root_dir=batch_root_dir,
        storage_backend=storage_backend,
        s3_bucket=_env_opt_str(env, "RANA_S3_BUCKET", _DEFAULTS.s3_bucket),
        s3_prefix=_env_str(env, "RANA_S3_PREFIX", _DEFAULTS.s3_prefix),
        s3_endpoint_url=_env_opt_str(env, "RANA_S3_ENDPOINT_URL", _DEFAULTS.s3_endpoint_url),
        s3_region=_env_opt_str(env, "RANA_S3_REGION", _DEFAULTS.s3_region),
        provider=_env_str(env, "RANA_PROVIDER", _DEFAULTS.provider),
        enrichment_enabled=_env_bool(env, "RANA_ENRICHMENT_ENABLED", _DEFAULTS.enrichment_enabled),
        provider_timeout_s=float(_env_str(env, "RANA_PROVIDER_TIMEOUT_S", str(_DEFAULTS.provider_timeout_s))),
        long_receipt_height_px=int(_env_str(env, "RANA_LONG_RECEIPT_PX", str(_DEFAULTS.long_receipt_height_px))),
        long_receipt_aspect_ratio=float(
            _env_str(env, "RANA_LONG_RECEIPT_RATIO", str(_DEFAULTS.long_receipt_aspect_ratio))
        ),
        chunk_target_height_px=int(
            _env_str(env, "RANA_CHUNK_TARGET_HEIGHT_PX", str(_DEFAULTS.chunk_target_height_px))
        ),
        chunk_overlap_px=int(_env_str(env, "RANA_CHUNK_OVERLAP_PX", str(_DEFAULTS.chunk_overlap_px))),
        ollama_cloud_model=_env_str(env, "OLLAMA_CLOUD_MODEL", _DEFAULTS.ollama_cloud_model),
        mistral_ocr_model=_env_str(env, "MISTRAL_OCR_MODEL", _DEFAULTS.mistral_ocr_model),
        gemini_model=_env_str(env, "RANA_GEMINI_MODEL", _DEFAULTS.gemini_model),
        claude_model=_env_str(env, "RANA_CLAUDE_MODEL", _DEFAULTS.claude_model),
        pydantic_ai_model=pydantic_ai_model,
    )


def load_settings() -> Settings:
    load_dotenv(override=False)
    return parse_settings(os.environ)
