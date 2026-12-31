from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from environs import Env

LOCAL_PROVIDER_NAME = "ocria-nano"
EnrichmentQueueBackend = Literal["sqlite", "tinyjobs"]
EnrichmentMode = Literal["off", "auto", "always"]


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
    enrichment_queue: EnrichmentQueueBackend = "sqlite"
    enrichment_mode: EnrichmentMode = "off"
    enrichment_providers: tuple[str, ...] = ("ollama-cloud", "mistral-ocr")
    enrichment_max_attempts: int = 5
    # 0 disables the live FX refresh job; parse_settings() defaults it to daily.
    fx_refresh_interval_s: float = 0.0
    enrichment_backoff_base_s: float = 5.0
    enrichment_backoff_max_s: float = 300.0
    enrichment_lease_s: float = 60.0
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
_FX_REFRESH_DEFAULT_S = 86400.0


def _str(env: Env, name: str, default: str) -> str:
    raw = env.str(name, default=default)
    return raw.strip() or default


def _opt_str(env: Env, name: str, default: str | None = None) -> str | None:
    raw = env.str(name, default=default)
    return raw.strip() or None if raw is not None else None


_CLOUD_KEY_ENVS = ("OLLAMA_API_KEY", "MISTRAL_API_KEY")


def _cloud_key_present() -> bool:
    return any((os.getenv(k) or "").strip() for k in _CLOUD_KEY_ENVS)


def _int(env: Env, name: str, default: int) -> int:
    raw = env.str(name, default=None)
    return default if raw is None or not raw.strip() else env.int(name)


def _float(env: Env, name: str, default: float) -> float:
    raw = env.str(name, default=None)
    return default if raw is None or not raw.strip() else env.float(name)


def _bool(env: Env, name: str, default: bool) -> bool:
    raw = env.str(name, default=None)
    return default if raw is None or not raw.strip() else env.bool(name)


def _parse_enrichment_providers(raw: str | None) -> tuple[str, ...]:
    if raw is None or not raw.strip():
        return _DEFAULTS.enrichment_providers
    seen: list[str] = []
    for part in raw.split(","):
        name = part.strip()
        if not name:
            continue
        if name == LOCAL_PROVIDER_NAME:
            raise ValueError(
                f"RANA_ENRICHMENT_PROVIDERS cannot include {LOCAL_PROVIDER_NAME!r}"
            )
        if name not in seen:
            seen.append(name)
    return tuple(seen)


def parse_settings() -> Settings:
    env = Env()
    pydantic_ai_model = _opt_str(
        env, "RANA_PYDANTIC_AI_MODEL", _DEFAULTS.pydantic_ai_model
    )
    raw_batch_root = _opt_str(env, "RANA_BATCH_ROOT_DIR")
    raw_backend = _str(env, "RANA_STORAGE_BACKEND", _DEFAULTS.storage_backend).lower()
    if raw_backend not in {"local", "s3"}:
        raise ValueError("RANA_STORAGE_BACKEND must be 'local' or 's3'")

    raw_queue = _str(env, "RANA_ENRICHMENT_QUEUE", _DEFAULTS.enrichment_queue).lower()
    if raw_queue not in {"sqlite", "tinyjobs"}:
        raise ValueError("RANA_ENRICHMENT_QUEUE must be 'sqlite' or 'tinyjobs'")

    enabled_explicit = _opt_str(env, "RANA_ENRICHMENT_ENABLED") is not None
    enrichment_enabled = _bool(
        env, "RANA_ENRICHMENT_ENABLED", _DEFAULTS.enrichment_enabled
    )
    raw_mode = _opt_str(env, "RANA_ENRICHMENT_MODE")
    if raw_mode is None:
        # Unless explicitly disabled, auto-enrich when a cloud key is present.
        if not enabled_explicit and _cloud_key_present():
            enrichment_enabled = True
        enrichment_mode: EnrichmentMode = "auto" if enrichment_enabled else "off"
    else:
        norm_mode = raw_mode.lower()
        if norm_mode not in {"off", "auto", "always"}:
            raise ValueError("RANA_ENRICHMENT_MODE must be 'off', 'auto', or 'always'")
        enrichment_mode = norm_mode  # type: ignore[assignment]

    return Settings(
        db_path=Path(_str(env, "RANA_DB_PATH", str(_DEFAULTS.db_path))),
        image_dir=Path(_str(env, "RANA_IMAGE_DIR", str(_DEFAULTS.image_dir))),
        batch_root_dir=Path(raw_batch_root)
        if raw_batch_root is not None
        else _DEFAULTS.batch_root_dir,
        storage_backend=raw_backend,
        s3_bucket=_opt_str(env, "RANA_S3_BUCKET", _DEFAULTS.s3_bucket),
        s3_prefix=_str(env, "RANA_S3_PREFIX", _DEFAULTS.s3_prefix),
        s3_endpoint_url=_opt_str(env, "RANA_S3_ENDPOINT_URL", _DEFAULTS.s3_endpoint_url),
        s3_region=_opt_str(env, "RANA_S3_REGION", _DEFAULTS.s3_region),
        provider=_str(env, "RANA_PROVIDER", _DEFAULTS.provider),
        enrichment_enabled=enrichment_enabled,
        enrichment_queue=raw_queue,  # type: ignore[arg-type]
        enrichment_mode=enrichment_mode,
        enrichment_providers=_parse_enrichment_providers(
            _opt_str(env, "RANA_ENRICHMENT_PROVIDERS")
        ),
        fx_refresh_interval_s=_float(env, "RANA_FX_REFRESH_S", _FX_REFRESH_DEFAULT_S),
        enrichment_max_attempts=_int(
            env, "RANA_ENRICHMENT_MAX_ATTEMPTS", _DEFAULTS.enrichment_max_attempts
        ),
        enrichment_backoff_base_s=_float(
            env, "RANA_ENRICHMENT_BACKOFF_BASE_S", _DEFAULTS.enrichment_backoff_base_s
        ),
        enrichment_backoff_max_s=_float(
            env, "RANA_ENRICHMENT_BACKOFF_MAX_S", _DEFAULTS.enrichment_backoff_max_s
        ),
        enrichment_lease_s=_float(
            env, "RANA_ENRICHMENT_LEASE_S", _DEFAULTS.enrichment_lease_s
        ),
        provider_timeout_s=_float(
            env, "RANA_PROVIDER_TIMEOUT_S", _DEFAULTS.provider_timeout_s
        ),
        long_receipt_height_px=_int(
            env, "RANA_LONG_RECEIPT_PX", _DEFAULTS.long_receipt_height_px
        ),
        long_receipt_aspect_ratio=_float(
            env, "RANA_LONG_RECEIPT_RATIO", _DEFAULTS.long_receipt_aspect_ratio
        ),
        chunk_target_height_px=_int(
            env, "RANA_CHUNK_TARGET_HEIGHT_PX", _DEFAULTS.chunk_target_height_px
        ),
        chunk_overlap_px=_int(env, "RANA_CHUNK_OVERLAP_PX", _DEFAULTS.chunk_overlap_px),
        ollama_cloud_model=_str(env, "OLLAMA_CLOUD_MODEL", _DEFAULTS.ollama_cloud_model),
        mistral_ocr_model=_str(env, "MISTRAL_OCR_MODEL", _DEFAULTS.mistral_ocr_model),
        gemini_model=_str(env, "RANA_GEMINI_MODEL", _DEFAULTS.gemini_model),
        claude_model=_str(env, "RANA_CLAUDE_MODEL", _DEFAULTS.claude_model),
        pydantic_ai_model=pydantic_ai_model,
    )


def load_settings() -> Settings:
    load_dotenv(override=False)
    return parse_settings()
