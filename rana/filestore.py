from __future__ import annotations

import contextlib
import os
import tempfile
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from rana.config import Settings

_NOT_FOUND_CODES = frozenset({"NoSuchKey", "404", "NotFound"})


def clean_key(key: str) -> str:
    """Validate and normalize a flat storage key, blocking path traversal."""
    if not key or "/" in key or "\\" in key:
        raise ValueError(f"Invalid storage key: {key!r}")
    name = Path(key).name
    if name != key or name.startswith("."):
        raise ValueError(f"Invalid storage key: {key!r}")
    return name


def make_storage_key(sha256: str, ext: str) -> str:
    """Build a canonical flat storage key from a SHA-256 digest and extension."""
    cleaned_ext = ext.lstrip(".").lower()
    if not sha256 or not cleaned_ext:
        raise ValueError("Both sha256 and ext are required")
    return clean_key(f"{sha256}.{cleaned_ext}")


@runtime_checkable
class FileStore(Protocol):
    def save(self, key: str, data: bytes) -> str: ...

    def replace(self, key: str, data: bytes) -> str: ...

    def read_bytes(self, key: str) -> bytes: ...

    def delete(self, key: str) -> None: ...

    def exists(self, key: str) -> bool: ...

    def list_keys(self) -> tuple[str, ...]: ...


class LocalFileStore:
    """Atomic local-filesystem FileStore with lazy directory creation."""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = root_dir

    def save(self, key: str, data: bytes) -> str:
        cleaned = clean_key(key)
        dest = self.root_dir / cleaned
        if dest.exists():
            return cleaned
        self.root_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(prefix=f".{cleaned[:8]}_", dir=self.root_dir)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, dest)
        except Exception:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise
        return cleaned

    def replace(self, key: str, data: bytes) -> str:
        cleaned = clean_key(key)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(prefix=f".{cleaned[:8]}_", dir=self.root_dir)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, self.root_dir / cleaned)
        except Exception:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise
        return cleaned

    def read_bytes(self, key: str) -> bytes:
        cleaned = clean_key(key)
        dest = self.root_dir / cleaned
        if not dest.is_file():
            raise FileNotFoundError(cleaned)
        return dest.read_bytes()

    def delete(self, key: str) -> None:
        cleaned = clean_key(key)
        (self.root_dir / cleaned).unlink(missing_ok=True)

    def exists(self, key: str) -> bool:
        cleaned = clean_key(key)
        return (self.root_dir / cleaned).is_file()

    def list_keys(self) -> tuple[str, ...]:
        if not self.root_dir.is_dir():
            return ()
        with os.scandir(self.root_dir) as entries:
            return tuple(
                sorted(
                    entry.name
                    for entry in entries
                    if entry.is_file() and not entry.name.startswith(".")
                )
            )


class InMemoryFileStore:
    """Fast stateful in-memory FileStore fake for mock-free boundary tests."""

    def __init__(self, initial: Mapping[str, bytes] | None = None) -> None:
        self._blobs: dict[str, bytes] = {
            clean_key(k): bytes(v) for k, v in (initial or {}).items()
        }

    def save(self, key: str, data: bytes) -> str:
        cleaned = clean_key(key)
        if cleaned not in self._blobs:
            self._blobs[cleaned] = bytes(data)
        return cleaned

    def replace(self, key: str, data: bytes) -> str:
        cleaned = clean_key(key)
        self._blobs[cleaned] = bytes(data)
        return cleaned

    def read_bytes(self, key: str) -> bytes:
        cleaned = clean_key(key)
        if cleaned not in self._blobs:
            raise FileNotFoundError(cleaned)
        return self._blobs[cleaned]

    def delete(self, key: str) -> None:
        cleaned = clean_key(key)
        self._blobs.pop(cleaned, None)

    def exists(self, key: str) -> bool:
        cleaned = clean_key(key)
        return cleaned in self._blobs

    def list_keys(self) -> tuple[str, ...]:
        return tuple(sorted(self._blobs))


class S3FileStore:
    """S3-compatible object store strategy with lazy boto3 import and client injection."""

    def __init__(
        self,
        *,
        bucket: str,
        prefix: str = "receipt_images/",
        endpoint_url: str | None = None,
        region: str | None = None,
        client: Any = None,
    ) -> None:
        if not bucket or not bucket.strip():
            raise ValueError("S3 bucket must be non-empty")
        self.bucket = bucket.strip()
        stripped_prefix = prefix.strip("/")
        self.prefix = f"{stripped_prefix}/" if stripped_prefix else ""
        self.endpoint_url = endpoint_url
        self.region = region
        self._client = client
        self._lock = threading.Lock()

    def _get_client(self) -> Any:
        with self._lock:
            if self._client is None:
                import boto3
                from botocore.config import Config

                self._client = boto3.client(
                    "s3",
                    endpoint_url=self.endpoint_url,
                    region_name=self.region,
                    config=Config(signature_version="s3v4"),
                )
            return self._client

    def _object_key(self, key: str) -> str:
        return f"{self.prefix}{clean_key(key)}"

    @staticmethod
    def _is_not_found(exc: Exception) -> bool:
        response = getattr(exc, "response", None)
        if not isinstance(response, Mapping):
            return False
        error = response.get("Error")
        if not isinstance(error, Mapping):
            return False
        return str(error.get("Code", "")) in _NOT_FOUND_CODES

    def save(self, key: str, data: bytes) -> str:
        cleaned = clean_key(key)
        self._get_client().put_object(
            Bucket=self.bucket, Key=self._object_key(cleaned), Body=data
        )
        return cleaned

    def replace(self, key: str, data: bytes) -> str:
        return self.save(key, data)

    def read_bytes(self, key: str) -> bytes:
        cleaned = clean_key(key)
        try:
            resp = self._get_client().get_object(
                Bucket=self.bucket, Key=self._object_key(cleaned)
            )
        except Exception as exc:
            if self._is_not_found(exc):
                raise FileNotFoundError(cleaned) from exc
            raise
        body = resp["Body"]
        if hasattr(body, "read"):
            with (
                contextlib.closing(body)
                if hasattr(body, "close")
                else contextlib.nullcontext(body)
            ):
                return body.read()
        return bytes(body)

    def delete(self, key: str) -> None:
        cleaned = clean_key(key)
        self._get_client().delete_object(
            Bucket=self.bucket, Key=self._object_key(cleaned)
        )

    def exists(self, key: str) -> bool:
        cleaned = clean_key(key)
        try:
            self._get_client().head_object(
                Bucket=self.bucket, Key=self._object_key(cleaned)
            )
            return True
        except Exception as exc:
            if self._is_not_found(exc):
                return False
            raise

    def list_keys(self) -> tuple[str, ...]:
        client = self._get_client()
        keys: list[str] = []
        token: str | None = None
        while True:
            kwargs: dict[str, Any] = {"Bucket": self.bucket, "Prefix": self.prefix}
            if token is not None:
                kwargs["ContinuationToken"] = token
            resp = client.list_objects_v2(**kwargs)
            for item in resp.get("Contents", ()):
                raw_key = str(item.get("Key", ""))
                rel = (
                    raw_key[len(self.prefix) :]
                    if self.prefix and raw_key.startswith(self.prefix)
                    else raw_key
                )
                if rel and "/" not in rel and not rel.startswith("."):
                    keys.append(rel)
            if not resp.get("IsTruncated"):
                break
            token = resp.get("NextContinuationToken")
        return tuple(sorted(keys))


def build_file_store(settings: Settings) -> FileStore:
    match settings.storage_backend:
        case "local":
            return LocalFileStore(settings.image_dir)
        case "s3":
            if not settings.s3_bucket:
                raise ValueError(
                    "RANA_S3_BUCKET must be set when RANA_STORAGE_BACKEND='s3'"
                )
            return S3FileStore(
                bucket=settings.s3_bucket,
                prefix=settings.s3_prefix,
                endpoint_url=settings.s3_endpoint_url,
                region=settings.s3_region,
            )
