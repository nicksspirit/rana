from __future__ import annotations

from dataclasses import dataclass

from fastapi import Request

from rana.batch import BatchRunner
from rana.config import Settings
from rana.filestore import FileStore
from rana.pipeline import ReceiptPipeline
from rana.providers import ProviderRegistry
from rana.storage import ReceiptRepository


@dataclass
class AppContainer:
    settings: Settings
    file_store: FileStore
    repo: ReceiptRepository
    registry: ProviderRegistry
    pipeline: ReceiptPipeline
    batch_runner: BatchRunner


def get_container(request: Request) -> AppContainer:
    return request.app.state.container


def get_settings(request: Request) -> Settings:
    return get_container(request).settings


def get_registry(request: Request) -> ProviderRegistry:
    return get_container(request).registry


def get_pipeline(request: Request) -> ReceiptPipeline:
    return get_container(request).pipeline


def get_repo(request: Request) -> ReceiptRepository:
    return get_container(request).repo


def get_file_store(request: Request) -> FileStore:
    return get_container(request).file_store


def get_batch_runner(request: Request) -> BatchRunner:
    return get_container(request).batch_runner
