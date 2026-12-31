"""Periodic refresh of the fx_rates cache.

SQLite triggers and generated columns do the conversion; this only updates rates.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager, suppress
from datetime import UTC, datetime
from typing import Any

import httpx
from fastapi.concurrency import run_in_threadpool

from rana.currency import BASE_CURRENCY
from rana.storage import ReceiptRepository

logger = logging.getLogger(__name__)

RATES_URL = "https://open.er-api.com/v6/latest/USD"
RateFetcher = Callable[[], Mapping[str, float]]


def fetch_units_per_usd() -> Mapping[str, float]:
    resp = httpx.get(RATES_URL, timeout=10.0)
    resp.raise_for_status()
    data: dict[str, Any] = resp.json()
    if data.get("result") != "success":
        raise RuntimeError(f"FX provider error: {data.get('error-type')}")
    return {k: float(v) for k, v in data["rates"].items()}


class FxRefresher:
    def __init__(
        self,
        repo: ReceiptRepository,
        *,
        interval_s: float,
        fetcher: RateFetcher = fetch_units_per_usd,
    ) -> None:
        self.repo = repo
        self.interval_s = interval_s
        self.fetcher = fetcher

    def refresh_once(self) -> int:
        """Fetch live rates and upsert them; SQL triggers update receipts."""
        supported = set(self.repo.fx_currencies())
        rates = {
            code: 1.0 / units
            for code, units in self.fetcher().items()
            if code in supported and code != BASE_CURRENCY and units > 0
        }
        self.repo.upsert_fx_rates(rates, source="open.er-api.com")
        return len(rates)

    def is_stale(self, now: datetime | None = None) -> bool:
        newest = self.repo.fx_newest_fetch()
        if newest is None:
            return True
        age = (now or datetime.now(UTC)) - newest
        return age.total_seconds() >= self.interval_s

    def _safe_refresh(self) -> None:
        try:
            self.refresh_once()
        except Exception:
            logger.warning("FX refresh failed; keeping cached rates", exc_info=True)

    async def _loop(self) -> None:
        while True:
            if await run_in_threadpool(self.is_stale):
                await run_in_threadpool(self._safe_refresh)
            await asyncio.sleep(min(self.interval_s, 3600.0))

    @asynccontextmanager
    async def lifespan_context(self) -> AsyncIterator[None]:
        if self.interval_s <= 0:
            yield
            return
        task = asyncio.create_task(self._loop(), name="rana-fx-refresh")
        try:
            yield
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
