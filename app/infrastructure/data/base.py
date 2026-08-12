"""Market data provider abstraction (Adapter pattern).

Every provider implements MarketDataProvider. Consumers depend only on
this interface, so yfinance can be swapped for Alpha Vantage, Twelve
Data, or a broker feed without touching strategy/engine code.
"""
from __future__ import annotations

import functools
import logging
import random
import time
from abc import ABC, abstractmethod
from typing import Callable, TypeVar

import pandas as pd

from app.domain.models import Instrument

logger = logging.getLogger(__name__)
T = TypeVar("T")


class DataProviderError(RuntimeError):
    """Raised when a provider cannot satisfy a request."""


def with_retry(max_attempts: int = 3, base_delay: float = 1.0,
               max_delay: float = 20.0) -> Callable:
    """Exponential backoff with jitter for flaky free-tier APIs."""
    def decorator(fn: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(fn)
        def wrapper(*args, **kwargs) -> T:
            last_exc: Exception | None = None
            for attempt in range(max_attempts):
                try:
                    return fn(*args, **kwargs)
                except DataProviderError:
                    raise
                except Exception as exc:  # noqa: BLE001 — provider libs raise anything
                    last_exc = exc
                    delay = min(max_delay, base_delay * 2 ** attempt) * (0.5 + random.random())
                    logger.warning("%s failed (attempt %d/%d): %s — retrying in %.1fs",
                                   fn.__name__, attempt + 1, max_attempts, exc, delay)
                    time.sleep(delay)
            raise DataProviderError(f"{fn.__name__} failed after {max_attempts} attempts") from last_exc
        return wrapper
    return decorator


class RateLimiter:
    """Simple token-bucket limiter: `calls` per `period` seconds."""

    def __init__(self, calls: int, period: float):
        self.calls, self.period = calls, period
        self._timestamps: list[float] = []

    def acquire(self) -> None:
        now = time.monotonic()
        self._timestamps = [t for t in self._timestamps if now - t < self.period]
        if len(self._timestamps) >= self.calls:
            sleep_for = self.period - (now - self._timestamps[0])
            if sleep_for > 0:
                logger.debug("Rate limit reached; sleeping %.2fs", sleep_for)
                time.sleep(sleep_for)
        self._timestamps.append(time.monotonic())


class MarketDataProvider(ABC):
    """All prices as pandas OHLCV frames: open/high/low/close/volume, DatetimeIndex."""

    name: str = "abstract"

    @abstractmethod
    def intraday(self, instrument: Instrument, interval: str = "5m",
                 lookback_days: int = 5) -> pd.DataFrame: ...

    @abstractmethod
    def daily(self, instrument: Instrument, lookback_days: int = 400) -> pd.DataFrame: ...

    @abstractmethod
    def quote(self, instrument: Instrument) -> dict: ...


class FallbackProvider(MarketDataProvider):
    """Tries providers in order; first success wins."""

    name = "fallback_chain"

    def __init__(self, providers: list[MarketDataProvider]):
        if not providers:
            raise ValueError("at least one provider required")
        self.providers = providers

    def _try(self, method: str, *args, **kwargs):
        errors = []
        for p in self.providers:
            try:
                return getattr(p, method)(*args, **kwargs)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Provider %s.%s failed: %s", p.name, method, exc)
                errors.append(f"{p.name}: {exc}")
        raise DataProviderError(f"All providers failed for {method}: {errors}")

    def intraday(self, instrument, interval="5m", lookback_days=5):
        return self._try("intraday", instrument, interval, lookback_days)

    def daily(self, instrument, lookback_days=400):
        return self._try("daily", instrument, lookback_days)

    def quote(self, instrument):
        return self._try("quote", instrument)
