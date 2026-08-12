"""Yahoo Finance provider (free, no API key, best NSE coverage).

Chosen as primary because: free, no key, generous informal limits,
intraday bars for .NS symbols, and a mature Python client (yfinance).
Alpha Vantage / Twelve Data adapters can be added alongside and chained
via FallbackProvider.
"""
from __future__ import annotations

import logging

import pandas as pd

from app.domain.models import Instrument
from app.infrastructure.data.base import (
    DataProviderError, MarketDataProvider, RateLimiter, with_retry,
)

logger = logging.getLogger(__name__)

_COLMAP = {"Open": "open", "High": "high", "Low": "low",
           "Close": "close", "Volume": "volume"}


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        raise DataProviderError("empty frame from yfinance")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=_COLMAP)[list(_COLMAP.values())]
    df.index = pd.to_datetime(df.index)
    if df.index.tz is not None:
        df.index = df.index.tz_convert("Asia/Kolkata").tz_localize(None)
    return df.dropna()


class YFinanceProvider(MarketDataProvider):
    name = "yfinance"

    def __init__(self, calls_per_minute: int = 60):
        self._limiter = RateLimiter(calls=calls_per_minute, period=60.0)

    def _ticker(self, instrument: Instrument):
        import yfinance as yf  # local import: keeps core importable without yfinance
        return yf.Ticker(instrument.yahoo_symbol)

    @with_retry(max_attempts=3)
    def intraday(self, instrument: Instrument, interval: str = "5m",
                 lookback_days: int = 5) -> pd.DataFrame:
        self._limiter.acquire()
        period = f"{min(lookback_days, 59)}d"  # yfinance intraday limit
        df = self._ticker(instrument).history(period=period, interval=interval)
        return _normalize(df)

    @with_retry(max_attempts=3)
    def daily(self, instrument: Instrument, lookback_days: int = 400) -> pd.DataFrame:
        self._limiter.acquire()
        df = self._ticker(instrument).history(period=f"{lookback_days}d", interval="1d")
        return _normalize(df)

    @with_retry(max_attempts=3)
    def quote(self, instrument: Instrument) -> dict:
        self._limiter.acquire()
        t = self._ticker(instrument)
        info = t.fast_info
        return {
            "symbol": instrument.symbol,
            "last_price": float(info.last_price),
            "previous_close": float(info.previous_close),
            "day_high": float(info.day_high) if info.day_high else None,
            "day_low": float(info.day_low) if info.day_low else None,
            "year_high": float(info.year_high) if info.year_high else None,
            "year_low": float(info.year_low) if info.year_low else None,
            "market_cap": float(info.market_cap) if info.market_cap else None,
        }
