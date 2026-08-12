"""Shared fixtures: deterministic synthetic intraday OHLCV data."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def make_intraday(days: int = 10, trend: float = 0.0, vol: float = 0.002,
                  seed: int = 42, start_price: float = 1000.0) -> pd.DataFrame:
    """Synthetic 5-minute NSE-session OHLCV with optional drift."""
    rng = np.random.default_rng(seed)
    frames = []
    price = start_price
    day = pd.Timestamp("2026-06-01")
    for _ in range(days):
        while day.weekday() >= 5:
            day += pd.Timedelta(days=1)
        idx = pd.date_range(day + pd.Timedelta(hours=9, minutes=15),
                            day + pd.Timedelta(hours=15, minutes=25), freq="5min")
        n = len(idx)
        rets = rng.normal(trend, vol, n)
        closes = price * np.cumprod(1 + rets)
        opens = np.concatenate([[price], closes[:-1]])
        spread = np.abs(rng.normal(0, vol, n)) * closes
        highs = np.maximum(opens, closes) + spread
        lows = np.minimum(opens, closes) - spread
        volume = rng.integers(50_000, 500_000, n).astype(float)
        frames.append(pd.DataFrame({"open": opens, "high": highs, "low": lows,
                                    "close": closes, "volume": volume}, index=idx))
        price = float(closes[-1])
        day += pd.Timedelta(days=1)
    return pd.concat(frames)


@pytest.fixture
def flat_df() -> pd.DataFrame:
    return make_intraday(days=10, trend=0.0)


@pytest.fixture
def uptrend_df() -> pd.DataFrame:
    return make_intraday(days=10, trend=0.0015, vol=0.0015, seed=7)


@pytest.fixture
def downtrend_df() -> pd.DataFrame:
    return make_intraday(days=10, trend=-0.0015, vol=0.0015, seed=7)
