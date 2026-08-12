"""Dedicated tests for RsiMeanReversion's dynamic holding period and
optional stationarity gate (Chan half-life / ADF diagnostics)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from app.domain.models import Instrument
from app.services.indicators import compute_feature_snapshot
from app.services.strategies.rsi_mean_reversion import (
    DIAGNOSTICS_MIN_BARS,
    FALLBACK_HOLDING_MINUTES,
    MAX_HOLDING_MINUTES,
    MIN_HOLDING_MINUTES,
    RsiMeanReversion,
)

INSTRUMENT = Instrument("TEST")


def make_oscillating_df(n: int = 200, mu: float = 1000.0, lam: float = -0.1,
                        sigma: float = 0.3, dip: float = 15.0,
                        seed: int = 7) -> pd.DataFrame:
    """A genuinely mean-reverting (Ornstein-Uhlenbeck) synthetic OHLCV
    frame, with a final single-bar dip so RSI is oversold and price sits
    below the lower Bollinger band while ADX stays low (range-bound, not
    trending) — exactly the setup RsiMeanReversion's long_conditions
    require, and genuinely stationary so the ADF gate also passes."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-06-01 09:15", periods=n, freq="5min")
    closes = np.empty(n)
    closes[0] = mu
    for i in range(1, n):
        closes[i] = closes[i - 1] + lam * (closes[i - 1] - mu) + rng.normal(0, sigma)
    closes[-1] = closes[-2] - dip
    opens = np.concatenate([[closes[0]], closes[:-1]])
    highs = np.maximum(opens, closes) + 0.3
    lows = np.minimum(opens, closes) - 0.3
    volume = rng.integers(100_000, 300_000, n).astype(float)
    return pd.DataFrame({"open": opens, "high": highs, "low": lows,
                         "close": closes, "volume": volume}, index=idx)


def make_trending_df(n: int = 200, seed: int = 2) -> pd.DataFrame:
    """Strong deterministic uptrend — never genuinely mean-reverting,
    used to confirm the stationarity gate blocks a false-positive fire."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-06-01 09:15", periods=n, freq="5min")
    rets = np.full(n, 0.004) + rng.normal(0, 0.0003, n)
    closes = 1000.0 * np.cumprod(1 + rets)
    opens = np.concatenate([[closes[0]], closes[:-1]])
    highs = np.maximum(opens, closes) * 1.001
    lows = np.minimum(opens, closes) * 0.999
    volume = rng.integers(100_000, 300_000, n).astype(float)
    return pd.DataFrame({"open": opens, "high": highs, "low": lows,
                         "close": closes, "volume": volume}, index=idx)


def test_holding_minutes_bounded_when_derived_from_half_life():
    df = make_oscillating_df()
    assert len(df) >= DIAGNOSTICS_MIN_BARS
    f = compute_feature_snapshot(df)
    raw = RsiMeanReversion().evaluate(INSTRUMENT, df, f)
    assert raw is not None, "expected the oversold dip to fire a signal"
    assert MIN_HOLDING_MINUTES <= raw.expected_holding_minutes <= MAX_HOLDING_MINUTES


def test_holding_minutes_falls_back_on_short_frame():
    df = make_oscillating_df(n=DIAGNOSTICS_MIN_BARS - 20)
    f = compute_feature_snapshot(df)
    raw = RsiMeanReversion().evaluate(INSTRUMENT, df, f)
    assert raw is not None, "expected the oversold dip to fire a signal"
    assert raw.expected_holding_minutes == FALLBACK_HOLDING_MINUTES


def test_stationarity_gate_off_by_default_unchanged():
    df = make_oscillating_df()
    f = compute_feature_snapshot(df)
    default_strat = RsiMeanReversion()
    assert default_strat.require_stationarity is False
    raw = default_strat.evaluate(INSTRUMENT, df, f)
    assert raw is not None


def test_stationarity_gate_blocks_non_stationary_series():
    df = make_trending_df()
    f = compute_feature_snapshot(df)
    gated = RsiMeanReversion(require_stationarity=True)
    raw = gated.evaluate(INSTRUMENT, df, f)
    assert raw is None


def test_stationarity_gate_allows_genuine_mean_reversion():
    df = make_oscillating_df()
    f = compute_feature_snapshot(df)
    gated = RsiMeanReversion(require_stationarity=True)
    raw = gated.evaluate(INSTRUMENT, df, f)
    assert raw is not None
