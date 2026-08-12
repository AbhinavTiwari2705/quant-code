"""Mean-reversion diagnostics tests — ADF direction and half-life ground truth."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from app.services.stats import (
    MIN_BARS,
    adf_test,
    diagnose_mean_reversion,
    half_life,
)
from tests.conftest import make_intraday


def make_ou_series(n: int = 500, lam: float = -0.1, mu: float = 1000.0,
                   sigma: float = 1.0, seed: int = 3) -> pd.Series:
    """Synthetic Ornstein-Uhlenbeck process with a KNOWN lambda, so the
    half-life formula can be checked against the analytical answer instead
    of just eyeballing a real/random series."""
    rng = np.random.default_rng(seed)
    prices = np.empty(n)
    prices[0] = mu
    for i in range(1, n):
        prices[i] = prices[i - 1] + lam * (prices[i - 1] - mu) + rng.normal(0, sigma)
    idx = pd.date_range("2026-06-01 09:15", periods=n, freq="5min")
    return pd.Series(prices, index=idx)


def test_adf_rejects_stationarity_on_trending_series():
    df = make_intraday(days=10, trend=0.0015, vol=0.0015, seed=7)  # strong deterministic drift
    _, pvalue = adf_test(df["close"])
    assert pvalue >= 0.10  # a trending random walk should NOT look stationary


def test_adf_detects_stationarity_on_synthetic_ou_process():
    series = make_ou_series(lam=-0.15)
    _, pvalue = adf_test(series)
    assert pvalue < 0.10


def test_half_life_matches_known_lambda():
    lam_true = -0.1
    series = make_ou_series(lam=lam_true, n=1000)
    hl_bars, lam_hat = half_life(series)
    expected_hl = -math.log(2) / lam_true
    assert lam_hat == pytest.approx(lam_true, abs=0.03)
    assert hl_bars == pytest.approx(expected_hl, rel=0.35)


def test_half_life_flagged_invalid_for_trending_series():
    df = make_intraday(days=10, trend=0.002, vol=0.0005, seed=11)
    hl_bars, lam = half_life(df["close"])
    assert lam >= 0
    assert not math.isfinite(hl_bars)


def test_diagnose_handles_short_series_gracefully():
    short = pd.DataFrame({"close": np.linspace(100, 101, MIN_BARS - 5)})
    diag = diagnose_mean_reversion(short)
    assert diag.valid is False
    assert "insufficient" in diag.reason


def test_diagnose_mean_reversion_keys_when_valid():
    series = make_ou_series(lam=-0.2, n=300)
    df = pd.DataFrame({"close": series.values}, index=series.index)
    diag = diagnose_mean_reversion(df, lookback_bars=300)
    assert diag.valid is True
    assert diag.is_stationary is True
    assert math.isfinite(diag.half_life_bars)
    assert math.isfinite(diag.half_life_minutes)
    assert diag.half_life_minutes == pytest.approx(diag.half_life_bars * 5.0)


def test_diagnose_invalid_for_non_mean_reverting_series():
    idx = pd.date_range("2026-06-01 09:15", periods=200, freq="5min")
    prices = 1000.0 * np.cumprod(1 + np.full(200, 0.003))  # strong, unambiguous deterministic drift
    df = pd.DataFrame({"close": prices}, index=idx)
    diag = diagnose_mean_reversion(df)
    assert diag.valid is False
    assert "non-mean-reverting" in diag.reason
