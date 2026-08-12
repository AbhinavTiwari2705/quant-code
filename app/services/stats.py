"""Statistical diagnostics for mean-reversion trading.

Kept separate from indicators.py because these are hypothesis tests /
regressions (statsmodels), not rolling-window technical indicators — a
different dependency footprint and different return semantics (a verdict
+ p-value, not a Series aligned to the input index).

Two diagnostics, both from Chan's mean-reversion chapters:
  * Augmented Dickey-Fuller test — reject the random-walk null before
    trusting a reversion signal (avoids trading noise that only looks
    like mean reversion).
  * Half-life of mean reversion via the Ornstein-Uhlenbeck discretization
    — regress price change on the lagged price level; a stock with a
    20-bar half-life shouldn't be held for 90 minutes on a 5-bar signal.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller

ADF_SIGNIFICANCE = 0.10  # intraday series are noisier than typical macro
                          # ADF use cases; 90% confidence avoids over-
                          # rejecting genuine reversion setups on short samples
MIN_BARS = 30             # statsmodels' adfuller needs a usable minimum sample


@dataclass
class MeanReversionDiagnostics:
    adf_statistic: float
    adf_pvalue: float
    is_stationary: bool
    half_life_bars: float
    half_life_minutes: float
    ou_lambda: float
    valid: bool
    reason: str


def adf_test(prices: pd.Series) -> tuple[float, float]:
    """Thin wrapper over statsmodels' ADF test. Returns (statistic, pvalue)."""
    clean = prices.dropna()
    if len(clean) < MIN_BARS:
        raise ValueError(f"adf_test needs at least {MIN_BARS} observations, got {len(clean)}")
    result = adfuller(clean.values, autolag="AIC")
    return float(result[0]), float(result[1])


def half_life(prices: pd.Series) -> tuple[float, float]:
    """OLS of price diff on lagged level (Ornstein-Uhlenbeck discretization).
    Returns (halflife_bars, lambda). lambda >= 0 means the series is not
    mean-reverting (a random walk or trending), signalled by an infinite
    half-life rather than a nonsensical negative one."""
    clean = prices.dropna()
    lagged = clean.shift(1).dropna()
    delta = clean.diff().dropna()
    lagged = lagged.loc[delta.index]

    X = sm.add_constant(lagged.values)
    model = sm.OLS(delta.values, X).fit()
    lam = float(model.params[1])

    if lam >= 0:
        return float("inf"), lam
    return -math.log(2) / lam, lam


def diagnose_mean_reversion(df: pd.DataFrame, price_col: str = "close",
                            lookback_bars: int = 150,
                            bar_minutes: float = 5.0) -> MeanReversionDiagnostics:
    """Composite verdict over the trailing `lookback_bars` of `price_col`.

    150 bars ≈ 2 sessions of 5-minute data — enough for ADF/OLS to have a
    usable sample without reaching further back than strategies typically
    receive (5-day/5-min frames, ~375 bars max).
    """
    prices = df[price_col].tail(lookback_bars).dropna()
    if len(prices) < MIN_BARS:
        return MeanReversionDiagnostics(
            adf_statistic=0.0, adf_pvalue=1.0, is_stationary=False,
            half_life_bars=float("inf"), half_life_minutes=float("inf"),
            ou_lambda=0.0, valid=False,
            reason=f"insufficient bars ({len(prices)} < {MIN_BARS})",
        )

    try:
        adf_stat, adf_p = adf_test(prices)
    except (ValueError, np.linalg.LinAlgError) as exc:
        return MeanReversionDiagnostics(
            adf_statistic=0.0, adf_pvalue=1.0, is_stationary=False,
            half_life_bars=float("inf"), half_life_minutes=float("inf"),
            ou_lambda=0.0, valid=False, reason=f"ADF test failed: {exc}",
        )

    hl_bars, lam = half_life(prices)
    if not math.isfinite(hl_bars) or hl_bars <= 0:
        return MeanReversionDiagnostics(
            adf_statistic=adf_stat, adf_pvalue=adf_p, is_stationary=adf_p < ADF_SIGNIFICANCE,
            half_life_bars=float("inf"), half_life_minutes=float("inf"),
            ou_lambda=lam, valid=False,
            reason="non-mean-reverting (lambda >= 0, no decay toward mean)",
        )

    return MeanReversionDiagnostics(
        adf_statistic=adf_stat,
        adf_pvalue=adf_p,
        is_stationary=adf_p < ADF_SIGNIFICANCE,
        half_life_bars=hl_bars,
        half_life_minutes=hl_bars * bar_minutes,
        ou_lambda=lam,
        valid=True,
        reason="ok",
    )
