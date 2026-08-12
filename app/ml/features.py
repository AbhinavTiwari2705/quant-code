"""ML feature engineering.

Builds a training matrix from intraday OHLCV history:
  X = indicator snapshot at bar t (same features live strategies use —
      critical: train/serve feature parity)
  y = 1 if the forward move within `horizon` bars hits +`target_atr`
      ATRs before -`stop_atr` ATRs (triple-barrier style labelling)

Labelling matches how trades are actually managed, so the model learns
"will this setup reach target before stop", not "will price go up".
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from app.services.indicators import (
    adx, atr, bollinger_bands, ema, macd, obv, relative_volume, rsi, sma, vwap,
)

FEATURE_COLUMNS = [
    "ret_1", "ret_3", "ret_12", "rsi14", "macd_hist_n", "adx",
    "atr_pct", "bb_width", "rel_volume", "dist_vwap_pct",
    "ema_stack_bull", "obv_slope_n", "hour",
]


def build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Vectorised features for every bar (fast path for training)."""
    close = df["close"]
    m = macd(df)
    bb = bollinger_bands(df)
    a = adx(df)["adx"]
    atr_ = atr(df, 14)
    vw = vwap(df)

    out = pd.DataFrame(index=df.index)
    out["ret_1"] = close.pct_change(1)
    out["ret_3"] = close.pct_change(3)
    out["ret_12"] = close.pct_change(12)
    out["rsi14"] = rsi(df, 14)
    out["macd_hist_n"] = m["hist"] / close
    out["adx"] = a
    out["atr_pct"] = atr_ / close * 100
    out["bb_width"] = bb["bb_width"]
    out["rel_volume"] = relative_volume(df)
    out["dist_vwap_pct"] = (close - vw) / vw * 100
    out["ema_stack_bull"] = (ema(df, 9) > ema(df, 21)).astype(float)
    out["obv_slope_n"] = obv(df).diff(5) / df["volume"].rolling(20).mean()
    out["hour"] = df.index.hour if isinstance(df.index, pd.DatetimeIndex) else 0
    return out


def triple_barrier_labels(df: pd.DataFrame, direction: str = "BUY",
                          horizon: int = 24, target_atr: float = 1.5,
                          stop_atr: float = 1.2) -> pd.Series:
    """1 = target barrier hit first, 0 = stop hit first or timeout."""
    atr_ = atr(df, 14).values
    high, low, close = df["high"].values, df["low"].values, df["close"].values
    sign = 1 if direction == "BUY" else -1
    n = len(df)
    labels = np.full(n, np.nan)

    for i in range(n - 1):
        entry = close[i]
        a = atr_[i]
        if not np.isfinite(a) or a <= 0:
            continue
        target = entry + sign * target_atr * a
        stop = entry - sign * stop_atr * a
        end = min(n, i + 1 + horizon)
        label = 0.0
        for j in range(i + 1, end):
            hit_target = high[j] >= target if sign == 1 else low[j] <= target
            hit_stop = low[j] <= stop if sign == 1 else high[j] >= stop
            if hit_stop:          # conservative: stop checked first
                label = 0.0
                break
            if hit_target:
                label = 1.0
                break
        labels[i] = label
    return pd.Series(labels, index=df.index)


def build_dataset(df: pd.DataFrame, direction: str = "BUY") -> tuple[pd.DataFrame, pd.Series]:
    X = build_feature_frame(df)
    y = triple_barrier_labels(df, direction)
    mask = X.notna().all(axis=1) & y.notna()
    return X[mask], y[mask]
