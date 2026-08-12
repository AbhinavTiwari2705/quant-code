"""Technical indicators.

Implemented with pandas/numpy only so the project has zero binary
dependencies (TA-Lib is notoriously painful to install). Every function
takes an OHLCV DataFrame with columns: open, high, low, close, volume
and a DatetimeIndex, and returns Series/DataFrames aligned to it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED_COLS = {"open", "high", "low", "close", "volume"}


def _validate(df: pd.DataFrame) -> None:
    missing = REQUIRED_COLS - set(df.columns)
    if missing:
        raise ValueError(f"OHLCV frame missing columns: {missing}")


# ---------------------------------------------------------------- trend

def sma(df: pd.DataFrame, period: int = 20, col: str = "close") -> pd.Series:
    return df[col].rolling(period).mean()


def ema(df: pd.DataFrame, period: int = 20, col: str = "close") -> pd.Series:
    return df[col].ewm(span=period, adjust=False).mean()


def macd(df: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    fast_ema = ema(df, fast)
    slow_ema = ema(df, slow)
    macd_line = fast_ema - slow_ema
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    return pd.DataFrame({
        "macd": macd_line,
        "signal": signal_line,
        "hist": macd_line - signal_line,
    })


def adx(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    _validate(df)
    up = df["high"].diff()
    down = -df["low"].diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    tr = true_range(df)
    atr_ = tr.ewm(alpha=1 / period, adjust=False).mean()
    plus_di = 100 * pd.Series(plus_dm, index=df.index).ewm(alpha=1 / period, adjust=False).mean() / atr_
    minus_di = 100 * pd.Series(minus_dm, index=df.index).ewm(alpha=1 / period, adjust=False).mean() / atr_
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return pd.DataFrame({
        "adx": dx.ewm(alpha=1 / period, adjust=False).mean(),
        "plus_di": plus_di,
        "minus_di": minus_di,
    })


def supertrend(df: pd.DataFrame, period: int = 10, multiplier: float = 3.0) -> pd.DataFrame:
    _validate(df)
    atr_ = atr(df, period)
    hl2 = (df["high"] + df["low"]) / 2
    upper = hl2 + multiplier * atr_
    lower = hl2 - multiplier * atr_

    st = pd.Series(np.nan, index=df.index)
    direction = pd.Series(1, index=df.index)
    fu, fl = upper.copy(), lower.copy()

    close = df["close"]
    for i in range(1, len(df)):
        fu.iloc[i] = min(upper.iloc[i], fu.iloc[i - 1]) if close.iloc[i - 1] <= fu.iloc[i - 1] else upper.iloc[i]
        fl.iloc[i] = max(lower.iloc[i], fl.iloc[i - 1]) if close.iloc[i - 1] >= fl.iloc[i - 1] else lower.iloc[i]
        if close.iloc[i] > fu.iloc[i - 1]:
            direction.iloc[i] = 1
        elif close.iloc[i] < fl.iloc[i - 1]:
            direction.iloc[i] = -1
        else:
            direction.iloc[i] = direction.iloc[i - 1]
        st.iloc[i] = fl.iloc[i] if direction.iloc[i] == 1 else fu.iloc[i]

    return pd.DataFrame({"supertrend": st, "direction": direction})


# ------------------------------------------------------------ momentum

def rsi(df: pd.DataFrame, period: int = 14, col: str = "close") -> pd.Series:
    delta = df[col].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    return out.fillna(50.0)


def stochastic_rsi(df: pd.DataFrame, period: int = 14, k: int = 3, d: int = 3) -> pd.DataFrame:
    r = rsi(df, period)
    lowest = r.rolling(period).min()
    highest = r.rolling(period).max()
    stoch = (r - lowest) / (highest - lowest).replace(0, np.nan) * 100
    k_line = stoch.rolling(k).mean()
    return pd.DataFrame({"stoch_rsi_k": k_line, "stoch_rsi_d": k_line.rolling(d).mean()})


def cci(df: pd.DataFrame, period: int = 20) -> pd.Series:
    tp = (df["high"] + df["low"] + df["close"]) / 3
    ma = tp.rolling(period).mean()
    md = (tp - ma).abs().rolling(period).mean()
    return (tp - ma) / (0.015 * md.replace(0, np.nan))


# ------------------------------------------------------------ volatility

def true_range(df: pd.DataFrame) -> pd.Series:
    prev_close = df["close"].shift(1)
    return pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    return true_range(df).ewm(alpha=1 / period, adjust=False).mean()


def bollinger_bands(df: pd.DataFrame, period: int = 20, num_std: float = 2.0) -> pd.DataFrame:
    mid = sma(df, period)
    std = df["close"].rolling(period).std()
    return pd.DataFrame({
        "bb_upper": mid + num_std * std,
        "bb_mid": mid,
        "bb_lower": mid - num_std * std,
        "bb_width": (2 * num_std * std) / mid,
    })


# --------------------------------------------------------------- volume

def vwap(df: pd.DataFrame) -> pd.Series:
    """Session VWAP — resets each calendar day (intraday semantics)."""
    _validate(df)
    tp = (df["high"] + df["low"] + df["close"]) / 3
    pv = tp * df["volume"]
    day = df.index.normalize() if isinstance(df.index, pd.DatetimeIndex) else pd.Series(0, index=df.index)
    cum_pv = pv.groupby(day).cumsum()
    cum_vol = df["volume"].groupby(day).cumsum().replace(0, np.nan)
    return cum_pv / cum_vol


def obv(df: pd.DataFrame) -> pd.Series:
    direction = np.sign(df["close"].diff()).fillna(0)
    return (direction * df["volume"]).cumsum()


def relative_volume(df: pd.DataFrame, period: int = 20) -> pd.Series:
    avg = df["volume"].rolling(period).mean()
    return df["volume"] / avg.replace(0, np.nan)


# ----------------------------------------------------- levels & structure

def pivot_points(prev_high: float, prev_low: float, prev_close: float) -> dict[str, float]:
    p = (prev_high + prev_low + prev_close) / 3
    return {
        "pivot": p,
        "r1": 2 * p - prev_low,
        "s1": 2 * p - prev_high,
        "r2": p + (prev_high - prev_low),
        "s2": p - (prev_high - prev_low),
        "r3": prev_high + 2 * (p - prev_low),
        "s3": prev_low - 2 * (prev_high - p),
    }


def fibonacci_retracement(high: float, low: float) -> dict[str, float]:
    diff = high - low
    return {f"fib_{int(l*1000)/10}": high - l * diff
            for l in (0.236, 0.382, 0.5, 0.618, 0.786)}


def donchian_channel(df: pd.DataFrame, period: int = 20) -> pd.DataFrame:
    """Upper/lower channel from the PRIOR `period` bars (today excluded),
    so a close beyond the band is a genuine breakout, not a tautology."""
    _validate(df)
    upper = df["high"].shift(1).rolling(period).max()
    lower = df["low"].shift(1).rolling(period).min()
    return pd.DataFrame({
        "donchian_upper": upper,
        "donchian_lower": lower,
        "donchian_mid": (upper + lower) / 2,
    })


def previous_day_levels(df: pd.DataFrame) -> tuple[float, float, float]:
    """High/low/close of the most recent COMPLETED session in df."""
    _validate(df)
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("previous_day_levels requires a DatetimeIndex")
    days = df.index.normalize()
    prior_days = sorted(set(days[days < days[-1]]))
    if not prior_days:
        raise ValueError("no completed prior session in frame")
    mask = days == prior_days[-1]
    session = df.loc[mask]
    return float(session["high"].max()), float(session["low"].min()), float(session["close"].iloc[-1])


def opening_range(df: pd.DataFrame, minutes: int = 15,
                  session_start: str = "09:15") -> tuple[float, float]:
    """High/low of the first N minutes of the latest session in df."""
    _validate(df)
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("opening_range requires a DatetimeIndex")
    last_day = df.index[-1].normalize()
    start = last_day + pd.Timedelta(hours=int(session_start[:2]), minutes=int(session_start[3:]))
    window = df[(df.index >= start) & (df.index < start + pd.Timedelta(minutes=minutes))]
    if window.empty:
        window = df[df.index.normalize() == last_day].head(3)
    return float(window["high"].max()), float(window["low"].min())


def support_resistance(df: pd.DataFrame, lookback: int = 100, window: int = 5,
                       tolerance_pct: float = 0.3) -> dict[str, list[float]]:
    """Swing-point clustering: local extrema grouped within a % tolerance."""
    _validate(df)
    sub = df.tail(lookback)
    highs, lows = [], []
    h, l = sub["high"].values, sub["low"].values
    for i in range(window, len(sub) - window):
        if h[i] == max(h[i - window:i + window + 1]):
            highs.append(h[i])
        if l[i] == min(l[i - window:i + window + 1]):
            lows.append(l[i])

    def cluster(levels: list[float]) -> list[float]:
        out: list[list[float]] = []
        for lv in sorted(levels):
            if out and abs(lv - out[-1][-1]) / lv * 100 <= tolerance_pct:
                out[-1].append(lv)
            else:
                out.append([lv])
        return [round(float(np.mean(c)), 2) for c in out]

    return {"resistance": cluster(highs), "support": cluster(lows)}


# --------------------------------------------------- composite snapshot

def compute_feature_snapshot(df: pd.DataFrame) -> dict[str, float]:
    """Latest-bar feature dict used by strategies and the ML pipeline."""
    _validate(df)
    m = macd(df)
    bb = bollinger_bands(df)
    a = adx(df)
    last = -1
    close = float(df["close"].iloc[last])
    snapshot = {
        "close": close,
        "ema9": float(ema(df, 9).iloc[last]),
        "ema21": float(ema(df, 21).iloc[last]),
        "sma50": float(sma(df, 50).iloc[last]) if len(df) >= 50 else close,
        "rsi14": float(rsi(df, 14).iloc[last]),
        "macd_hist": float(m["hist"].iloc[last]),
        "macd_cross_up": float(m["macd"].iloc[last] > m["signal"].iloc[last]
                               and m["macd"].iloc[last - 1] <= m["signal"].iloc[last - 1]),
        "adx": float(a["adx"].iloc[last]) if not np.isnan(a["adx"].iloc[last]) else 0.0,
        "atr14": float(atr(df, 14).iloc[last]),
        "vwap": float(vwap(df).iloc[last]),
        "bb_width": float(bb["bb_width"].iloc[last]) if not np.isnan(bb["bb_width"].iloc[last]) else 0.0,
        "rel_volume": float(relative_volume(df).iloc[last]) if not np.isnan(relative_volume(df).iloc[last]) else 1.0,
        "obv_slope": float(pd.Series(obv(df)).diff(5).iloc[last]),
    }
    snapshot["above_vwap"] = float(close > snapshot["vwap"])
    snapshot["ema_stack_bull"] = float(snapshot["ema9"] > snapshot["ema21"])
    return snapshot
