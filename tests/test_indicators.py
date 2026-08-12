"""Indicator correctness tests."""
import numpy as np
import pandas as pd
import pytest

from app.services import indicators as ind
from tests.conftest import make_intraday


def test_sma_matches_manual(flat_df):
    s = ind.sma(flat_df, 5)
    manual = flat_df["close"].iloc[-5:].mean()
    assert s.iloc[-1] == pytest.approx(manual)


def test_rsi_bounds_and_direction(uptrend_df, downtrend_df):
    up = ind.rsi(uptrend_df).dropna()
    down = ind.rsi(downtrend_df).dropna()
    assert ((up >= 0) & (up <= 100)).all()
    assert up.iloc[-1] > 50 > down.iloc[-1]


def test_macd_columns_and_hist(flat_df):
    m = ind.macd(flat_df)
    assert set(m.columns) == {"macd", "signal", "hist"}
    pd.testing.assert_series_equal(m["hist"], m["macd"] - m["signal"], check_names=False)


def test_atr_positive(flat_df):
    assert (ind.atr(flat_df).dropna() > 0).all()


def test_vwap_resets_daily(flat_df):
    vw = ind.vwap(flat_df)
    first_bar_of_day2 = flat_df[flat_df.index.normalize() == flat_df.index.normalize().unique()[1]].index[0]
    tp = (flat_df.loc[first_bar_of_day2, ["high", "low", "close"]]).mean()
    assert vw.loc[first_bar_of_day2] == pytest.approx(tp)


def test_bollinger_ordering(flat_df):
    bb = ind.bollinger_bands(flat_df).dropna()
    assert (bb["bb_upper"] >= bb["bb_mid"]).all()
    assert (bb["bb_mid"] >= bb["bb_lower"]).all()


def test_supertrend_direction_flips_in_trends(uptrend_df, downtrend_df):
    st_up = ind.supertrend(uptrend_df.tail(150))
    st_down = ind.supertrend(downtrend_df.tail(150))
    assert st_up["direction"].iloc[-1] == 1
    assert st_down["direction"].iloc[-1] == -1


def test_pivot_points_relationships():
    p = ind.pivot_points(110, 90, 100)
    assert p["s2"] < p["s1"] < p["pivot"] < p["r1"] < p["r2"]


def test_opening_range_uses_first_15_minutes():
    df = make_intraday(days=2)
    hi, lo = ind.opening_range(df, minutes=15)
    last_day = df.index[-1].normalize()
    session = df[(df.index >= last_day + pd.Timedelta(hours=9, minutes=15))
                 & (df.index < last_day + pd.Timedelta(hours=9, minutes=30))]
    assert hi == pytest.approx(session["high"].max())
    assert lo == pytest.approx(session["low"].min())


def test_support_resistance_returns_levels(flat_df):
    levels = ind.support_resistance(flat_df)
    assert levels["support"] and levels["resistance"]


def test_feature_snapshot_keys(flat_df):
    snap = ind.compute_feature_snapshot(flat_df)
    for key in ("close", "rsi14", "vwap", "atr14", "adx", "rel_volume"):
        assert key in snap and np.isfinite(snap[key])


def test_validation_rejects_bad_frame():
    with pytest.raises(ValueError):
        ind.vwap(pd.DataFrame({"close": [1, 2, 3]}))
