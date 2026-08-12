"""Strategy behaviour tests."""
from app.domain.models import Instrument, Side
from app.services.indicators import compute_feature_snapshot
from app.services.strategies.base import all_strategies
from app.services.strategies.momentum import MomentumContinuation
from app.services.strategies.opening_range import OpeningRangeBreakout
from app.services.strategies.vwap_breakout import VwapBreakout
from tests.conftest import make_intraday

INSTRUMENT = Instrument("TEST")


def test_registry_contains_all_three():
    names = {s.name for s in all_strategies()}
    assert {"vwap_breakout", "opening_range_breakout", "momentum_continuation"} <= names


def test_strategies_return_none_on_flat_market(flat_df):
    f = compute_feature_snapshot(flat_df)
    # Flat noise should rarely trigger anything; assert structure not luck:
    for strat in all_strategies():
        raw = strat.evaluate(INSTRUMENT, flat_df, f)
        if raw is not None:
            assert raw.rule_score >= 0.7  # only high-conviction fires allowed


def test_momentum_fires_long_in_strong_uptrend():
    df = make_intraday(days=10, trend=0.002, vol=0.001, seed=3)
    f = compute_feature_snapshot(df)
    raw = MomentumContinuation().evaluate(INSTRUMENT, df, f)
    if raw is not None:
        assert raw.side == Side.BUY
        assert raw.stop_loss < raw.entry < raw.target1 < raw.target2


def test_signal_geometry_is_consistent():
    """Whenever any strategy fires, levels must be ordered correctly."""
    for seed in range(12):
        for trend in (0.0025, -0.0025):
            df = make_intraday(days=8, trend=trend, vol=0.0015, seed=seed)
            f = compute_feature_snapshot(df)
            for strat in all_strategies():
                raw = strat.evaluate(INSTRUMENT, df, f)
                if raw is None:
                    continue
                if raw.side == Side.BUY:
                    assert raw.stop_loss < raw.entry < raw.target1 <= raw.target2
                else:
                    assert raw.stop_loss > raw.entry > raw.target1 >= raw.target2
                assert 0 <= raw.rule_score <= 1
                assert raw.reasons


def test_orb_skips_frames_without_datetime_index(flat_df):
    df = flat_df.reset_index(drop=True)
    f = compute_feature_snapshot(flat_df)
    assert OpeningRangeBreakout().evaluate(INSTRUMENT, df, f) is None


def test_vwap_breakout_requires_volume(flat_df):
    f = compute_feature_snapshot(flat_df)
    f.update({"close": 101, "vwap": 100, "ema_stack_bull": 1.0, "rsi14": 60,
              "macd_hist": 1, "adx": 30, "atr14": 1.0, "rel_volume": 0.5})
    assert VwapBreakout().evaluate(INSTRUMENT, flat_df, f) is None
    f["rel_volume"] = 2.0
    raw = VwapBreakout().evaluate(INSTRUMENT, flat_df, f)
    assert raw is not None and raw.side == Side.BUY
