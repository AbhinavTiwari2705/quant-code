"""Signal engine integration tests with a fake provider (no network)."""
from typing import Optional

import pandas as pd
import pytest

from app.domain.models import Instrument, RiskParameters
from app.infrastructure.data.base import MarketDataProvider
from app.services.risk_engine import RiskEngine
from app.services.signal_engine import SignalEngine
from tests.conftest import make_intraday


class FakeProvider(MarketDataProvider):
    name = "fake"

    def __init__(self, df: pd.DataFrame):
        self.df = df

    def intraday(self, instrument, interval="5m", lookback_days=5):
        return self.df

    def daily(self, instrument, lookback_days=400):
        return self.df

    def quote(self, instrument):
        return {"last_price": float(self.df["close"].iloc[-1])}


@pytest.fixture
def engine_factory():
    def make(df):
        provider = FakeProvider(df)
        return SignalEngine(provider, RiskEngine(RiskParameters(capital=500_000)))
    return make


def test_signals_are_fully_specified(engine_factory):
    found = 0
    for seed in range(15):
        df = make_intraday(days=8, trend=0.002, vol=0.0015, seed=seed)
        engine = engine_factory(df)
        for sig in engine.evaluate_instrument(Instrument("TEST"), df):
            found += 1
            d = sig.to_dict()
            assert d["quantity"] and d["quantity"] > 0
            assert d["capital_allocation"] > 0
            assert d["risk_reward"] >= 1.2
            assert 55 <= d["confidence"] <= 100
            assert d["reasons"]
            assert d["expected_exit_time"]
            assert d["estimated_loss"] > 0 and d["estimated_profit"] > 0
    assert found > 0, "expected at least one signal across trending seeds"


def test_short_history_returns_no_signals(engine_factory):
    df = make_intraday(days=1).head(10)
    engine = engine_factory(df)
    assert engine.evaluate_instrument(Instrument("TEST"), df) == []


def test_risk_engine_blocks_after_max_trades(engine_factory):
    df = make_intraday(days=8, trend=0.002, vol=0.0015, seed=3)
    provider = FakeProvider(df)
    risk = RiskEngine(RiskParameters(capital=500_000, max_trades_per_day=0))
    engine = SignalEngine(provider, risk)
    assert engine.evaluate_instrument(Instrument("TEST"), df) == []
