"""Scanner portfolio-Kelly-cap tests — rescaling across concurrent signals."""
from __future__ import annotations

import pandas as pd
import pytest

from app.domain.models import Instrument, RiskParameters, Side, Signal
from app.infrastructure.data.base import MarketDataProvider
from app.services.kelly import KellyEstimate
from app.services.risk_engine import RiskEngine
from app.services.scanner import Scanner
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


def make_signal(symbol="AAA", strategy="test", entry=1000.0, quantity=100):
    sig = Signal(
        instrument=Instrument(symbol), side=Side.BUY, entry=entry, stop_loss=entry - 10,
        target1=entry + 15, target2=entry + 25, target3=None, strategy=strategy,
        confidence=80, probability=0.6,
    )
    risk = RiskEngine(RiskParameters(capital=100_000, max_position_pct=100))
    sig.position = risk.size_position(sig)
    sig.position.quantity = quantity
    sig.position.capital_allocated = round(quantity * entry, 2)
    return sig


def make_scanner_with_cache(cap_pct, cache):
    df = make_intraday(days=8, trend=0.0, seed=1)
    provider = FakeProvider(df)
    risk = RiskEngine(RiskParameters(capital=100_000, max_position_pct=100,
                                     sizing_mode="kelly", portfolio_kelly_cap_pct=cap_pct))
    engine = SignalEngine(provider, risk, kelly_cache=cache)
    return Scanner(provider, engine, universe=["AAA"])


def test_apply_portfolio_cap_noop_without_cap_configured():
    scanner = make_scanner_with_cache(cap_pct=None, cache={})
    signals = [make_signal(quantity=100)]
    scanner._apply_portfolio_cap(signals)
    assert signals[0].position.quantity == 100


def test_apply_portfolio_cap_noop_without_kelly_estimates():
    scanner = make_scanner_with_cache(cap_pct=5.0, cache={})
    signals = [make_signal(quantity=100)]
    scanner._apply_portfolio_cap(signals)
    assert signals[0].position.quantity == 100


def test_apply_portfolio_cap_rescales_when_over_cap():
    big_estimate = KellyEstimate(f_full=1.0, f_half=0.5, f_quarter=0.25, mean_return_pct=10.0,
                                 std_return_pct=5.0, sample_size=40, reliable=True, reason="ok")
    cache = {f"AAA:test": big_estimate}
    scanner = make_scanner_with_cache(cap_pct=5.0, cache=cache)
    signals = [make_signal(symbol="AAA", quantity=500)]
    scanner._apply_portfolio_cap(signals)
    assert signals[0].position.quantity < 500
