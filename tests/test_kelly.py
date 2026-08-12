"""Kelly-criterion sizing tests — formula correctness, reliability guards, portfolio cap."""
from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pytest

from app.domain.models import Instrument, Side, Signal, Trade
from app.services.kelly import MIN_TRADES, estimate_kelly, portfolio_scale_factor


def make_trade(pnl: float, entry_price: float = 1000.0, quantity: int = 10) -> Trade:
    now = datetime(2026, 6, 1, 10, 0)
    trade = Trade(
        instrument=Instrument("TEST"), side=Side.BUY, entry_time=now,
        entry_price=entry_price, quantity=quantity, stop_loss=entry_price - 10,
        target=entry_price + 20, strategy="test",
    )
    # Reverse-engineer an exit_price that yields the desired net pnl, with
    # zero costs, so we control the exact pnl value used in the test.
    trade.exit_time = now + timedelta(minutes=30)
    trade.exit_price = entry_price + pnl / quantity
    trade.costs = 0.0
    return trade


def make_signal(entry=1000.0, stop=990.0, t1=1015.0, t2=1025.0, side=Side.BUY):
    return Signal(
        instrument=Instrument("TEST"), side=side, entry=entry, stop_loss=stop,
        target1=t1, target2=t2, target3=None, strategy="test",
        confidence=80, probability=0.6,
    )


def test_kelly_matches_manual_formula():
    rng = np.random.default_rng(1)
    pnls = rng.normal(50, 200, MIN_TRADES + 20)
    trades = [make_trade(p) for p in pnls]
    est = estimate_kelly(trades)

    returns = np.array([t.pnl / (t.entry_price * t.quantity) for t in trades])
    expected_f_full = returns.mean() / returns.var(ddof=1)

    assert est.f_full == pytest.approx(expected_f_full)
    assert est.sample_size == len(trades)


def test_half_kelly_is_half():
    rng = np.random.default_rng(2)
    pnls = rng.normal(80, 150, MIN_TRADES + 10)
    trades = [make_trade(p) for p in pnls]
    est = estimate_kelly(trades)
    assert est.f_half == pytest.approx(est.f_full / 2)


def test_insufficient_sample_marked_unreliable():
    trades = [make_trade(50.0) for _ in range(MIN_TRADES - 5)]
    est = estimate_kelly(trades)
    assert est.reliable is False
    assert "insufficient sample" in est.reason


def test_negative_edge_marked_unreliable():
    rng = np.random.default_rng(3)
    pnls = rng.normal(-50, 100, MIN_TRADES + 50)
    trades = [make_trade(p) for p in pnls]
    est = estimate_kelly(trades)
    assert est.reliable is False
    assert est.f_full <= 0
    assert "negative" in est.reason or "edge" in est.reason


def test_zero_variance_handled():
    trades = [make_trade(50.0) for _ in range(MIN_TRADES + 5)]  # identical pnl every trade
    est = estimate_kelly(trades)
    assert est.reliable is False
    assert "variance" in est.reason


def test_open_trades_excluded_from_sample():
    rng = np.random.default_rng(4)
    closed = [make_trade(p) for p in rng.normal(60, 100, MIN_TRADES)]
    open_trade = Trade(
        instrument=Instrument("TEST"), side=Side.BUY, entry_time=datetime(2026, 6, 1),
        entry_price=1000, quantity=5, stop_loss=990, target=1020, strategy="test",
    )
    est = estimate_kelly(closed + [open_trade])
    assert est.sample_size == MIN_TRADES


def test_portfolio_scale_factor_noop_when_under_cap():
    from app.services.kelly import KellyEstimate
    small_est = KellyEstimate(f_full=0.04, f_half=0.02, f_quarter=0.01, mean_return_pct=1.0,
                              std_return_pct=5.0, sample_size=MIN_TRADES, reliable=True, reason="ok")
    signals = [(make_signal(), small_est)]
    factor = portfolio_scale_factor(signals, capital=100_000, cap_pct=50.0)
    assert factor == 1.0


def test_portfolio_scale_factor_reduces_when_over_cap():
    rng = np.random.default_rng(6)
    trades = [make_trade(p, entry_price=1000, quantity=50) for p in rng.normal(200, 100, MIN_TRADES)]
    est = estimate_kelly(trades)
    assert est.reliable and est.f_half > 0
    signals = [(make_signal(), est) for _ in range(10)]  # many concurrent signals, same big estimate
    factor = portfolio_scale_factor(signals, capital=100_000, cap_pct=5.0)
    assert 0 < factor < 1.0
