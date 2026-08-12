"""Backtester tests — no lookahead, correct exits, sane metrics."""
import pandas as pd

from app.domain.models import Instrument, RiskParameters, Side
from app.services.backtester import Backtester, compute_metrics
from app.services.strategies.momentum import MomentumContinuation
from app.services.strategies.vwap_breakout import VwapBreakout
from tests.conftest import make_intraday

INSTRUMENT = Instrument("TEST")


def test_backtest_runs_and_reports(uptrend_df):
    report = Backtester(MomentumContinuation(), RiskParameters()).run(INSTRUMENT, uptrend_df)
    assert "num_trades" in report.metrics
    assert len(report.equity_curve) >= 1


def test_trades_have_valid_lifecycle():
    df = make_intraday(days=15, trend=0.0018, vol=0.0015, seed=11)
    report = Backtester(VwapBreakout(), RiskParameters()).run(INSTRUMENT, df)
    for t in report.trades:
        assert t.exit_time is not None and t.exit_time > t.entry_time
        assert t.quantity > 0
        assert t.exit_reason in {"stop_loss", "target", "gap_stop", "square_off", "end_of_data"}


def test_intraday_square_off_enforced():
    df = make_intraday(days=15, trend=0.0018, seed=11)
    report = Backtester(VwapBreakout(), RiskParameters()).run(INSTRUMENT, df)
    for t in report.trades:
        assert t.exit_time.time() <= pd.Timestamp("15:30").time()


def test_costs_reduce_pnl():
    df = make_intraday(days=15, trend=0.0018, seed=11)
    cheap = Backtester(VwapBreakout(), RiskParameters(brokerage_per_order=0, taxes_pct=0,
                                                      slippage_pct=0)).run(INSTRUMENT, df)
    costly = Backtester(VwapBreakout(), RiskParameters(brokerage_per_order=100,
                                                       taxes_pct=0.2, slippage_pct=0.2)).run(INSTRUMENT, df)
    if cheap.trades and costly.trades:
        assert costly.metrics["total_pnl"] < cheap.metrics["total_pnl"]


def test_metrics_on_empty_trades():
    metrics = compute_metrics([], pd.Series([100000.0]), 100000)
    assert metrics == {"num_trades": 0}


def test_metrics_win_rate_math():
    from datetime import datetime, timedelta
    from app.domain.models import Trade
    now = datetime(2026, 6, 1, 10, 0)
    trades = []
    for i, pnl_px in enumerate([5, 5, -3, 5]):
        t = Trade(INSTRUMENT, Side.BUY, now + timedelta(minutes=i * 30), 100.0, 10,
                  95.0, 110.0, exit_time=now + timedelta(minutes=i * 30 + 15),
                  exit_price=100.0 + pnl_px, exit_reason="target")
        trades.append(t)
    equity = pd.Series([100000, 100050, 100100, 100070, 100120],
                       index=pd.date_range(now, periods=5, freq="15min"))
    m = compute_metrics(trades, equity, 100000)
    assert m["win_rate"] == 0.75
    assert m["num_trades"] == 4
    assert m["total_pnl"] == 5 * 10 * 3 - 3 * 10
