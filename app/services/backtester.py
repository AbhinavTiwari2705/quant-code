"""Event-driven intraday backtester.

Walks bar-by-bar through historical intraday data, asks the strategy
for a signal on each bar (using only data up to that bar — no
lookahead), simulates fills with slippage/costs from the risk engine,
and enforces intraday square-off. Produces the full metrics suite.

Fill model (conservative):
  * entry at next bar open (you can't trade the close you just observed)
  * stop checked against bar low/high BEFORE target (worst case first)
  * gap through stop fills at the open, not the stop price
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, time as dtime

import numpy as np
import pandas as pd

from app.domain.models import Instrument, RiskParameters, Side, Trade
from app.services.indicators import compute_feature_snapshot
from app.services.risk_engine import RiskEngine
from app.services.strategies.base import Strategy

logger = logging.getLogger(__name__)

SQUARE_OFF = dtime(15, 15)
MIN_WARMUP_BARS = 30


@dataclass
class BacktestReport:
    trades: list[Trade] = field(default_factory=list)
    equity_curve: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    metrics: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"metrics": self.metrics, "num_trades": len(self.trades)}


class Backtester:
    def __init__(self, strategy: Strategy, risk_params: RiskParameters | None = None):
        self.strategy = strategy
        self.risk_params = risk_params or RiskParameters()

    # ------------------------------------------------------------------

    def run(self, instrument: Instrument, df: pd.DataFrame) -> BacktestReport:
        if not isinstance(df.index, pd.DatetimeIndex):
            raise ValueError("backtester requires a DatetimeIndex")
        risk = RiskEngine(self.risk_params)
        trades: list[Trade] = []
        equity = [self.risk_params.capital]
        timestamps = [df.index[0]]
        open_trade: Trade | None = None
        pending = None  # signal generated on previous bar, fills at this open
        current_day = None

        for i in range(MIN_WARMUP_BARS, len(df)):
            bar_time = df.index[i]
            bar = df.iloc[i]

            if current_day != bar_time.date():
                current_day = bar_time.date()
                risk.state.trades_taken = 0  # daily counters reset

            # ---- manage open position -------------------------------
            if open_trade is not None:
                exit_price, reason = self._check_exit(open_trade, bar, bar_time)
                if exit_price is not None:
                    self._close(open_trade, exit_price, bar_time, reason, risk)
                    trades.append(open_trade)
                    equity.append(equity[-1] + open_trade.pnl)
                    timestamps.append(bar_time)
                    open_trade = None

            # ---- fill pending entry at this bar's open ---------------
            if pending is not None and open_trade is None:
                raw, plan = pending
                fill = float(bar["open"])
                open_trade = Trade(
                    instrument=instrument, side=raw.side, entry_time=bar_time,
                    entry_price=fill, quantity=plan.quantity,
                    stop_loss=raw.stop_loss, target=raw.target1,
                    strategy=raw.strategy,
                )
                risk.register_entry(plan)
            pending = None

            # ---- generate new signal from data up to and incl. bar i --
            if open_trade is None and bar_time.time() < dtime(15, 0):
                window = df.iloc[: i + 1]
                try:
                    features = compute_feature_snapshot(window)
                    raw = self.strategy.evaluate(instrument, window, features)
                except Exception as exc:  # noqa: BLE001
                    logger.debug("strategy error at %s: %s", bar_time, exc)
                    raw = None
                if raw is not None:
                    from app.domain.models import Signal  # sizing needs a Signal shell
                    shell = Signal(
                        instrument=instrument, side=raw.side, entry=raw.entry,
                        stop_loss=raw.stop_loss, target1=raw.target1,
                        target2=raw.target2, target3=raw.target3,
                        strategy=raw.strategy, confidence=100 * raw.rule_score,
                        probability=raw.rule_score,
                    )
                    if shell.risk_reward >= 1.2:
                        plan = risk.size_position(shell)
                        ok, _ = risk.can_take_trade(plan)
                        if ok:
                            pending = (raw, plan)

        # close anything still open at the last bar
        if open_trade is not None:
            last = df.iloc[-1]
            self._close(open_trade, float(last["close"]), df.index[-1], "end_of_data", risk)
            trades.append(open_trade)
            equity.append(equity[-1] + open_trade.pnl)
            timestamps.append(df.index[-1])

        curve = pd.Series(equity, index=pd.DatetimeIndex(timestamps))
        return BacktestReport(trades=trades, equity_curve=curve,
                              metrics=compute_metrics(trades, curve, self.risk_params.capital))

    # ------------------------------------------------------------------

    def _check_exit(self, trade: Trade, bar: pd.Series,
                    bar_time: datetime) -> tuple[float | None, str]:
        high, low, open_ = float(bar["high"]), float(bar["low"]), float(bar["open"])
        if trade.side == Side.BUY:
            if open_ <= trade.stop_loss:
                return open_, "gap_stop"
            if low <= trade.stop_loss:
                return trade.stop_loss, "stop_loss"
            if high >= trade.target:
                return trade.target, "target"
        else:
            if open_ >= trade.stop_loss:
                return open_, "gap_stop"
            if high >= trade.stop_loss:
                return trade.stop_loss, "stop_loss"
            if low <= trade.target:
                return trade.target, "target"
        if bar_time.time() >= SQUARE_OFF:
            return float(bar["close"]), "square_off"
        return None, ""

    def _close(self, trade: Trade, price: float, when: datetime,
               reason: str, risk: RiskEngine) -> None:
        trade.exit_price = price
        trade.exit_time = when
        trade.exit_reason = reason
        trade.costs = risk.round_trip_costs(trade.entry_price, price, trade.quantity)


# ---------------------------------------------------------------------- metrics

def compute_metrics(trades: list[Trade], equity: pd.Series, capital: float) -> dict:
    if not trades:
        return {"num_trades": 0}
    pnls = np.array([t.pnl for t in trades])
    wins, losses = pnls[pnls > 0], pnls[pnls <= 0]
    gross_profit, gross_loss = wins.sum(), abs(losses.sum())

    returns = equity.pct_change().dropna()
    ann = np.sqrt(252 * 75)  # 75 five-minute bars per NSE session
    sharpe = float(returns.mean() / returns.std() * ann) if len(returns) > 1 and returns.std() > 0 else 0.0
    downside = returns[returns < 0]
    sortino = float(returns.mean() / downside.std() * ann) if len(downside) > 1 and downside.std() > 0 else 0.0

    running_max = equity.cummax()
    drawdown = (equity - running_max) / running_max
    holding = [
        (t.exit_time - t.entry_time).total_seconds() / 60
        for t in trades if t.exit_time
    ]

    y_true = [1 if t.pnl > 0 else 0 for t in trades]
    precision = float(len(wins) / len(pnls)) if len(pnls) else 0.0

    return {
        "num_trades": len(trades),
        "win_rate": round(len(wins) / len(pnls), 4),
        "profit_factor": round(float(gross_profit / gross_loss), 3) if gross_loss > 0 else float("inf"),
        "total_pnl": round(float(pnls.sum()), 2),
        "return_pct": round(float(pnls.sum()) / capital * 100, 2),
        "sharpe_ratio": round(sharpe, 3),
        "sortino_ratio": round(sortino, 3),
        "max_drawdown_pct": round(float(drawdown.min()) * 100, 2),
        "avg_profit": round(float(wins.mean()), 2) if len(wins) else 0.0,
        "avg_loss": round(float(losses.mean()), 2) if len(losses) else 0.0,
        "avg_holding_minutes": round(float(np.mean(holding)), 1) if holding else 0.0,
        "expectancy": round(float(pnls.mean()), 2),
        "precision_win": round(precision, 4),
        "exit_reasons": pd.Series([t.exit_reason for t in trades]).value_counts().to_dict(),
        "wins_by_year_true": int(sum(y_true)),
    }


def quick_backtest(provider, instrument: Instrument, strategy: Strategy,
                   lookback_days: int = 30, capital: float = 100_000.0) -> dict:
    """Historical win-rate/expectancy for one (symbol, strategy) pair, run
    on demand (e.g. to attach to a live signal before sending it out).
    Cheap relative to a full universe backtest — one symbol, one strategy —
    but still a real data fetch, so callers on a hot path should cache."""
    try:
        df = provider.intraday(instrument, interval="5m", lookback_days=lookback_days)
    except Exception as exc:  # noqa: BLE001 — a bad quote shouldn't block sending the signal
        logger.warning("quick_backtest data fetch failed for %s: %s", instrument.symbol, exc)
        return {"num_trades": 0, "lookback_days": lookback_days}
    report = Backtester(strategy, RiskParameters(capital=capital)).run(instrument, df)
    return {**report.metrics, "lookback_days": lookback_days}
