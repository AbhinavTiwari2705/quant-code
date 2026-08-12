"""Paper trading — tracks live signals to resolution without real money.

Persisted to Postgres (TradeRow) rather than kept in-process, so the
book survives restarts and both the api and worker containers see the
same open/closed trades. Every fresh signal opens a row at its computed
entry/stop/target; check_exits() polls the current quote for each open
row and closes it the same way the backtester would (stop checked
before target, square off by 15:15 IST). Metrics reuse
backtester.compute_metrics so win-rate/profit-factor/Sharpe math has one
source of truth, not a second copy that can drift from backtest numbers.
"""
from __future__ import annotations

import logging
import threading
from datetime import date, datetime, time as dtime
from typing import Optional

import pandas as pd

from app.domain.models import Instrument, Side, Signal, Trade
from app.infrastructure.data.base import MarketDataProvider
from app.infrastructure.db.models import TradeRow
from app.infrastructure.db.session import get_session
from app.services.backtester import compute_metrics
from app.services.risk_engine import DailyRiskState, RiskEngine

logger = logging.getLogger(__name__)

SQUARE_OFF = dtime(15, 15)


def _row_to_trade(row: TradeRow) -> Trade:
    return Trade(
        instrument=Instrument(symbol=row.symbol), side=Side(row.side),
        entry_time=row.entry_time, entry_price=row.entry_price,
        quantity=row.quantity, stop_loss=row.stop_loss, target=row.target,
        exit_time=row.exit_time, exit_price=row.exit_price,
        exit_reason=row.exit_reason or "", costs=row.costs or 0.0, strategy=row.strategy,
    )


class PaperTradingBook:
    def __init__(self, provider: MarketDataProvider, risk_engine: RiskEngine):
        self.provider = provider
        self.risk = risk_engine
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ risk state

    def _sync_risk_state(self) -> None:
        """Rebuild today's trade-count/exposure/pnl from the DB. Called
        before every mutation, not just once — the api and worker
        containers each hold their own RiskEngine instance, so this is
        what keeps daily limits consistent across processes."""
        today = date.today()
        start_of_day = datetime.combine(today, dtime.min)
        with get_session() as session:
            rows = session.query(TradeRow).filter(
                TradeRow.is_paper.is_(True), TradeRow.entry_time >= start_of_day).all()
        trades_taken = len(rows)
        realized_pnl = sum(r.pnl for r in rows if r.exit_price is not None)
        open_exposure = sum(r.entry_price * r.quantity for r in rows if r.exit_price is None)
        self.risk.state = DailyRiskState(trading_day=today, trades_taken=trades_taken,
                                         realized_pnl=realized_pnl, open_exposure=open_exposure)

    # ------------------------------------------------------------------ reads

    @property
    def open_trades(self) -> list[Trade]:
        with get_session() as session:
            rows = session.query(TradeRow).filter(
                TradeRow.is_paper.is_(True), TradeRow.exit_price.is_(None)
            ).order_by(TradeRow.entry_time).all()
        return [_row_to_trade(r) for r in rows]

    @property
    def closed_trades(self) -> list[Trade]:
        with get_session() as session:
            rows = session.query(TradeRow).filter(
                TradeRow.is_paper.is_(True), TradeRow.exit_price.isnot(None)
            ).order_by(TradeRow.exit_time).all()
        return [_row_to_trade(r) for r in rows]

    # ------------------------------------------------------------------ open

    def open_from_signal(self, signal: Signal) -> Optional[Trade]:
        if signal.position is None or signal.position.quantity < 1:
            return None
        with self._lock:
            self._sync_risk_state()
            with get_session() as session:
                existing = session.query(TradeRow).filter(
                    TradeRow.is_paper.is_(True),
                    TradeRow.symbol == signal.instrument.symbol,
                    TradeRow.exit_price.is_(None),
                ).first()
                if existing is not None:
                    # One open position per symbol at a time, regardless of
                    # which strategy proposed it — otherwise two strategies
                    # agreeing on the same stock doubles exposure and costs
                    # on what is really one idea.
                    return None
                ok, reason = self.risk.can_take_trade(signal.position)
                if not ok:
                    logger.info("Paper trade skipped for %s (%s): %s",
                               signal.instrument.symbol, signal.strategy, reason)
                    return None
                row = TradeRow(
                    symbol=signal.instrument.symbol, side=signal.side.value,
                    quantity=signal.position.quantity, entry_price=signal.entry,
                    stop_loss=signal.stop_loss, target=signal.target1,
                    entry_time=datetime.now(), strategy=signal.strategy,
                    is_paper=True, exit_reason="",
                )
                session.add(row)
                session.commit()
                session.refresh(row)
            self.risk.register_entry(signal.position)
            return _row_to_trade(row)

    # ------------------------------------------------------------------ close

    def _current_price(self, instrument: Instrument) -> Optional[float]:
        try:
            return float(self.provider.quote(instrument)["last_price"])
        except Exception as exc:  # noqa: BLE001 — one bad quote shouldn't wedge the book
            logger.warning("Quote failed for %s: %s", instrument.symbol, exc)
            return None

    @staticmethod
    def _check_hit(row: TradeRow, price: float) -> tuple[Optional[float], str]:
        if row.side == Side.BUY.value:
            if price <= row.stop_loss:
                return row.stop_loss, "stop_loss"
            if price >= row.target:
                return row.target, "target"
        else:
            if price >= row.stop_loss:
                return row.stop_loss, "stop_loss"
            if price <= row.target:
                return row.target, "target"
        return None, ""

    def check_exits(self) -> list[Trade]:
        """Call periodically (every scan cycle, or paper_check_exits /
        /paper/sync) to close positions that hit target/stop, or square
        off at 15:15 IST."""
        now = datetime.now()
        force_square_off = now.time() >= SQUARE_OFF
        closed_now: list[Trade] = []
        with self._lock:
            self._sync_risk_state()
            with get_session() as session:
                rows = session.query(TradeRow).filter(
                    TradeRow.is_paper.is_(True), TradeRow.exit_price.is_(None)).all()
                for row in rows:
                    price = self._current_price(Instrument(symbol=row.symbol))
                    if price is None:
                        continue
                    exit_price, reason = self._check_hit(row, price)
                    if exit_price is None and force_square_off:
                        exit_price, reason = price, "square_off"
                    if exit_price is None:
                        continue
                    row.exit_price = exit_price
                    row.exit_time = now
                    row.exit_reason = reason
                    row.costs = self.risk.round_trip_costs(row.entry_price, exit_price, row.quantity)
                    direction = 1 if row.side == Side.BUY.value else -1
                    row.pnl = direction * (exit_price - row.entry_price) * row.quantity - row.costs
                    session.add(row)
                    self.risk.state.realized_pnl += row.pnl
                    self.risk.state.open_exposure = max(
                        0.0, self.risk.state.open_exposure - row.entry_price * row.quantity)
                    closed_now.append(_row_to_trade(row))
                session.commit()
        return closed_now

    # ------------------------------------------------------------------ analysis

    def performance(self) -> dict:
        trades = self.closed_trades
        open_count = len(self.open_trades)
        if not trades:
            return {"num_trades": 0, "open_positions": open_count}
        capital = self.risk.params.capital
        cum = capital
        values, idx = [capital], [trades[0].entry_time]
        for t in trades:
            cum += t.pnl
            values.append(cum)
            idx.append(t.exit_time)
        equity = pd.Series(values, index=pd.DatetimeIndex(idx))
        metrics = compute_metrics(trades, equity, capital)
        metrics["open_positions"] = open_count
        return metrics

    def daily_performance(self, from_date: Optional[date] = None,
                          to_date: Optional[date] = None) -> list[dict]:
        """Per-day breakdown of closed trades, most recent day first: how
        much capital was allocated to each trade and what it resolved to
        (target/stop/square-off, pnl), plus a same-day summary. Optionally
        bounded to [from_date, to_date] inclusive."""
        trades = [t for t in self.closed_trades if t.exit_time is not None]
        if from_date is not None:
            trades = [t for t in trades if t.exit_time.date() >= from_date]
        if to_date is not None:
            trades = [t for t in trades if t.exit_time.date() <= to_date]
        by_day: dict[date, list[Trade]] = {}
        for t in trades:
            by_day.setdefault(t.exit_time.date(), []).append(t)

        capital = self.risk.params.capital
        days = []
        for day, day_trades in sorted(by_day.items(), reverse=True):
            day_trades = sorted(day_trades, key=lambda t: t.entry_time)
            pnls = [t.pnl for t in day_trades]
            wins = [p for p in pnls if p > 0]
            losses = [p for p in pnls if p <= 0]
            trade_rows = [{
                "symbol": t.instrument.symbol,
                "strategy": t.strategy,
                "side": t.side.value,
                "quantity": t.quantity,
                "capital_allocated": round(t.entry_price * t.quantity, 2),
                "entry_price": t.entry_price,
                "exit_price": t.exit_price,
                "exit_reason": t.exit_reason,
                "entry_time": t.entry_time.isoformat(),
                "exit_time": t.exit_time.isoformat(),
                "pnl": round(t.pnl, 2),
                "result": "win" if t.pnl > 0 else "loss",
            } for t in day_trades]
            days.append({
                "date": day.isoformat(),
                "num_trades": len(day_trades),
                "capital_allocated_total": round(sum(t.entry_price * t.quantity for t in day_trades), 2),
                "capital_base": capital,
                "wins": len(wins),
                "losses": len(losses),
                "win_rate": round(len(wins) / len(pnls), 4) if pnls else 0.0,
                "total_pnl": round(sum(pnls), 2),
                "return_pct_of_capital": round(sum(pnls) / capital * 100, 2) if capital else 0.0,
                "gross_profit": round(sum(wins), 2),
                "gross_loss": round(sum(losses), 2),
                "avg_pnl_per_trade": round(sum(pnls) / len(pnls), 2) if pnls else 0.0,
                "trades": trade_rows,
            })
        return days
