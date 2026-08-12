"""Risk engine.

Position sizing follows the fixed-fractional model by default: risk a
fixed % of capital per trade, quantity = risk_amount / risk_per_share,
capped by a maximum position size. All costs (brokerage, taxes,
slippage) are modelled so estimated P&L is net, not gross.

When `RiskParameters.sizing_mode == "kelly"` and a reliable
`KellyEstimate` is supplied, risk_amount is instead derived from the
strategy's own historical edge (quarter-Kelly), hard-capped at a multiple
of the user's stated risk_per_trade_pct so an overfit/lucky backtest
sample can't produce a dangerously large bet. Computing the estimate
itself (which needs a backtest over historical trades) is the caller's
job (SignalEngine/Scanner) — this class stays I/O-free.

Whatever risk_amount the above produces is then run through
_protective_multiplier(), which only ever shrinks it further:

  * loss-streak throttle — each consecutive same-day loss multiplies risk
    by loss_streak_shrink_factor (compounding), floored at
    loss_streak_min_multiplier, and resets to full size on the next win.
    This targets the case where win rate is fine but a losing streak at
    full size erodes P&L faster than wins rebuild it.
  * drawdown scaling — as today's realized_pnl approaches
    -max_daily_loss_pct, risk is linearly scaled down toward
    drawdown_scaling_min_multiplier, rather than staying full-size right
    up until the hard daily-loss cutoff in can_take_trade().

Both are on by default and independent of sizing_mode (apply on top of
fixed-fractional or Kelly sizing alike).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Optional

from app.domain.models import PositionPlan, RiskParameters, Side, Signal
from app.services.kelly import KellyEstimate

KELLY_MAX_MULTIPLE = 3.0  # cap Kelly-implied risk at N x the user's stated risk_per_trade_pct


@dataclass
class DailyRiskState:
    """Tracks intraday exposure so limits can be enforced across signals."""
    trading_day: date = field(default_factory=date.today)
    trades_taken: int = 0
    realized_pnl: float = 0.0
    open_exposure: float = 0.0
    consecutive_losses: int = 0


class RiskEngine:
    def __init__(self, params: RiskParameters):
        params.validate()
        self.params = params
        self.state = DailyRiskState()

    # ------------------------------------------------------------ costs

    def round_trip_costs(self, entry: float, exit_price: float, quantity: int) -> float:
        p = self.params
        turnover = (entry + exit_price) * quantity
        # Groww-style intraday brokerage: min(0.1% of order value, flat cap) per leg.
        entry_value, exit_value = entry * quantity, exit_price * quantity
        brokerage = (
            min(entry_value * p.brokerage_pct_per_order / 100, p.brokerage_per_order)
            + min(exit_value * p.brokerage_pct_per_order / 100, p.brokerage_per_order)
        )
        taxes = turnover * p.taxes_pct / 100
        slippage = turnover * p.slippage_pct / 100
        return round(brokerage + taxes + slippage, 2)

    # ----------------------------------------------------------- sizing

    def size_position(self, signal: Signal,
                      kelly_estimate: Optional[KellyEstimate] = None) -> PositionPlan:
        p = self.params
        risk_per_share = signal.risk_per_share
        if risk_per_share <= 0:
            raise ValueError("stop loss must differ from entry")

        risk_amount = p.capital * p.risk_per_trade_pct / 100
        if p.sizing_mode == "kelly" and kelly_estimate is not None and kelly_estimate.reliable:
            max_risk_pct = p.risk_per_trade_pct * KELLY_MAX_MULTIPLE
            kelly_risk_pct = max(kelly_estimate.f_quarter, 0.0) * 100
            risk_amount = p.capital * min(kelly_risk_pct, max_risk_pct) / 100

        risk_amount *= self._protective_multiplier()
        qty_by_risk = int(risk_amount // risk_per_share)

        max_capital = p.capital * p.max_position_pct / 100
        qty_by_capital = int(max_capital // signal.entry)

        quantity = max(0, min(qty_by_risk, qty_by_capital))
        capital_allocated = round(quantity * signal.entry, 2)

        costs_sl = self.round_trip_costs(signal.entry, signal.stop_loss, quantity)
        costs_t1 = self.round_trip_costs(signal.entry, signal.target1, quantity)
        costs_t2 = self.round_trip_costs(signal.entry, signal.target2, quantity)

        direction = 1 if signal.side == Side.BUY else -1
        gross_loss = abs(signal.entry - signal.stop_loss) * quantity
        gross_t1 = direction * (signal.target1 - signal.entry) * quantity
        gross_t2 = direction * (signal.target2 - signal.entry) * quantity

        return PositionPlan(
            quantity=quantity,
            capital_allocated=capital_allocated,
            risk_amount=round(gross_loss, 2),
            estimated_loss=round(gross_loss + costs_sl, 2),
            estimated_profit_t1=round(gross_t1 - costs_t1, 2),
            estimated_profit_t2=round(gross_t2 - costs_t2, 2),
            round_trip_costs=costs_t1,
        )

    def _protective_multiplier(self) -> float:
        """Combined size-down factor from the loss-streak throttle and
        drawdown scaling. Both start at 1.0 (no-op) and only ever shrink
        risk_amount — they never scale it up above the caller's base size.
        """
        p, s = self.params, self.state
        multiplier = 1.0

        if p.loss_streak_throttle_enabled and s.consecutive_losses > 0:
            streak_mult = p.loss_streak_shrink_factor ** s.consecutive_losses
            multiplier *= max(streak_mult, p.loss_streak_min_multiplier)

        if p.drawdown_scaling_enabled and s.realized_pnl < 0:
            max_daily_loss = p.capital * p.max_daily_loss_pct / 100
            if max_daily_loss > 0:
                drawdown_frac = min(-s.realized_pnl / max_daily_loss, 1.0)
                # Linear interpolation from 1.0 (no drawdown) down to the
                # configured floor as realized_pnl approaches the daily limit.
                drawdown_mult = 1.0 - drawdown_frac * (1.0 - p.drawdown_scaling_min_multiplier)
                multiplier *= drawdown_mult

        return multiplier

    # ----------------------------------------------------------- limits

    def can_take_trade(self, plan: PositionPlan) -> tuple[bool, str]:
        p, s = self.params, self.state
        if s.trades_taken >= p.max_trades_per_day:
            return False, "max trades per day reached"
        max_daily_loss = p.capital * p.max_daily_loss_pct / 100
        if s.realized_pnl <= -max_daily_loss:
            return False, "daily loss limit hit"
        if s.realized_pnl - plan.estimated_loss <= -max_daily_loss:
            return False, "trade risk would breach daily loss limit"
        if s.open_exposure + plan.capital_allocated > p.capital:
            return False, "insufficient free capital"
        if plan.quantity < 1:
            return False, "position size rounds to zero"
        return True, "ok"

    def register_entry(self, plan: PositionPlan) -> None:
        self.state.trades_taken += 1
        self.state.open_exposure += plan.capital_allocated

    def register_exit(self, plan: PositionPlan, pnl: float) -> None:
        self.state.realized_pnl += pnl
        self.state.open_exposure = max(0.0, self.state.open_exposure - plan.capital_allocated)
        if pnl < 0:
            self.state.consecutive_losses += 1
        elif pnl > 0:
            self.state.consecutive_losses = 0
