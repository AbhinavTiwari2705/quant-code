"""Domain models.

Pure Python — no framework imports. Everything in the domain layer is
framework-agnostic so the core logic can be tested and reused anywhere
(CLI, API, Celery worker, notebook).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional


class Side(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class SignalStatus(str, Enum):
    ACTIVE = "ACTIVE"
    TRIGGERED = "TRIGGERED"
    STOPPED_OUT = "STOPPED_OUT"
    TARGET_HIT = "TARGET_HIT"
    EXPIRED = "EXPIRED"


@dataclass(frozen=True)
class Instrument:
    symbol: str                      # e.g. "RELIANCE"
    exchange: str = "NSE"
    name: str = ""
    sector: str = ""
    industry: str = ""
    market_cap: Optional[float] = None

    @property
    def yahoo_symbol(self) -> str:
        suffix = ".NS" if self.exchange == "NSE" else ".BO"
        return f"{self.symbol}{suffix}"


@dataclass
class RiskParameters:
    """User-supplied risk configuration."""
    capital: float = 100_000.0
    risk_per_trade_pct: float = 1.0          # % of capital risked per trade
    max_position_pct: float = 25.0           # max % of capital in one position
    max_trades_per_day: int = 5
    max_daily_loss_pct: float = 3.0
    brokerage_per_order: float = 20.0        # cap, e.g. Groww intraday: min(0.1% of order value, this)
    brokerage_pct_per_order: float = 0.1     # Groww intraday equity: 0.1% of order value per leg
    slippage_pct: float = 0.05               # per side
    taxes_pct: float = 0.06                  # STT/stamp/GST approximation on turnover

    # Kelly-criterion sizing (opt-in; fixed-fractional above remains the default)
    sizing_mode: str = "fixed_fractional"    # "fixed_fractional" | "kelly"
    kelly_lookback_days: int = 30            # history window used to estimate a strategy's edge
    portfolio_kelly_cap_pct: float | None = None  # optional cap across concurrent signals' Kelly sizes

    # Loss-streak throttle: shrink risk per trade after consecutive same-day
    # losses, so a losing streak stops eating gains at full-size bets.
    loss_streak_throttle_enabled: bool = True
    loss_streak_shrink_factor: float = 0.5   # multiply risk by this per consecutive loss
    loss_streak_min_multiplier: float = 0.25  # floor so sizing never goes to zero mid-streak

    # Drawdown-scaled sizing: continuously shrink risk as the day's realized
    # P&L approaches max_daily_loss_pct, instead of only cutting off at the limit.
    drawdown_scaling_enabled: bool = True
    drawdown_scaling_min_multiplier: float = 0.2  # size multiplier once at the daily loss limit

    def validate(self) -> None:
        if self.capital <= 0:
            raise ValueError("capital must be positive")
        if not (0 < self.risk_per_trade_pct <= 5):
            raise ValueError("risk_per_trade_pct must be in (0, 5]")
        if not (0 < self.max_position_pct <= 100):
            raise ValueError("max_position_pct must be in (0, 100]")
        if self.sizing_mode not in ("fixed_fractional", "kelly"):
            raise ValueError("sizing_mode must be 'fixed_fractional' or 'kelly'")
        if not (0 < self.loss_streak_shrink_factor <= 1):
            raise ValueError("loss_streak_shrink_factor must be in (0, 1]")
        if not (0 < self.loss_streak_min_multiplier <= 1):
            raise ValueError("loss_streak_min_multiplier must be in (0, 1]")
        if not (0 < self.drawdown_scaling_min_multiplier <= 1):
            raise ValueError("drawdown_scaling_min_multiplier must be in (0, 1]")


@dataclass
class PositionPlan:
    """Output of the risk engine for a single trade."""
    quantity: int
    capital_allocated: float
    risk_amount: float               # rupees at risk if stop hits
    estimated_loss: float            # risk + costs
    estimated_profit_t1: float
    estimated_profit_t2: float
    round_trip_costs: float


@dataclass
class Signal:
    """A single, fully-specified trade recommendation."""
    instrument: Instrument
    side: Side
    entry: float
    stop_loss: float
    target1: float
    target2: float
    target3: Optional[float]
    strategy: str
    confidence: float                # 0–100, model/rule blended
    probability: float               # 0–1, calibrated model probability
    reasons: list[str] = field(default_factory=list)
    generated_at: datetime = field(default_factory=datetime.utcnow)
    expected_holding_minutes: int = 90
    expected_exit_time: str = ""
    status: SignalStatus = SignalStatus.ACTIVE
    position: Optional[PositionPlan] = None
    features: dict[str, float] = field(default_factory=dict)

    @property
    def risk_per_share(self) -> float:
        return abs(self.entry - self.stop_loss)

    @property
    def reward_per_share_t1(self) -> float:
        return abs(self.target1 - self.entry)

    @property
    def risk_reward(self) -> float:
        r = self.risk_per_share
        return round(self.reward_per_share_t1 / r, 2) if r > 0 else 0.0

    def to_dict(self) -> dict:
        return {
            "stock": self.instrument.name or self.instrument.symbol,
            "symbol": self.instrument.symbol,
            "recommendation": self.side.value,
            "entry": round(self.entry, 2),
            "stop_loss": round(self.stop_loss, 2),
            "target1": round(self.target1, 2),
            "target2": round(self.target2, 2),
            "target3": round(self.target3, 2) if self.target3 else None,
            "risk_reward": self.risk_reward,
            "probability_of_success": round(self.probability, 3),
            "confidence": round(self.confidence, 1),
            "capital_allocation": self.position.capital_allocated if self.position else None,
            "quantity": self.position.quantity if self.position else None,
            "estimated_profit": self.position.estimated_profit_t1 if self.position else None,
            "estimated_loss": self.position.estimated_loss if self.position else None,
            "expected_holding_minutes": self.expected_holding_minutes,
            "expected_exit_time": self.expected_exit_time,
            "strategy": self.strategy,
            "reasons": self.reasons,
            "generated_at": self.generated_at.isoformat(),
        }


@dataclass
class Trade:
    """A completed (or open) trade — used by the backtester and paper trader."""
    instrument: Instrument
    side: Side
    entry_time: datetime
    entry_price: float
    quantity: int
    stop_loss: float
    target: float
    exit_time: Optional[datetime] = None
    exit_price: Optional[float] = None
    exit_reason: str = ""
    costs: float = 0.0
    strategy: str = ""

    @property
    def is_open(self) -> bool:
        return self.exit_price is None

    @property
    def pnl(self) -> float:
        if self.exit_price is None:
            return 0.0
        direction = 1 if self.side == Side.BUY else -1
        gross = direction * (self.exit_price - self.entry_price) * self.quantity
        return gross - self.costs
