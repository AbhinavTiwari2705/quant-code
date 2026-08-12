"""Kelly-criterion position sizing.

For a strategy whose trade returns have mean m and variance s^2, the
growth-optimal leverage fraction is f* = m / s^2 (Kelly, as used
throughout Chan's books). Both books stress two safety practices:

  * use a fraction of full Kelly in live trading (this project uses
    QUARTER-Kelly) — estimation error in m/s^2 from a finite sample
    causes full Kelly to overbet;
  * don't trust the estimate at all without a reasonable trade count —
    a handful of trades can make a losing strategy look like a winner
    (or vice versa) purely from sampling noise.

This module is pure statistics (numpy mean/var) with zero knowledge of
RiskParameters or capital limits — the caller (RiskEngine) is
responsible for clipping f_half into whatever bounds it enforces,
mirroring indicators.py's separation from strategy logic.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.domain.models import Signal, Trade

MIN_TRADES = 30


@dataclass
class KellyEstimate:
    f_full: float
    f_half: float
    f_quarter: float
    mean_return_pct: float
    std_return_pct: float
    sample_size: int
    reliable: bool
    reason: str


def _unreliable(sample_size: int, reason: str) -> KellyEstimate:
    return KellyEstimate(
        f_full=0.0, f_half=0.0, f_quarter=0.0, mean_return_pct=0.0, std_return_pct=0.0,
        sample_size=sample_size, reliable=False, reason=reason,
    )


def estimate_kelly(trades: list[Trade]) -> KellyEstimate:
    """Estimate f* from a Backtester's completed Trade list for one
    (symbol, strategy) pair. Per-trade return is computed on the capital
    actually DEPLOYED in that trade (entry_price * quantity), not on
    total account capital — that is the unit Kelly's formula operates on.
    Trade.pnl is already net of round-trip costs (see Backtester._close /
    RiskEngine.round_trip_costs), so no cost model is duplicated here.
    """
    closed = [t for t in trades if not t.is_open]
    n = len(closed)
    if n < MIN_TRADES:
        return _unreliable(n, f"insufficient sample ({n} < {MIN_TRADES} trades)")

    returns = np.array([
        t.pnl / (t.entry_price * t.quantity)
        for t in closed if t.entry_price > 0 and t.quantity > 0
    ])
    if len(returns) < MIN_TRADES:
        return _unreliable(len(returns), f"insufficient valid trades ({len(returns)} < {MIN_TRADES})")

    mean = float(returns.mean())
    var = float(returns.var(ddof=1))

    if var <= 0:
        return _unreliable(n, "zero variance in trade returns — cannot size by Kelly")

    f_full = mean / var
    if f_full <= 0:
        return KellyEstimate(
            f_full=f_full, f_half=f_full / 2, f_quarter=f_full / 4, mean_return_pct=mean * 100,
            std_return_pct=(var ** 0.5) * 100, sample_size=n, reliable=False,
            reason="negative or zero edge — Kelly says do not bet",
        )

    return KellyEstimate(
        f_full=f_full,
        f_half=f_full / 2,
        f_quarter=f_full / 4,
        mean_return_pct=mean * 100,
        std_return_pct=(var ** 0.5) * 100,
        sample_size=n,
        reliable=True,
        reason="ok",
    )


def portfolio_scale_factor(
    signals_with_estimates: list[tuple[Signal, KellyEstimate]],
    capital: float,
    cap_pct: float,
) -> float:
    """Simplified portfolio-level cap across concurrently-active signals.

    NOTE: this is a diagonal-covariance approximation (sums independent
    f_half-implied allocations), NOT the full Kelly portfolio formula
    F* = C^-1 M from Chan's books, which needs a return-covariance matrix
    across strategies. No shared, time-aligned return series exists across
    this project's strategies today to estimate real covariances from —
    building that would be a much larger, disconnected scope increase.
    This approximation assumes strategy returns are uncorrelated, which
    understates true risk when signals are correlated (e.g. many BUY
    signals firing together in a market-wide rally) — a known, accepted
    simplification, not a correctness gap to silently paper over.

    Returns a single multiplier in (0, 1] to apply uniformly to every
    candidate signal's position size. 1.0 means no scaling needed.
    """
    if capital <= 0 or cap_pct <= 0:
        return 1.0

    implied_allocation = sum(
        max(est.f_quarter, 0.0) * capital
        for _, est in signals_with_estimates
        if est.reliable
    )
    cap_amount = capital * cap_pct / 100
    if implied_allocation <= cap_amount or implied_allocation <= 0:
        return 1.0
    return cap_amount / implied_allocation
