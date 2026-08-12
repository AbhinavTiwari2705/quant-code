"""RSI Mean Reversion — counter-trend scalp.

Opposite paradigm to the trend/breakout strategies: bets that an
extreme, range-bound move snaps back. Requires RSI at a genuine
extreme AND price outside the Bollinger band (statistically stretched)
AND the trend NOT strongly established (low ADX) — mean reversion is a
range-bound tool, and fighting a strong trend on RSI alone is how
"buying the dip" turns into catching a falling knife. Stops/targets are
tighter than the trend strategies since reversion moves are shallow.

Holding period is derived from the statistical half-life of mean
reversion (Ornstein-Uhlenbeck fit, see app/services/stats.py) rather
than a fixed guess — a stock with a 10-bar half-life shouldn't be held
as long as one with a 30-bar half-life. Optionally (require_stationarity)
the setup can also be gated on a genuine ADF stationarity test, so the
rule doesn't fire on a series that merely looks range-bound but is
actually a random walk (Chan's data-snooping warning).
"""
from __future__ import annotations

from typing import Optional

import pandas as pd

from app.domain.models import Instrument, Side
from app.services.indicators import bollinger_bands
from app.services.stats import diagnose_mean_reversion
from app.services.strategies.base import RawSignal, Strategy, register

FALLBACK_HOLDING_MINUTES = 45
MIN_HOLDING_MINUTES = 15
MAX_HOLDING_MINUTES = 90
DIAGNOSTICS_MIN_BARS = 150


@register
class RsiMeanReversion(Strategy):
    name = "rsi_mean_reversion"

    OVERSOLD, OVERBOUGHT = 25, 75
    MAX_ADX = 25
    ATR_STOP_MULT = 0.8
    REQUIRE_STATIONARITY = False

    def __init__(self, require_stationarity: bool = REQUIRE_STATIONARITY):
        self.require_stationarity = require_stationarity

    def evaluate(self, instrument: Instrument, df: pd.DataFrame,
                 f: dict[str, float]) -> Optional[RawSignal]:
        atr_ = f["atr14"]
        if atr_ <= 0 or len(df) < 25:
            return None

        bb = bollinger_bands(df)
        upper, lower = bb["bb_upper"].iloc[-1], bb["bb_lower"].iloc[-1]
        if pd.isna(upper) or pd.isna(lower):
            return None
        close, rsi_ = f["close"], f["rsi14"]

        diagnostics = None
        if len(df) >= DIAGNOSTICS_MIN_BARS:
            diagnostics = diagnose_mean_reversion(df)

        long_conditions = {
            "RSI extremely oversold (< 25)": rsi_ < self.OVERSOLD,
            "Price below lower Bollinger band": close < lower,
            "Not a strong established trend (ADX < 25)": f["adx"] < self.MAX_ADX,
        }
        short_conditions = {
            "RSI extremely overbought (> 75)": rsi_ > self.OVERBOUGHT,
            "Price above upper Bollinger band": close > upper,
            "Not a strong established trend (ADX < 25)": f["adx"] < self.MAX_ADX,
        }
        if self.require_stationarity:
            is_stationary = diagnostics.is_stationary if diagnostics and diagnostics.valid else False
            stationarity_reason = "Price series is statistically mean-reverting (ADF)"
            long_conditions[stationarity_reason] = is_stationary
            short_conditions[stationarity_reason] = is_stationary

        for side, conditions in ((Side.BUY, long_conditions), (Side.SELL, short_conditions)):
            if not all(conditions.values()):
                continue  # all conditions are structural for a reversion bet
            hits = list(conditions.keys())
            direction = 1 if side == Side.BUY else -1
            entry = close
            stop_dist = self.ATR_STOP_MULT * atr_
            mid = float(bb["bb_mid"].iloc[-1])  # revert-to-mean target anchor
            target2 = entry + direction * stop_dist * 2.0
            target3 = entry + direction * stop_dist * 2.8
            target1 = entry + direction * stop_dist * 1.2
            # Cap the reversion target at the band midline — don't extrapolate
            # a scalp bet into a trend-strategy-sized move. Safe by
            # construction: target1 is the tightest rung (1.2x vs 2.0x/2.8x),
            # and min/max here can only pull it closer to entry, never past
            # target2/target3.
            target1 = min(target1, mid) if side == Side.BUY else max(target1, mid)

            holding_minutes = FALLBACK_HOLDING_MINUTES
            if diagnostics is not None and diagnostics.valid:
                holding_minutes = int(min(max(diagnostics.half_life_minutes, MIN_HOLDING_MINUTES),
                                          MAX_HOLDING_MINUTES))

            return RawSignal(
                side=side,
                entry=round(entry, 2),
                stop_loss=round(entry - direction * stop_dist, 2),
                target1=round(target1, 2),
                target2=round(target2, 2),
                target3=round(target3, 2),
                strategy=self.name,
                rule_score=1.0,
                reasons=hits,
                expected_holding_minutes=holding_minutes,
            )
        return None
