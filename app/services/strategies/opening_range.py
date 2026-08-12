"""Opening Range Breakout (ORB).

Classic 15-minute ORB: after the first 15 minutes, a close beyond the
opening range with volume confirmation signals continuation. Range low
(for longs) / high (for shorts) is the stop; targets ladder off the
range height.
"""
from __future__ import annotations

from typing import Optional

import pandas as pd

from app.domain.models import Instrument, Side
from app.services.indicators import opening_range
from app.services.strategies.base import RawSignal, Strategy, register


@register
class OpeningRangeBreakout(Strategy):
    name = "opening_range_breakout"

    RANGE_MINUTES = 15
    MIN_REL_VOLUME = 1.2
    MAX_RANGE_ATR_MULT = 3.0   # skip absurdly wide opening ranges

    def evaluate(self, instrument: Instrument, df: pd.DataFrame,
                 f: dict[str, float]) -> Optional[RawSignal]:
        if not isinstance(df.index, pd.DatetimeIndex) or len(df) < 5:
            return None
        try:
            or_high, or_low = opening_range(df, self.RANGE_MINUTES)
        except ValueError:
            return None

        close, atr_ = f["close"], f["atr14"]
        rng = or_high - or_low
        if rng <= 0 or atr_ <= 0 or rng > self.MAX_RANGE_ATR_MULT * atr_:
            return None
        if f["rel_volume"] < self.MIN_REL_VOLUME:
            return None

        if close > or_high:
            side, entry, stop = Side.BUY, close, or_low
            reasons = [
                f"Close above {self.RANGE_MINUTES}-min opening range high ({or_high:.2f})",
                "Volume above 20-bar average",
            ]
        elif close < or_low:
            side, entry, stop = Side.SELL, close, or_high
            reasons = [
                f"Close below {self.RANGE_MINUTES}-min opening range low ({or_low:.2f})",
                "Volume above 20-bar average",
            ]
        else:
            return None

        direction = 1 if side == Side.BUY else -1
        risk = abs(entry - stop)
        if risk / entry * 100 > 2.5:          # cap risk to 2.5% of price
            stop = entry - direction * 0.6 * rng
            risk = abs(entry - stop)
            reasons.append("Stop tightened to 60% of range")

        score = 0.7
        if f["above_vwap"] == (1.0 if side == Side.BUY else 0.0):
            score += 0.15
            reasons.append("VWAP confirms direction")
        if (f["macd_hist"] > 0) == (side == Side.BUY):
            score += 0.15
            reasons.append("MACD histogram confirms direction")

        return RawSignal(
            side=side,
            entry=round(entry, 2),
            stop_loss=round(stop, 2),
            target1=round(entry + direction * rng, 2),
            target2=round(entry + direction * 1.75 * rng, 2),
            target3=round(entry + direction * 2.5 * rng, 2),
            strategy=self.name,
            rule_score=min(score, 1.0),
            reasons=reasons,
            expected_holding_minutes=120,
        )
