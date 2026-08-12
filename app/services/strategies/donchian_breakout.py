"""Donchian Channel Breakout (20-period).

Classic channel breakout: a close beyond the highest high / lowest low
of the prior N bars (Turtle-style). Since the channel is built from
bars BEFORE the current one (see indicators.donchian_channel), a
breakout here is a genuine new extreme, not an artifact of including
today's own bar in the max/min.
"""
from __future__ import annotations

from typing import Optional

import pandas as pd

from app.domain.models import Instrument, Side
from app.services.indicators import donchian_channel
from app.services.strategies.base import RawSignal, Strategy, register


@register
class DonchianBreakout(Strategy):
    name = "donchian_breakout"

    PERIOD = 20
    MIN_REL_VOLUME = 1.3
    ATR_STOP_MULT = 1.2

    def evaluate(self, instrument: Instrument, df: pd.DataFrame,
                 f: dict[str, float]) -> Optional[RawSignal]:
        atr_ = f["atr14"]
        if atr_ <= 0 or len(df) < self.PERIOD + 5:
            return None

        dc = donchian_channel(df, self.PERIOD)
        upper, lower = dc["donchian_upper"].iloc[-1], dc["donchian_lower"].iloc[-1]
        if pd.isna(upper) or pd.isna(lower):
            return None
        close = f["close"]

        if close > upper:
            side = Side.BUY
            reasons = [f"Close above {self.PERIOD}-bar Donchian high ({upper:.2f})"]
        elif close < lower:
            side = Side.SELL
            reasons = [f"Close below {self.PERIOD}-bar Donchian low ({lower:.2f})"]
        else:
            return None

        conditions = {
            "Above-average volume": f["rel_volume"] >= self.MIN_REL_VOLUME,
            "Trend strength ADX > 20": f["adx"] > 20,
            "MACD histogram confirms direction": (f["macd_hist"] > 0) == (side == Side.BUY),
        }
        hits = [k for k, v in conditions.items() if v]
        if len(hits) < 2:  # need at least volume/trend/momentum confirmation
            return None

        score = min(0.6 + 0.15 * len(hits), 1.0)
        reasons += hits
        direction = 1 if side == Side.BUY else -1
        entry = close
        stop_dist = self.ATR_STOP_MULT * atr_

        return RawSignal(
            side=side,
            entry=round(entry, 2),
            stop_loss=round(entry - direction * stop_dist, 2),
            target1=round(entry + direction * stop_dist * 1.5, 2),
            target2=round(entry + direction * stop_dist * 2.5, 2),
            target3=round(entry + direction * stop_dist * 3.5, 2),
            strategy=self.name,
            rule_score=score,
            reasons=reasons,
            expected_holding_minutes=90,
        )
