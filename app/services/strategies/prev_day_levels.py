"""Previous Day High Breakout / Low Breakdown.

Yesterday's high/low are levels every participant with a chart can see
— breaking them with volume tends to trigger stops and attract
momentum flow. Requires at least one completed prior session in the
frame, so this naturally returns None on a stock's first day of data.
"""
from __future__ import annotations

from typing import Optional

import pandas as pd

from app.domain.models import Instrument, Side
from app.services.indicators import previous_day_levels
from app.services.strategies.base import RawSignal, Strategy, register


@register
class PrevDayLevelsBreakout(Strategy):
    name = "prev_day_levels_breakout"

    MIN_REL_VOLUME = 1.3
    ATR_STOP_MULT = 1.0

    def evaluate(self, instrument: Instrument, df: pd.DataFrame,
                 f: dict[str, float]) -> Optional[RawSignal]:
        if not isinstance(df.index, pd.DatetimeIndex):
            return None
        atr_ = f["atr14"]
        if atr_ <= 0:
            return None
        try:
            prev_high, prev_low, _prev_close = previous_day_levels(df)
        except ValueError:
            return None

        close = f["close"]
        if close > prev_high:
            side = Side.BUY
            reasons = [f"Close above previous day's high ({prev_high:.2f})"]
        elif close < prev_low:
            side = Side.SELL
            reasons = [f"Close below previous day's low ({prev_low:.2f})"]
        else:
            return None

        conditions = {
            "Above-average volume": f["rel_volume"] >= self.MIN_REL_VOLUME,
            "Bullish EMA stack" if side == Side.BUY else "Bearish EMA stack":
                f["ema_stack_bull"] == (1.0 if side == Side.BUY else 0.0),
            "MACD histogram confirms direction": (f["macd_hist"] > 0) == (side == Side.BUY),
        }
        hits = [k for k, v in conditions.items() if v]
        if len(hits) < 2:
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
            expected_holding_minutes=100,
        )
