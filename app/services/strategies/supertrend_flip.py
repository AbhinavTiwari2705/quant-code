"""SuperTrend flip.

Enters the moment the SuperTrend line flips direction — the classic
"stop-and-reverse" trend entry. The SuperTrend line itself (not a plain
ATR multiple) becomes the initial stop, since that's the level the
indicator says invalidates the new trend.
"""
from __future__ import annotations

from typing import Optional

import pandas as pd

from app.domain.models import Instrument, Side
from app.services.indicators import supertrend
from app.services.strategies.base import RawSignal, Strategy, register


@register
class SupertrendFlip(Strategy):
    name = "supertrend_flip"

    MIN_REL_VOLUME = 1.2

    def evaluate(self, instrument: Instrument, df: pd.DataFrame,
                 f: dict[str, float]) -> Optional[RawSignal]:
        atr_ = f["atr14"]
        if atr_ <= 0 or len(df) < 20:
            return None

        st = supertrend(df)
        direction = st["direction"]
        if len(direction) < 2 or direction.iloc[-1] == direction.iloc[-2]:
            return None  # no flip on this bar

        flipped_bull = direction.iloc[-1] == 1
        side = Side.BUY if flipped_bull else Side.SELL

        conditions = {
            "SuperTrend flipped bullish" if flipped_bull else "SuperTrend flipped bearish": True,
            "Above-average volume": f["rel_volume"] >= self.MIN_REL_VOLUME,
            "Trend strength ADX > 20": f["adx"] > 20,
            "RSI confirms direction": (f["rsi14"] > 50) if flipped_bull else (f["rsi14"] < 50),
        }
        hits = [k for k, v in conditions.items() if v]
        score = len(hits) / len(conditions)
        if score < 0.75:
            return None

        entry = f["close"]
        stop = float(st["supertrend"].iloc[-1])
        risk = abs(entry - stop)
        if risk <= 0:
            return None
        direction_sign = 1 if side == Side.BUY else -1

        return RawSignal(
            side=side,
            entry=round(entry, 2),
            stop_loss=round(stop, 2),
            target1=round(entry + direction_sign * risk * 1.5, 2),
            target2=round(entry + direction_sign * risk * 2.5, 2),
            target3=round(entry + direction_sign * risk * 3.5, 2),
            strategy=self.name,
            rule_score=score,
            reasons=hits,
            expected_holding_minutes=90,
        )
