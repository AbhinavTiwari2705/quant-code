"""Bollinger Band Breakout (volatility expansion, trend-following).

A close beyond the band after a period of contraction signals the start
of a volatility expansion move — the opposite bet from Bollinger mean
reversion. Requires the bands to actually be widening (bb_width rising)
so this doesn't fire on a single noisy spike inside an already-wide,
directionless range.
"""
from __future__ import annotations

from typing import Optional

import pandas as pd

from app.domain.models import Instrument, Side
from app.services.indicators import bollinger_bands
from app.services.strategies.base import RawSignal, Strategy, register


@register
class BollingerBreakout(Strategy):
    name = "bollinger_breakout"

    MIN_REL_VOLUME = 1.3
    ATR_STOP_MULT = 1.2

    def evaluate(self, instrument: Instrument, df: pd.DataFrame,
                 f: dict[str, float]) -> Optional[RawSignal]:
        atr_ = f["atr14"]
        if atr_ <= 0 or len(df) < 25:
            return None

        bb = bollinger_bands(df)
        upper, lower = bb["bb_upper"].iloc[-1], bb["bb_lower"].iloc[-1]
        width_now, width_prev = bb["bb_width"].iloc[-1], bb["bb_width"].iloc[-5]
        if pd.isna(upper) or pd.isna(lower) or pd.isna(width_prev):
            return None
        close = f["close"]

        if close > upper:
            side = Side.BUY
            reasons = [f"Close above upper Bollinger band ({upper:.2f})"]
        elif close < lower:
            side = Side.SELL
            reasons = [f"Close below lower Bollinger band ({lower:.2f})"]
        else:
            return None

        conditions = {
            "Bands expanding (volatility breakout, not noise)": width_now > width_prev,
            "Above-average volume": f["rel_volume"] >= self.MIN_REL_VOLUME,
            "Trend strength ADX > 20": f["adx"] > 20,
        }
        # Expanding bands are structural — a breakout inside an already
        # flat/contracting range is the mean-reversion trap, not this setup.
        if not conditions["Bands expanding (volatility breakout, not noise)"]:
            return None
        hits = [k for k, v in conditions.items() if v]
        score = len(hits) / len(conditions)
        if score < 0.8:
            return None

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
