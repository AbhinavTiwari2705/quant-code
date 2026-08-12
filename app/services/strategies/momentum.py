"""Momentum continuation strategy.

Enters in the direction of a strong established trend (high ADX, EMA
stack, OBV slope agreement) on any bar, using a tighter ATR stop and
trend-following targets. Complements the breakout strategies, which
only fire at specific structural events.
"""
from __future__ import annotations

from typing import Optional

import pandas as pd

from app.domain.models import Instrument, Side
from app.services.strategies.base import RawSignal, Strategy, register


@register
class MomentumContinuation(Strategy):
    name = "momentum_continuation"

    MIN_ADX = 25
    ATR_STOP_MULT = 1.0

    def evaluate(self, instrument: Instrument, df: pd.DataFrame,
                 f: dict[str, float]) -> Optional[RawSignal]:
        if f["adx"] < self.MIN_ADX or f["atr14"] <= 0:
            return None

        bull = {
            "Strong trend (ADX >= 25)": f["adx"] >= self.MIN_ADX,
            "Bullish EMA stack": f["ema_stack_bull"] == 1.0,
            "Price above VWAP": f["above_vwap"] == 1.0,
            "OBV rising": f["obv_slope"] > 0,
            "RSI not overbought (< 78)": f["rsi14"] < 78,
            "RSI above 55": f["rsi14"] > 55,
        }
        bear = {
            "Strong trend (ADX >= 25)": f["adx"] >= self.MIN_ADX,
            "Bearish EMA stack": f["ema_stack_bull"] == 0.0,
            "Price below VWAP": f["above_vwap"] == 0.0,
            "OBV falling": f["obv_slope"] < 0,
            "RSI not oversold (> 22)": f["rsi14"] > 22,
            "RSI below 45": f["rsi14"] < 45,
        }

        for side, conditions in ((Side.BUY, bull), (Side.SELL, bear)):
            hits = [k for k, v in conditions.items() if v]
            score = len(hits) / len(conditions)
            if score >= 5 / 6:
                direction = 1 if side == Side.BUY else -1
                entry = f["close"]
                stop_dist = self.ATR_STOP_MULT * f["atr14"]
                return RawSignal(
                    side=side,
                    entry=round(entry, 2),
                    stop_loss=round(entry - direction * stop_dist, 2),
                    target1=round(entry + direction * stop_dist * 1.5, 2),
                    target2=round(entry + direction * stop_dist * 2.5, 2),
                    target3=None,
                    strategy=self.name,
                    rule_score=score,
                    reasons=hits,
                    expected_holding_minutes=60,
                )
        return None
