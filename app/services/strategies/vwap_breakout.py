"""VWAP breakout strategy.

Long setup: price crosses and holds above session VWAP with expanding
volume, bullish EMA stack and RSI in the momentum zone. Short is the
mirror image. Stops use ATR; targets are laddered at 1R / 2R / 3R.
"""
from __future__ import annotations

from typing import Optional

import pandas as pd

from app.domain.models import Instrument, Side
from app.services.strategies.base import RawSignal, Strategy, register


@register
class VwapBreakout(Strategy):
    name = "vwap_breakout"

    MIN_REL_VOLUME = 1.3
    ATR_STOP_MULT = 1.2

    def evaluate(self, instrument: Instrument, df: pd.DataFrame,
                 f: dict[str, float]) -> Optional[RawSignal]:
        close, vw, atr_ = f["close"], f["vwap"], f["atr14"]
        if atr_ <= 0:
            return None

        long_conditions = {
            "Price above VWAP": close > vw,
            "Bullish EMA stack (9>21)": f["ema_stack_bull"] == 1.0,
            "RSI in bullish zone (55-75)": 55 <= f["rsi14"] <= 75,
            "Above-average volume": f["rel_volume"] >= self.MIN_REL_VOLUME,
            "MACD histogram positive": f["macd_hist"] > 0,
            "Trend strength ADX > 20": f["adx"] > 20,
        }
        short_conditions = {
            "Price below VWAP": close < vw,
            "Bearish EMA stack (9<21)": f["ema_stack_bull"] == 0.0,
            "RSI in bearish zone (25-45)": 25 <= f["rsi14"] <= 45,
            "Above-average volume": f["rel_volume"] >= self.MIN_REL_VOLUME,
            "MACD histogram negative": f["macd_hist"] < 0,
            "Trend strength ADX > 20": f["adx"] > 20,
        }

        for side, conditions in ((Side.BUY, long_conditions), (Side.SELL, short_conditions)):
            hits = [k for k, v in conditions.items() if v]
            score = len(hits) / len(conditions)
            # Structural requirements: VWAP position, EMA stack AND volume.
            # A "breakout" without volume is noise — never trade it.
            vals = list(conditions.values())
            structural = vals[0] and vals[1] and vals[3]
            if structural and score >= 0.8:
                stop_dist = self.ATR_STOP_MULT * atr_
                direction = 1 if side == Side.BUY else -1
                entry = close
                stop = entry - direction * stop_dist
                return RawSignal(
                    side=side,
                    entry=round(entry, 2),
                    stop_loss=round(stop, 2),
                    target1=round(entry + direction * stop_dist * 1.5, 2),
                    target2=round(entry + direction * stop_dist * 2.5, 2),
                    target3=round(entry + direction * stop_dist * 3.5, 2),
                    strategy=self.name,
                    rule_score=score,
                    reasons=hits,
                    expected_holding_minutes=90,
                )
        return None
