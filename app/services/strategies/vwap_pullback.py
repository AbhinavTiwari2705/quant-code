"""VWAP Pullback — continuation entry, not breakout entry.

Complements vwap_breakout: instead of chasing the initial move away
from VWAP, this waits for an established trend to pull back TO the
session VWAP and show a rejection candle there, then enters in the
trend direction at a better price. Requires the broader trend (EMA
stack) to already be intact — a pullback in a trendless market is just
noise around VWAP, not a setup.
"""
from __future__ import annotations

from typing import Optional

import pandas as pd

from app.domain.models import Instrument, Side
from app.services.strategies.base import RawSignal, Strategy, register


@register
class VwapPullback(Strategy):
    name = "vwap_pullback"

    MAX_DIST_ATR = 0.5      # "close to VWAP" means within this many ATRs
    ATR_STOP_MULT = 1.0

    def evaluate(self, instrument: Instrument, df: pd.DataFrame,
                 f: dict[str, float]) -> Optional[RawSignal]:
        close, vw, atr_ = f["close"], f["vwap"], f["atr14"]
        if atr_ <= 0 or len(df) < 2:
            return None

        last_open = float(df["open"].iloc[-1])
        near_vwap = abs(close - vw) <= self.MAX_DIST_ATR * atr_

        long_conditions = {
            "Established uptrend (bullish EMA stack)": f["ema_stack_bull"] == 1.0,
            "Price pulled back near session VWAP": near_vwap,
            "Reclaimed VWAP on this bar": close >= vw,
            "Bullish rejection candle (close > open)": close > last_open,
            "RSI not overbought (< 70)": f["rsi14"] < 70,
        }
        short_conditions = {
            "Established downtrend (bearish EMA stack)": f["ema_stack_bull"] == 0.0,
            "Price pulled back near session VWAP": near_vwap,
            "Lost VWAP on this bar": close <= vw,
            "Bearish rejection candle (close < open)": close < last_open,
            "RSI not oversold (> 30)": f["rsi14"] > 30,
        }

        for side, conditions in ((Side.BUY, long_conditions), (Side.SELL, short_conditions)):
            if not all(conditions.values()):
                continue  # every condition here is structural for a pullback entry
            hits = list(conditions.keys())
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
                rule_score=1.0,
                reasons=hits,
                expected_holding_minutes=75,
            )
        return None
