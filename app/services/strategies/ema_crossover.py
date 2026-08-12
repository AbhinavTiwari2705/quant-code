"""EMA Crossover — multi-horizon trend alignment.

Checks three classic EMA pairs — 9/21 (short-term), 20/50 (medium-term),
and 50/200 (long-term, "golden/death cross" territory). Requiring all
three pairs to agree filters out single-timeframe noise: a stock only
qualifies when short, medium and long horizons all point the same way.
"""
from __future__ import annotations

from typing import Optional

import pandas as pd

from app.domain.models import Instrument, Side
from app.services.indicators import ema
from app.services.strategies.base import RawSignal, Strategy, register


@register
class EmaCrossover(Strategy):
    name = "ema_crossover"

    PAIRS = ((9, 21), (20, 50), (50, 200))
    ATR_STOP_MULT = 1.2
    MIN_REL_VOLUME = 1.0

    def evaluate(self, instrument: Instrument, df: pd.DataFrame,
                 f: dict[str, float]) -> Optional[RawSignal]:
        atr_ = f["atr14"]
        if atr_ <= 0 or len(df) < 60:
            return None

        periods = sorted({p for pair in self.PAIRS for p in pair})
        emas = {p: float(ema(df, p).iloc[-1]) for p in periods}

        long_conditions = {
            f"EMA{fast} > EMA{slow}": emas[fast] > emas[slow] for fast, slow in self.PAIRS
        }
        long_conditions["Above-average volume"] = f["rel_volume"] >= self.MIN_REL_VOLUME
        long_conditions["Trend strength ADX > 20"] = f["adx"] > 20

        short_conditions = {
            f"EMA{fast} < EMA{slow}": emas[fast] < emas[slow] for fast, slow in self.PAIRS
        }
        short_conditions["Above-average volume"] = f["rel_volume"] >= self.MIN_REL_VOLUME
        short_conditions["Trend strength ADX > 20"] = f["adx"] > 20

        for side, conditions in ((Side.BUY, long_conditions), (Side.SELL, short_conditions)):
            hits = [k for k, v in conditions.items() if v]
            score = len(hits) / len(conditions)
            vals = list(conditions.values())
            # Structural requirement: ALL three EMA pairs must align — a
            # single-pair crossover without the others is just noise.
            structural = vals[0] and vals[1] and vals[2]
            if structural and score >= 0.8:
                direction = 1 if side == Side.BUY else -1
                entry = f["close"]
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
                    reasons=hits,
                    expected_holding_minutes=120,
                )
        return None
