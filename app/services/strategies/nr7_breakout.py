"""NR7 / Inside-Bar volatility-contraction breakout.

Finds the narrowest-range bar among the last 7 completed bars (the
"NR7" — a squeeze; an inside bar is the single-bar special case of the
same idea) and looks for the current bar to break out of that narrow
bar's range with volume and an actual expansion in range. Contraction
followed by expansion is one of the more reliable "something is about
to move" tells in short-term price action.
"""
from __future__ import annotations

from typing import Optional

import pandas as pd

from app.domain.models import Instrument, Side
from app.services.strategies.base import RawSignal, Strategy, register


@register
class Nr7Breakout(Strategy):
    name = "nr7_breakout"

    LOOKBACK = 7
    MIN_REL_VOLUME = 1.3
    ATR_STOP_MULT = 1.0

    def evaluate(self, instrument: Instrument, df: pd.DataFrame,
                 f: dict[str, float]) -> Optional[RawSignal]:
        atr_ = f["atr14"]
        if atr_ <= 0 or len(df) < self.LOOKBACK + 2:
            return None

        window = df.iloc[-(self.LOOKBACK + 1):-1]      # last N completed bars
        current = df.iloc[-1]
        ranges = window["high"] - window["low"]
        narrow_idx = ranges.idxmin()
        narrow_bar = window.loc[narrow_idx]
        narrow_range = float(narrow_bar["high"] - narrow_bar["low"])
        current_range = float(current["high"] - current["low"])
        if narrow_range <= 0 or current_range <= narrow_range:
            return None  # no contraction-then-expansion

        close = f["close"]
        if close > narrow_bar["high"]:
            side = Side.BUY
            reasons = [f"Broke above {self.LOOKBACK}-bar narrow-range high ({narrow_bar['high']:.2f})"]
        elif close < narrow_bar["low"]:
            side = Side.SELL
            reasons = [f"Broke below {self.LOOKBACK}-bar narrow-range low ({narrow_bar['low']:.2f})"]
        else:
            return None

        conditions = {
            "Range expanded off the squeeze": True,
            "Above-average volume": f["rel_volume"] >= self.MIN_REL_VOLUME,
            "Trend strength ADX > 18": f["adx"] > 18,
        }
        hits = [k for k, v in conditions.items() if v]
        score = len(hits) / len(conditions)
        if score < 0.65:   # need at least volume OR ADX confirmation
            return None

        reasons += [k for k in hits if k != "Range expanded off the squeeze"]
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
            expected_holding_minutes=75,
        )
