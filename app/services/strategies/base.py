"""Strategy framework.

A Strategy inspects an intraday OHLCV frame plus precomputed features
and either returns a RawSignal (direction + levels + reasons + rule
score) or None. The SignalEngine converts RawSignals into fully-sized
Signals, blending the rule score with the ML probability.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional

import pandas as pd

from app.domain.models import Instrument, Side


@dataclass
class RawSignal:
    side: Side
    entry: float
    stop_loss: float
    target1: float
    target2: float
    target3: Optional[float]
    strategy: str
    rule_score: float                 # 0–1, how strongly rules agree
    reasons: list[str] = field(default_factory=list)
    expected_holding_minutes: int = 90


class Strategy(ABC):
    name: str = "base"

    @abstractmethod
    def evaluate(self, instrument: Instrument, df: pd.DataFrame,
                 features: dict[str, float]) -> Optional[RawSignal]:
        """Return a RawSignal if setup conditions are met, else None."""


_REGISTRY: dict[str, type[Strategy]] = {}


def register(cls: type[Strategy]) -> type[Strategy]:
    _REGISTRY[cls.name] = cls
    return cls


def all_strategies() -> list[Strategy]:
    return [cls() for cls in _REGISTRY.values()]
