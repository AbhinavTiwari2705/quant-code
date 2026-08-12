"""Signal engine.

Pipeline per instrument:
  data → features → each strategy → RawSignal(s)
       → ML probability (if a trained model exists, else rule score)
       → confidence blend → risk sizing → final Signal

Confidence = 100 * (0.5 * rule_score + 0.5 * model_probability).
This is deliberately transparent: both components are surfaced in the
API response so users can see *why* a number is what it is. No claim of
certainty is ever made — these are probabilities, not predictions.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Optional

import pandas as pd

from app.domain.models import Instrument, Signal, SignalStatus
from app.infrastructure.data.base import MarketDataProvider
from app.ml.predict import ProbabilityModel
from app.services.indicators import compute_feature_snapshot
from app.services.kelly import KellyEstimate
from app.services.risk_engine import RiskEngine
from app.services.strategies.base import RawSignal, Strategy, all_strategies

# Ensure strategies register themselves on import.
from app.services.strategies import (  # noqa: F401
    bollinger_breakout,
    donchian_breakout,
    ema_crossover,
    momentum,
    nr7_breakout,
    opening_range,
    prev_day_levels,
    rsi_mean_reversion,
    supertrend_flip,
    vwap_breakout,
    vwap_pullback,
)

logger = logging.getLogger(__name__)


class SignalEngine:
    MIN_RISK_REWARD = 1.2
    MIN_CONFIDENCE = 55.0

    def __init__(self, provider: MarketDataProvider, risk_engine: RiskEngine,
                 model: Optional[ProbabilityModel] = None,
                 strategies: Optional[list[Strategy]] = None,
                 kelly_cache: Optional[dict[str, KellyEstimate]] = None):
        self.provider = provider
        self.risk = risk_engine
        self.model = model
        self.strategies = strategies or all_strategies()
        # Populated once per scan cycle by the caller (Scanner/worker) via a
        # backtest per (symbol, strategy) — looking one up here is O(1) and
        # avoids re-running a 30-day backtest on every single signal
        # evaluation. None/missing key == fixed-fractional sizing (default).
        self.kelly_cache = kelly_cache or {}

    # ------------------------------------------------------------------

    def evaluate_instrument(self, instrument: Instrument,
                            df: Optional[pd.DataFrame] = None) -> list[Signal]:
        if df is None:
            df = self.provider.intraday(instrument, interval="5m", lookback_days=5)
        if len(df) < 30:
            return []

        features = compute_feature_snapshot(df)
        signals: list[Signal] = []
        for strat in self.strategies:
            try:
                raw = strat.evaluate(instrument, df, features)
            except Exception as exc:  # noqa: BLE001 — one bad strategy must not kill the scan
                logger.exception("Strategy %s failed on %s: %s", strat.name, instrument.symbol, exc)
                continue
            if raw is None:
                continue
            sig = self._finalize(instrument, raw, features)
            if sig is not None:
                signals.append(sig)
        return signals

    # ------------------------------------------------------------------

    def _finalize(self, instrument: Instrument, raw: RawSignal,
                  features: dict[str, float]) -> Optional[Signal]:
        if self.model is not None:
            probability = self.model.predict_probability(features, raw.side.value)
        else:
            # Honest fallback before a model is trained — but a rule score of
            # 1.0 just means every boolean condition happened to be true, not
            # that the setup is certain. Same [0.01, 0.99] ceiling predict.py
            # applies to trained probabilities, so no signal ever claims 100%.
            probability = min(max(raw.rule_score, 0.01), 0.99)

        confidence = 100 * (0.5 * raw.rule_score + 0.5 * probability)

        exit_dt = datetime.now() + timedelta(minutes=raw.expected_holding_minutes)
        # Square off before 15:15 IST regardless of holding estimate.
        eod = exit_dt.replace(hour=15, minute=15, second=0, microsecond=0)
        exit_dt = min(exit_dt, eod)

        signal = Signal(
            instrument=instrument,
            side=raw.side,
            entry=raw.entry,
            stop_loss=raw.stop_loss,
            target1=raw.target1,
            target2=raw.target2,
            target3=raw.target3,
            strategy=raw.strategy,
            confidence=confidence,
            probability=probability,
            reasons=raw.reasons,
            expected_holding_minutes=raw.expected_holding_minutes,
            expected_exit_time=exit_dt.strftime("%H:%M"),
            features=features,
        )

        if signal.risk_reward < self.MIN_RISK_REWARD:
            return None
        if confidence < self.MIN_CONFIDENCE:
            return None

        kelly_estimate = self.kelly_cache.get(f"{instrument.symbol}:{raw.strategy}")
        plan = self.risk.size_position(signal, kelly_estimate=kelly_estimate)
        ok, reason = self.risk.can_take_trade(plan)
        if not ok:
            logger.info("Signal %s %s rejected by risk engine: %s",
                        signal.side.value, instrument.symbol, reason)
            signal.status = SignalStatus.EXPIRED
            return None
        if plan.estimated_profit_t1 <= 0:
            # Gross target profit doesn't clear round-trip costs (brokerage/
            # taxes/slippage) at this capital/position size — taking it is a
            # guaranteed net loser even if price moves exactly as expected.
            logger.info("Signal %s %s rejected: target profit %.2f doesn't clear costs",
                        signal.side.value, instrument.symbol, plan.estimated_profit_t1)
            signal.status = SignalStatus.EXPIRED
            return None
        signal.position = plan
        return signal
