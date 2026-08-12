"""Stock scanner.

Scans a universe of NSE symbols, applies liquidity/price filters,
evaluates strategies on survivors, and ranks resulting signals.
Designed to run every minute via Celery beat (see worker.py); also
callable synchronously from the API or CLI.
"""
from __future__ import annotations

import concurrent.futures as cf
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import pandas as pd

from app.domain.models import Instrument, Signal
from app.infrastructure.data.base import MarketDataProvider
from app.services.indicators import compute_feature_snapshot
from app.services.kelly import portfolio_scale_factor
from app.services.signal_engine import SignalEngine

logger = logging.getLogger(__name__)

# Small curated fallback (liquid large-caps) used only if the NIFTY 500
# data file below is missing — keeps startup zero-dependency.
_FALLBACK_UNIVERSE = [
    "RELIANCE", "TCS", "HDFCBANK", "ICICIBANK", "INFY", "SBIN", "BHARTIARTL",
    "ITC", "LT", "KOTAKBANK", "AXISBANK", "HINDUNILVR", "BAJFINANCE", "MARUTI",
    "M&M", "SUNPHARMA", "TITAN", "TATAMOTORS", "TATASTEEL", "NTPC", "POWERGRID",
    "ULTRACEMCO", "ASIANPAINT", "WIPRO", "HCLTECH", "ADANIENT", "ADANIPORTS",
    "JSWSTEEL", "COALINDIA", "ONGC", "BAJAJFINSV", "NESTLEIND", "TECHM",
    "HINDALCO", "DRREDDY", "CIPLA", "GRASIM", "BPCL", "TATACONSUM", "EICHERMOT",
    "APOLLOHOSP", "DIVISLAB", "HEROMOTOCO", "BRITANNIA", "INDUSINDBK",
    "SBILIFE", "HDFCLIFE", "BAJAJ-AUTO", "SHRIRAMFIN", "TRENT",
]

_UNIVERSE_FILE = Path(__file__).resolve().parent / "universe_nifty500.txt"


def _load_universe() -> list[str]:
    """NIFTY 500 constituents from scripts/update_universe.py's output if
    present, else the small fallback above."""
    if _UNIVERSE_FILE.exists():
        symbols = [line.strip() for line in _UNIVERSE_FILE.read_text().splitlines() if line.strip()]
        if symbols:
            return symbols
    return _FALLBACK_UNIVERSE


# Default universe. Kept file-backed (not just hardcoded) so
# scripts/update_universe.py can refresh it from NSE's public index CSV
# without touching this file.
DEFAULT_UNIVERSE = _load_universe()


@dataclass
class ScanFilters:
    min_price: float = 50.0          # exclude penny stocks
    max_price: float = 50_000.0
    min_avg_volume: float = 200_000  # 20-bar average volume (liquidity)
    min_atr_pct: float = 0.15        # skip dead stocks — need range to trade


@dataclass
class ScanResult:
    started_at: datetime
    finished_at: datetime
    universe_size: int
    scanned: int
    filtered_out: int
    errors: int
    signals: list[Signal] = field(default_factory=list)

    def top(self, n: int = 10, by: str = "confidence") -> list[Signal]:
        """Rank signals by `confidence` (default) or `profit` (estimated
        profit at target1, net of costs) — the latter answers "which
        stocks look most profitable", not just "most rule/model agreement"."""
        if by == "profit":
            key = lambda s: s.position.estimated_profit_t1 if s.position else 0.0
        else:
            key = lambda s: s.confidence
        return sorted(self.signals, key=key, reverse=True)[:n]

    def by_strategy(self, name: str) -> list[Signal]:
        return [s for s in self.signals if s.strategy == name]


class Scanner:
    def __init__(self, provider: MarketDataProvider, engine: SignalEngine,
                 universe: list[str] | None = None,
                 filters: ScanFilters | None = None,
                 max_workers: int = 8):
        self.provider = provider
        self.engine = engine
        self.universe = universe or DEFAULT_UNIVERSE
        self.filters = filters or ScanFilters()
        self.max_workers = max_workers

    # ------------------------------------------------------------------

    def _apply_portfolio_cap(self, signals: list[Signal]) -> None:
        """Rescale every signal's position size uniformly when the sum of
        their Kelly-implied allocations would exceed
        RiskParameters.portfolio_kelly_cap_pct of capital. This is the
        simplified, covariance-free approximation described in
        kelly.portfolio_scale_factor — a no-op unless the cap is configured
        and at least one signal used Kelly sizing (kelly_cache lookups on
        SignalEngine)."""
        risk = self.engine.risk
        cap_pct = risk.params.portfolio_kelly_cap_pct
        if not cap_pct or not signals:
            return
        with_estimates = [
            (s, self.engine.kelly_cache.get(f"{s.instrument.symbol}:{s.strategy}"))
            for s in signals
        ]
        with_estimates = [(s, est) for s, est in with_estimates if est is not None]
        if not with_estimates:
            return
        factor = portfolio_scale_factor(with_estimates, risk.params.capital, cap_pct)
        if factor >= 1.0:
            return
        for signal in signals:
            if signal.position is None:
                continue
            estimate = self.engine.kelly_cache.get(f"{signal.instrument.symbol}:{signal.strategy}")
            rescaled = risk.size_position(signal, kelly_estimate=estimate)
            rescaled.quantity = int(rescaled.quantity * factor)
            rescaled.capital_allocated = round(rescaled.quantity * signal.entry, 2)
            signal.position = rescaled

    def _passes_filters(self, df: pd.DataFrame) -> bool:
        f = self.filters
        close = float(df["close"].iloc[-1])
        if not (f.min_price <= close <= f.max_price):
            return False
        if float(df["volume"].tail(20).mean()) < f.min_avg_volume:
            return False
        atr_pct = float((df["high"] - df["low"]).tail(14).mean()) / close * 100
        return atr_pct >= f.min_atr_pct

    def _scan_one(self, symbol: str) -> tuple[list[Signal], bool, bool]:
        """Returns (signals, was_filtered, had_error)."""
        instrument = Instrument(symbol=symbol)
        try:
            df = self.provider.intraday(instrument, interval="5m", lookback_days=5)
            if len(df) < 30 or not self._passes_filters(df):
                return [], True, False
            return self.engine.evaluate_instrument(instrument, df), False, False
        except Exception as exc:  # noqa: BLE001
            logger.warning("Scan failed for %s: %s", symbol, exc)
            return [], False, True

    def _trending_one(self, symbol: str, min_adx: float) -> tuple[list[Signal], bool, bool]:
        """Same as _scan_one, but gated on ADX first — only stocks in a
        genuine trend right now get the full strategy + ML analysis."""
        instrument = Instrument(symbol=symbol)
        try:
            df = self.provider.intraday(instrument, interval="5m", lookback_days=5)
            if len(df) < 30 or not self._passes_filters(df):
                return [], True, False
            if compute_feature_snapshot(df)["adx"] < min_adx:
                return [], True, False  # not trending — skip, don't waste an evaluation
            return self.engine.evaluate_instrument(instrument, df), False, False
        except Exception as exc:  # noqa: BLE001
            logger.warning("Trend scan failed for %s: %s", symbol, exc)
            return [], False, True

    def trending(self, min_adx: float = 25.0) -> ScanResult:
        """Full signals (strategy + ML probability + risk sizing), but only
        for stocks currently in a strong trend (ADX >= min_adx). Note:
        rsi_mean_reversion structurally requires LOW ADX, so it will
        correctly never appear here — this view is for trend-followers."""
        started = datetime.now()
        signals: list[Signal] = []
        filtered = errors = 0

        with cf.ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            fn = lambda s: self._trending_one(s, min_adx)
            for sigs, was_filtered, had_error in pool.map(fn, self.universe):
                signals.extend(sigs)
                filtered += was_filtered
                errors += had_error

        self._apply_portfolio_cap(signals)
        return ScanResult(
            started_at=started,
            finished_at=datetime.now(),
            universe_size=len(self.universe),
            scanned=len(self.universe) - errors,
            filtered_out=filtered,
            errors=errors,
            signals=signals,
        )

    def run(self) -> ScanResult:
        started = datetime.now()
        signals: list[Signal] = []
        filtered = errors = 0

        with cf.ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            for sigs, was_filtered, had_error in pool.map(self._scan_one, self.universe):
                signals.extend(sigs)
                filtered += was_filtered
                errors += had_error

        self._apply_portfolio_cap(signals)
        result = ScanResult(
            started_at=started,
            finished_at=datetime.now(),
            universe_size=len(self.universe),
            scanned=len(self.universe) - errors,
            filtered_out=filtered,
            errors=errors,
            signals=signals,
        )
        logger.info("Scan complete: %d signals from %d symbols (%d filtered, %d errors)",
                    len(signals), result.universe_size, filtered, errors)
        return result
