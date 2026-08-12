"""Dependency injection.

Singletons are built lazily and shared across requests. FastAPI routes
declare dependencies on these functions; tests can override them via
app.dependency_overrides.
"""
from __future__ import annotations

from functools import lru_cache

from app.config import get_settings
from app.domain.models import RiskParameters
from app.infrastructure.data.base import FallbackProvider, MarketDataProvider
from app.infrastructure.data.cache import CachedProvider
from app.infrastructure.data.yfinance_provider import YFinanceProvider
from app.ml.predict import ProbabilityModel
from app.services.paper_trader import PaperTradingBook
from app.services.risk_engine import RiskEngine
from app.services.scanner import Scanner
from app.services.signal_engine import SignalEngine


@lru_cache
def get_provider() -> MarketDataProvider:
    s = get_settings()
    chain = FallbackProvider([YFinanceProvider()])   # add more adapters here
    return CachedProvider(chain, redis_url=s.redis_url, cache_dir=s.cache_dir)


@lru_cache
def get_model() -> ProbabilityModel:
    return ProbabilityModel()


def get_risk_engine() -> RiskEngine:
    s = get_settings()
    return RiskEngine(RiskParameters(capital=s.default_capital,
                                     risk_per_trade_pct=s.default_risk_pct))


def get_signal_engine() -> SignalEngine:
    model = get_model()
    return SignalEngine(get_provider(), get_risk_engine(),
                        model=model if model.is_trained else None)


def get_scanner() -> Scanner:
    s = get_settings()
    return Scanner(get_provider(), get_signal_engine(),
                   max_workers=s.scanner_max_workers)


@lru_cache
def get_paper_book() -> PaperTradingBook:
    """One persistent book per process — @lru_cache (unlike
    get_risk_engine/get_signal_engine) so daily trade-count/loss-limit
    state actually accumulates across requests instead of resetting."""
    s = get_settings()
    return PaperTradingBook(get_provider(), RiskEngine(RiskParameters(
        capital=s.default_capital, risk_per_trade_pct=s.default_risk_pct)))
