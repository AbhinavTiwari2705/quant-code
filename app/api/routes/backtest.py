"""Backtest endpoints."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query

from app.api.deps import get_provider
from app.domain.models import Instrument, RiskParameters
from app.infrastructure.data.base import MarketDataProvider
from app.services.backtester import Backtester
from app.services.strategies.base import all_strategies

router = APIRouter()


@router.post("/{symbol}")
def backtest_symbol(symbol: str,
                    strategy: str = Query("vwap_breakout"),
                    lookback_days: int = Query(30, ge=5, le=59),
                    capital: float = Query(100_000, gt=0),
                    provider: MarketDataProvider = Depends(get_provider)) -> dict:
    strategies = {s.name: s for s in all_strategies()}
    if strategy not in strategies:
        raise HTTPException(404, f"unknown strategy; available: {list(strategies)}")
    instrument = Instrument(symbol=symbol.upper())
    try:
        df = provider.intraday(instrument, interval="5m", lookback_days=lookback_days)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"data fetch failed: {exc}") from exc
    bt = Backtester(strategies[strategy], RiskParameters(capital=capital))
    report = bt.run(instrument, df)
    return {"symbol": instrument.symbol, "strategy": strategy,
            "bars": len(df), **report.to_dict()}
