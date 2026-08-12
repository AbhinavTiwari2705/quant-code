"""Signal endpoints — evaluate a single symbol on demand."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from app.api.deps import get_signal_engine
from app.domain.models import Instrument
from app.services.signal_engine import SignalEngine

router = APIRouter()


@router.get("/{symbol}")
def evaluate_symbol(symbol: str,
                    engine: SignalEngine = Depends(get_signal_engine)) -> dict:
    """Run all strategies on one NSE symbol and return any signals."""
    instrument = Instrument(symbol=symbol.upper())
    try:
        signals = engine.evaluate_instrument(instrument)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"data fetch failed: {exc}") from exc
    return {
        "symbol": instrument.symbol,
        "signals": [s.to_dict() for s in signals],
        "count": len(signals),
        "disclaimer": "Probability-based estimates, not financial advice.",
    }
