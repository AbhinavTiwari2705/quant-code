"""Scanner endpoints — scan the universe and return ranked opportunities."""
from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from app.api.deps import get_scanner
from app.services.scanner import Scanner

router = APIRouter()


@router.post("/run")
def run_scan(top: int = Query(10, ge=1, le=50),
             sort_by: str = Query("confidence", pattern="^(confidence|profit)$",
                                  description="Rank by rule/model confidence, or by estimated profit at target1"),
             scanner: Scanner = Depends(get_scanner)) -> dict:
    """Synchronous scan (production uses the Celery beat schedule)."""
    result = scanner.run()
    return {
        "started_at": result.started_at.isoformat(),
        "finished_at": result.finished_at.isoformat(),
        "universe_size": result.universe_size,
        "filtered_out": result.filtered_out,
        "errors": result.errors,
        "sort_by": sort_by,
        "top_signals": [s.to_dict() for s in result.top(top, by=sort_by)],
        "disclaimer": "Probability-based estimates, not financial advice.",
    }


@router.get("/trending")
def trending_stocks(top: int = Query(10, ge=1, le=50),
                    min_adx: float = Query(25.0, ge=0, le=100,
                                           description="ADX threshold to call a stock 'trending'"),
                    sort_by: str = Query("confidence", pattern="^(confidence|profit)$"),
                    scanner: Scanner = Depends(get_scanner)) -> dict:
    """Same full strategy + ML analysis as /run, narrowed to stocks
    currently in a strong trend (ADX >= min_adx) — every result here
    comes with entry/stop/target/confidence, not just a trend label."""
    result = scanner.trending(min_adx=min_adx)
    return {
        "min_adx": min_adx,
        "universe_size": result.universe_size,
        "filtered_out": result.filtered_out,
        "errors": result.errors,
        "sort_by": sort_by,
        "trending_signals": [s.to_dict() for s in result.top(top, by=sort_by)],
        "disclaimer": "Probability-based estimates, not financial advice.",
    }
