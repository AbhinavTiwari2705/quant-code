"""Paper trading endpoints.

Simulates actually taking the signals the engine produces — no real
money moves. /sync opens fresh top signals as paper positions and
resolves any open ones against the current quote; /performance answers
"if I had followed every signal this system gave me, what would have
happened" using the same metrics the backtester reports.
"""
from __future__ import annotations

from datetime import date

from fastapi import APIRouter, Depends, Query

from app.api.deps import get_paper_book, get_scanner
from app.domain.models import Trade
from app.services.paper_trader import PaperTradingBook
from app.services.scanner import Scanner

router = APIRouter()


def _trade_dict(t: Trade) -> dict:
    return {
        "symbol": t.instrument.symbol,
        "side": t.side.value,
        "strategy": t.strategy,
        "entry_time": t.entry_time.isoformat(),
        "entry_price": t.entry_price,
        "quantity": t.quantity,
        "stop_loss": t.stop_loss,
        "target": t.target,
        "exit_time": t.exit_time.isoformat() if t.exit_time else None,
        "exit_price": t.exit_price,
        "exit_reason": t.exit_reason,
        "pnl": round(t.pnl, 2) if not t.is_open else None,
        "is_open": t.is_open,
    }


@router.post("/sync")
def sync_paper_book(top: int = Query(10, ge=1, le=50),
                    sort_by: str = Query("confidence", pattern="^(confidence|profit)$"),
                    scanner: Scanner = Depends(get_scanner),
                    book: PaperTradingBook = Depends(get_paper_book)) -> dict:
    """Check open positions for target/stop/square-off first, then scan
    and open paper trades for fresh top signals. Call this repeatedly
    (e.g. every few minutes) to keep the book live during market hours."""
    closed = book.check_exits()
    result = scanner.run()
    opened = [t for sig in result.top(top, by=sort_by)
             if (t := book.open_from_signal(sig)) is not None]
    return {
        "scanned_signals": len(result.signals),
        "opened": [_trade_dict(t) for t in opened],
        "closed": [_trade_dict(t) for t in closed],
        "open_positions": len(book.open_trades),
        "disclaimer": "Simulated (paper) trades only — no real orders are placed.",
    }


@router.get("/positions")
def open_positions(book: PaperTradingBook = Depends(get_paper_book)) -> dict:
    return {"open_positions": [_trade_dict(t) for t in book.open_trades]}


@router.get("/trades")
def closed_trades(book: PaperTradingBook = Depends(get_paper_book)) -> dict:
    return {"closed_trades": [_trade_dict(t) for t in book.closed_trades]}


@router.get("/performance")
def performance(book: PaperTradingBook = Depends(get_paper_book)) -> dict:
    return book.performance()


@router.get("/daily")
def daily_performance(from_date: date | None = Query(None, alias="from"),
                      to_date: date | None = Query(None, alias="to"),
                      book: PaperTradingBook = Depends(get_paper_book)) -> dict:
    """Day-wise P&L / trade count, most recent day first. Filter with
    ?from=2026-07-22&to=2026-07-23 (both inclusive, both optional)."""
    return {"days": book.daily_performance(from_date=from_date, to_date=to_date)}
