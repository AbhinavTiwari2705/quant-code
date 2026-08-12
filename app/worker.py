"""Celery worker & beat schedule.

Runs the scanner every SCAN_INTERVAL_SECONDS during market hours and a
nightly retraining job. Start with:
  celery -A app.worker worker --beat --loglevel=info
"""
from __future__ import annotations

import logging
from datetime import datetime, time as dtime

from celery import Celery
from celery.schedules import crontab

from app.config import get_settings
from app.infrastructure.db.session import init_db

logger = logging.getLogger(__name__)
settings = get_settings()

try:
    init_db()  # creates tables if missing; safe/idempotent to call repeatedly
except Exception:  # noqa: BLE001 — don't block worker startup if Postgres is briefly unreachable
    logger.exception("init_db() failed at startup")

celery_app = Celery("intraday", broker=settings.redis_url, backend=settings.redis_url)
celery_app.conf.timezone = "Asia/Kolkata"
celery_app.conf.beat_schedule = {
    "scan-every-minute": {
        "task": "app.worker.scheduled_scan",
        "schedule": float(settings.scan_interval_seconds),
    },
    "telegram-digest": {
        "task": "app.worker.telegram_digest",
        "schedule": float(settings.telegram_interval_seconds),
    },
    "telegram-trending-digest": {
        "task": "app.worker.telegram_trending_digest",
        "schedule": crontab(hour=10, minute=0, day_of_week="mon-fri"),
    },
    "paper-check-exits": {
        "task": "app.worker.paper_check_exits",
        "schedule": float(settings.paper_check_interval_seconds),
    },
    "nightly-retrain": {
        "task": "app.worker.nightly_retrain",
        "schedule": 24 * 3600.0,
    },
}

MARKET_OPEN, MARKET_CLOSE = dtime(9, 15), dtime(15, 30)


def _market_is_open() -> bool:
    now = datetime.now()
    return now.weekday() < 5 and MARKET_OPEN <= now.time() <= MARKET_CLOSE


@celery_app.task
def scheduled_scan() -> dict:
    if not _market_is_open():
        return {"skipped": "market closed"}
    from app.api.deps import get_paper_book, get_scanner
    book = get_paper_book()
    closed = book.check_exits()
    result = get_scanner().run()
    opened = sum(1 for sig in result.top(10, by="confidence")
                if book.open_from_signal(sig) is not None)
    return {"signals": len(result.signals), "paper_opened": opened, "paper_closed": len(closed)}


@celery_app.task
def telegram_digest() -> dict:
    """Independent cadence (TELEGRAM_INTERVAL_SECONDS, default 30 min) so
    Telegram gets a periodic digest of top opportunities rather than a
    push on every scan-every-minute cycle. BUY-only (no shorts) with each
    signal's strategy backtested on that symbol so the win-rate travels
    with the recommendation, not just the live confidence score."""
    if not _market_is_open():
        return {"skipped": "market closed"}
    if not (settings.telegram_bot_token and settings.telegram_chat_id):
        return {"skipped": "telegram not configured"}
    from app.api.deps import get_provider, get_scanner
    from app.domain.models import Side
    from app.services.backtester import quick_backtest
    from app.services.strategies.base import all_strategies

    result = get_scanner().run()
    buys = [s for s in result.top(20, by="profit") if s.side == Side.BUY][:10]
    strategies = {s.name: s for s in all_strategies()}
    provider = get_provider()
    backtests = {
        id(sig): quick_backtest(provider, sig.instrument, strategies[sig.strategy])
        for sig in buys if sig.strategy in strategies
    }
    delivered = False
    if buys:
        from app.services.notifications import send_telegram_signals
        delivered = send_telegram_signals(buys, backtests, heading="📊 Signal Digest (every 30 min)")
    return {"signals_sent": len(buys), "telegram_delivered": delivered}


@celery_app.task
def telegram_trending_digest() -> dict:
    """Fires once daily at 10:00 IST (~45 min after open, enough bars for
    ADX to mean something) with full strategy + ML signals, narrowed to
    stocks currently in a strong trend — see Scanner.trending(). Same
    BUY-only + per-signal backtest treatment as telegram_digest."""
    if not _market_is_open():
        return {"skipped": "market closed"}
    if not (settings.telegram_bot_token and settings.telegram_chat_id):
        return {"skipped": "telegram not configured"}
    from app.api.deps import get_provider, get_scanner
    from app.domain.models import Side
    from app.services.backtester import quick_backtest
    from app.services.strategies.base import all_strategies

    result = get_scanner().trending(min_adx=25.0)
    buys = [s for s in result.top(20, by="profit") if s.side == Side.BUY][:10]
    strategies = {s.name: s for s in all_strategies()}
    provider = get_provider()
    backtests = {
        id(sig): quick_backtest(provider, sig.instrument, strategies[sig.strategy])
        for sig in buys if sig.strategy in strategies
    }
    delivered = False
    if buys:
        from app.services.notifications import send_telegram_signals
        delivered = send_telegram_signals(buys, backtests, heading="🔥 Trending Digest (daily, 10:00 IST)")
    return {"signals_sent": len(buys), "telegram_delivered": delivered}


@celery_app.task
def paper_check_exits() -> dict:
    """Lightweight — only fetches quotes for currently-open paper
    positions (no universe scan), so this can run far more often than
    scheduled_scan without touching the same rate limit."""
    if not _market_is_open():
        return {"skipped": "market closed"}
    from app.api.deps import get_paper_book
    closed = get_paper_book().check_exits()
    return {"paper_closed": len(closed)}


@celery_app.task
def nightly_retrain() -> dict:
    from scripts.train_model import main as train_main
    return train_main()
