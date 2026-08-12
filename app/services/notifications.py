"""Notifications — Telegram (free) first; email/desktop pluggable."""
from __future__ import annotations

import logging
from typing import Optional

import requests

from app.config import get_settings
from app.domain.models import Signal

logger = logging.getLogger(__name__)


def format_signal(s: Signal, backtest: Optional[dict] = None) -> str:
    d = s.to_dict()
    lines = [
        f"*{d['recommendation']} {d['symbol']}* ({d['strategy']})",
        f"Entry: ₹{d['entry']}  SL: ₹{d['stop_loss']}",
        f"T1: ₹{d['target1']}  T2: ₹{d['target2']}" + (f"  T3: ₹{d['target3']}" if d['target3'] else ""),
        f"R:R {d['risk_reward']} | Conf {d['confidence']}% | P(win) {d['probability_of_success']}",
        f"Qty {d['quantity']} | Alloc ₹{d['capital_allocation']}",
        f"Sell by {d['expected_exit_time']} (square-off)",
    ]
    if backtest is not None and backtest.get("num_trades", 0) > 0:
        lines.append(
            f"Backtest ({backtest['num_trades']} trades, {backtest['lookback_days']}d): "
            f"win rate {backtest['win_rate'] * 100:.0f}%, avg P&L ₹{backtest['expectancy']}"
        )
    lines.append("Reasons: " + "; ".join(d["reasons"]))
    return "\n".join(lines)


def send_telegram_signals(signals: list[Signal], backtests: Optional[dict[int, dict]] = None,
                          heading: Optional[str] = None) -> bool:
    """Returns True only if Telegram confirmed delivery (ok=true) — a bad
    chat_id or token gets a 200/400 response, not a network exception, so
    callers need this to actually know whether the message landed.
    `backtests`, if given, maps id(signal) -> that strategy's historical
    stats dict (see backtest_lookup.quick_backtest). `heading`, if given,
    is prefixed so different digests (e.g. the daily trending one) read as
    visually distinct from each other in the chat."""
    s = get_settings()
    if not (s.telegram_bot_token and s.telegram_chat_id):
        logger.info("Telegram not configured; skipping notification")
        return False
    url = f"https://api.telegram.org/bot{s.telegram_bot_token}/sendMessage"
    backtests = backtests or {}
    text = "\n\n".join(format_signal(sig, backtests.get(id(sig))) for sig in signals[:10])
    if heading:
        text = f"*{heading}*\n\n{text}"
    text += "\n\n_Probability-based estimates, not financial advice._"
    try:
        resp = requests.post(url, json={"chat_id": s.telegram_chat_id, "text": text,
                                        "parse_mode": "Markdown"}, timeout=10)
        body = resp.json()
        if not body.get("ok"):
            logger.warning("Telegram rejected message: %s", body.get("description"))
        return bool(body.get("ok"))
    except requests.RequestException as exc:
        logger.warning("Telegram send failed: %s", exc)
        return False
