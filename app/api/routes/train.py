"""Model training endpoints.

Wraps scripts/train_model.py so it can be triggered on demand without
blocking the request — training pools ~20 symbols x 55 days of 5-min
history and cross-validates several classifiers, which takes a while.
State is kept in-process (single dict, lock-guarded); fine for a
single-instance dev/API deployment, same persistence tier as the rest
of Phase 1 (see README roadmap — DB-backed job tracking is Phase 2).
"""
from __future__ import annotations

import logging
import threading
from datetime import datetime
from typing import Optional

from fastapi import APIRouter, BackgroundTasks, HTTPException, Query

logger = logging.getLogger(__name__)
router = APIRouter()

_lock = threading.Lock()
_state: dict = {
    "status": "idle",       # idle | running | completed | failed
    "started_at": None,
    "finished_at": None,
    "result": None,
    "error": None,
}


def _run_training(days: int, symbols: Optional[list[str]]) -> None:
    from scripts.train_model import main as train_main
    with _lock:
        _state.update(status="running", started_at=datetime.utcnow().isoformat(),
                      finished_at=None, result=None, error=None)
    try:
        result = train_main(days=days, symbols=symbols)
        with _lock:
            _state.update(status="completed", finished_at=datetime.utcnow().isoformat(),
                          result=result)
    except Exception as exc:  # noqa: BLE001 — surface via /status, don't crash the worker
        logger.exception("Background training failed: %s", exc)
        with _lock:
            _state.update(status="failed", finished_at=datetime.utcnow().isoformat(),
                          error=str(exc))


@router.post("/run")
def start_training(background_tasks: BackgroundTasks,
                   days: int = Query(55, ge=5, le=59),
                   symbols: Optional[list[str]] = Query(
                       None, description="Repeat as ?symbols=RELIANCE&symbols=TCS; "
                                         "defaults to the first 20 universe symbols")) -> dict:
    with _lock:
        if _state["status"] == "running":
            raise HTTPException(409, "training already in progress — check /api/v1/train/status")
    background_tasks.add_task(_run_training, days, symbols)
    return {
        "status": "started",
        "days": days,
        "symbols": symbols or "default (first 20 universe symbols)",
        "poll": "/api/v1/train/status",
    }


@router.get("/status")
def training_status() -> dict:
    with _lock:
        return dict(_state)
