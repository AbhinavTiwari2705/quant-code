"""FastAPI application entrypoint.

Run: uvicorn app.main:app --reload
Docs: http://localhost:8000/docs (Swagger) and /redoc
"""
from __future__ import annotations

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import backtest, health, paper, scanner, signals, train
from app.config import get_settings
from app.infrastructure.db.session import init_db

settings = get_settings()
logging.basicConfig(
    level=settings.log_level,
    format="%(asctime)s %(levelname)s %(name)s :: %(message)s",
)

try:
    init_db()  # creates tables if missing; safe/idempotent to call repeatedly
except Exception:  # noqa: BLE001 — don't block API startup if Postgres is briefly unreachable
    logging.getLogger(__name__).exception("init_db() failed at startup")

app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
    description=(
        "Probability-based intraday signal generation for NSE stocks. "
        "All outputs are statistical estimates, not guarantees — nothing "
        "here is financial advice. Use paper trading first."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router, tags=["health"])
app.include_router(signals.router, prefix="/api/v1/signals", tags=["signals"])
app.include_router(scanner.router, prefix="/api/v1/scanner", tags=["scanner"])
app.include_router(backtest.router, prefix="/api/v1/backtest", tags=["backtest"])
app.include_router(train.router, prefix="/api/v1/train", tags=["training"])
app.include_router(paper.router, prefix="/api/v1/paper", tags=["paper-trading"])
