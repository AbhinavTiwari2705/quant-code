"""Application configuration.

All settings come from environment variables (12-factor). Uses
pydantic-settings when available (validation + .env loading in the API
container); falls back to a plain dataclass so the quant core stays
importable in minimal environments (CI, notebooks).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # optional outside the API/worker containers (CI, notebooks)


def _env(key: str, default: str) -> str:
    return os.getenv(key, default)


@dataclass
class Settings:
    app_name: str = "Intraday AI Trading Assistant"
    environment: str = field(default_factory=lambda: _env("ENVIRONMENT", "development"))
    log_level: str = field(default_factory=lambda: _env("LOG_LEVEL", "INFO"))

    # Data
    redis_url: str = field(default_factory=lambda: _env("REDIS_URL", "redis://localhost:6379/0"))
    cache_dir: str = field(default_factory=lambda: _env("CACHE_DIR", ".cache"))
    database_url: str = field(default_factory=lambda: _env(
        "DATABASE_URL", "postgresql+psycopg://trader:trader@localhost:5432/intraday"))

    # Auth
    jwt_secret: str = field(default_factory=lambda: _env("JWT_SECRET", "change-me-in-production"))
    jwt_algorithm: str = "HS256"
    jwt_expiry_minutes: int = 720

    # Risk defaults (overridable per-user via API)
    default_capital: float = field(default_factory=lambda: float(_env("DEFAULT_CAPITAL", "100000")))
    default_risk_pct: float = field(default_factory=lambda: float(_env("DEFAULT_RISK_PCT", "1.0")))

    # Scanner
    scan_interval_seconds: int = field(default_factory=lambda: int(_env("SCAN_INTERVAL_SECONDS", "60")))
    scanner_max_workers: int = field(default_factory=lambda: int(_env("SCANNER_MAX_WORKERS", "8")))

    # Notifications (optional, free)
    telegram_bot_token: str = field(default_factory=lambda: _env("TELEGRAM_BOT_TOKEN", ""))
    telegram_chat_id: str = field(default_factory=lambda: _env("TELEGRAM_CHAT_ID", ""))
    telegram_interval_seconds: int = field(
        default_factory=lambda: int(_env("TELEGRAM_INTERVAL_SECONDS", "1800")))

    # Paper trading — how often OPEN positions are checked against the
    # current quote for target/stop/square-off. Deliberately separate from
    # scan_interval_seconds: checking a handful of open positions' quotes
    # is cheap, unlike a full universe scan, so it can run much more often.
    paper_check_interval_seconds: int = field(
        default_factory=lambda: int(_env("PAPER_CHECK_INTERVAL_SECONDS", "150")))


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings
