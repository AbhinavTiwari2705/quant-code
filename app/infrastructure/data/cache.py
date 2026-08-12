"""Two-tier cache: Redis if reachable, local parquet/JSON files otherwise.

Free APIs have tight rate limits; caching intraday frames for 60s and
daily frames for hours cuts request volume by an order of magnitude and
lets the scanner cover hundreds of symbols.
"""
from __future__ import annotations

import hashlib
import io
import json
import logging
import time
from pathlib import Path
from typing import Optional

import pandas as pd

from app.domain.models import Instrument
from app.infrastructure.data.base import MarketDataProvider

logger = logging.getLogger(__name__)


class LocalCache:
    def __init__(self, root: str = ".cache"):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str, suffix: str) -> Path:
        digest = hashlib.sha256(key.encode()).hexdigest()[:24]
        return self.root / f"{digest}{suffix}"

    def get_frame(self, key: str, ttl: int) -> Optional[pd.DataFrame]:
        path = self._path(key, ".parquet")
        if path.exists() and time.time() - path.stat().st_mtime < ttl:
            try:
                return pd.read_parquet(path)
            except Exception:  # noqa: BLE001
                path.unlink(missing_ok=True)
        return None

    def set_frame(self, key: str, df: pd.DataFrame) -> None:
        try:
            df.to_parquet(self._path(key, ".parquet"))
        except Exception as exc:  # noqa: BLE001 — pyarrow missing etc.
            logger.debug("Local frame cache write skipped: %s", exc)

    def get_json(self, key: str, ttl: int) -> Optional[dict]:
        path = self._path(key, ".json")
        if path.exists() and time.time() - path.stat().st_mtime < ttl:
            return json.loads(path.read_text())
        return None

    def set_json(self, key: str, value: dict) -> None:
        self._path(key, ".json").write_text(json.dumps(value))


class RedisCache:
    def __init__(self, url: str):
        import redis  # local import; optional dependency
        self.client = redis.Redis.from_url(url, socket_connect_timeout=2)
        self.client.ping()

    def get_frame(self, key: str, ttl: int) -> Optional[pd.DataFrame]:
        raw = self.client.get(key)
        if raw:
            return pd.read_parquet(io.BytesIO(raw))
        return None

    def set_frame(self, key: str, df: pd.DataFrame, ttl: int = 300) -> None:
        buf = io.BytesIO()
        df.to_parquet(buf)
        self.client.setex(key, ttl, buf.getvalue())

    def get_json(self, key: str, ttl: int) -> Optional[dict]:
        raw = self.client.get(key)
        return json.loads(raw) if raw else None

    def set_json(self, key: str, value: dict, ttl: int = 60) -> None:
        self.client.setex(key, ttl, json.dumps(value))


class CachedProvider(MarketDataProvider):
    """Decorator around any provider adding transparent caching."""

    name = "cached"

    TTL = {"intraday": 60, "daily": 6 * 3600, "quote": 15}

    def __init__(self, inner: MarketDataProvider, redis_url: Optional[str] = None,
                 cache_dir: str = ".cache"):
        self.inner = inner
        self.local = LocalCache(cache_dir)
        self.redis: Optional[RedisCache] = None
        if redis_url:
            try:
                self.redis = RedisCache(redis_url)
                logger.info("Redis cache connected")
            except Exception as exc:  # noqa: BLE001
                logger.warning("Redis unavailable (%s); using local cache only", exc)

    def _cached_frame(self, key: str, ttl: int, fetch) -> pd.DataFrame:
        if self.redis:
            try:
                hit = self.redis.get_frame(key, ttl)
                if hit is not None:
                    return hit
            except Exception:  # noqa: BLE001
                pass
        hit = self.local.get_frame(key, ttl)
        if hit is not None:
            return hit
        df = fetch()
        self.local.set_frame(key, df)
        if self.redis:
            try:
                self.redis.set_frame(key, df, ttl)
            except Exception:  # noqa: BLE001
                pass
        return df

    def intraday(self, instrument: Instrument, interval: str = "5m",
                 lookback_days: int = 5) -> pd.DataFrame:
        key = f"intraday:{instrument.yahoo_symbol}:{interval}:{lookback_days}"
        return self._cached_frame(key, self.TTL["intraday"],
                                  lambda: self.inner.intraday(instrument, interval, lookback_days))

    def daily(self, instrument: Instrument, lookback_days: int = 400) -> pd.DataFrame:
        key = f"daily:{instrument.yahoo_symbol}:{lookback_days}"
        return self._cached_frame(key, self.TTL["daily"],
                                  lambda: self.inner.daily(instrument, lookback_days))

    def quote(self, instrument: Instrument) -> dict:
        key = f"quote:{instrument.yahoo_symbol}"
        hit = self.local.get_json(key, self.TTL["quote"])
        if hit:
            return hit
        q = self.inner.quote(instrument)
        self.local.set_json(key, q)
        return q
