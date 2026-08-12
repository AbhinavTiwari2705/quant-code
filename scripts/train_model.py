#!/usr/bin/env python3
"""Train and select the best probability model from real NSE history.

Usage: python scripts/train_model.py [--days 55] [--symbols RELIANCE TCS ...]
Pools intraday history across liquid symbols, builds triple-barrier
datasets for BUY and SELL, trains/compares all candidate models, and
saves the calibrated winner to models/.
"""
from __future__ import annotations

import argparse
import logging

import pandas as pd

from app.api.deps import get_provider
from app.domain.models import Instrument
from app.ml.features import build_dataset
from app.ml.train import train_and_select
from app.services.scanner import DEFAULT_UNIVERSE

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("train")


def main(days: int = 55, symbols: list[str] | None = None) -> dict:
    provider = get_provider()
    symbols = symbols or DEFAULT_UNIVERSE[:20]
    out = {}
    for direction in ("BUY", "SELL"):
        xs, ys = [], []
        for symbol in symbols:
            try:
                df = provider.intraday(Instrument(symbol), interval="5m", lookback_days=days)
                X, y = build_dataset(df, direction)
                xs.append(X)
                ys.append(y)
                logger.info("%s: %d samples (%s)", symbol, len(X), direction)
            except Exception as exc:  # noqa: BLE001
                logger.warning("skip %s: %s", symbol, exc)
        if not xs:
            logger.error("no data collected — aborting")
            return {"error": "no data"}
        X_all, y_all = pd.concat(xs), pd.concat(ys)
        report = train_and_select(X_all, y_all, direction)
        out[direction] = {"best": report.best_model,
                          "auc": report.scores[report.best_model]["roc_auc"]}
    logger.info("Training complete: %s", out)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--days", type=int, default=55)
    p.add_argument("--symbols", nargs="*", default=None)
    args = p.parse_args()
    main(args.days, args.symbols)
