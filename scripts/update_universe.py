#!/usr/bin/env python3
"""Refresh the trading universe from NSE's public index constituent CSV.

Usage: python scripts/update_universe.py [--index nifty500|nifty100]
Writes app/services/universe_nifty500.txt (one symbol per line), which
Scanner loads at import time, falling back to a small curated list if
the file is missing. Re-run this every so often — NSE reconstitutes
indices roughly twice a year, so symbols do drop in/out over time.
"""
from __future__ import annotations

import argparse
import csv
import io
import logging
from pathlib import Path

import requests

logger = logging.getLogger("update_universe")

NSE_INDEX_URLS = {
    "nifty500": "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv",
    "nifty100": "https://nsearchives.nseindia.com/content/indices/ind_nifty100list.csv",
}
OUTPUT_PATH = Path(__file__).resolve().parent.parent / "app" / "services" / "universe_nifty500.txt"


def fetch_symbols(index: str = "nifty500") -> list[str]:
    resp = requests.get(NSE_INDEX_URLS[index], headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
    resp.raise_for_status()
    reader = csv.DictReader(io.StringIO(resp.text))
    return sorted({row["Symbol"].strip() for row in reader if row.get("Symbol", "").strip()})


def main(index: str = "nifty500") -> int:
    symbols = fetch_symbols(index)
    OUTPUT_PATH.write_text("\n".join(symbols) + "\n")
    logger.info("Wrote %d symbols to %s", len(symbols), OUTPUT_PATH)
    return len(symbols)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--index", choices=list(NSE_INDEX_URLS), default="nifty500")
    args = p.parse_args()
    count = main(args.index)
    print(f"Universe updated: {count} symbols ({args.index})")
