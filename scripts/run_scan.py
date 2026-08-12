#!/usr/bin/env python3
"""CLI scan — prints today's ranked opportunities without the API."""
from __future__ import annotations

import logging

from app.api.deps import get_scanner
from app.services.notifications import format_signal

logging.basicConfig(level=logging.INFO)

if __name__ == "__main__":
    result = get_scanner().run()
    print(f"\nScanned {result.universe_size} symbols "
          f"({result.filtered_out} filtered, {result.errors} errors)\n")
    top = result.top(10)
    if not top:
        print("No qualifying setups right now.")
    for i, sig in enumerate(top, 1):
        print(f"#{i}\n{format_signal(sig)}\n")
    print("Probability-based estimates — not financial advice. Paper trade first.")
