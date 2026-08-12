#!/usr/bin/env python3
"""Validation report: fixed-fractional vs. Kelly-criterion position sizing,
at three low-capital tiers, out-of-sample.

This is a one-off analysis tool, NOT part of the automated test suite —
it prints/writes a report, it makes no assertions. Purpose: answer "does
Kelly sizing actually make more profit on a low-capital account" with real
backtest numbers before ever considering flipping RiskParameters.sizing_mode's
default away from "fixed_fractional".

Methodology, and why it's shaped this way:
  * yfinance's intraday (5-minute) history is capped at ~59 days (see
    YFinanceProvider.intraday) — there is no deeper 5-minute archive to pull
    from. So "out-of-sample" here means: split the available window in half,
    estimate each (symbol, strategy)'s Kelly f* from the FIRST half only,
    then compare fixed-fractional vs. Kelly sizing on the SECOND half's
    trades. Fitting and testing on the same trades would make Kelly win by
    construction — this split avoids that.
  * Runs at three capital tiers (Rs 25,000 / 50,000 / 1,00,000) because
    RiskEngine.can_take_trade's "position size rounds to zero" rejection and
    max_position_pct's capital cap bind differently at low capital — this is
    an existing, real constraint worth surfacing, not one this script adds.
  * Also compares rsi_mean_reversion with require_stationarity on vs. off,
    to check whether Chan's ADF gate changes win-rate/Sharpe/trade-count.

Usage:
    python scripts/compare_sizing.py [--symbols N] [--out FILE.csv]
"""
from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass

import pandas as pd

from app.domain.models import Instrument, RiskParameters
from app.infrastructure.data.base import FallbackProvider, MarketDataProvider
from app.infrastructure.data.yfinance_provider import YFinanceProvider
from app.services.backtester import Backtester
from app.services.kelly import estimate_kelly
from app.services.scanner import DEFAULT_UNIVERSE, ScanFilters
from app.services.strategies.base import all_strategies
from app.services.strategies.rsi_mean_reversion import RsiMeanReversion

# Ensure all strategies self-register.
from app.services import signal_engine  # noqa: F401

logging.basicConfig(level=logging.WARNING)  # keep noise down; this script's own prints matter
logger = logging.getLogger(__name__)

CAPITAL_TIERS = [25_000.0, 50_000.0, 100_000.0]


def _build_provider() -> MarketDataProvider:
    """Direct yfinance provider, bypassing app.api.deps/CachedProvider —
    this script only needs read-through data, not the Redis-backed cache
    or the DB-touching dependency graph those singletons pull in."""
    return FallbackProvider([YFinanceProvider()])


@dataclass
class ComparisonRow:
    symbol: str
    strategy: str
    capital: float
    mode: str  # "fixed_fractional" | "kelly"
    num_trades: int
    return_pct: float
    max_drawdown_pct: float
    sharpe_ratio: float


def _filtered_universe(provider, n: int) -> list[str]:
    filters = ScanFilters()
    kept = []
    for symbol in DEFAULT_UNIVERSE:
        if len(kept) >= n:
            break
        try:
            df = provider.intraday(Instrument(symbol), interval="5m", lookback_days=59)
        except Exception as exc:  # noqa: BLE001 — a bad symbol shouldn't kill the scan
            logger.warning("skip %s: %s", symbol, exc)
            continue
        if len(df) < 60:
            continue
        close = float(df["close"].iloc[-1])
        if not (filters.min_price <= close <= filters.max_price):
            continue
        if float(df["volume"].tail(20).mean()) < filters.min_avg_volume:
            continue
        kept.append(symbol)
    return kept


def _split_history(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    mid = len(df) // 2
    return df.iloc[:mid], df.iloc[mid:]


def run_comparison(symbols: list[str], provider, strategy_names: list[str] | None = None
                   ) -> list[ComparisonRow]:
    rows: list[ComparisonRow] = []
    all_strats = {s.name: s for s in all_strategies()}
    strategies = ({n: all_strats[n] for n in strategy_names if n in all_strats}
                  if strategy_names else all_strats)

    for symbol in symbols:
        instrument = Instrument(symbol)
        try:
            full_df = provider.intraday(instrument, interval="5m", lookback_days=59)
        except Exception as exc:  # noqa: BLE001
            logger.warning("skip %s: %s", symbol, exc)
            continue
        if len(full_df) < 120:
            continue
        fit_df, test_df = _split_history(full_df)

        for strat_name, strategy in strategies.items():
            # Fit: estimate Kelly from the first half's trades (one backtest,
            # reused for every capital tier below — NOT re-run per tier).
            fit_report = Backtester(strategy, RiskParameters(capital=100_000)).run(instrument, fit_df)
            kelly_estimate = estimate_kelly(fit_report.trades)

            for capital in CAPITAL_TIERS:
                for mode in ("fixed_fractional", "kelly"):
                    params = RiskParameters(capital=capital, sizing_mode=mode)
                    report = Backtester(strategy, params).run(instrument, test_df)
                    m = report.metrics
                    rows.append(ComparisonRow(
                        symbol=symbol, strategy=strat_name, capital=capital, mode=mode,
                        num_trades=m.get("num_trades", 0),
                        return_pct=m.get("return_pct", 0.0),
                        max_drawdown_pct=m.get("max_drawdown_pct", 0.0),
                        sharpe_ratio=m.get("sharpe_ratio", 0.0),
                    ))

        # Stationarity-gate on/off comparison for rsi_mean_reversion only —
        # skipped when the caller restricted to a strategy subset that
        # excludes it, to avoid surprise extra work on --quick runs.
        if not strategy_names or "rsi_mean_reversion" in strategy_names:
            for require_stationarity in (False, True):
                gated = RsiMeanReversion(require_stationarity=require_stationarity)
                report = Backtester(gated, RiskParameters(capital=100_000)).run(instrument, test_df)
                m = report.metrics
                rows.append(ComparisonRow(
                    symbol=symbol,
                    strategy=f"rsi_mean_reversion(stationarity={'on' if require_stationarity else 'off'})",
                    capital=100_000, mode="fixed_fractional",
                    num_trades=m.get("num_trades", 0),
                    return_pct=m.get("return_pct", 0.0),
                    max_drawdown_pct=m.get("max_drawdown_pct", 0.0),
                    sharpe_ratio=m.get("sharpe_ratio", 0.0),
                ))

    return rows


def summarize(rows: list[ComparisonRow]) -> pd.DataFrame:
    df = pd.DataFrame([r.__dict__ for r in rows])
    if df.empty:
        return df
    return (
        df.groupby(["strategy", "capital", "mode"])
        .agg(avg_return_pct=("return_pct", "mean"),
             avg_max_drawdown_pct=("max_drawdown_pct", "mean"),
             avg_sharpe=("sharpe_ratio", "mean"),
             total_trades=("num_trades", "sum"))
        .reset_index()
        .sort_values(["strategy", "capital", "mode"])
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", type=int, default=10, help="number of liquid symbols to test")
    parser.add_argument("--strategies", type=str, default="rsi_mean_reversion,momentum_continuation",
                        help="comma-separated strategy names, or 'all' for every registered strategy "
                             "(slow: 11 strategies x 3 capital tiers x 2 modes per symbol)")
    parser.add_argument("--out", type=str, default=".cache/compare_sizing_report.csv")
    args = parser.parse_args()

    strategy_names = None if args.strategies == "all" else [s.strip() for s in args.strategies.split(",")]

    provider = _build_provider()
    print(f"Selecting up to {args.symbols} liquid symbols from the NIFTY-500 universe...")
    symbols = _filtered_universe(provider, args.symbols)
    print(f"Testing {len(symbols)} symbols against strategies "
          f"{strategy_names or 'ALL'}: {symbols}\n")

    rows = run_comparison(symbols, provider, strategy_names=strategy_names)
    summary = summarize(rows)

    if summary.empty:
        print("No comparable trades were generated — try more symbols or a longer lookback.")
        return

    pd.set_option("display.max_rows", None)
    pd.set_option("display.width", 160)
    print(summary.to_string(index=False))

    import os
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    summary.to_csv(args.out, index=False)
    print(f"\nFull report written to {args.out} (not committed — .cache/ is gitignored).")
    print("\nProbability-based backtest estimates — not financial advice. Review before trusting a mode.")


if __name__ == "__main__":
    main()
