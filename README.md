# Intraday AI Trading Assistant (NSE)

Probability-based intraday signal generation for the Indian stock market. Free data sources only (yfinance primary, adapter pattern for swapping providers), clean architecture, fully tested quant core.

> **Disclaimer:** this system produces statistical estimates, not predictions. Nothing it outputs is financial advice. Intraday trading carries substantial risk of loss — most retail intraday traders lose money (SEBI's own studies put it around 7 in 10). Run it in paper-trading mode first, and only ever risk capital you can afford to lose.

## What a signal looks like

```
BUY RELIANCE (vwap_breakout)
Entry: ₹2910.00   SL: ₹2892.00
T1: ₹2937.00   T2: ₹2955.00   T3: ₹2973.00
R:R 1.5 | Confidence 78.4% | P(win) 0.63
Qty 8 | Allocation ₹23,280
Exit by 11:40
Reasons: Price above VWAP; Bullish EMA stack (9>21); Above-average volume;
         MACD histogram positive; Trend strength ADX > 20
```

Confidence is a transparent blend: `100 × (0.5 × rule_score + 0.5 × calibrated_model_probability)`. Before a model is trained the engine honestly falls back to rule scores — it never invents probabilities.

## Quick start (local, no Docker)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

# Run tests (the quant core is fully covered)
pytest tests/ -v

# One-off scan from the CLI (market hours give best results)
python scripts/run_scan.py

# Train the ML models on ~55 days of 5-min NSE history (free via yfinance)
python scripts/train_model.py

# Start the API
uvicorn app.main:app --reload      # Swagger at http://localhost:8000/docs
```

## Quick start (Docker)

```bash
cp .env.example .env
docker compose up --build
# api      → http://localhost:8000/docs
# worker   → scans every 60s during market hours, retrains nightly
```

## API

| Endpoint | What it does |
|---|---|
| `GET /health` | liveness |
| `GET /api/v1/signals/{symbol}` | run all strategies on one symbol |
| `POST /api/v1/scanner/run?top=10` | scan the universe, return ranked signals |
| `POST /api/v1/backtest/{symbol}?strategy=vwap_breakout&lookback_days=30` | backtest a strategy on real history |

## Architecture

```
app/
├── domain/            # pure models: Signal, Trade, RiskParameters (no framework deps)
├── services/
│   ├── indicators.py  # 15+ indicators, pandas-only (no TA-Lib binary pain)
│   ├── strategies/    # Strategy ABC + registry; vwap_breakout, ORB, momentum
│   ├── signal_engine.py  # strategies → ML probability → confidence → risk sizing
│   ├── risk_engine.py    # fixed-fractional sizing, cost model, daily limits
│   ├── scanner.py        # universe scan, liquidity filters, ranking
│   ├── backtester.py     # event-driven, no lookahead, conservative fills
│   └── notifications.py  # Telegram (free)
├── ml/
│   ├── features.py    # vectorised features + triple-barrier labels
│   ├── train.py       # trains LR/RF/GB (+XGB/LGBM/CatBoost if installed),
│   │                  # time-series CV, picks best by ROC-AUC, isotonic calibration
│   └── predict.py     # loads latest model; neutral prior if untrained
├── infrastructure/
│   ├── data/          # MarketDataProvider ABC, yfinance adapter, fallback chain,
│   │                  # retry w/ backoff, rate limiter, Redis+local 2-tier cache
│   └── db/            # SQLAlchemy models (signals/trades/backtests/model_metrics)
├── api/               # FastAPI routes + dependency injection
├── worker.py          # Celery beat: minute scans in market hours, nightly retrain
├── config.py          # 12-factor env config
└── main.py
tests/                 # 40 tests: indicators, risk, strategies, backtester, ML, engine
```

### Design decisions worth knowing

* **Adapter pattern for data.** Everything depends on `MarketDataProvider`. yfinance is primary (free, keyless, best NSE intraday coverage); adding Alpha Vantage/Twelve Data means one new adapter dropped into `FallbackProvider`'s chain — zero strategy changes.
* **Two-tier cache.** Redis when reachable, local parquet otherwise. Free APIs are rate-limited; caching is what makes a 50–500 symbol per-minute scan feasible.
* **Triple-barrier labelling.** The model is trained to answer the question the trader actually asks — "will this hit +1.5 ATR before −1.2 ATR within the horizon?" — not "will price go up".
* **Time-series CV + isotonic calibration.** Random-shuffle CV leaks future into past and produces fantasy AUCs. Calibration matters because raw tree scores aren't probabilities, and sizing decisions consume these numbers.
* **Conservative backtest fills.** Entry at next bar's open, stops checked before targets, gaps fill at the open. Optimistic fill models are the #1 source of strategies that "work" in backtests and bleed live.
* **Feature parity.** Live snapshot features and training features come from the same indicator code, so the model sees the same world in training and serving.

## Configuration

All via environment variables — see `.env.example`. Risk defaults (`DEFAULT_CAPITAL`, `DEFAULT_RISK_PCT`) plus per-request overrides on the backtest endpoint. Brokerage/taxes/slippage are modelled in `RiskParameters` and included in every estimated P&L.

## Roadmap (subsequent phases)

- **Phase 2 — Persistence & auth:** wire SignalRow/TradeRow repositories into the scan loop, JWT auth + roles, paper-trading executor that tracks open signals to resolution, Alembic migrations.
- **Phase 3 — React frontend:** dashboard, scanner view, charts (TradingView Lightweight Charts), positions, analytics, settings; WebSocket live updates.
- **Phase 4 — Breadth:** news/sentiment pipeline (GNews/Reddit free tiers), NIFTY/BANKNIFTY/VIX regime filters, sector-strength ranking, more strategies (gap-and-go, reversal), LSTM/Transformer experiments, deep hyperparameter search.

## Testing

```bash
pytest tests/ -v --cov=app
```

40 tests cover indicator math (including VWAP daily reset and supertrend direction), risk sizing/limits/costs, strategy signal geometry (stop < entry < targets for longs, mirrored for shorts, across dozens of random market seeds), backtester lifecycle (square-off enforcement, cost impact, metric math), and the ML pipeline end-to-end (labelling, training, model selection, calibrated prediction, untrained fallback).
