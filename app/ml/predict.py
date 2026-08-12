"""Probability model wrapper used at inference time.

Loads the latest calibrated model per direction (BUY/SELL) and maps the
live feature snapshot into the training feature space. If no model file
exists yet (fresh install), predict_probability returns the neutral
prior and the SignalEngine falls back to rule scores — the system is
usable on day one and improves once `scripts/train_model.py` runs.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

MODEL_DIR = Path("models")

# live snapshot key -> training feature column
_SNAPSHOT_TO_FEATURE = {
    "rsi14": "rsi14",
    "adx": "adx",
    "bb_width": "bb_width",
    "rel_volume": "rel_volume",
    "ema_stack_bull": "ema_stack_bull",
}


class ProbabilityModel:
    def __init__(self, model_dir: Path = MODEL_DIR):
        self.model_dir = model_dir
        self._models: dict[str, dict] = {}
        self._load()

    def _load(self) -> None:
        import joblib
        for direction in ("buy", "sell"):
            path = self.model_dir / f"model_{direction}_latest.joblib"
            if path.exists():
                try:
                    self._models[direction.upper()] = joblib.load(path)
                    logger.info("Loaded %s model from %s", direction, path)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Could not load model %s: %s", path, exc)

    @property
    def is_trained(self) -> bool:
        return bool(self._models)

    def _vector(self, snapshot: dict[str, float], columns: list[str]) -> pd.DataFrame:
        close = snapshot.get("close", 0.0) or 1.0
        vw = snapshot.get("vwap", close) or close
        derived = {
            "ret_1": 0.0, "ret_3": 0.0, "ret_12": 0.0,  # unavailable live-lite; imputed neutral
            "macd_hist_n": snapshot.get("macd_hist", 0.0) / close,
            "atr_pct": snapshot.get("atr14", 0.0) / close * 100,
            "dist_vwap_pct": (close - vw) / vw * 100,
            "obv_slope_n": np.sign(snapshot.get("obv_slope", 0.0)),
            "hour": 11,
        }
        row = {}
        for col in columns:
            if col in _SNAPSHOT_TO_FEATURE.values():
                row[col] = snapshot.get(col, 0.0)
            else:
                row[col] = derived.get(col, 0.0)
        return pd.DataFrame([row], columns=columns)

    def predict_probability(self, snapshot: dict[str, float], side: str) -> float:
        bundle = self._models.get(side.upper())
        if bundle is None:
            return 0.5  # neutral prior — engine falls back to rule score blend
        try:
            X = self._vector(snapshot, bundle["features"])
            proba = float(bundle["model"].predict_proba(X)[0, 1])
            return min(max(proba, 0.01), 0.99)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Prediction failed (%s); returning neutral prior", exc)
            return 0.5

    def load_or_none(self) -> Optional["ProbabilityModel"]:
        return self if self.is_trained else None
