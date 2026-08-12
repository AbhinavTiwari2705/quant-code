"""Model training and comparison.

Trains several classifiers with TIME-SERIES cross-validation (no random
shuffling — leakage kills trading models), compares them on ROC-AUC,
calibrates the winner's probabilities (isotonic), and persists it with
version metadata. XGBoost/LightGBM/CatBoost are used when installed;
sklearn models guarantee the pipeline always works on a fresh machine.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.ml.features import FEATURE_COLUMNS

logger = logging.getLogger(__name__)

MODEL_DIR = Path("models")


def candidate_models() -> dict[str, Pipeline]:
    models: dict[str, Pipeline] = {
        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, C=0.5)),
        ]),
        "random_forest": Pipeline([
            ("clf", RandomForestClassifier(
                n_estimators=300, max_depth=6, min_samples_leaf=25,
                n_jobs=-1, random_state=42)),
        ]),
        "gradient_boosting": Pipeline([
            ("clf", GradientBoostingClassifier(
                n_estimators=200, max_depth=3, learning_rate=0.05,
                subsample=0.8, random_state=42)),
        ]),
    }
    try:
        from xgboost import XGBClassifier
        models["xgboost"] = Pipeline([("clf", XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, eval_metric="logloss", random_state=42))])
    except ImportError:
        logger.info("xgboost not installed — skipping")
    try:
        from lightgbm import LGBMClassifier
        models["lightgbm"] = Pipeline([("clf", LGBMClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            subsample=0.8, random_state=42, verbose=-1))])
    except ImportError:
        logger.info("lightgbm not installed — skipping")
    try:
        from catboost import CatBoostClassifier
        models["catboost"] = Pipeline([("clf", CatBoostClassifier(
            iterations=300, depth=4, learning_rate=0.05, verbose=False,
            random_state=42))])
    except ImportError:
        logger.info("catboost not installed — skipping")
    return models


@dataclass
class TrainingReport:
    best_model: str = ""
    scores: dict[str, dict[str, float]] = field(default_factory=dict)
    feature_importance: dict[str, float] = field(default_factory=dict)
    trained_at: str = ""
    version: str = ""
    n_samples: int = 0
    positive_rate: float = 0.0


def evaluate_cv(model: Pipeline, X: pd.DataFrame, y: pd.Series,
                n_splits: int = 4) -> dict[str, float]:
    tscv = TimeSeriesSplit(n_splits=n_splits)
    aucs, f1s, precisions, recalls, accs = [], [], [], [], []
    for train_idx, test_idx in tscv.split(X):
        X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
        y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]
        if y_tr.nunique() < 2 or y_te.nunique() < 2:
            continue
        model.fit(X_tr, y_tr)
        proba = model.predict_proba(X_te)[:, 1]
        pred = (proba >= 0.5).astype(int)
        aucs.append(roc_auc_score(y_te, proba))
        f1s.append(f1_score(y_te, pred, zero_division=0))
        precisions.append(precision_score(y_te, pred, zero_division=0))
        recalls.append(recall_score(y_te, pred, zero_division=0))
        accs.append(accuracy_score(y_te, pred))
    if not aucs:
        return {"roc_auc": 0.5, "f1": 0.0, "precision": 0.0, "recall": 0.0, "accuracy": 0.0}
    return {
        "roc_auc": round(float(np.mean(aucs)), 4),
        "f1": round(float(np.mean(f1s)), 4),
        "precision": round(float(np.mean(precisions)), 4),
        "recall": round(float(np.mean(recalls)), 4),
        "accuracy": round(float(np.mean(accs)), 4),
    }


def extract_importance(model: Pipeline, columns: list[str]) -> dict[str, float]:
    clf = model.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        raw = clf.feature_importances_
    elif hasattr(clf, "coef_"):
        raw = np.abs(clf.coef_[0])
    else:
        return {}
    total = raw.sum() or 1.0
    return {c: round(float(v / total), 4)
            for c, v in sorted(zip(columns, raw), key=lambda kv: -kv[1])}


def train_and_select(X: pd.DataFrame, y: pd.Series,
                     direction: str = "BUY",
                     model_dir: Path = MODEL_DIR) -> TrainingReport:
    X = X[FEATURE_COLUMNS]
    report = TrainingReport(
        trained_at=datetime.utcnow().isoformat(),
        version=datetime.utcnow().strftime("%Y%m%d_%H%M%S"),
        n_samples=len(X),
        positive_rate=round(float(y.mean()), 4),
    )

    models = candidate_models()
    for name, model in models.items():
        report.scores[name] = evaluate_cv(model, X, y)
        logger.info("%s: %s", name, report.scores[name])

    report.best_model = max(report.scores, key=lambda k: report.scores[k]["roc_auc"])
    best = models[report.best_model]

    # Refit on all data, then calibrate probabilities (critical for
    # position sizing / confidence — raw tree scores are not probabilities).
    calibrated = CalibratedClassifierCV(best, method="isotonic",
                                        cv=TimeSeriesSplit(n_splits=3))
    calibrated.fit(X, y)
    best.fit(X, y)
    report.feature_importance = extract_importance(best, FEATURE_COLUMNS)

    model_dir.mkdir(parents=True, exist_ok=True)
    path = model_dir / f"model_{direction.lower()}_{report.version}.joblib"
    joblib.dump({"model": calibrated, "features": FEATURE_COLUMNS,
                 "direction": direction, "report": report.__dict__}, path)
    latest = model_dir / f"model_{direction.lower()}_latest.joblib"
    joblib.dump({"model": calibrated, "features": FEATURE_COLUMNS,
                 "direction": direction, "report": report.__dict__}, latest)
    (model_dir / f"report_{direction.lower()}_{report.version}.json").write_text(
        json.dumps(report.__dict__, indent=2, default=str))
    logger.info("Best model: %s (AUC %.4f) saved to %s",
                report.best_model, report.scores[report.best_model]["roc_auc"], path)
    return report
