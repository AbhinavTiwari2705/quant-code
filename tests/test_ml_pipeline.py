"""ML pipeline tests — labelling logic, training, prediction interface."""
import numpy as np
import pandas as pd

from app.ml.features import FEATURE_COLUMNS, build_dataset, build_feature_frame, triple_barrier_labels
from app.ml.predict import ProbabilityModel
from app.ml.train import train_and_select
from tests.conftest import make_intraday


def test_feature_frame_has_expected_columns(flat_df):
    X = build_feature_frame(flat_df)
    assert list(X.columns) == FEATURE_COLUMNS


def test_triple_barrier_labels_binary(flat_df):
    y = triple_barrier_labels(flat_df).dropna()
    assert set(y.unique()) <= {0.0, 1.0}


def test_labels_favor_direction_of_trend():
    up = make_intraday(days=10, trend=0.002, vol=0.001, seed=5)
    down = make_intraday(days=10, trend=-0.002, vol=0.001, seed=5)
    y_up = triple_barrier_labels(up, "BUY").dropna().mean()
    y_down = triple_barrier_labels(down, "BUY").dropna().mean()
    assert y_up > y_down


def test_train_select_and_predict(tmp_path):
    df = make_intraday(days=25, trend=0.0008, vol=0.002, seed=1)
    X, y = build_dataset(df, "BUY")
    assert len(X) > 200
    report = train_and_select(X, y, "BUY", model_dir=tmp_path)
    assert report.best_model in report.scores
    assert 0 <= report.scores[report.best_model]["roc_auc"] <= 1
    assert report.feature_importance

    model = ProbabilityModel(model_dir=tmp_path)
    assert model.is_trained
    snap = {"close": 100, "vwap": 99.5, "rsi14": 60, "adx": 28, "atr14": 0.8,
            "bb_width": 0.02, "rel_volume": 1.5, "ema_stack_bull": 1.0,
            "macd_hist": 0.1, "obv_slope": 100.0}
    p = model.predict_probability(snap, "BUY")
    assert 0.01 <= p <= 0.99


def test_untrained_model_returns_neutral(tmp_path):
    model = ProbabilityModel(model_dir=tmp_path)
    assert not model.is_trained
    assert model.predict_probability({}, "BUY") == 0.5
