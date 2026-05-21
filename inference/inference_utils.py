"""Shared inference helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = ROOT / "models" / "credit_model.json"
FEATURE_COLUMNS_PATH = ROOT / "models" / "feature_columns.json"

TARGET_COL = "SeriousDlqin2yrs"
ID_COLS = {"Id", "ID", "id", "Unnamed: 0"}


def load_feature_columns() -> list[str]:
    import json

    if FEATURE_COLUMNS_PATH.exists():
        with open(FEATURE_COLUMNS_PATH, encoding="utf-8") as f:
            return json.load(f)
    return []


def prepare_features(sample: pd.Series | np.ndarray | pd.DataFrame) -> np.ndarray:
    feature_cols = load_feature_columns()
    if isinstance(sample, pd.DataFrame):
        if feature_cols:
            return sample[feature_cols].values.astype(np.float32)
        numeric = sample.select_dtypes(include=[np.number])
        drop = [c for c in numeric.columns if c in ID_COLS or c == TARGET_COL]
        return numeric.drop(columns=drop, errors="ignore").values.astype(np.float32)

    if isinstance(sample, pd.Series):
        if feature_cols:
            return sample[feature_cols].values.astype(np.float32).reshape(1, -1)
        row = sample.drop(labels=[TARGET_COL], errors="ignore")
        row = row.drop(labels=[c for c in row.index if c in ID_COLS], errors="ignore")
        return row.values.astype(np.float32).reshape(1, -1)

    arr = np.asarray(sample, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr


def load_booster(model_path: str | Path | None = None) -> xgb.Booster:
    path = Path(model_path) if model_path else DEFAULT_MODEL
    if not path.exists():
        raise FileNotFoundError(
            f"Model not found at {path}. Run: python training/train_model.py"
        )
    booster = xgb.Booster()
    booster.load_model(str(path))
    return booster


def predict_proba(booster: xgb.Booster, features: np.ndarray, predictor: str) -> float:
    feature_names = load_feature_columns() or None
    dmatrix = xgb.DMatrix(features, feature_names=feature_names)
    try:
        booster.set_param({"predictor": predictor})
    except xgb.core.XGBoostError:
        pass
    preds = booster.predict(dmatrix)
    return float(preds[0])
