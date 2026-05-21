#!/usr/bin/env python3
"""Train XGBoost on Kaggle 'Give Me Some Credit' and export borderline demo samples."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.device_resolver import get_compute_device

DATASET_DIR = ROOT / "dataset"
# Kaggle default filenames (Give Me Some Credit)
KAGGLE_TRAIN = DATASET_DIR / "cs-training.csv"
KAGGLE_TEST = DATASET_DIR / "cs-test.csv"
CREDIT_CSV = DATASET_DIR / "credit.csv"
MODEL_PATH = ROOT / "models" / "credit_model.json"
BORDERLINE_PATH = DATASET_DIR / "borderline_samples.csv"
FEATURE_COLUMNS_PATH = ROOT / "models" / "feature_columns.json"
MODEL_CONFIG_PATH = ROOT / "models" / "model_config.json"

TARGET_COL = "SeriousDlqin2yrs"
ID_COLS = {"Id", "ID", "id", "Unnamed: 0"}


def _clean_kaggle_df(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize Kaggle CSV quirks (unnamed index column, missing labels)."""
    if "Unnamed: 0" in df.columns and "Id" not in df.columns:
        df = df.rename(columns={"Unnamed: 0": "Id"})
    if TARGET_COL in df.columns:
        df = df.dropna(subset=[TARGET_COL])
        df[TARGET_COL] = df[TARGET_COL].astype(int)
    return df


def load_dataset() -> pd.DataFrame:
    """Load labeled training data from Kaggle files."""
    candidates = [
        (KAGGLE_TRAIN, "cs-training.csv (Kaggle Give Me Some Credit)"),
        (CREDIT_CSV, "credit.csv"),
    ]
    for path, label in candidates:
        if path.exists():
            df = pd.read_csv(path)
            df = _clean_kaggle_df(df)
            print(f"Loaded {len(df):,} rows from {label}")
            if TARGET_COL in df.columns:
                rate = df[TARGET_COL].mean()
                print(f"  Default rate (SeriousDlqin2yrs=1): {rate:.2%}")
            return df

    raise FileNotFoundError(
        "No training data found. Place Kaggle files in dataset/:\n"
        "  - cs-training.csv  (required)\n"
        "  - cs-test.csv      (optional, for submission-style inference)"
    )


def prepare_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    if TARGET_COL not in df.columns:
        raise ValueError(f"Expected target column '{TARGET_COL}' in dataset.")

    y = df[TARGET_COL]
    feature_cols = [
        c
        for c in df.columns
        if c not in ID_COLS and c != TARGET_COL and pd.api.types.is_numeric_dtype(df[c])
    ]
    X = df[feature_cols].copy()
    for col in feature_cols:
        if X[col].isna().any():
            X[col] = X[col].fillna(X[col].median())
    return X, y, feature_cols


def train_model():
    """Train with auto-detected device (CUDA on Colab/Linux, CPU on Mac/MPS)."""
    dev = get_compute_device()
    print(f"Auto-detected accelerator: {dev.accelerator} (XGBoost device={dev.xgboost_device})")
    print(f"  {dev.note}")

    df = load_dataset()
    dataset_name = "cs-training.csv" if KAGGLE_TRAIN.exists() else "credit.csv"
    X, y, feature_cols = prepare_xy(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scale_pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))

    params: dict = {
        "n_estimators": 300,
        "max_depth": 6,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "scale_pos_weight": scale_pos_weight,
        "random_state": 42,
        "eval_metric": "auc",
    }

    fit_kwargs: dict = {"device": dev.xgboost_device}
    if dev.xgboost_device == "cuda":
        fit_kwargs["tree_method"] = "hist"

    model = XGBClassifier(**params, **fit_kwargs)
    model.fit(X_train, y_train)
    print(f"Trained on XGBoost device={dev.xgboost_device}.")

    train_meta = {
        "dataset": dataset_name,
        "n_rows": len(df),
        "n_features": len(feature_cols),
        "feature_columns": feature_cols,
        "hyperparameters": params,
        "tree_method": dev.tree_method,
        "predictor": dev.predictor_gpu if dev.xgboost_device == "cuda" else dev.predictor_cpu,
        "train_device": dev.accelerator.upper(),
        "xgboost_device": dev.xgboost_device,
        "accelerator": dev.accelerator,
        "gpu_name": dev.gpu_name,
        "target": TARGET_COL,
        "test_size": 0.2,
        "random_state": 42,
        "device_resolution": dev.to_dict(),
    }
    return model, X_test, y_test, feature_cols, df, train_meta


def find_borderline_samples(
    model: XGBClassifier,
    X_test: pd.DataFrame,
    df: pd.DataFrame,
    feature_cols: list[str],
    low: float = 0.49,
    high: float = 0.51,
    max_samples: int = 50,
) -> pd.DataFrame:
    preds = model.predict_proba(X_test)[:, 1]
    mask = (preds > low) & (preds < high)
    indices = X_test.index[mask]

    if len(indices) == 0:
        print("No borderline samples in 0.49–0.51 — widening to 0.45–0.55.")
        mask = (preds > 0.45) & (preds < 0.55)
        indices = X_test.index[mask]

    if len(indices) == 0:
        print("Still none — using closest-to-0.5 samples from test set.")
        order = np.argsort(np.abs(preds - 0.5))
        indices = X_test.index[order[:max_samples]]

    pred_series = pd.Series(preds, index=X_test.index)
    borderline = df.loc[indices].copy()
    borderline["_pred_proba"] = pred_series.loc[indices].values
    borderline["_test_index"] = borderline.index

    if len(borderline) > max_samples:
        borderline = borderline.iloc[:max_samples]

    return borderline


def main() -> None:
    ROOT.joinpath("models").mkdir(parents=True, exist_ok=True)
    ROOT.joinpath("dataset").mkdir(parents=True, exist_ok=True)
    ROOT.joinpath("logs").mkdir(parents=True, exist_ok=True)

    model, X_test, y_test, feature_cols, df, train_meta = train_model()

    model.save_model(str(MODEL_PATH))
    with open(FEATURE_COLUMNS_PATH, "w", encoding="utf-8") as f:
        json.dump(feature_cols, f, indent=2)
    print(f"Model saved to {MODEL_PATH}")

    borderline = find_borderline_samples(model, X_test, df, feature_cols)
    borderline.to_csv(BORDERLINE_PATH, index=False)
    print(f"Saved {len(borderline)} borderline samples to {BORDERLINE_PATH}")

    from sklearn.metrics import roc_auc_score

    proba = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, proba)
    acc = (model.predict(X_test) == y_test).mean()
    print(f"Test AUC: {auc:.4f}")
    print(f"Test accuracy: {acc:.4f}")

    import platform
    import sys

    from core.environment_info import get_runtime_environment

    model_config = {
        **train_meta,
        "model_type": "XGBClassifier",
        "model_file": MODEL_PATH.name,
        "metrics": {"test_auc": round(auc, 4), "test_accuracy": round(acc, 4)},
        "trained_on_platform": platform.platform(),
        "trained_with_python": sys.version.split()[0],
        "runtime_at_train": get_runtime_environment(),
    }
    with open(MODEL_CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(model_config, f, indent=2)
    print(f"Model config saved to {MODEL_CONFIG_PATH}")


if __name__ == "__main__":
    main()
