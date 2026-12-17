"""
Classical ML: Ridge and RandomForest, one model per target metric.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def feature_columns(df: pd.DataFrame, target_col: str) -> list[str]:
    """Numeric features only; drop targets, raw leakage, ids."""
    drop_prefix = ("target_",)
    drop_exact = {
        "city",
        "timestamp_utc",
        "n_imputed",
        "is_complete",
        target_col,
    }
    cols = []
    for c in df.columns:
        if c in drop_exact or c.startswith(drop_prefix):
            continue
        if c == target_col:
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            cols.append(c)
    return cols


def make_ridge() -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=1.0, random_state=42)),
        ]
    )


def make_rf() -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=80,
        max_depth=12,
        min_samples_leaf=3,
        n_jobs=-1,
        random_state=42,
    )


def train_one(
    train: pd.DataFrame,
    test: pd.DataFrame,
    target_col: str,
    model_kind: str = "ridge",
) -> dict[str, Any]:
    feats = feature_columns(train, target_col)
    if not feats:
        raise ValueError(f"No features for target {target_col}")

    X_train = train[feats].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    y_train = train[target_col]
    X_test = test[feats].reindex(columns=feats).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    y_test = test[target_col]

    mask_tr = y_train.notna()
    mask_te = y_test.notna()
    X_train, y_train = X_train.loc[mask_tr], y_train.loc[mask_tr]
    X_test, y_test = X_test.loc[mask_te], y_test.loc[mask_te]

    model = make_ridge() if model_kind == "ridge" else make_rf()
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    return {
        "model": model,
        "features": feats,
        "y_true": y_test.to_numpy(),
        "y_pred": np.asarray(pred, dtype=float),
        "kind": model_kind,
        "target": target_col,
    }
