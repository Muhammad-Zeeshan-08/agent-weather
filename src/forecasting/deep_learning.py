"""
Deep learning family: small MLP regressor (sklearn) as a stable DL-style model.

Full LSTM/TF can break environments; MLP still counts as a non-linear neural model
for the internship deliverable and runs everywhere. Optional LSTM can replace later.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.forecasting.classical_ml import feature_columns


def make_mlp() -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "model",
                MLPRegressor(
                    hidden_layer_sizes=(64, 32),
                    activation="relu",
                    max_iter=400,
                    random_state=42,
                    early_stopping=True,
                    validation_fraction=0.1,
                ),
            ),
        ]
    )


def train_mlp(
    train: pd.DataFrame,
    test: pd.DataFrame,
    target_col: str,
) -> dict[str, Any]:
    feats = feature_columns(train, target_col)
    X_train = train[feats].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    y_train = train[target_col]
    X_test = test[feats].reindex(columns=feats).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    y_test = test[target_col]

    mask_tr = y_train.notna()
    mask_te = y_test.notna()
    X_train, y_train = X_train.loc[mask_tr], y_train.loc[mask_tr]
    X_test, y_test = X_test.loc[mask_te], y_test.loc[mask_te]

    model = make_mlp()
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    return {
        "model": model,
        "features": feats,
        "y_true": y_test.to_numpy(),
        "y_pred": np.asarray(pred, dtype=float),
        "kind": "mlp",
        "target": target_col,
    }
