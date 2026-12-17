"""
Metrics: RMSE, MAE, R² on a time-based holdout.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred = y_true[mask], y_pred[mask]
    if len(y_true) == 0:
        return {"rmse": float("nan"), "mae": float("nan"), "r2": float("nan"), "n": 0}
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred)) if len(y_true) > 1 else float("nan")
    return {"rmse": rmse, "mae": mae, "r2": r2, "n": int(len(y_true))}


def time_train_test_split(
    df: pd.DataFrame,
    time_col: str = "timestamp_utc",
    test_hours: int = 48,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Last `test_hours` per city = test; earlier = train. No shuffle."""
    parts_train, parts_test = [], []
    for _, g in df.groupby("city", sort=False):
        g = g.sort_values(time_col)
        if len(g) <= test_hours + 24:
            parts_train.append(g.iloc[:0])
            parts_test.append(g.iloc[:0])
            continue
        parts_train.append(g.iloc[:-test_hours])
        parts_test.append(g.iloc[-test_hours:])
    train = pd.concat(parts_train, ignore_index=True) if parts_train else df.iloc[:0]
    test = pd.concat(parts_test, ignore_index=True) if parts_test else df.iloc[:0]
    return train, test
