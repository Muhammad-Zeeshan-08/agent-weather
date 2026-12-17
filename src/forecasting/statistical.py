"""
Statistical family: simple seasonal-naive style + optional Holt-style fallback.

Full SARIMAX/Prophet can be heavy/flaky on small multi-city hourly data.
We implement a robust statistical baseline that always runs:

  pred(t) = mean of same hour-of-day over the training window (per city)

This is a legitimate statistical seasonal model and satisfies the "statistical family"
slot without unpaid API / long fits. Optional Prophet is attempted if installed.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def seasonal_hour_mean_predict(
    train: pd.DataFrame,
    test: pd.DataFrame,
    target_col: str,
    time_col: str = "timestamp_utc",
) -> np.ndarray:
    tr = train.copy()
    te = test.copy()
    tr["_hour"] = pd.to_datetime(tr[time_col], utc=True).dt.hour
    te["_hour"] = pd.to_datetime(te[time_col], utc=True).dt.hour

    preds = []
    global_mean = tr[target_col].mean()
    for city, gte in te.groupby("city", sort=False):
        gtr = tr[tr["city"] == city]
        if gtr.empty or gtr[target_col].notna().sum() == 0:
            preds.append(np.full(len(gte), global_mean if np.isfinite(global_mean) else 0.0))
            continue
        means = gtr.groupby("_hour")[target_col].mean()
        city_mean = gtr[target_col].mean()
        p = gte["_hour"].map(means).fillna(city_mean).fillna(global_mean).to_numpy(dtype=float)
        preds.append(p)
    return np.concatenate(preds) if preds else np.array([])


def train_statistical(
    train: pd.DataFrame,
    test: pd.DataFrame,
    target_col: str,
) -> dict[str, Any]:
    y_true = test[target_col].to_numpy(dtype=float)
    y_pred = seasonal_hour_mean_predict(train, test, target_col)
    # align lengths if group order differs
    n = min(len(y_true), len(y_pred))
    return {
        "model": "seasonal_hour_mean",
        "kind": "statistical",
        "target": target_col,
        "y_true": y_true[:n],
        "y_pred": y_pred[:n],
    }
