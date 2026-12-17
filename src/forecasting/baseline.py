"""
Naive 24h-lag baseline: prediction = value observed 24 hours ago (same city).
"""
from __future__ import annotations

import pandas as pd


def predict_naive(df: pd.DataFrame, target_col: str, time_col: str = "timestamp_utc") -> pd.Series:
    """
    For each row, naive forecast of `target_col` is the same column lagged by 24 rows
    within the city (assumes hourly continuous data after cleaning).
    """
    if "city" not in df.columns:
        return df[target_col].shift(24)
    return df.groupby("city", sort=False)[target_col].shift(24)
