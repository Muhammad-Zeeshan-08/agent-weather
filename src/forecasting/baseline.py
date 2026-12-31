"""
src/forecasting/baseline.py
---------------------------
Naive baseline: "tomorrow at this hour will be the same as now".

    prediction for t+24  =  value observed at t

It learns nothing. Its job is to be the score that every real model has to beat.
"""
from __future__ import annotations

import pandas as pd

from src.preprocessing.feature_engineering import RAIN_THRESHOLD_MM

# Rain comes in short events. All other targets change smoothly.
EVENT_TARGETS = ("target_precip_mm_24h", "target_rain_24h")

# target column -> the column that holds the same quantity "now"
NOW_COLUMN = {
    "target_temperature_c_24h": "temperature_c",
    "target_humidity_pct_24h": "humidity_pct",
    "target_precip_mm_24h": "precip_mm",
    "target_uv_index_24h": "uv_index",
    "target_wind_speed_ms_24h": "wind_speed_ms",
    "target_wind_dir_sin_24h": "wind_dir_sin",
    "target_wind_dir_cos_24h": "wind_dir_cos",
    "target_aqi_us_24h": "aqi_us",
}


def current_values(table: pd.DataFrame) -> pd.DataFrame:
    """The value of every target quantity at hour t itself, named like the targets."""
    out = pd.DataFrame({target: table[now] for target, now in NOW_COLUMN.items()}, index=table.index)
    out["target_rain_24h"] = (table["precip_mm"] >= RAIN_THRESHOLD_MM).astype(float).where(
        table["precip_mm"].notna())
    return out


def change_base(table: pd.DataFrame) -> pd.DataFrame:
    """What the learned models add their prediction to.

    Smooth quantities are predicted as a CHANGE from now, because "tomorrow is similar to today" is a
    good starting point. A forest especially needs this: it can never predict a colder day than it saw
    in training, but it can predict "2 degrees less than now". Rain has no useful "now", so its base is 0.
    """
    base = current_values(table)
    for target in EVENT_TARGETS:
        base[target] = 0.0
    return base


class NaiveModel:
    name = "naive"

    def fit(self, train: pd.DataFrame) -> "NaiveModel":
        return self  # nothing to learn

    def predict(self, table: pd.DataFrame) -> pd.DataFrame:
        return current_values(table)
