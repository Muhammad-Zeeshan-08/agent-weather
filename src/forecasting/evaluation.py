"""
src/forecasting/evaluation.py
-----------------------------
How models are compared: the time split, the metrics, and the scoring table.

Every model returns the same thing: one prediction column per name in MODEL_TARGETS, one row per
(city, hour). That is why one function can score the naive baseline and the LSTM in the same way.

The split (per hour, the same for both cities):

    train ........ | 24 h gap | validation (14 days) | 24 h gap | test (7 days)

Why the gaps: the target of hour t is the value at t+24. Without a gap, the targets of the last
training day would be values that also belong to the validation period.
Validation picks the best model. Test is used only once, for the final honest numbers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score

from src.preprocessing.feature_engineering import HORIZON, wind_dir_from_sin_cos
from src.utils.config import TIME_COL

# The columns every model predicts. Wind direction is predicted as sin and cos.
MODEL_TARGETS = [
    "target_temperature_c_24h", "target_humidity_pct_24h", "target_precip_mm_24h",
    "target_rain_24h", "target_uv_index_24h", "target_wind_speed_ms_24h",
    "target_wind_dir_sin_24h", "target_wind_dir_cos_24h", "target_aqi_us_24h",
]

# What we report and choose a best model for: metric name -> prediction columns it needs.
METRICS = {
    "temperature_c": ["target_temperature_c_24h"],
    "humidity_pct": ["target_humidity_pct_24h"],
    "precip_mm": ["target_precip_mm_24h"],
    "rain_probability": ["target_rain_24h"],
    "uv_index": ["target_uv_index_24h"],
    "wind_speed_ms": ["target_wind_speed_ms_24h"],
    "wind_dir_deg": ["target_wind_dir_sin_24h", "target_wind_dir_cos_24h"],
    "aqi_us": ["target_aqi_us_24h"],
}

# Physically possible range of each prediction (a linear model can predict -0.2 mm of rain).
LIMITS = {
    "target_humidity_pct_24h": (0, 100), "target_precip_mm_24h": (0, None),
    "target_rain_24h": (0, 1), "target_uv_index_24h": (0, None),
    "target_wind_speed_ms_24h": (0, None), "target_wind_dir_sin_24h": (-1, 1),
    "target_wind_dir_cos_24h": (-1, 1), "target_aqi_us_24h": (0, 500),
}


def clip_predictions(pred: pd.DataFrame) -> pd.DataFrame:
    """Push impossible predictions back to the nearest possible value."""
    out = pred.copy()
    for col, (low, high) in LIMITS.items():
        if col in out:
            out[col] = out[col].clip(low, high)
    return out


# ---------------------------------------------------------------- split
def time_split(table: pd.DataFrame, val_days: int = 14, test_days: int = 7,
               gap_hours: int = HORIZON) -> dict[str, pd.DataFrame]:
    """Chronological split of the train-ready rows into train / val / test, with gaps."""
    df = table[table["is_train_ready"]] if "is_train_ready" in table else table
    if df.empty:
        raise ValueError("No train-ready rows to split")
    gap = pd.Timedelta(hours=gap_hours)
    end = df[TIME_COL].max() + pd.Timedelta(hours=1)          # end is exclusive
    test_start = end - pd.Timedelta(days=test_days)
    val_end = test_start - gap
    val_start = val_end - pd.Timedelta(days=val_days)
    train_end = val_start - gap

    t = df[TIME_COL]
    parts = {
        "train": df[t < train_end],
        "val": df[(t >= val_start) & (t < val_end)],
        "test": df[t >= test_start],
    }
    empty = [name for name, part in parts.items() if part.empty]
    if empty:
        raise ValueError(f"Not enough history for the split, empty parts: {empty}")
    return parts


# ---------------------------------------------------------------- metrics
def regression_metrics(y_true, y_pred) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred = y_true[mask], y_pred[mask]
    if len(y_true) == 0:
        return {"rmse": float("nan"), "mae": float("nan"), "r2": float("nan"), "n": 0}
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    # R2 compares with "always predict the mean", so it needs values that actually vary
    r2 = float(r2_score(y_true, y_pred)) if np.ptp(y_true) > 0 else float("nan")
    return {"rmse": rmse, "mae": mae, "r2": r2, "n": int(len(y_true))}


def circular_metrics(true_deg, pred_deg) -> dict[str, float]:
    """Errors for angles: the difference between 350 and 10 degrees is 20, not 340."""
    diff = (np.asarray(pred_deg, dtype=float) - np.asarray(true_deg, dtype=float) + 180) % 360 - 180
    diff = diff[np.isfinite(diff)]
    if len(diff) == 0:
        return {"rmse": float("nan"), "mae": float("nan"), "r2": float("nan"), "n": 0}
    # R2 has no clear meaning for an angle, so it is left empty
    return {"rmse": float(np.sqrt(np.mean(diff ** 2))), "mae": float(np.mean(np.abs(diff))),
            "r2": float("nan"), "n": int(len(diff))}


def score_predictions(rows: pd.DataFrame, pred: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Score one model on `rows`. `pred` must have the same index as `rows`.

    For rain probability the RMSE is the square root of the Brier score (0 = perfect).
    """
    pred = clip_predictions(pred.loc[rows.index])
    scores = {}
    for metric, cols in METRICS.items():
        if metric == "wind_dir_deg":
            scores[metric] = circular_metrics(wind_dir_from_sin_cos(rows[cols[0]], rows[cols[1]]),
                                              wind_dir_from_sin_cos(pred[cols[0]], pred[cols[1]]))
        else:
            scores[metric] = regression_metrics(rows[cols[0]], pred[cols[0]])
        if metric == "rain_probability":
            # AUC: the chance that a rainy hour got a higher probability than a dry one (0.5 = guessing)
            known = pred[cols[0]].notna()
            truth = rows.loc[known, cols[0]]
            scores[metric]["auc"] = (float(roc_auc_score(truth, pred.loc[known, cols[0]]))
                                     if truth.nunique() == 2 else float("nan"))
    return scores


def skill(rmse: float, naive_rmse: float) -> float:
    """How much better than naive: 0 = same as naive, 0.2 = 20 % smaller error, below 0 = worse."""
    return 1 - rmse / naive_rmse if naive_rmse > 0 else float("nan")
