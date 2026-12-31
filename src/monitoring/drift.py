"""
src/monitoring/drift.py
-----------------------
The calculations behind the Drift Agent. No API and no storage here, so they are easy to test.

DATA DRIFT   Do the live features still look like the features the model was trained on?
    Score = PSI (Population Stability Index). The training values are cut into 10 equally full boxes.
    Then we count how the last 7 days fall into the same boxes. Same shares = 0, very different = large.

    The usual textbook limit is 0.25. With hourly weather it is useless: on our 90 days a normal week
    crossed it for almost every feature, because one week is always narrower than three months.
    So the limit is learned: the PSI of every past 7-day window in the training data is calculated, and the
    live week is drift only if it is stranger than ALL of them (and above 0.25).

MODEL DRIFT  Are the recent forecasts worse than the model was in validation?
    Score = MAE of the forecasts of the last 7 days / validation MAE of the same model.
    1 = as good as expected. Drift from 1.5 on, if the error is also big enough to matter
    (a UV error of 0.09 instead of 0.05 is 1.7 times larger, but nobody would notice it).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.forecasting.evaluation import METRICS
from src.preprocessing.feature_engineering import RAIN_THRESHOLD_MM
from src.utils.config import TIME_COL

LIVE_HOURS = 7 * 24
MIN_REFERENCE_HOURS = 4 * LIVE_HOURS      # with less history a "normal week" is unknown
PSI_FLOOR = 0.25
ERROR_RATIO_LIMIT = 1.5
MIN_FORECASTS = 48                        # finished forecasts needed before a model is judged

# feature -> the metric whose model depends on it most (its training period is the reference)
KEY_FEATURES = {"temperature_c": "temperature_c", "humidity_pct": "humidity_pct", "uv_index": "uv_index",
                "wind_speed_ms": "wind_speed_ms", "precip_mm": "precip_mm", "aqi_us": "aqi_us", "pm25": "aqi_us"}

# an average error below this does not matter in practice, whatever the ratio says
SMALL_ERROR = {"temperature_c": 1.5, "humidity_pct": 10, "precip_mm": 0.2, "rain_probability": 0.15,
               "uv_index": 0.5, "wind_speed_ms": 1.0, "wind_dir_deg": 45, "aqi_us": 20}


# ---------------------------------------------------------------- data drift
def psi(reference: np.ndarray, live: np.ndarray, boxes: int = 10) -> float:
    """Population Stability Index of `live` against `reference`."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, boxes + 1)))[1:-1]
    shares = []
    for values in (reference, live):
        counts = np.bincount(np.searchsorted(edges, values), minlength=len(edges) + 1)
        shares.append(np.clip(counts / len(values), 0.001, None))   # an empty box would give log(0)
    expected, actual = shares
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def learned_limit(reference: np.ndarray) -> float:
    """The PSI of the strangest 7-day window inside the training data (one window per day)."""
    ends = range(LIVE_HOURS, len(reference) + 1, 24)
    return max([PSI_FLOOR] + [psi(reference, reference[end - LIVE_HOURS:end]) for end in ends])


def data_drift(table: pd.DataFrame, trained_until: dict[str, str]) -> list[dict]:
    """One row per city and key feature. `trained_until` = metric -> last hour its model was trained on."""
    rows = []
    for city, g in table.sort_values(TIME_COL).groupby("city"):
        for feature, metric in KEY_FEATURES.items():
            if metric not in trained_until:
                continue        # no registered model, so there are no training features to compare with
            known = g[TIME_COL] <= pd.Timestamp(trained_until[metric])
            reference = g.loc[known, feature].dropna().to_numpy(float)
            live = g[feature].dropna().to_numpy(float)[-LIVE_HOURS:]
            if len(reference) < MIN_REFERENCE_HOURS or len(live) < LIVE_HOURS // 2:
                continue
            score, limit = psi(reference, live), learned_limit(reference)
            rows.append({"drift_type": "data", "city": city, "metric": feature, "score": score,
                         "threshold": limit, "is_drift": score > limit,
                         "details": f"last 7 days: average {live.mean():.1f}, training: {reference.mean():.1f}"})
    return rows


# ---------------------------------------------------------------- model drift
def actual_values(table: pd.DataFrame) -> pd.DataFrame:
    """What really happened, as rows of (city, target_time, metric, actual)."""
    wide = table[["city", TIME_COL]].copy()
    for metric in METRICS:
        if metric == "rain_probability":
            wide[metric] = (table["precip_mm"] >= RAIN_THRESHOLD_MM).astype(float).where(table["precip_mm"].notna())
        else:
            wide[metric] = table[metric]
    long = wide.melt(["city", TIME_COL], var_name="metric", value_name="actual").dropna()
    return long.rename(columns={TIME_COL: "target_time"})


def forecast_errors(ledger: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """Every ledger forecast whose hour has passed, with the actual value and both absolute errors."""
    done = ledger.merge(actual_values(table), on=["city", "target_time", "metric"], how="inner")
    for column, prediction in (("error", "forecast"), ("naive_error", "value_now")):
        gap = done[prediction] - done["actual"]
        around = (gap + 180) % 360 - 180          # 350 and 10 degrees are 20 apart, not 340
        done[column] = gap.where(done["metric"] != "wind_dir_deg", around).abs()
    return done


def model_drift(ledger: pd.DataFrame, table: pd.DataFrame, now: pd.Timestamp) -> list[dict]:
    """One row per metric: recent error against the validation error of the models that made the forecasts."""
    if ledger.empty:
        return []
    done = forecast_errors(ledger, table)
    recent = done[(done["target_time"] > now - pd.Timedelta(hours=LIVE_HOURS)) & done["val_mae"].gt(0)]
    rows = []
    for metric, g in recent.groupby("metric"):
        if len(g) < MIN_FORECASTS:
            continue
        error, usual = g["error"].mean(), g["val_mae"].mean()
        rows.append({"drift_type": "model", "city": "all", "metric": metric, "score": error / usual,
                     "threshold": ERROR_RATIO_LIMIT,
                     "is_drift": bool(error / usual > ERROR_RATIO_LIMIT and error > SMALL_ERROR[metric]),
                     "details": f"recent MAE {error:.2f}, validation MAE {usual:.2f}, "
                                f"naive MAE {g['naive_error'].mean():.2f}, {len(g)} forecasts"})
    return rows
