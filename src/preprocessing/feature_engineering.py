"""
src/preprocessing/feature_engineering.py
----------------------------------------
DAY 4: clean hourly table -> model-ready features + 24h-ahead targets (per city).

Input  : the CLEAN table from cleaning.py (one row per city and hour, canonical column names)
Output : the same hours with
           * features   time, cyclical wind, lags, rolling stats, rate of change
           * targets    value 24 hours in the FUTURE (shift -24)
           * flags      is_forecast_row, has_target, is_train_ready, is_forecast_ready

Rules this module guarantees (all covered by tests):
  1. NO LEAKAGE: a feature at hour t only uses data from hour t or earlier.
  2. Wind direction is circular, so it is used and predicted as sin/cos, never as raw degrees
     (the mean of 350 and 10 degrees is 0, not 180).
  3. The newest 24 hours of each city have no target yet. They are KEPT (is_forecast_row) because
     they are the input for the live forecast; training must filter on is_train_ready.
  4. Cities never mix: everything is computed per city.
  5. Windows are strict: a rolling mean needs a FULL window, so early rows get NaN, not a
     statistic computed from 1 or 2 hours.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.preprocessing.cleaning import OPENWEATHER_AIR
from src.utils.config import BASE_DIR, TIME_COL

log = logging.getLogger(__name__)

PROCESSED_DIR = BASE_DIR / "data" / "processed"
CLEAN_PATH = PROCESSED_DIR / "clean_history.parquet"
FEATURE_PATH = PROCESSED_DIR / "features_model.parquet"

HORIZON = 24            # hours ahead we predict
RAIN_THRESHOLD_MM = 0.1  # "it rains" = at least this much precipitation in that hour

# ---------------------------------------------------------------- feature plan
LAG_COLS = ["temperature_c", "humidity_pct", "precip_mm", "precip_prob_pct",
            "uv_index", "wind_speed_ms", "aqi_us", "pm25"]
CIRC_COLS = ["wind_dir_sin", "wind_dir_cos"]
ROC_COLS = ["temperature_c", "humidity_pct", "wind_speed_ms", "uv_index", "aqi_us", "pm25"]
LAGS = [1, 3, 6, 24]
WINDOWS = [3, 6, 24]
CIRC_WINDOWS = [6, 24]
OTHER_POLLUTANTS = ["pm10", "no2", "o3", "so2", "co"]

TIME_FEATURES = ["hour", "day", "dayofweek", "month", "is_weekend",
                 "hour_sin", "hour_cos", "dow_sin", "dow_cos"]
CURRENT_VALUES = LAG_COLS + OTHER_POLLUTANTS + OPENWEATHER_AIR + CIRC_COLS
LAG_FEATURES = [f"{c}_lag{k}" for c in LAG_COLS + CIRC_COLS for k in LAGS]
ROLL_FEATURES = ([f"{c}_roll{w}_{stat}" for c in LAG_COLS for w in WINDOWS for stat in ("mean", "std")]
                 + [f"{c}_roll{w}_mean" for c in CIRC_COLS for w in CIRC_WINDOWS]
                 + ["precip_mm_roll24_sum"])
ROC_FEATURES = [f"{c}_roc1" for c in ROC_COLS]

FEATURE_COLUMNS = TIME_FEATURES + CURRENT_VALUES + LAG_FEATURES + ROLL_FEATURES + ROC_FEATURES

TARGET_COLUMNS = [
    "target_temperature_c_24h", "target_humidity_pct_24h", "target_precip_mm_24h",
    "target_precip_prob_pct_24h", "target_rain_24h", "target_uv_index_24h",
    "target_wind_speed_ms_24h", "target_wind_dir_sin_24h", "target_wind_dir_cos_24h",
    "target_aqi_us_24h",
]
FLAG_COLUMNS = ["is_forecast_row", "has_target", "is_train_ready", "is_forecast_ready"]

REQUIRED_INPUT = ["city", TIME_COL, "wind_dir_deg"] + LAG_COLS + OTHER_POLLUTANTS + OPENWEATHER_AIR


def wind_dir_from_sin_cos(sin: pd.Series | np.ndarray, cos: pd.Series | np.ndarray):
    """Turn predicted sin/cos back into compass degrees (0-360)."""
    return np.rad2deg(np.arctan2(sin, cos)) % 360


# ---------------------------------------------------------------- per-city computation
def _city_block(g: pd.DataFrame) -> pd.DataFrame:
    """All new columns for ONE city, from a table sorted by time with one row per hour."""
    t = g[TIME_COL]
    new: dict[str, pd.Series] = {}

    # time features
    new["hour"] = t.dt.hour
    new["day"] = t.dt.day
    new["dayofweek"] = t.dt.day_of_week
    new["month"] = t.dt.month
    new["is_weekend"] = (t.dt.day_of_week >= 5).astype(int)
    new["hour_sin"] = np.sin(2 * np.pi * new["hour"] / 24)
    new["hour_cos"] = np.cos(2 * np.pi * new["hour"] / 24)
    new["dow_sin"] = np.sin(2 * np.pi * new["dayofweek"] / 7)
    new["dow_cos"] = np.cos(2 * np.pi * new["dayofweek"] / 7)

    # wind direction as a vector
    rad = np.deg2rad(g["wind_dir_deg"])
    new["wind_dir_sin"] = np.sin(rad)
    new["wind_dir_cos"] = np.cos(rad)
    series = {c: g[c] for c in LAG_COLS}
    series.update({c: new[c] for c in CIRC_COLS})

    # lags (value k hours AGO) -> past only
    for c, s in series.items():
        for k in LAGS:
            new[f"{c}_lag{k}"] = s.shift(k)

    # rolling statistics over the last w hours INCLUDING the current hour; strict full windows
    for c in LAG_COLS:
        for w in WINDOWS:
            roll = g[c].rolling(w, min_periods=w)
            new[f"{c}_roll{w}_mean"] = roll.mean()
            new[f"{c}_roll{w}_std"] = roll.std()
    for c in CIRC_COLS:  # the mean of sin and cos = the circular (vector) mean of the direction
        for w in CIRC_WINDOWS:
            new[f"{c}_roll{w}_mean"] = new[c].rolling(w, min_periods=w).mean()
    new["precip_mm_roll24_sum"] = g["precip_mm"].rolling(24, min_periods=24).sum()

    # rate of change over the last hour
    for c in ROC_COLS:
        new[f"{c}_roc1"] = g[c].diff(1)

    # targets: the value HORIZON hours in the future
    ahead = lambda s: s.shift(-HORIZON)
    new["target_temperature_c_24h"] = ahead(g["temperature_c"])
    new["target_humidity_pct_24h"] = ahead(g["humidity_pct"])
    new["target_precip_mm_24h"] = ahead(g["precip_mm"])
    new["target_precip_prob_pct_24h"] = ahead(g["precip_prob_pct"])
    future_rain = ahead(g["precip_mm"])
    new["target_rain_24h"] = (future_rain >= RAIN_THRESHOLD_MM).astype(float).where(future_rain.notna())
    new["target_uv_index_24h"] = ahead(g["uv_index"])
    new["target_wind_speed_ms_24h"] = ahead(g["wind_speed_ms"])
    new["target_wind_dir_sin_24h"] = ahead(new["wind_dir_sin"])
    new["target_wind_dir_cos_24h"] = ahead(new["wind_dir_cos"])
    new["target_aqi_us_24h"] = ahead(g["aqi_us"])

    return pd.concat([g, pd.DataFrame(new, index=g.index)], axis=1)


def _check_input(clean: pd.DataFrame) -> None:
    if clean is None or clean.empty:
        raise ValueError("Clean table is empty")
    missing = [c for c in REQUIRED_INPUT if c not in clean.columns]
    if missing:
        raise ValueError(f"Clean table is missing columns: {missing}. Run cleaning.clean_dataset first.")
    if clean[TIME_COL].dt.tz is None:
        raise ValueError(f"{TIME_COL} must be timezone-aware (UTC)")
    for city, g in clean.groupby("city"):
        gaps = g.sort_values(TIME_COL)[TIME_COL].diff().dropna()
        if not (gaps == pd.Timedelta(hours=1)).all():
            raise ValueError(f"{city}: hours are not one-per-hour without gaps or duplicates. "
                             "Features use shifts, so run cleaning.clean_dataset first.")


# ---------------------------------------------------------------- public functions
def build_feature_table(clean: pd.DataFrame) -> pd.DataFrame:
    """Pure function: clean table in -> feature + target + flag table out (no files)."""
    _check_input(clean)
    blocks = []
    for _, g in clean.groupby("city", sort=True):
        g = g.sort_values(TIME_COL).reset_index(drop=True)
        block = _city_block(g)
        # the newest HORIZON hours of this city can never have a target
        block["is_forecast_row"] = block[TIME_COL] > block[TIME_COL].max() - pd.Timedelta(hours=HORIZON)
        blocks.append(block)
    out = pd.concat(blocks, ignore_index=True)

    features_ok = out[FEATURE_COLUMNS].notna().all(axis=1)
    out["has_target"] = out[TARGET_COLUMNS].notna().all(axis=1)
    out["is_train_ready"] = out["has_target"] & features_ok & ~out["is_forecast_row"]
    out["is_forecast_ready"] = out["is_forecast_row"] & features_ok
    return out.sort_values(["city", TIME_COL]).reset_index(drop=True)


def latest_feature_rows(features: pd.DataFrame) -> pd.DataFrame:
    """The newest forecast-ready row of each city = the input for the live 24h forecast."""
    ready = features[features["is_forecast_ready"]]
    return ready.sort_values(TIME_COL).groupby("city", as_index=False).tail(1).reset_index(drop=True)


def split_train(features: pd.DataFrame) -> pd.DataFrame:
    """Rows usable for training (features complete AND a 24h target exists)."""
    return features[features["is_train_ready"]].reset_index(drop=True)


def build_features(clean_path: Path = CLEAN_PATH, out_path: Path = FEATURE_PATH) -> pd.DataFrame:
    """File wrapper: read clean parquet, build the table, write features parquet (atomic)."""
    if not clean_path.exists():
        raise FileNotFoundError(f"{clean_path} not found. Run cleaning first:\n"
                                "  python -m src.preprocessing.cleaning")
    clean = pd.read_parquet(clean_path)
    log.info("Loaded clean data: %d rows | cities=%s", len(clean), sorted(clean["city"].unique()))

    feats = build_feature_table(clean)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    feats.to_parquet(tmp, index=False)
    tmp.replace(out_path)
    log.info("Saved features -> %s (%d rows, %d columns)", out_path, len(feats), feats.shape[1])
    return feats


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    build_features()
