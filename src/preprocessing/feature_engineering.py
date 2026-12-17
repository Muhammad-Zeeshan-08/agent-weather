"""
src/preprocessing/feature_engineering.py
----------------------------------------
DAY 3: Build model-ready features + 24h targets from the cleaned hourly table.

Input : data/processed/clean_history.parquet  (from cleaning.py)
Output: data/processed/features_model.parquet

Features
--------
Time-based : hour, dayofweek, month, is_weekend
Cyclical   : hour_sin/cos, dow_sin/cos, wind_dir_sin/cos
Lags       : 1h, 3h, 6h, 24h for main metrics
Rolling    : 3h / 6h / 24h mean & std
Rate-of-change : 1h diff for key metrics
Targets    : each metric shifted -24h (predict 24 hours ahead)
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.config import BASE_DIR, TIME_COL

log = logging.getLogger(__name__)

PROCESSED_DIR = BASE_DIR / "data" / "processed"
CLEAN_PATH = PROCESSED_DIR / "clean_history.parquet"
FEATURE_PATH = PROCESSED_DIR / "features_model.parquet"

# Metrics we forecast 24h ahead (aligns with project brief)
TARGET_BASE = [
    "temperature_c",
    "humidity_pct",
    "precip_mm",
    "precip_prob_pct",
    "uv_index",
    "wind_speed_ms",
    "wind_dir_deg",
    "aqi_us",
]

LAG_HOURS = [1, 3, 6, 24]
ROLL_WINDOWS = [3, 6, 24]


def _add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    ts = df[TIME_COL]
    out = df.copy()
    out["hour"] = ts.dt.hour
    out["dayofweek"] = ts.dt.dayofweek
    out["month"] = ts.dt.month
    out["is_weekend"] = (out["dayofweek"] >= 5).astype(int)

    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)
    out["dow_sin"] = np.sin(2 * np.pi * out["dayofweek"] / 7)
    out["dow_cos"] = np.cos(2 * np.pi * out["dayofweek"] / 7)
    return out


def _add_wind_cyclical(df: pd.DataFrame) -> pd.DataFrame:
    if "wind_dir_deg" not in df.columns:
        return df
    out = df.copy()
    rad = np.deg2rad(out["wind_dir_deg"].astype(float))
    out["wind_dir_sin"] = np.sin(rad)
    out["wind_dir_cos"] = np.cos(rad)
    return out


def _add_lags_and_rolling(df: pd.DataFrame) -> pd.DataFrame:
    """Per-city lags and rolling stats so cities never leak into each other."""
    parts = []
    for _, g in df.groupby("city", sort=False):
        g = g.sort_values(TIME_COL).copy()

        for col in TARGET_BASE:
            if col not in g.columns:
                continue
            for lag in LAG_HOURS:
                g[f"{col}_lag{lag}"] = g[col].shift(lag)
            for w in ROLL_WINDOWS:
                g[f"{col}_roll{w}_mean"] = g[col].rolling(w, min_periods=1).mean()
                g[f"{col}_roll{w}_std"] = g[col].rolling(w, min_periods=1).std()

        for col in ["temperature_c", "humidity_pct", "aqi_us", "pm25"]:
            if col in g.columns:
                g[f"{col}_roc1"] = g[col].diff(1)

        parts.append(g)

    return pd.concat(parts, ignore_index=True)


def _add_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Target = value 24 hours in the FUTURE (shift -24)."""
    parts = []
    for _, g in df.groupby("city", sort=False):
        g = g.sort_values(TIME_COL).copy()
        for col in TARGET_BASE:
            if col in g.columns:
                g[f"target_{col}_24h"] = g[col].shift(-24)
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def build_features(
    clean_path: Path = CLEAN_PATH,
    out_path: Path = FEATURE_PATH,
) -> pd.DataFrame:
    if not clean_path.exists():
        raise FileNotFoundError(
            f"{clean_path} not found. Run cleaning first:\n"
            "  python -m src.preprocessing.cleaning"
        )

    df = pd.read_parquet(clean_path)
    log.info(
        "Loaded clean data: %d rows | cities=%s",
        len(df),
        sorted(df["city"].unique().tolist()),
    )

    df = _add_time_features(df)
    df = _add_wind_cyclical(df)
    df = _add_lags_and_rolling(df)
    df = _add_targets(df)

    target_cols = [c for c in df.columns if c.startswith("target_")]
    before = len(df)
    df = df.dropna(subset=target_cols, how="any").reset_index(drop=True)
    log.info("Dropped %d rows without full 24h targets", before - len(df))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(out_path)

    log.info(
        "Saved model features -> %s (%d rows, %d cols)",
        out_path,
        len(df),
        df.shape[1],
    )
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    build_features()
