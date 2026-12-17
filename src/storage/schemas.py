"""
src/storage/schemas.py
----------------------
Fixed column lists and feature-group names, so that EVERY writer (backfill, hourly snapshot)
produces exactly the same raw columns. A Hopsworks feature group has a fixed schema: a later
insert with extra columns can fail, so we never rely on "whatever columns the fetcher returned".
"""
import pandas as pd

from src.preprocessing.cleaning import OPENMETEO_TO_CLEAN, OPENWEATHER_AIR
from src.utils.config import TIME_COL

RAW_FG_NAME = "agentweather_multicity_features"   # hourly RAW observations (same as store.DEFAULT_FG_NAME)
FEATURES_FG_NAME = "agentweather_model_features"  # engineered features + 24h targets

# The raw columns we persist = exactly what the historical backfill produces.
# (OpenWeather current weather and AQICN are current-only / not storable, so they are not here.)
RAW_COLUMNS = ["city", TIME_COL] + list(OPENMETEO_TO_CLEAN) + OPENWEATHER_AIR


def to_raw_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Enforce fixed columns and float64 types on all numeric fields across every writer."""
    out = df.copy()
    out.columns = [str(c).strip().lower() for c in out.columns]
    for col in RAW_COLUMNS:
        if col not in out.columns:
            out[col] = float("nan")
        elif col not in {"city", TIME_COL}:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
    return out[RAW_COLUMNS]
