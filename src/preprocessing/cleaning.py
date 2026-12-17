"""
src/preprocessing/cleaning.py
-----------------------------
DAY 3: turn the raw multi-source hourly table into ONE clean, gap-aware table per city.

    raw (history.parquet or snapshots)
      1. validate        required columns, UTC timestamps, no duplicate (city, hour)
      2. fuse sources    Open-Meteo = primary for everything; OpenWeather air kept as SEPARATE columns
      3. hourly grid     every city gets every hour; missing hours become explicit NaN rows
      4. plausibility    impossible values (e.g. AQI 2745) are set to NaN, and counted
      5. impute          documented, per-variable rules; only SHORT gaps inside the data are filled
      6. report          what was removed / filled / still missing (for the project report)

Why Open-Meteo is the primary source: it is the only source that has BOTH history and live data
for weather and air quality, so a model trained on history sees the same columns at forecast time.
OpenWeather current weather exists only for "now" (no free history) so it is NOT a model column.
OpenWeather air pollution has history, but its levels differ a lot from Open-Meteo (see the
real data: Lahore PM2.5 mean 70 vs 125 ug/m3), so we KEEP it as separate columns, not averaged.

Run:  python -m src.preprocessing.cleaning
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.config import BASE_DIR, TIME_COL

log = logging.getLogger(__name__)

# ---------------------------------------------------------------- 1. column plan
# raw Open-Meteo column -> clean (canonical) name. These are the model columns.
OPENMETEO_TO_CLEAN = {
    "temp_om": "temperature_c",
    "humidity_om": "humidity_pct",
    "precip_om": "precip_mm",
    "precip_prob_om": "precip_prob_pct",
    "uv_om": "uv_index",
    "wind_speed_om": "wind_speed_ms",
    "wind_dir_om": "wind_dir_deg",
    "us_aqi_om": "aqi_us",
    "pm25_om": "pm25",
    "pm10_om": "pm10",
    "no2_om": "no2",
    "o3_om": "o3",
    "so2_om": "so2",
    "co_om": "co",
}
# OpenWeather air-pollution columns are kept as they are (separate features, not fused).
OPENWEATHER_AIR = ["aqi_ow", "pm25_ow", "pm10_ow", "no2_ow", "o3_ow", "so2_ow", "co_ow"]

# The six project metrics (precipitation and wind have two columns each).
TARGET_COLS = ["temperature_c", "humidity_pct", "precip_mm", "precip_prob_pct",
               "uv_index", "wind_speed_ms", "wind_dir_deg", "aqi_us"]
VALUE_COLS = list(OPENMETEO_TO_CLEAN.values()) + OPENWEATHER_AIR

# ---------------------------------------------------------------- 4. plausibility ranges
# Outside these limits a value is physically impossible or not a valid scale value -> NaN.
# These limits remove IMPOSSIBLE values only; they are not meant to remove "unusual" ones.
VALID_RANGE = {
    "temperature_c": (-50, 60), "humidity_pct": (0, 100), "precip_mm": (0, 200),
    "precip_prob_pct": (0, 100), "uv_index": (0, 20), "wind_speed_ms": (0, 75),
    "wind_dir_deg": (0, 360), "aqi_us": (0, 500),            # US AQI scale ends at 500
    "pm25": (0, 1000), "pm10": (0, 2000), "no2": (0, 1000), "o3": (0, 1000),
    "so2": (0, 1000), "co": (0, 50000),
    "aqi_ow": (1, 5), "pm25_ow": (0, 1000), "pm10_ow": (0, 2000), "no2_ow": (0, 1000),
    "o3_ow": (0, 1000), "so2_ow": (0, 1000), "co_ow": (0, 50000),
}

# ---------------------------------------------------------------- 5. imputation rules
# (method, max gap in hours). A gap LONGER than the limit is left completely empty.
#   linear   straight line between the last and next real value (smooth variables)
#   ffill    repeat the last real value (event-like variables: rain)
#   circular linear on sin/cos, so 350 deg -> 10 deg goes through 0, not through 180
SHORT, LONG = 3, 6
IMPUTE_RULES: dict[str, tuple[str, int]] = {
    "temperature_c": ("linear", SHORT), "humidity_pct": ("linear", SHORT),
    "uv_index": ("linear", SHORT), "wind_speed_ms": ("linear", SHORT),
    "wind_dir_deg": ("circular", SHORT),
    "precip_mm": ("ffill", SHORT), "precip_prob_pct": ("ffill", SHORT),
    "aqi_us": ("linear", LONG), "pm25": ("linear", LONG), "pm10": ("linear", LONG),
    "no2": ("linear", LONG), "o3": ("linear", LONG), "so2": ("linear", LONG),
    "co": ("linear", LONG),
    "aqi_ow": ("ffill", SHORT),  # a 1-5 category: repeat, never invent 2.4
    "pm25_ow": ("linear", LONG), "pm10_ow": ("linear", LONG), "no2_ow": ("linear", LONG),
    "o3_ow": ("linear", LONG), "so2_ow": ("linear", LONG), "co_ow": ("linear", LONG),
}
assert set(IMPUTE_RULES) == set(VALUE_COLS) == set(VALID_RANGE)  # one rule + one range per column

PROCESSED_DIR = BASE_DIR / "data" / "processed"
REPORTS_DIR = BASE_DIR / "reports"


# ---------------------------------------------------------------- 1. validate
def _validate(raw: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Normalise names and keys, drop AQICN columns, remove duplicate (city, hour) rows."""
    if raw is None or raw.empty:
        raise ValueError("Raw data is empty")

    df = raw.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    df = df.drop(columns=[c for c in df.columns if c.endswith("_aqicn")])  # never stored

    missing = {"city", TIME_COL} - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if df["city"].isna().any():
        raise ValueError("city cannot be null")
    df["city"] = df["city"].astype(str).str.strip().str.lower()
    if (df["city"] == "").any():
        raise ValueError("city cannot be empty")

    ts = pd.to_datetime(df[TIME_COL])
    if ts.isna().any():
        raise ValueError(f"{TIME_COL} contains missing values")
    if ts.dt.tz is None:
        # Never guess a timezone: our fetchers always produce UTC-aware times.
        raise ValueError(f"{TIME_COL} must be timezone-aware (UTC); got naive timestamps")
    df[TIME_COL] = ts.dt.tz_convert("UTC").dt.floor("h").astype("datetime64[ns, UTC]")

    duplicate = df.duplicated(["city", TIME_COL], keep="last")
    n_duplicates = int(duplicate.sum())
    df = df.loc[~duplicate].sort_values(["city", TIME_COL]).reset_index(drop=True)
    return df, n_duplicates


# ---------------------------------------------------------------- 2. fuse
def _fuse(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Build the clean column set. Returns (frame, absent_columns, ignored_columns)."""
    out = pd.DataFrame({"city": df["city"], TIME_COL: df[TIME_COL]})
    used, absent = {"city", TIME_COL}, []

    for raw_name, clean_name in OPENMETEO_TO_CLEAN.items():
        used.add(raw_name)
        if raw_name in df.columns:
            out[clean_name] = pd.to_numeric(df[raw_name], errors="coerce").astype("float64")
        else:
            out[clean_name] = np.nan
            absent.append(raw_name)
    for name in OPENWEATHER_AIR:
        used.add(name)
        if name in df.columns:
            out[name] = pd.to_numeric(df[name], errors="coerce").astype("float64")
        else:
            out[name] = np.nan
            absent.append(name)

    ignored = sorted(set(df.columns) - used)  # e.g. temp_ow, pressure_ow (current-only columns)
    return out, sorted(absent), ignored


# ---------------------------------------------------------------- 3. hourly grid
def _hourly_grid(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Give every city a row for EVERY hour between its first and last observation."""
    parts, added = [], {}
    for city, g in df.groupby("city", sort=True):
        g = g.drop(columns="city").set_index(TIME_COL).sort_index()
        full = pd.date_range(g.index.min(), g.index.max(), freq="h")
        added[city] = len(full) - len(g)
        g = g.reindex(full)
        g.index.name = TIME_COL
        g.insert(0, "city", city)
        parts.append(g.reset_index())
    out = pd.concat(parts, ignore_index=True)
    out[TIME_COL] = out[TIME_COL].astype("datetime64[ns, UTC]")
    return out, added


# ---------------------------------------------------------------- 4. plausibility
def _null_out_of_range(df: pd.DataFrame) -> pd.DataFrame:
    """Set impossible values to NaN in place. Returns the counts per (city, column)."""
    rows = []
    for col, (low, high) in VALID_RANGE.items():
        bad = df[col].notna() & ((df[col] < low) | (df[col] > high))
        if bad.any():
            counts = df.loc[bad].groupby("city").size()
            rows += [{"city": c, "column": col, "n": int(n)} for c, n in counts.items()]
            df.loc[bad, col] = np.nan
    df["wind_dir_deg"] = df["wind_dir_deg"] % 360  # 360 means the same direction as 0
    return pd.DataFrame(rows, columns=["city", "column", "n"])


# ---------------------------------------------------------------- 5. imputation helpers
def _gap_lengths(is_missing: pd.Series) -> pd.Series:
    """For every missing hour: the length of the whole gap it belongs to (0 if not missing)."""
    run_id = is_missing.ne(is_missing.shift(fill_value=False)).cumsum()
    return is_missing.groupby(run_id).transform("sum").where(is_missing, 0)


def _fill_short_gaps(s: pd.Series, method: str, max_gap: int) -> tuple[pd.Series, pd.Series]:
    """Fill only gaps of <= max_gap hours that have a real value on BOTH sides.
    Returns (filled series, boolean mask of the positions that were filled)."""
    missing = s.isna()
    if not missing.any():
        return s, missing
    if method == "linear":
        candidate = s.interpolate(method="linear", limit_area="inside")
    elif method == "ffill":
        candidate = s.ffill().where(s.bfill().notna())  # needs a real value later too
    else:
        raise ValueError(f"Unknown imputation method: {method}")
    fillable = missing & (_gap_lengths(missing) <= max_gap) & candidate.notna()
    return s.where(~fillable, candidate), fillable


def _fill_circular(s: pd.Series, max_gap: int) -> tuple[pd.Series, pd.Series]:
    """Wind direction: interpolate sin and cos separately, then turn them back into degrees."""
    radians = np.deg2rad(s)
    sin_filled, mask = _fill_short_gaps(np.sin(radians), "linear", max_gap)
    cos_filled, _ = _fill_short_gaps(np.cos(radians), "linear", max_gap)
    angle = pd.Series(np.rad2deg(np.arctan2(sin_filled, cos_filled)) % 360, index=s.index)
    return s.where(~mask, angle), mask


def _impute(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply IMPUTE_RULES per city. Returns (frame, table of how many values were filled)."""
    out = df.copy()
    out["n_imputed"] = 0
    log_rows = []
    for city, idx in out.groupby("city").groups.items():
        for col, (method, max_gap) in IMPUTE_RULES.items():
            series = out.loc[idx, col]
            if method == "circular":
                filled, mask = _fill_circular(series, max_gap)
            else:
                filled, mask = _fill_short_gaps(series, method, max_gap)
            if mask.any():
                out.loc[idx, col] = filled
                out.loc[mask[mask].index, "n_imputed"] += 1
                log_rows.append({"city": city, "column": col, "n": int(mask.sum())})
    return out, pd.DataFrame(log_rows, columns=["city", "column", "n"])


# ---------------------------------------------------------------- 6. main function
def clean_dataset(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Raw multi-city table in -> (clean table, report dict) out. Does not change `raw`."""
    df, n_duplicates = _validate(raw)
    rows_in = df.groupby("city").size().to_dict()
    df, absent, ignored = _fuse(df)
    df, hours_added = _hourly_grid(df)
    nulled = _null_out_of_range(df)
    df, filled = _impute(df)

    df["is_complete"] = df[TARGET_COLS].notna().all(axis=1)  # all six metrics usable this hour
    ordered = ["city", TIME_COL] + list(OPENMETEO_TO_CLEAN.values()) + OPENWEATHER_AIR
    df = df[ordered + ["n_imputed", "is_complete"]].sort_values(["city", TIME_COL]).reset_index(drop=True)
    df["n_imputed"] = df["n_imputed"].astype("int64")

    def per_city(table: pd.DataFrame, city: str) -> dict:
        t = table[table["city"] == city]
        return {r.column: int(r.n) for r in t.itertuples()}

    report = {"absent_input_columns": absent, "ignored_input_columns": ignored,
              "duplicates_removed_total": n_duplicates, "cities": {}}
    for city, g in df.groupby("city"):
        report["cities"][city] = {
            "rows_in": int(rows_in[city]),
            "rows_out": int(len(g)),
            "hours_added_by_grid": int(hours_added[city]),
            "from": str(g[TIME_COL].min()), "to": str(g[TIME_COL].max()),
            "out_of_range_set_to_nan": per_city(nulled, city),
            "values_imputed": per_city(filled, city),
            "complete_rows": int(g["is_complete"].sum()),
            "still_missing_pct": {c: round(float(g[c].isna().mean() * 100), 1)
                                  for c in VALUE_COLS if g[c].isna().any()},
        }
    return df, report


# ---------------------------------------------------------------- command line
def _write_parquet_atomic(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Clean the raw hourly dataset (Day 3).")
    parser.add_argument("--input", type=Path, default=BASE_DIR / "data" / "raw" / "history.parquet")
    parser.add_argument("--output", type=Path, default=PROCESSED_DIR / "clean_history.parquet")
    parser.add_argument("--report", type=Path, default=REPORTS_DIR / "cleaning_report.json")
    args = parser.parse_args()

    raw = pd.read_parquet(args.input)
    clean, report = clean_dataset(raw)

    _write_parquet_atomic(clean, args.output)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")

    for city, info in report["cities"].items():
        log.info("%s: %d rows in -> %d out | grid added %d | out-of-range %s | imputed %s | complete %d",
                 city, info["rows_in"], info["rows_out"], info["hours_added_by_grid"],
                 sum(info["out_of_range_set_to_nan"].values()),
                 sum(info["values_imputed"].values()), info["complete_rows"])
    log.info("Saved clean data -> %s", args.output)
    log.info("Saved report     -> %s", args.report)


if __name__ == "__main__":
    main()
