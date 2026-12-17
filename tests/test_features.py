"""Tests for src/preprocessing/feature_engineering.py (Day 4). Synthetic data, no files."""
import numpy as np
import pandas as pd
import pytest

from src.preprocessing.cleaning import clean_dataset
from src.preprocessing.feature_engineering import (FEATURE_COLUMNS, FLAG_COLUMNS, HORIZON,
                                                   TARGET_COLUMNS, build_feature_table,
                                                   latest_feature_rows, split_train,
                                                   wind_dir_from_sin_cos)
from src.utils.config import TIME_COL

START = pd.Timestamp("2026-12-01 00:00", tz="UTC")


def make_clean(n=100, city="karachi", seed=0, **overrides) -> pd.DataFrame:
    """Raw-looking hourly data (smooth + noise) pushed through the real cleaning step."""
    rng = np.random.default_rng(seed)
    h = np.arange(n)
    daily = np.sin(2 * np.pi * h / 24)
    raw = pd.DataFrame({
        "city": city, TIME_COL: pd.date_range(START, periods=n, freq="h"),
        "temp_om": 22 + 5 * daily + rng.normal(0, .2, n), "humidity_om": 60 - 10 * daily + rng.normal(0, 1, n),
        "precip_om": np.where(h % 37 == 0, 0.5, 0.0), "precip_prob_om": 10 + 5 * daily,
        "uv_om": np.clip(4 * daily, 0, None), "wind_speed_om": 3 + daily + rng.normal(0, .1, n),
        "wind_dir_om": (180 + 90 * daily) % 360, "us_aqi_om": 100 + 20 * daily, "pm25_om": 30 + 5 * daily,
        "pm10_om": 50 + 5 * daily, "no2_om": 10 + daily, "o3_om": 40 + daily, "so2_om": 2 + 0 * h,
        "co_om": 300 + 10 * daily, "aqi_ow": 2.0, "pm25_ow": 25 + 4 * daily, "pm10_ow": 45 + 0 * h,
        "no2_ow": 9 + 0 * h, "o3_ow": 38 + 0 * h, "so2_ow": 2 + 0 * h, "co_ow": 150 + 0 * h,
    })
    for k, v in overrides.items():
        raw[k] = v
    clean, _ = clean_dataset(raw)
    return clean


def col(df, name, city="karachi"):
    return df.loc[df.city == city, name].reset_index(drop=True)


# ------------------------------------------------------------------ structure
def test_all_columns_exist_without_duplicates():
    f = build_feature_table(make_clean())
    assert len(set(f.columns)) == len(f.columns)
    for c in FEATURE_COLUMNS + TARGET_COLUMNS + FLAG_COLUMNS:
        assert c in f.columns
    assert len(f) == 100                      # no row is thrown away
    assert "wind_dir_deg_lag1" not in f.columns  # raw degrees are never lagged


def test_newest_24_hours_are_kept_as_forecast_rows():
    f = build_feature_table(make_clean(100))
    last24 = f.tail(HORIZON)
    assert last24["is_forecast_row"].all() and not last24["has_target"].any()
    assert not f.head(100 - HORIZON)["is_forecast_row"].any()
    assert last24["is_forecast_ready"].all()       # features exist -> they can drive a forecast


def test_train_ready_count_is_exact():
    f = build_feature_table(make_clean(100))
    # needs a full 24h of history (rows 24..) and a target 24h ahead (rows ..75)
    assert int(f["is_train_ready"].sum()) == 100 - 24 - 24
    assert not (f["is_train_ready"] & f["is_forecast_row"]).any()


def test_split_train_and_latest_rows():
    f = build_feature_table(pd.concat([make_clean(100, "karachi"), make_clean(100, "lahore", seed=1)]))
    assert split_train(f)["is_train_ready"].all()
    latest = latest_feature_rows(f)
    assert sorted(latest["city"]) == ["karachi", "lahore"]
    assert (latest[TIME_COL] == f[TIME_COL].max()).all()


# ------------------------------------------------------------------ correctness
def test_targets_are_exactly_24_hours_ahead():
    f = build_feature_table(make_clean(100))
    t = col(f, "target_temperature_c_24h")
    assert t.iloc[10] == col(f, "temperature_c").iloc[34]
    assert t.iloc[-24:].isna().all()


def test_no_leakage_features_ignore_the_future():
    clean = make_clean(100)
    changed = clean.copy()
    changed.loc[changed.index >= 61, [c for c in changed.columns if changed[c].dtype == float]] *= 100
    a, b = build_feature_table(clean), build_feature_table(changed)
    first_60 = slice(0, 60)  # .loc is inclusive: rows 0..60 may only depend on hours 0..60
    pd.testing.assert_frame_equal(a.loc[first_60, FEATURE_COLUMNS], b.loc[first_60, FEATURE_COLUMNS])


def test_lag_and_strict_rolling_window():
    f = build_feature_table(make_clean(100))
    temp = col(f, "temperature_c")
    assert col(f, "temperature_c_lag3").iloc[10] == temp.iloc[7]
    assert col(f, "temperature_c_roll24_mean").iloc[:23].isna().all()    # no partial windows
    assert col(f, "temperature_c_roll24_mean").iloc[23] == pytest.approx(temp.iloc[:24].mean())
    assert col(f, "temperature_c_roc1").iloc[5] == pytest.approx(temp.iloc[5] - temp.iloc[4])


def test_wind_direction_is_circular():
    wd = np.where(np.arange(100) % 2 == 0, 350.0, 10.0)   # flips between 350 and 10 degrees
    f = build_feature_table(make_clean(100, wind_dir_om=wd))
    mean_sin, mean_cos = col(f, "wind_dir_sin_roll6_mean").iloc[30], col(f, "wind_dir_cos_roll6_mean").iloc[30]
    angle = float(wind_dir_from_sin_cos(mean_sin, mean_cos))
    assert min(angle, 360 - angle) < 1.0        # about north, NOT 180 (south)


def test_wind_dir_from_sin_cos_roundtrip():
    deg = np.array([0.0, 90.0, 180.0, 270.0, 359.0, 1.0])
    back = wind_dir_from_sin_cos(np.sin(np.deg2rad(deg)), np.cos(np.deg2rad(deg)))
    assert np.allclose(back, deg, atol=1e-6)


def test_rain_target_is_binary_and_follows_precipitation():
    precip = np.zeros(100)
    precip[40] = 0.5
    f = build_feature_table(make_clean(100, precip_om=precip))
    rain = col(f, "target_rain_24h")
    assert rain.iloc[16] == 1.0 and rain.iloc[15] == 0.0   # hour 16 looks 24h ahead to hour 40
    assert set(rain.dropna().unique()) <= {0.0, 1.0}


def test_cities_do_not_leak_into_each_other():
    k, l = make_clean(100, "karachi", seed=0), make_clean(100, "lahore", seed=1, temp_om=5.0)
    both = build_feature_table(pd.concat([k, l], ignore_index=True))
    alone = build_feature_table(k)
    pd.testing.assert_frame_equal(both[both.city == "karachi"].reset_index(drop=True), alone)


def test_a_missing_feature_value_makes_the_row_not_train_ready():
    clean = make_clean(100)
    clean.loc[40, "pm10"] = np.nan   # one hole in a feature column
    f = build_feature_table(clean)
    assert not f.loc[40, "is_train_ready"] and f.loc[41, "is_train_ready"]


# ------------------------------------------------------------------ input checks
def test_gaps_duplicates_and_naive_time_are_rejected():
    clean = make_clean(50)
    with pytest.raises(ValueError, match="one-per-hour"):
        build_feature_table(clean.drop(index=10))
    with pytest.raises(ValueError, match="timezone-aware"):
        naive = clean.copy()
        naive[TIME_COL] = naive[TIME_COL].dt.tz_localize(None)
        build_feature_table(naive)
    with pytest.raises(ValueError, match="missing columns"):
        build_feature_table(clean.drop(columns=["pm25"]))
    with pytest.raises(ValueError, match="empty"):
        build_feature_table(clean.iloc[0:0])
