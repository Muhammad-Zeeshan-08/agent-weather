"""Tests for src/preprocessing/cleaning.py (Day 3). Synthetic data only, no files, no internet."""
import numpy as np
import pandas as pd
import pytest

from src.preprocessing.cleaning import (IMPUTE_RULES, OPENMETEO_TO_CLEAN, OPENWEATHER_AIR,
                                        TARGET_COLS, VALID_RANGE, VALUE_COLS, _gap_lengths,
                                        clean_dataset)
from src.utils.config import TIME_COL

START = pd.Timestamp("2026-12-01 00:00", tz="UTC")


def make_raw(n=12, city="karachi", drop_hours=(), **overrides) -> pd.DataFrame:
    """A perfect raw table of n hours, then optional overrides {raw_col: list} and dropped hours."""
    base = {"temp_om": 20.0, "humidity_om": 50.0, "precip_om": 0.0, "precip_prob_om": 10.0,
            "uv_om": 2.0, "wind_speed_om": 3.0, "wind_dir_om": 180.0, "us_aqi_om": 100.0,
            "pm25_om": 30.0, "pm10_om": 50.0, "no2_om": 10.0, "o3_om": 40.0, "so2_om": 2.0,
            "co_om": 300.0, "aqi_ow": 2.0, "pm25_ow": 25.0, "pm10_ow": 45.0, "no2_ow": 9.0,
            "o3_ow": 38.0, "so2_ow": 2.0, "co_ow": 150.0}
    data = {k: [v] * n for k, v in base.items()}
    data.update(overrides)
    df = pd.DataFrame({"city": city, TIME_COL: pd.date_range(START, periods=n, freq="h"), **data})
    return df.drop(index=list(drop_hours)).reset_index(drop=True)


def col(clean, name, city="karachi"):
    return clean.loc[clean.city == city, name].reset_index(drop=True)


# ------------------------------------------------------------------ structure
def test_every_column_has_one_rule_and_one_range():
    assert set(IMPUTE_RULES) == set(VALUE_COLS) == set(VALID_RANGE)
    assert set(TARGET_COLS) <= set(VALUE_COLS)


def test_clean_table_layout_and_flags():
    clean, report = clean_dataset(make_raw())
    assert list(clean.columns) == (["city", TIME_COL] + list(OPENMETEO_TO_CLEAN.values())
                                   + OPENWEATHER_AIR + ["n_imputed", "is_complete"])
    assert len(clean) == 12 and clean["is_complete"].all() and (clean["n_imputed"] == 0).all()
    assert str(clean[TIME_COL].dt.tz) == "UTC"
    assert report["cities"]["karachi"]["rows_out"] == 12


def test_input_is_not_modified():
    raw = make_raw(humidity_om=[50.0] * 11 + [150.0])
    before = raw.copy(deep=True)
    clean_dataset(raw)
    pd.testing.assert_frame_equal(raw, before)


# ------------------------------------------------------------------ validation
def test_naive_timestamps_are_rejected():
    raw = make_raw()
    raw[TIME_COL] = raw[TIME_COL].dt.tz_localize(None)
    with pytest.raises(ValueError, match="timezone-aware"):
        clean_dataset(raw)


def test_missing_city_column_and_empty_input_are_rejected():
    with pytest.raises(ValueError, match="city"):
        clean_dataset(make_raw().drop(columns="city"))
    with pytest.raises(ValueError, match="empty"):
        clean_dataset(make_raw().iloc[0:0])


def test_duplicates_keep_last_and_are_counted():
    raw = make_raw(4)
    dup = raw.iloc[[1]].copy()
    dup["temp_om"] = 25.0
    clean, report = clean_dataset(pd.concat([raw, dup], ignore_index=True))
    assert len(clean) == 4 and report["duplicates_removed_total"] == 1
    assert col(clean, "temperature_c")[1] == 25.0  # the LAST duplicate wins


def test_aqicn_columns_never_reach_the_clean_table():
    raw = make_raw()
    raw["aqi_aqicn"], raw["station_aqicn"] = 151.0, "Somewhere"
    clean, report = clean_dataset(raw)
    assert not any(c.endswith("_aqicn") for c in clean.columns)
    assert not any(c.endswith("_aqicn") for c in report["ignored_input_columns"])


def test_unused_live_only_columns_are_reported_not_kept():
    raw = make_raw()
    raw["temp_ow"] = 29.0
    clean, report = clean_dataset(raw)
    assert "temp_ow" not in clean.columns and "temp_ow" in report["ignored_input_columns"]


def test_absent_source_columns_become_nan_and_are_reported():
    clean, report = clean_dataset(make_raw().drop(columns=["uv_om"]))
    assert clean["uv_index"].isna().all() and "uv_om" in report["absent_input_columns"]
    assert not clean["is_complete"].any()


# ------------------------------------------------------------------ hourly grid
def test_missing_hours_become_rows():
    clean, report = clean_dataset(make_raw(10, drop_hours=[4, 5]))
    assert len(clean) == 10 and report["cities"]["karachi"]["hours_added_by_grid"] == 2
    assert clean[TIME_COL].diff().dropna().eq(pd.Timedelta(hours=1)).all()


# ------------------------------------------------------------------ plausibility
def test_impossible_values_become_nan_and_are_counted():
    raw = make_raw(humidity_om=[50.0] * 10 + [150.0, 50.0], us_aqi_om=[100.0] * 11 + [2745.0],
                   wind_dir_om=[180.0] * 11 + [360.0])
    clean, report = clean_dataset(raw)
    info = report["cities"]["karachi"]["out_of_range_set_to_nan"]
    assert info == {"humidity_pct": 1, "aqi_us": 1}
    assert pd.isna(col(clean, "aqi_us").iloc[-1])  # the 2745 is gone (end of series: not invented)
    assert col(clean, "wind_dir_deg").iloc[-1] == 0.0  # 360 == 0


def test_valid_extreme_values_are_kept():
    clean, report = clean_dataset(make_raw(us_aqi_om=[500.0] * 12, uv_om=[11.0] * 12))
    assert (clean["aqi_us"] == 500).all() and report["cities"]["karachi"]["out_of_range_set_to_nan"] == {}


# ------------------------------------------------------------------ imputation
def test_gap_length_helper():
    s = pd.Series([False, True, True, False, True, False, True, True, True])
    assert list(_gap_lengths(s)) == [0, 2, 2, 0, 1, 0, 3, 3, 3]


def test_short_gap_is_filled_linearly_and_counted():
    temp = [20.0, np.nan, np.nan, 26.0] + [26.0] * 8
    clean, report = clean_dataset(make_raw(temperature_c=None, temp_om=temp))
    assert list(col(clean, "temperature_c").iloc[:4]) == [20.0, 22.0, 24.0, 26.0]
    assert list(clean["n_imputed"].iloc[:4]) == [0, 1, 1, 0]
    assert report["cities"]["karachi"]["values_imputed"] == {"temperature_c": 2}


def test_gap_longer_than_limit_is_left_completely_empty():
    temp = [20.0] + [np.nan] * 4 + [30.0] + [30.0] * 6  # 4 missing > limit 3
    clean, _ = clean_dataset(make_raw(temp_om=temp))
    assert col(clean, "temperature_c").iloc[1:5].isna().all()  # not even partly filled


def test_pollutant_gap_limit_is_six_hours():
    pm = [30.0] + [np.nan] * 6 + [60.0] + [60.0] * 4
    clean, _ = clean_dataset(make_raw(pm25_om=pm))
    assert col(clean, "pm25").iloc[1:7].notna().all()
    pm7 = [30.0] + [np.nan] * 7 + [60.0] + [60.0] * 3
    clean, _ = clean_dataset(make_raw(pm25_om=pm7))
    assert col(clean, "pm25").iloc[1:8].isna().all()


def test_edges_are_never_extrapolated():
    temp = [np.nan, np.nan] + [20.0] * 8 + [np.nan, np.nan]
    clean, _ = clean_dataset(make_raw(temp_om=temp))
    t = col(clean, "temperature_c")
    assert t.iloc[:2].isna().all() and t.iloc[-2:].isna().all()


def test_wind_direction_goes_the_short_way_round():
    wd = [350.0, np.nan, 10.0] + [10.0] * 9
    clean, _ = clean_dataset(make_raw(wind_dir_om=wd))
    middle = col(clean, "wind_dir_deg").iloc[1]
    assert min(middle, 360 - middle) < 1.0  # about 0 (north), NOT 180 (south)


def test_rain_is_repeated_not_interpolated_and_not_extended_past_the_end():
    rain = [0.0, 0.5, np.nan, np.nan, 0.0] + [0.0] * 5 + [0.4, np.nan]
    clean, _ = clean_dataset(make_raw(12, precip_om=rain))
    p = col(clean, "precip_mm")
    assert p.iloc[2] == 0.5 and p.iloc[3] == 0.5  # repeated, not 0.33 / 0.17
    assert pd.isna(p.iloc[-1])                    # the newest hour is never invented


def test_openweather_category_aqi_is_repeated_not_averaged():
    aqi = [2.0, np.nan, np.nan, 4.0] + [4.0] * 8
    clean, _ = clean_dataset(make_raw(aqi_ow=aqi))
    assert list(col(clean, "aqi_ow").iloc[:4]) == [2.0, 2.0, 2.0, 4.0]


def test_cities_never_leak_into_each_other():
    a = make_raw(8, city="karachi", temp_om=[20.0, np.nan, 20.0] + [20.0] * 5)
    b = make_raw(8, city="lahore", temp_om=[5.0] * 8)
    clean, _ = clean_dataset(pd.concat([a, b], ignore_index=True))
    assert col(clean, "temperature_c", "karachi").iloc[1] == 20.0  # not pulled toward 5.0
    assert (col(clean, "temperature_c", "lahore") == 5.0).all()


def test_a_bad_city_is_visible_in_the_report():
    bad = make_raw(10, city="riyadh", us_aqi_om=[2000.0] * 10)
    good = make_raw(10, city="karachi")
    clean, report = clean_dataset(pd.concat([good, bad], ignore_index=True))
    assert report["cities"]["riyadh"]["complete_rows"] == 0
    assert report["cities"]["riyadh"]["still_missing_pct"]["aqi_us"] == 100.0
    assert report["cities"]["karachi"]["complete_rows"] == 10
