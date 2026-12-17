"""
Offline tests: no internet and no API keys needed.
They feed small fake JSON (same shape as the real APIs) into the parse_* functions.
Run from the project root:  python -m pytest -q
"""
import pandas as pd
import pytest

from src.ingestion.air_quality_api import (parse_aqicn, parse_openmeteo_air,
                                           parse_openweather_air)
from src.ingestion.weather_api import parse_openmeteo_weather, parse_openweather_current
from src.utils.config import TIME_COL
from src.utils.time_utils import to_utc_hour

DT = 1796900000  # some unix time (seconds)


def test_time_is_utc_and_rounded_to_hour():
    ts = to_utc_hour([DT + 1234], unit="s").iloc[0]
    assert str(ts.tz) == "UTC"
    assert ts.minute == 0 and ts.second == 0


def test_openweather_current_missing_rain_is_zero():
    data = {"dt": DT, "main": {"temp": 24.5, "humidity": 60, "pressure": 1013},
            "wind": {"speed": 3.2, "deg": 200}, "clouds": {"all": 10}}  # no "rain" key
    df = parse_openweather_current(data)
    assert len(df) == 1 and df["precip_ow"].iloc[0] == 0.0
    assert df["temp_ow"].iloc[0] == 24.5


def test_openweather_air_history_many_rows():
    item = lambda t: {"dt": t, "main": {"aqi": 3},
                      "components": {"pm2_5": 40.1, "pm10": 80.0, "no2": 10, "o3": 5, "so2": 2, "co": 300}}
    df = parse_openweather_air({"list": [item(DT), item(DT + 3600)]})
    assert len(df) == 2 and df["pm25_ow"].iloc[0] == 40.1
    assert str(df[TIME_COL].dt.tz) == "UTC"  # timezone must survive the conversion


def test_openweather_air_empty_list_gives_empty_frame_with_columns():
    df = parse_openweather_air({"list": []})
    assert df.empty and TIME_COL in df.columns


def _aqicn(aqi="-", geo=(24.85, 67.0), iso="2026-12-10T13:00:00+05:00", iaqi=None):
    return {"status": "ok", "data": {"aqi": aqi, "time": {"v": DT, "iso": iso},
            "iaqi": iaqi if iaqi is not None else {"pm25": {"v": 95}},
            "city": {"name": "Test Station", "geo": list(geo)}}}


def test_aqicn_ok_and_dash_aqi_becomes_nan():
    df = parse_aqicn(_aqicn(), now=pd.Timestamp("2026-12-10T12:00:00Z"))
    assert pd.isna(df["aqi_aqicn"].iloc[0])
    assert df["pm25_aqicn"].iloc[0] == 95
    assert pd.isna(df["pm10_aqicn"].iloc[0])  # pollutant not reported -> NaN, not a crash


def test_aqicn_time_uses_real_utc_offset():
    # 13:00 at UTC+05:00 is 08:00 UTC
    ts = parse_aqicn(_aqicn(),now=pd.Timestamp("2026-12-10T12:00:00Z"),)[TIME_COL].iloc[0]
    assert ts == pd.Timestamp("2026-12-10 08:00", tz="UTC")
    # a +05:30 station (India): 13:00 local is 07:30 UTC, floored to 07:00
    ts = parse_aqicn( _aqicn(iso="2026-12-10T13:00:00+05:30"), now=pd.Timestamp("2026-12-10T12:00:00Z"),)[TIME_COL].iloc[0]
    assert ts == pd.Timestamp("2026-12-10 07:00", tz="UTC")


def test_aqicn_station_in_another_city_is_rejected():
    ahmedabad = (23.04, 72.45)  # the wrong station we really received once
    with pytest.raises(ValueError, match="km from Karachi"):
        parse_aqicn(_aqicn(geo=ahmedabad), now=pd.Timestamp("2026-12-10T12:00:00Z"))


def test_aqicn_stale_reading_is_rejected():
    # reading at 08:00 UTC, "now" is 3 days later (limit is 6 hours)
    with pytest.raises(ValueError, match="stale"):
        parse_aqicn(_aqicn(), now=pd.Timestamp("2026-12-13T08:00:00Z"))


def test_aqicn_without_iso_timestamp_is_rejected_not_guessed():
    payload = _aqicn()
    del payload["data"]["time"]["iso"]   # only the ambiguous "v" is left
    with pytest.raises(ValueError, match="ISO timestamp"):
        parse_aqicn(payload, now=pd.Timestamp("2026-12-10T12:00:00Z"))


def test_aqicn_future_timestamp_is_rejected():
    with pytest.raises(ValueError, match="future"):
        parse_aqicn(_aqicn(), now=pd.Timestamp("2026-12-10T06:00:00Z"))


def test_aqicn_error_status_raises():
    with pytest.raises(ValueError):
        parse_aqicn({"status": "error", "data": "Invalid key"})


def test_openmeteo_weather_columns_and_utc():
    data = {"hourly": {"time": ["2026-12-10T08:00", "2026-12-10T09:00"],
                       "temperature_2m": [22.0, 23.0], "relative_humidity_2m": [50, 48],
                       "precipitation": [0.0, 0.0], "precipitation_probability": [None, None],
                       "uv_index": [1.0, 2.0], "wind_speed_10m": [3.0, 3.5],
                       "wind_direction_10m": [180, 190]}}
    df = parse_openmeteo_weather(data)
    assert "city" in df.columns
    assert TIME_COL in df.columns
    assert "temp_om" in df.columns
    assert str(df[TIME_COL].dt.tz) == "UTC" and len(df) == 2


def test_sources_merge_on_the_same_hour():
    w = parse_openmeteo_weather({"hourly": {"time": ["2026-12-10T08:00"], "temperature_2m": [22.0],
        "relative_humidity_2m": [50], "precipitation": [0.0], "precipitation_probability": [None],
        "uv_index": [1.0], "wind_speed_10m": [3.0], "wind_direction_10m": [180]}})
    a = parse_openmeteo_air({"hourly": {"time": ["2026-12-10T08:00"], "us_aqi": [120], "pm2_5": [40.0],
        "pm10": [70.0], "nitrogen_dioxide": [10], "ozone": [30], "sulphur_dioxide": [2],
        "carbon_monoxide": [250]}})
    ow = parse_openweather_air({"list": [{"dt": int(pd.Timestamp("2026-12-10 08:20", tz="UTC").timestamp()),
        "main": {"aqi": 3}, "components": {"pm2_5": 41.0}}]})
    keys = ["city", TIME_COL]  # the same keys the real pipeline merges on
    merged = w.merge(a, on=keys, how="outer").merge(ow, on=keys, how="outer")
    assert len(merged) == 1  # all three sources land on the same hour -> ONE row