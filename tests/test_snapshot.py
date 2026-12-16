"""Snapshot tests with fake fetchers (no internet). Checks hour alignment and failure reporting."""
import pandas as pd
import pytest

import src.ingestion.snapshot as snap
from src.utils.config import TIME_COL

NOW = pd.Timestamp("2026-12-16 10:26", tz="UTC")   # snapshot hour = 10:00
H10, H09, H08 = (pd.Timestamp(f"2026-12-16 {h}:00", tz="UTC") for h in ("10", "09", "08"))


def frame(hour, **cols):
    return pd.DataFrame({"city": "x", TIME_COL: [hour], **{k: [v] for k, v in cols.items()}})


@pytest.fixture
def fakes(monkeypatch):
    """Install working fake sources; tests then override single ones."""
    state = {"ow_w": H10, "ow_a": H10, "om_w": H10, "om_a": H10}
    monkeypatch.setattr(snap, "fetch_openweather_current", lambda city: frame(state["ow_w"], temp_ow=29.0))
    monkeypatch.setattr(snap, "fetch_openweather_air_current", lambda city: frame(state["ow_a"], pm25_ow=10.0))
    monkeypatch.setattr(snap, "fetch_openmeteo_weather", lambda past_days, city: frame(state["om_w"], temp_om=27.0, uv_om=3.5))
    monkeypatch.setattr(snap, "fetch_openmeteo_air", lambda past_days, city: frame(state["om_a"], pm25_om=30.0))
    monkeypatch.setattr(snap, "fetch_aqicn_current", lambda city: pd.DataFrame())
    return state


def test_all_sources_same_hour_give_one_row(fakes):
    r = snap.fetch_current_snapshot("karachi", now=NOW)
    assert len(r) == 1 and r["city"].iloc[0] == "karachi" and r[TIME_COL].iloc[0] == H10
    # live data has the same Open-Meteo weather columns as the history (uv, temp_om, ...)
    assert {"temp_om", "uv_om", "temp_ow", "pm25_om", "pm25_ow"} <= set(r.columns)


def test_source_one_hour_behind_is_aligned_into_one_row(fakes):
    fakes["om_a"] = H09           # Open-Meteo has not published 10:00 yet
    r = snap.fetch_current_snapshot("karachi", now=NOW)
    assert len(r) == 1 and r[TIME_COL].iloc[0] == H10 and r["pm25_om"].iloc[0] == 30.0


def test_source_two_hours_behind_fails_the_city(fakes):
    fakes["om_a"] = H08
    with pytest.raises(RuntimeError, match="Open-Meteo air"):
        snap.fetch_current_snapshot("karachi", now=NOW)


def test_source_from_the_future_is_not_used(fakes):
    fakes["ow_w"] = pd.Timestamp("2026-12-16 11:00", tz="UTC")
    with pytest.raises(RuntimeError, match="OpenWeather weather"):
        snap.fetch_current_snapshot("karachi", now=NOW)


def test_one_city_failing_is_reported_and_others_survive(fakes, monkeypatch):
    def flaky(city):
        if city == "lahore":
            raise RuntimeError("boom")
        return frame(H10, temp_ow=29.0)
    monkeypatch.setattr(snap, "fetch_openweather_current", flaky)
    df, failures = snap.fetch_all_current_snapshots(("karachi", "lahore"), now=NOW)
    assert df["city"].tolist() == ["karachi"]
    assert list(failures) == ["lahore"] and "boom" in failures["lahore"]


def test_all_cities_failing_raises(monkeypatch):
    def always_fail(**kw):
        raise RuntimeError("down")
    for name in ("fetch_openweather_current", "fetch_openweather_air_current"):
        monkeypatch.setattr(snap, name, lambda city, **kw: always_fail())
    monkeypatch.setattr(snap, "fetch_openmeteo_weather", lambda past_days, city: always_fail())
    monkeypatch.setattr(snap, "fetch_openmeteo_air", lambda past_days, city: always_fail())
    monkeypatch.setattr(snap, "fetch_aqicn_current", lambda city: pd.DataFrame())
    with pytest.raises(RuntimeError, match="No city snapshot"):
        snap.fetch_all_current_snapshots(("karachi",), now=NOW)


def test_aqicn_is_merged_when_fresh_and_skipped_when_old(fakes, monkeypatch):
    aq = lambda hour: pd.DataFrame({"city": ["x"], TIME_COL: [hour], "aqi_aqicn": [90.0]})
    monkeypatch.setattr(snap, "fetch_aqicn_current", lambda city: aq(H10))
    assert snap.fetch_current_snapshot("karachi", now=NOW)["aqi_aqicn"].iloc[0] == 90.0
    monkeypatch.setattr(snap, "fetch_aqicn_current", lambda city: aq(H08))
    r = snap.fetch_current_snapshot("karachi", now=NOW)
    assert "aqi_aqicn" not in r.columns and len(r) == 1
