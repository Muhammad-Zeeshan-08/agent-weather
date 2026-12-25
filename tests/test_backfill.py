"""Backfill tests with fake fetchers: window filtering and per-city failure isolation."""
import pandas as pd
import pytest

import src.ingestion.historical_backfill as hb
from src.utils.config import TIME_COL

END = pd.Timestamp.now(tz="UTC").floor("h")


def hours(n_before_end, extra_after=0, extra_before=0):
    """Hourly stamps from (END - n_before_end - extra_before) to (END + extra_after - 1h)."""
    return pd.date_range(END - pd.Timedelta(hours=n_before_end + extra_before),
                         END + pd.Timedelta(hours=extra_after) - pd.Timedelta(hours=1), freq="h")


def frame(stamps, **cols):
    return pd.DataFrame({"city": "x", TIME_COL: stamps, **{k: 1.0 for k in cols}})


@pytest.fixture
def sources(monkeypatch):
    days = 1
    window = hours(24)
    monkeypatch.setattr(hb, "fetch_openmeteo_weather", lambda past_days, city: frame(hours(24, extra_after=3, extra_before=5), temp_om=1))
    monkeypatch.setattr(hb, "fetch_openmeteo_air", lambda past_days, city: frame(window, pm25_om=1))
    monkeypatch.setattr(hb, "fetch_openweather_air_history", lambda start, end, city: frame(window, pm25_ow=1))
    return days


def test_window_is_enforced_and_sources_merge_to_one_row_per_hour(sources):
    df, failures = hb.fetch_history(days=1, cities=("karachi", "lahore"))
    assert failures == {}
    assert df.groupby("city").size().to_dict() == {"karachi": 24, "lahore": 24}
    assert df[TIME_COL].max() < END and df[TIME_COL].min() >= END - pd.Timedelta(days=1)
    assert not df.duplicated(["city", TIME_COL]).any()
    assert {"temp_om", "pm25_om", "pm25_ow"} <= set(df.columns)


def test_a_failing_source_fails_only_that_city(sources, monkeypatch):
    def history(start, end, city):
        if city == "lahore":
            raise RuntimeError("OpenWeather down")
        return frame(hours(24), pm25_ow=1)
    monkeypatch.setattr(hb, "fetch_openweather_air_history", history)
    df, failures = hb.fetch_history(days=1, cities=("karachi", "lahore"))
    assert df["city"].unique().tolist() == ["karachi"]
    assert list(failures) == ["lahore"] and "OpenWeather air history" in failures["lahore"]


def test_empty_source_counts_as_failure(sources, monkeypatch):
    monkeypatch.setattr(hb, "fetch_openmeteo_air", lambda past_days, city: pd.DataFrame())
    with pytest.raises(RuntimeError, match="No historical data"):
        hb.fetch_history(days=1, cities=("karachi",))


@pytest.mark.parametrize("bad", [0, 93, -1, 2.5, True, "7"])
def test_invalid_days_are_rejected(bad):
    with pytest.raises(ValueError, match="days must be"):
        hb.fetch_history(days=bad, cities=("karachi",))


def test_an_optional_source_may_fail_but_a_mandatory_one_may_not(sources, monkeypatch):
    def down(**kw):
        raise RuntimeError("timeout")
    optional = ("OpenWeather air history",)
    monkeypatch.setattr(hb, "fetch_openweather_air_history", down)
    df, failures = hb.fetch_history(days=1, cities=("karachi",), optional=optional)
    assert len(df) == 24 and failures == {} and "pm25_ow" not in df

    monkeypatch.setattr(hb, "fetch_openmeteo_weather", down)
    with pytest.raises(RuntimeError, match="Open-Meteo weather"):
        hb.fetch_history(days=1, cities=("karachi",), optional=optional)
