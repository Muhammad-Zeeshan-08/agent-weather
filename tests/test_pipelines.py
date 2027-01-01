"""Tests for the historical and hourly pipelines. Everything runs in a temp folder, local backend."""
import numpy as np
import pandas as pd
import pytest
import requests

import scripts.run_feature_pipeline as fp
import scripts.run_hourly_pipeline as hp
import src.storage.store as store
from src.preprocessing.cleaning import OPENWEATHER_AIR
from src.storage.schemas import FEATURES_FG_NAME, RAW_COLUMNS, RAW_FG_NAME, to_raw_schema
from src.utils import http
from src.utils.config import TIME_COL

END = pd.Timestamp("2026-12-16 10:00", tz="UTC")


def raw_history(city, hours=120, end=END, seed=0, **overrides) -> pd.DataFrame:
    """Raw rows in the exact RAW_COLUMNS layout, ending at `end` (inclusive)."""
    rng = np.random.default_rng(seed)
    h = np.arange(hours)
    d = np.sin(2 * np.pi * h / 24)
    df = pd.DataFrame({
        "city": city, TIME_COL: pd.date_range(end=end, periods=hours, freq="h"),
        "temp_om": 22 + 5 * d + rng.normal(0, .1, hours), "humidity_om": 60 - 10 * d, "precip_om": 0.0,
        "precip_prob_om": 10 + 5 * d, "uv_om": np.clip(4 * d, 0, None), "wind_speed_om": 3 + d,
        "wind_dir_om": (180 + 90 * d) % 360, "us_aqi_om": 100 + 20 * d, "pm25_om": 30 + 5 * d,
        "pm10_om": 50.0, "no2_om": 10.0, "o3_om": 40.0, "so2_om": 2.0, "co_om": 300.0,
        "aqi_ow": 2.0, "pm25_ow": 25 + 4 * d, "pm10_ow": 45.0, "no2_ow": 9.0, "o3_ow": 38.0,
        "so2_ow": 2.0, "co_ow": 150.0,
    })
    for k, v in overrides.items():
        df[k] = v
    return df[RAW_COLUMNS]


@pytest.fixture
def local_store(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "LOCAL_PATH", tmp_path / "raw.parquet")
    monkeypatch.setenv("STORAGE_BACKEND", "local")

    def offline(**kw):
        raise RuntimeError("no internet in tests")
    monkeypatch.setattr(hp, "fetch_history", offline)
    return tmp_path


# ------------------------------------------------------------------ historical pipeline
def test_feature_pipeline_ignores_inactive_cities_and_writes_files(tmp_path, local_store):
    hist = pd.concat([raw_history("karachi"), raw_history("lahore", seed=1),
                      raw_history("riyadh", seed=2, us_aqi_om=2745.0)], ignore_index=True)
    path = tmp_path / "history.parquet"
    hist.to_parquet(path, index=False)

    summary = fp.run_pipeline(path, ("karachi", "lahore"), tmp_path / "clean.parquet",
                              tmp_path / "feat.parquet", tmp_path / "report.json", save_store=True)

    assert summary["cities"] == ["karachi", "lahore"] and summary["ignored_cities"] == {"riyadh": 120}
    assert summary["per_city"]["karachi"] == {"rows": 120, "train_ready": 120 - 24 - 24, "forecast_ready": 24}
    assert (tmp_path / "clean.parquet").exists() and (tmp_path / "report.json").exists()
    feats = pd.read_parquet(tmp_path / "feat.parquet")
    assert "riyadh" not in set(feats["city"]) and len(feats) == 240

    # the store got ONLY complete rows, in its OWN file (not mixed with raw rows)
    saved = pd.read_parquet(local_store / f"{FEATURES_FG_NAME}.parquet")
    assert saved["is_train_ready"].sum() + saved["is_forecast_ready"].sum() == len(saved)
    assert len(saved) == 2 * ((120 - 24 - 24) + 24)   # train-ready + forecast-ready per city


def test_feature_pipeline_missing_file_and_no_active_rows(tmp_path):
    with pytest.raises(FileNotFoundError, match="historical_backfill"):
        fp.run_pipeline(tmp_path / "nope.parquet", ("karachi",))
    path = tmp_path / "h.parquet"
    raw_history("riyadh").to_parquet(path, index=False)
    with pytest.raises(ValueError, match="No rows left"):
        fp.run_pipeline(path, ("karachi",), tmp_path / "c.parquet", tmp_path / "f.parquet", tmp_path / "r.json")


# ------------------------------------------------------------------ hourly pipeline
def fake_fetch(hour, fail=()):
    """A fetcher like fetch_all_current_snapshots: one row per city, with extra live-only columns."""
    def fetch(cities, now=None):
        rows = []
        for c in cities:
            if c in fail:
                continue
            r = raw_history(c, hours=1, end=hour, seed=hash(c) % 7)
            r["temp_ow"], r["clouds_ow"], r["aqi_aqicn"] = 29.0, 10, 151.0   # must NOT reach the store
            rows.append(r)
        return pd.concat(rows, ignore_index=True), {c: "RuntimeError: boom" for c in fail}
    return fetch


def seed_raw_store(hours=120, end=END - pd.Timedelta(hours=1)):
    for i, c in enumerate(("karachi", "lahore")):
        store.save_features(raw_history(c, hours, end, seed=i), RAW_FG_NAME)


def test_hourly_run_creates_forecast_rows_for_the_new_hour(local_store):
    seed_raw_store()
    result = hp.run(("karachi", "lahore"), fetch=fake_fetch(END))
    assert result["failures"] == {} and result["cities_ok"] == ["karachi", "lahore"]
    assert result["latest_forecast_hour"] == {"karachi": str(END), "lahore": str(END)}

    raw = pd.read_parquet(local_store / "raw.parquet")
    assert list(raw.columns) == RAW_COLUMNS            # fixed schema: no temp_ow / clouds_ow / aqicn
    assert raw.groupby("city").size().to_dict() == {"karachi": 121, "lahore": 121}

    feats = pd.read_parquet(local_store / f"{FEATURES_FG_NAME}.parquet")
    assert (feats["is_train_ready"] | feats["is_forecast_ready"]).all()
    assert feats[feats.is_forecast_ready][TIME_COL].max() == END


def test_hourly_run_is_idempotent(local_store):
    seed_raw_store()
    hp.run(("karachi", "lahore"), fetch=fake_fetch(END))
    first = pd.read_parquet(local_store / f"{FEATURES_FG_NAME}.parquet")
    hp.run(("karachi", "lahore"), fetch=fake_fetch(END))
    second = pd.read_parquet(local_store / f"{FEATURES_FG_NAME}.parquet")
    assert len(first) == len(second) and not second.duplicated(["city", TIME_COL]).any()


def test_hourly_run_works_even_if_the_store_is_slow_to_show_the_new_row(local_store, monkeypatch):
    seed_raw_store()
    real_load = hp.load_features
    monkeypatch.setattr(hp, "load_features",
                        lambda fg: real_load(fg)[lambda d: d[TIME_COL] < END])   # newest hour not readable yet
    result = hp.run(("karachi", "lahore"), fetch=fake_fetch(END))
    assert result["latest_forecast_hour"] == {"karachi": str(END), "lahore": str(END)}


def test_hourly_run_reports_a_failed_city_and_still_saves_the_rest(local_store):
    seed_raw_store()
    result = hp.run(("karachi", "lahore"), fetch=fake_fetch(END, fail=("lahore",)))
    assert list(result["failures"]) == ["lahore"] and result["cities_ok"] == ["karachi"]
    assert "karachi" in result["latest_forecast_hour"]


def test_hourly_run_without_enough_history_saves_no_feature_rows(local_store, monkeypatch):
    result = hp.run(("karachi",), fetch=fake_fetch(END))     # store is empty: only 1 raw row exists
    assert result["feature_rows_saved"] == 0 and result["feature_backend"] is None
    assert result["raw_rows_saved"] == 1
    monkeypatch.setattr(hp, "run", lambda: result)
    assert hp.main() == 1                                    # the job must turn red, not stay green


def exit_code(result, monkeypatch) -> int:
    monkeypatch.setattr(hp, "run", lambda: result)
    return hp.main()


def test_job_is_red_when_only_old_feature_rows_are_saved(local_store, monkeypatch):
    # 39 hours are missing: rows from before the hole are still saved, but there is nothing to forecast from
    seed_raw_store(end=END - pd.Timedelta(hours=40))
    result = hp.run(("karachi", "lahore"), fetch=fake_fetch(END))
    assert result["feature_rows_saved"] > 0 and result["stale_cities"] == []
    assert result["cities_without_fresh_forecast_row"] == ["karachi", "lahore"]
    assert exit_code(result, monkeypatch) == 1


def test_job_is_red_when_one_city_has_no_forecast_row(local_store, monkeypatch):
    store.save_features(raw_history("karachi", end=END - pd.Timedelta(hours=1)), RAW_FG_NAME)
    result = hp.run(("karachi", "lahore"), fetch=fake_fetch(END))
    assert result["cities_without_fresh_forecast_row"] == ["lahore"]
    assert exit_code(result, monkeypatch) == 1


def test_job_is_red_when_a_city_has_only_old_raw_data(local_store, monkeypatch):
    seed_raw_store(end=END - pd.Timedelta(hours=5))
    result = hp.run(("karachi", "lahore"), fetch=fake_fetch(END, fail=("lahore",)))
    assert result["stale_cities"] == ["lahore"]
    # the raw check must work on its own too
    assert exit_code({**result, "cities_without_fresh_forecast_row": []}, monkeypatch) == 1


def test_job_is_green_when_every_city_has_a_fresh_forecast_row(local_store, monkeypatch):
    seed_raw_store()
    assert exit_code(hp.run(("karachi", "lahore"), fetch=fake_fetch(END)), monkeypatch) == 0


def fake_history(end):
    """Stands in for fetch_history: complete hourly rows up to `end`."""
    def fetch(days, cities, **options):
        return pd.concat([raw_history(c, days * 24, end) for c in cities], ignore_index=True), {}
    return fetch


def test_hourly_run_refills_hours_that_the_scheduler_missed(local_store, monkeypatch):
    # the job last ran 8 hours ago, so 7 hours per city are missing: too long for imputation
    seed_raw_store(end=END - pd.Timedelta(hours=8))
    broken = hp.run(("karachi", "lahore"), fetch=fake_fetch(END))
    assert broken["hours_missing"] == 14 and broken["hours_refilled"] == 0
    assert broken["latest_forecast_hour"]["karachi"] != str(END)   # stuck at the last hour before the hole

    monkeypatch.setattr(hp, "fetch_history", fake_history(END - pd.Timedelta(hours=1)))
    fixed = hp.run(("karachi", "lahore"), fetch=fake_fetch(END))
    assert fixed["hours_refilled"] == 14
    assert fixed["latest_forecast_hour"] == {"karachi": str(END), "lahore": str(END)}
    assert hp.run(("karachi", "lahore"), fetch=fake_fetch(END))["hours_missing"] == 0   # stays fixed


def test_refill_works_without_openweather_history(local_store, monkeypatch):
    """The real case of 24 December: Open-Meteo answered, OpenWeather history timed out."""
    seed_raw_store(end=END - pd.Timedelta(hours=60))
    asked = {}

    def open_meteo_only(days, cities, optional=(), **request):
        asked["optional"] = optional
        rows, _ = fake_history(END - pd.Timedelta(hours=1))(days, cities)
        rows[OPENWEATHER_AIR] = np.nan
        return rows, {}
    monkeypatch.setattr(hp, "fetch_history", open_meteo_only)
    result = hp.run(("karachi", "lahore"), fetch=fake_fetch(END))
    assert asked["optional"] == ("OpenWeather air history",)
    assert result["latest_forecast_hour"] == {"karachi": str(END), "lahore": str(END)}


def test_snapshot_is_saved_even_if_the_store_cannot_be_read(local_store, monkeypatch):
    seed_raw_store()

    def broken(name):
        raise RuntimeError("read timeout")
    with monkeypatch.context() as m:
        m.setattr(hp, "load_features", broken)
        with pytest.raises(RuntimeError, match="read timeout"):   # the job is red ...
            hp.run(("karachi", "lahore"), fetch=fake_fetch(END))
    saved = store.load_features(RAW_FG_NAME)
    assert saved.groupby("city")[TIME_COL].max().eq(END).all()     # ... but the new hour is stored


def test_a_dead_history_api_cannot_use_up_the_job_time(monkeypatch):
    """Every request times out. Add up the waiting time instead of really waiting."""
    waited = []

    def timeout(url, params=None, timeout=0):
        waited.append(timeout)
        raise requests.Timeout("slow")
    monkeypatch.setenv("OPENWEATHER_API_KEY", "test")
    monkeypatch.setattr(http.requests, "get", timeout)
    monkeypatch.setattr(http.time, "sleep", waited.append)
    gaps = pd.DataFrame({"city": ["karachi", "lahore"], TIME_COL: [END, END]})
    assert hp.refill(gaps, hp.LOOKBACK_HOURS).empty
    assert waited and sum(waited) <= 16 * 60     # the workflow stops after 45 minutes, the saves need the rest


def test_rows_with_empty_columns_are_refilled_later(local_store, monkeypatch):
    for c in ("karachi", "lahore"):
        rows = raw_history(c, end=END - pd.Timedelta(hours=1))
        rows.loc[rows[TIME_COL] > END - pd.Timedelta(hours=20), OPENWEATHER_AIR] = np.nan
        store.save_features(rows, RAW_FG_NAME)
    monkeypatch.setattr(hp, "fetch_history", fake_history(END - pd.Timedelta(hours=1)))
    result = hp.run(("karachi", "lahore"), fetch=fake_fetch(END))
    assert result["hours_missing"] == result["hours_refilled"] == 2 * 19
    assert store.load_features(RAW_FG_NAME).notna().all(axis=None)


def test_refill_never_erases_a_stored_value():
    old, new = raw_history("karachi", hours=2), raw_history("karachi", hours=2)
    old["temp_om"], new["pm25_ow"] = np.nan, np.nan
    merged = hp.keep_known_values(new, old)
    assert merged["temp_om"].tolist() == new["temp_om"].tolist()
    assert merged["pm25_ow"].tolist() == old["pm25_ow"].tolist()


def test_hourly_run_survives_a_total_snapshot_failure(local_store, monkeypatch):
    seed_raw_store(end=END - pd.Timedelta(hours=3))
    monkeypatch.setattr(hp, "fetch_history", fake_history(END - pd.Timedelta(hours=1)))

    def down(cities, now=None):
        raise RuntimeError("No city snapshot could be collected")
    result = hp.run(("karachi", "lahore"), fetch=down, now=END)
    assert result["stale_cities"] == [] and set(result["failures"]) == {"karachi", "lahore"}
    assert result["latest_forecast_hour"]["karachi"] == str(END - pd.Timedelta(hours=1))


# ------------------------------------------------------------------ schema + store
def test_to_raw_schema_fixes_columns():
    df = pd.DataFrame({"City": ["x"], TIME_COL: [END], "temp_om": [1.0], "temp_ow": [2.0], "aqi_aqicn": [3.0]})
    out = to_raw_schema(df)
    assert list(out.columns) == RAW_COLUMNS and out["temp_om"].iloc[0] == 1.0 and out["pm25_ow"].isna().all()
