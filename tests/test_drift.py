"""Tests for the drift calculations and the log tables."""
import numpy as np
import pandas as pd
import pytest

import src.storage.store as store
from src.monitoring.drift import LIVE_HOURS, data_drift, forecast_errors, learned_limit, model_drift, psi
from src.storage.schemas import AGENT_CALLS, DRIFT_LOG, FORECAST_LEDGER, LOG_TABLES, to_log_schema
from src.utils.config import TIME_COL

NOW = pd.Timestamp("2026-12-16 10:00", tz="UTC")


def table(hours=60 * 24, shift_last_week=0.0):
    rng, h = np.random.default_rng(0), np.arange(hours)
    wave = np.sin(2 * np.pi * h / 24)
    t = pd.DataFrame({
        "city": "karachi", TIME_COL: pd.date_range(end=NOW, periods=hours, freq="h"),
        "temperature_c": 25 + 5 * wave + rng.normal(0, 1, hours), "humidity_pct": 60 + 10 * wave + rng.normal(0, 3, hours),
        "uv_index": np.clip(5 * wave, 0, None), "wind_speed_ms": 3 + rng.normal(0, 1, hours), "precip_mm": 0.0,
        "aqi_us": 100 + 20 * wave + rng.normal(0, 5, hours), "pm25": 35 + rng.normal(0, 4, hours), "wind_dir_deg": 350.0})
    t.loc[t.index[-LIVE_HOURS:], "temperature_c"] += shift_last_week
    return t


def trained(days_ago=7):
    return {m: str(NOW - pd.Timedelta(days=days_ago)) for m in
            ("temperature_c", "humidity_pct", "uv_index", "wind_speed_ms", "precip_mm", "aqi_us")}


def test_psi_is_zero_for_equal_and_large_for_shifted_data():
    x = np.random.default_rng(1).normal(size=2000)
    assert psi(x, x) == pytest.approx(0) and psi(x, x + 3) > 2
    assert psi(np.zeros(500), np.zeros(100)) == pytest.approx(0)          # weeks without rain


def test_learned_limit_is_never_below_the_textbook_value_and_grows_with_restless_data():
    rng = np.random.default_rng(2)
    calm = rng.normal(size=60 * 24)
    restless = calm + np.repeat(rng.normal(0, 3, 60), 24)
    assert learned_limit(calm) == 0.25 and learned_limit(restless) > 0.5


def test_data_drift_finds_only_the_shifted_feature():
    assert not any(r["is_drift"] for r in data_drift(table(), trained()))
    drifted = [r["metric"] for r in data_drift(table(shift_last_week=8), trained()) if r["is_drift"]]
    assert drifted == ["temperature_c"]


def test_a_new_model_already_knows_the_shifted_week():
    assert not any(r["is_drift"] for r in data_drift(table(shift_last_week=8), trained(days_ago=0)))


def test_data_drift_needs_a_model_and_enough_history():
    assert data_drift(table(), {}) == [] and data_drift(table(hours=20 * 24), trained()) == []


def ledger(metric="temperature_c", error=1.0, val_mae=1.0, hours=100, forecast_base=None):
    t = table().tail(hours)
    base = t[metric] if forecast_base is None else forecast_base
    return to_log_schema(pd.DataFrame({
        "city": "karachi", "metric": metric, "target_time": t[TIME_COL], "feature_time": t[TIME_COL] - pd.Timedelta(hours=24),
        "made_at": NOW, "forecast": base + error, "value_now": base, "val_mae": val_mae}), FORECAST_LEDGER)


@pytest.mark.parametrize("error, val_mae, drift", [
    (1.6, 1.0, True), (1.4, 1.0, False),      # ratio above / below 1.5
    (0.9, 0.3, False)])                       # three times worse, but an error of 0.9 degrees does not matter
def test_model_drift_compares_recent_and_validation_error(error, val_mae, drift):
    row, = model_drift(ledger(error=error, val_mae=val_mae), table(), NOW)
    assert row["score"] == pytest.approx(error / val_mae) and row["is_drift"] is drift


def test_model_drift_ignores_naive_rows_few_rows_and_open_forecasts():
    assert model_drift(ledger(val_mae=np.nan), table(), NOW) == []
    assert model_drift(ledger(hours=20), table(), NOW) == []
    future = ledger()
    future["target_time"] += pd.Timedelta(days=30)
    assert model_drift(future, table(), NOW) == []


def test_wind_direction_error_goes_the_short_way_round():
    done = forecast_errors(ledger("wind_dir_deg", forecast_base=15.0, error=0), table())
    assert done["error"].eq(25).all()


# ------------------------------------------------------------------ log tables
def test_log_tables_have_fixed_columns_and_replace_rows_with_the_same_key(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "LOCAL_PATH", tmp_path / "raw.parquet")
    monkeypatch.setenv("STORAGE_BACKEND", "local")
    assert store.load_log(DRIFT_LOG).empty and store.append_log([], DRIFT_LOG) == 0
    row = {"run_id": "1", "drift_type": "data", "city": "karachi", "metric": "aqi_us", "checked_at": NOW, "score": 1}
    store.append_log([row], DRIFT_LOG)
    store.append_log([{**row, "score": 2, "is_drift": True}, {**row, "metric": "pm25"}], DRIFT_LOG)
    saved = store.load_log(DRIFT_LOG)
    assert list(saved.columns) == list(LOG_TABLES[DRIFT_LOG]["columns"]) and len(saved) == 2
    assert saved.set_index("metric").loc["aqi_us", "score"] == 2 and saved["is_drift"].dtype == bool


def test_every_log_table_is_described_correctly_and_never_has_empty_text():
    for name, info in LOG_TABLES.items():
        assert set(info["keys"]) | {info["time"]} <= set(info["columns"])
        empty = to_log_schema([], name)
        assert empty.empty and list(empty.columns) == list(info["columns"])
    assert to_log_schema([{"call_id": "1", "error": None}], AGENT_CALLS)["error"][0] == ""


def test_hopsworks_log_uses_the_keys_and_a_missing_table_is_empty(monkeypatch):
    calls = {}

    class Fs:
        def get_or_create_feature_group(self, **kw):
            calls.update(kw)
            return type("Fg", (), {"insert": lambda self, df, write_options: calls.update(rows=len(df))})()

        def get_feature_group(self, name, version):
            return None
    monkeypatch.setenv("STORAGE_BACKEND", "hopsworks")
    monkeypatch.setattr(store, "_feature_store", lambda: Fs())
    store.append_log([{"run_id": "1", "checked_at": NOW}], DRIFT_LOG)
    assert calls["primary_key"] == LOG_TABLES[DRIFT_LOG]["keys"] and calls["event_time"] == "checked_at" and calls["rows"] == 1
    assert store.load_log(DRIFT_LOG).empty
