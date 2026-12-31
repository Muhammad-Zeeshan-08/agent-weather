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


# ---------------------------------------------------------------- log tables (Week 3)
# name -> keys (what makes a row unique), time (the event time) and the type of every column.
# Every column always exists with the same type, because Hopsworks fixes the schema at the first insert.
FORECAST_LEDGER = "agentweather_forecast_ledger"   # every forecast that was made, never changed afterwards
LEDGER_STATE = "agentweather_ledger_state"         # the shared state of the agents, one row per run
ALERTS_LOG = "agentweather_alerts"
REPORTS_LOG = "agentweather_weather_reports"
AGENT_CALLS = "agentweather_agent_calls"           # every LLM call; the rows that are not "ok" = failure log
DRIFT_LOG = "agentweather_drift_log"
TRAINING_LOG = "agentweather_training_log"         # one row per metric and training run

LOG_TABLES = {
    FORECAST_LEDGER: {
        "keys": ["city", "metric", "feature_time"], "time": "made_at",
        "columns": {"run_id": "text", "made_at": "time", "city": "text", "metric": "text",
                    "feature_time": "time", "target_time": "time", "forecast": "number",
                    "value_now": "number", "model": "text", "model_version": "number", "val_mae": "number"}},
    LEDGER_STATE: {
        "keys": ["run_id"], "time": "saved_at",
        "columns": {"run_id": "text", "saved_at": "time", "errors": "text", "state_json": "text"}},
    ALERTS_LOG: {
        "keys": ["alert_id"], "time": "issued_at",
        "columns": {"alert_id": "text", "run_id": "text", "issued_at": "time", "city": "text",
                    "metric": "text", "hazard": "text", "level": "number", "severity": "text",
                    "value": "number", "unit": "text", "starts": "time", "ends": "time", "peak_time": "time",
                    "public": "text", "sensitive": "text", "outdoor": "text", "written_by": "text"}},
    REPORTS_LOG: {
        "keys": ["run_id"], "time": "written_at",
        "columns": {"run_id": "text", "written_at": "time", "reason": "text", "report": "text",
                    "written_by": "text"}},
    AGENT_CALLS: {
        "keys": ["call_id"], "time": "called_at",
        "columns": {"call_id": "text", "run_id": "text", "called_at": "time", "agent": "text",
                    "model": "text", "prompt": "text", "response": "text", "latency_ms": "number",
                    "status": "text", "error": "text"}},
    DRIFT_LOG: {
        "keys": ["run_id", "drift_type", "city", "metric"], "time": "checked_at",
        "columns": {"run_id": "text", "checked_at": "time", "drift_type": "text", "city": "text",
                    "metric": "text", "score": "number", "threshold": "number", "is_drift": "flag",
                    "action": "text", "details": "text"}},
    TRAINING_LOG: {
        "keys": ["trained_at", "metric"], "time": "trained_at",
        "columns": {"trained_at": "time", "metric": "text", "winner": "text", "val_rmse": "number",
                    "naive_rmse": "number", "skill": "number", "registered": "flag", "reason": "text",
                    "top_features": "text"}},
}


def to_log_schema(rows, table: str) -> pd.DataFrame:
    """Rows (DataFrame or list of dicts) -> exactly the columns and types of this log table."""
    df = pd.DataFrame(rows)
    out = {}
    for col, kind in LOG_TABLES[table]["columns"].items():
        values = df[col] if col in df else pd.Series([None] * len(df), index=df.index, dtype=object)
        if kind == "time":
            out[col] = pd.to_datetime(values, utc=True).astype("datetime64[us, UTC]")
        elif kind == "number":
            out[col] = pd.to_numeric(values, errors="coerce").astype("float64")
        elif kind == "flag":
            out[col] = values.astype("boolean").fillna(False).astype(bool)
        else:
            out[col] = values.fillna("").astype(str)
    return pd.DataFrame(out)
