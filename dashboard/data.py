"""
dashboard/data.py
-----------------
Everything the dashboard reads. It never trains, forecasts or writes: the agents did that already and the results
are in the Feature Store. So the page is fast and the free server needs no PyTorch.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.agents.state import local_time
from src.monitoring.drift import forecast_errors
from src.preprocessing.feature_engineering import FEATURE_PATH
from src.storage.schemas import (AGENT_CALLS, ALERTS_LOG, DRIFT_LOG, FEATURES_FG_NAME, FORECAST_LEDGER, LEDGER_STATE,
                                 REPORTS_LOG, TRAINING_LOG)
from src.storage.store import _backend, load_features, load_log
from src.utils.config import BASE_DIR, TIME_COL

REPORTS = BASE_DIR / "reports"
LOGS = {"ledger": FORECAST_LEDGER, "state": LEDGER_STATE, "alerts": ALERTS_LOG, "reports": REPORTS_LOG,
        "calls": AGENT_CALLS, "drift": DRIFT_LOG, "training": TRAINING_LOG}


def load_everything() -> tuple[dict[str, pd.DataFrame], list[str]]:
    """(tables, problems). One table that cannot be read must not take the whole page down."""
    tables, problems = {}, []
    try:
        features = load_features(FEATURES_FG_NAME)
        if features.empty and _backend() == "local" and FEATURE_PATH.exists():
            features = pd.read_parquet(FEATURE_PATH)
    except Exception as exc:
        features = pd.DataFrame()
        problems.append(f"features ({type(exc).__name__})")
    tables["features"] = features
    for name, table in LOGS.items():
        try:
            tables[name] = load_log(table)
        except Exception as exc:
            tables[name] = pd.DataFrame()
            problems.append(f"{name} ({type(exc).__name__})")
    return tables, problems


def with_local_time(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Add `time` = the column as Pakistan time without a timezone, so charts show it as it is."""
    return df.assign(time=df[column].dt.tz_convert("Asia/Karachi").dt.tz_localize(None))


def next_24h(ledger: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    if ledger.empty:
        return ledger
    return ledger[ledger["target_time"] > now]


def active_alerts(state: pd.DataFrame, now: pd.Timestamp) -> list[dict]:
    """The alerts of the newest run. Those whose dangerous hours are over are left out."""
    if state.empty:
        return []
    alerts = json.loads(state["state_json"].iloc[-1]).get("active_alerts", [])
    return [a for a in alerts if pd.Timestamp(a["ends"]) >= now.floor("h")]


def latest_drift(drift: pd.DataFrame) -> pd.DataFrame:
    """The checks of the newest run."""
    return drift if drift.empty else drift[drift["run_id"] == drift["run_id"].iloc[-1]]


def accuracy(ledger: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    """Average error per metric of all finished forecasts: ours, the naive forecast, and validation."""
    if ledger.empty or features.empty:
        return pd.DataFrame()
    done = forecast_errors(ledger, features)
    table = done.groupby("metric").agg(finished=("error", "size"), our_error=("error", "mean"),
                                       naive_error=("naive_error", "mean"), validation_error=("val_mae", "mean"))
    return table.reset_index()


def top_features(training: pd.DataFrame, metric: str) -> tuple[pd.DataFrame, str]:
    """(feature importance, where it comes from): newest training log row, else the file in reports/shap."""
    if not training.empty:
        rows = training[training["metric"] == metric]
        if not rows.empty:
            row = rows.iloc[-1]
            top = json.loads(row["top_features"] or "{}")
            if top:
                source = f"{row['winner']}, trained {local_time(row['trained_at']):%d %b %Y}"
                return pd.DataFrame({"feature": list(top), "importance": list(top.values())}), source
    path = REPORTS / "shap" / "importance.csv"
    if path.exists():
        from src.forecasting.evaluation import METRICS
        saved = pd.read_csv(path)
        saved = saved[saved["target"] == METRICS[metric][0].replace("target_", "")].nlargest(10, "importance")
        if not saved.empty:
            return saved[["feature", "importance"]], f"{saved['model'].iloc[0]}, saved report in the repository"
    return pd.DataFrame(columns=["feature", "importance"]), ""


def saved_scores() -> pd.DataFrame:
    """The model comparison of the saved training report: test error of the winner against naive."""
    path = REPORTS / "model_metrics.json"
    if not path.exists():
        return pd.DataFrame()
    result = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for metric, name in result["winners"].items():
        own, naive = result["test"][metric][name], result["test"][metric]["naive"]
        weeks = (result.get("rolling") or {}).get(metric, {})
        rows.append({"metric": metric, "winner": name, "rmse": own["rmse"], "mae": own["mae"], "r2": own["r2"],
                     "naive_rmse": naive["rmse"], "better_than_naive": own["skill"], "four_weeks": weeks.get("skill")})
    return pd.DataFrame(rows)


def pictures(folder: str) -> list[Path]:
    return sorted((REPORTS / folder).glob("*.png"))


def history(features: pd.DataFrame, city: str, days: int) -> pd.DataFrame:
    if features.empty:
        return features
    g = features[features["city"] == city]
    return with_local_time(g[g[TIME_COL] > g[TIME_COL].max() - pd.Timedelta(days=days)], TIME_COL)
