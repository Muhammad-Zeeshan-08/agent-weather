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

from src.agents.forecast_agent import read_features
from src.agents.state import local_time
from src.forecasting.near_term import correct
from src.monitoring.drift import forecast_errors
from src.storage.schemas import (AGENT_CALLS, ALERTS_LOG, DRIFT_LOG, FORECAST_LEDGER, LEDGER_STATE, REPORTS_LOG,
                                  TRAINING_LOG)
from src.storage.store import load_log
from src.utils.config import BASE_DIR, TIME_COL

REPORTS = BASE_DIR / "reports"
LOGS = {"ledger": FORECAST_LEDGER, "state": LEDGER_STATE, "alerts": ALERTS_LOG, "reports": REPORTS_LOG,
        "calls": AGENT_CALLS, "drift": DRIFT_LOG, "training": TRAINING_LOG}

# stored value x factor = the unit people know: m/s -> km/h, 0.3 -> 30 %
SHOWN_AS = {"wind_speed_ms": 3.6, "rain_probability": 100}


def load_everything() -> tuple[dict[str, pd.DataFrame], list[str]]:
    """(tables, problems). One table that cannot be read must not take the whole page down."""
    tables, problems = {}, []
    try:
        features = read_features()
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


def memory(state: pd.DataFrame) -> dict:
    """What the agents remembered in their newest run."""
    return {} if state.empty else json.loads(state["state_json"].iloc[-1])


def next_24h(tables: dict, now: pd.Timestamp) -> pd.DataFrame:
    """The coming hours from the ledger, corrected in the same way as in the last run of the agents. So the page,
    the alerts and the report show the same numbers."""
    ledger = tables["ledger"]
    if ledger.empty:
        return ledger
    coming = ledger[(ledger["target_time"] > now) & (ledger["target_time"] <= now + pd.Timedelta(hours=24))]
    return correct(coming, memory(tables["state"]).get("gaps", []))


def by_hour(coming: pd.DataFrame, city: str) -> pd.DataFrame:
    """One row per hour, one column per metric."""
    return coming[coming["city"] == city].pivot_table("forecast", "target_time", "metric") if not coming.empty else coming


def measured_now(features: pd.DataFrame, city: str) -> pd.Series | None:
    """The newest measured hour of a city."""
    if features.empty or city not in set(features["city"]):
        return None
    return features[features["city"] == city].sort_values(TIME_COL).iloc[-1]


def models_in_use(coming: pd.DataFrame) -> dict[str, str]:
    """metric -> name of the model behind the newest forecast on the page, e.g. 'sarimax'."""
    return {} if coming.empty else coming.sort_values("feature_time").groupby("metric")["model"].last().to_dict()


def active_alerts(state: pd.DataFrame, now: pd.Timestamp) -> list[dict]:
    """The alerts of the newest run. Those whose dangerous hours are over are left out."""
    alerts = memory(state).get("active_alerts", [])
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


def top_features(training: pd.DataFrame, metric: str) -> tuple[pd.DataFrame, str, str]:
    """(feature importance, name of the explained model, where it comes from): newest training log row, else the file in reports/shap."""
    if not training.empty:
        rows = training[training["metric"] == metric]
        if not rows.empty:
            row = rows.iloc[-1]
            top = json.loads(row["top_features"] or "{}")
            if top:
                source = f"training of {local_time(row['trained_at']):%d %b %Y}"
                return pd.DataFrame({"feature": list(top), "importance": list(top.values())}), row["winner"], source
    path = REPORTS / "shap" / "importance.csv"
    if path.exists():
        from src.forecasting.evaluation import METRICS
        saved = pd.read_csv(path)
        saved = saved[saved["target"] == METRICS[metric][0].replace("target_", "")].nlargest(10, "importance")
        if not saved.empty:
            return saved[["feature", "importance"]], saved["model"].iloc[0], "saved training report"
    return pd.DataFrame(columns=["feature", "importance"]), "", ""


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
    g = g[g[TIME_COL] > g[TIME_COL].max() - pd.Timedelta(days=days)]
    return with_local_time(g.assign(**{m: g[m] * f for m, f in SHOWN_AS.items() if m in g}), TIME_COL)
