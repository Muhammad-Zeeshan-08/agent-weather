"""
src/agents/forecast_agent.py
----------------------------
Forecast Agent: latest features + best registered model -> forecast 24 hours ahead for every metric.

One feature row gives ONE forecast: the row of 2 PM today says something about 2 PM tomorrow. The rows of the
last 24 hours together therefore cover the whole next 24 hours, hour by hour. Every run adds the hours that are
missing in the ledger. So if GitHub starts the job three hours late, no hour is lost.

A forecast that is in the ledger is never changed. Otherwise we could not check later how good it was.

If a metric has no registered model, or the model cannot predict an hour, the naive value ("same as now") is
used and the ledger says model = naive.

The ledger holds the plain model forecasts. The other agents and the dashboard get them with the next hours corrected
by the newest measurement (src/forecasting/near_term.py).
"""
from __future__ import annotations

import logging

import pandas as pd

from src.agents.state import AgentState
from src.forecasting.baseline import NaiveModel
from src.forecasting.evaluation import METRICS, clip_predictions
from src.forecasting.near_term import correct, find_gaps
from src.forecasting.registry import load_champion
from src.preprocessing.feature_engineering import FEATURE_PATH, HORIZON, wind_dir_from_sin_cos
from src.storage.schemas import FEATURES_FG_NAME, FORECAST_LEDGER, to_log_schema
from src.storage.store import _backend, append_log, load_features, load_log
from src.utils.cities import ACTIVE_CITIES
from src.utils.config import TIME_COL

log = logging.getLogger(__name__)

HISTORY_DAYS = 30        # SARIMAX and the LSTM need the hours before; more only costs time
MAX_FEATURE_AGE = 6      # hours. Older data would leave a large part of the next 24 hours empty


def read_features() -> pd.DataFrame:
    """The feature rows of the store. On my computer the file of run_feature_pipeline is used if it is newer,
    because that script writes to the store only with --save-store."""
    table = load_features(FEATURES_FG_NAME)
    if _backend() == "local" and FEATURE_PATH.exists():
        file = pd.read_parquet(FEATURE_PATH)
        if table.empty or file[TIME_COL].max() > table[TIME_COL].max():
            table = file
    if table.empty:
        return table
    table[TIME_COL] = pd.to_datetime(table[TIME_COL], utc=True).astype("datetime64[ns, UTC]")
    return table[table["city"].isin(ACTIVE_CITIES)].sort_values(["city", TIME_COL]).reset_index(drop=True)


def load_table() -> pd.DataFrame:
    table = read_features()
    if table.empty:
        raise RuntimeError("The feature store has no feature rows. Run the backfill and feature pipelines first")
    return table


def as_metric(predictions: pd.DataFrame, metric: str) -> pd.Series:
    """The prediction columns of one metric as one value (wind: sin and cos back to degrees)."""
    columns = METRICS[metric]
    if metric == "wind_dir_deg":
        return wind_dir_from_sin_cos(predictions[columns[0]], predictions[columns[1]])
    return predictions[columns[0]]


def make_forecasts(table: pd.DataFrame, now: pd.Timestamp, load=load_champion) -> tuple[pd.DataFrame, dict, list]:
    """(forecast rows, info of the models, problems). The rows cover the next 24 h, and also the newest measured hour:
    find_gaps() needs to know what the models say about it."""
    recent = table[table[TIME_COL] > now - pd.Timedelta(days=HISTORY_DAYS)].reset_index(drop=True)
    newest = recent.groupby("city")[TIME_COL].transform("max")
    rows = recent.loc[recent[TIME_COL] >= newest - pd.Timedelta(hours=HORIZON), ["city", TIME_COL]]
    naive = NaiveModel().predict(recent)
    parts, models, problems = [], {}, []
    for metric in METRICS:
        now_value = as_metric(naive, metric)
        values, info = pd.Series(float("nan"), index=recent.index), None
        try:
            champion = load(metric)
            if champion is None:
                log.warning("%s: no registered model yet, using the naive forecast", metric)
            else:
                values = as_metric(clip_predictions(champion[0].predict(recent)), metric)
                info = models[metric] = champion[1]
        except Exception as exc:
            problems.append(f"forecast {metric}: {type(exc).__name__}: {exc}")
            log.error("%s: the registered model failed, using the naive forecast", metric, exc_info=True)
        good = values.loc[rows.index].notna()
        part = pd.DataFrame({
            "city": rows["city"], "metric": metric, "feature_time": rows[TIME_COL],
            "target_time": rows[TIME_COL] + pd.Timedelta(hours=HORIZON),
            "forecast": values.loc[rows.index].fillna(now_value), "value_now": now_value.loc[rows.index]})
        part["model"] = [info["model"] if ok else "naive" for ok in good]
        part["model_version"] = [info["version"] if ok else 0 for ok in good]
        part["val_mae"] = [info.get("mae") if ok else None for ok in good]
        parts.append(part)
    return pd.concat(parts, ignore_index=True).dropna(subset=["forecast"]), models, problems


def forecast_agent(state: AgentState) -> dict:
    now, errors = state["now"], []
    try:
        table = load_table()
    except Exception as exc:
        log.exception("Forecast Agent could not load the features")
        return {"errors": [f"forecast: {type(exc).__name__}: {exc}"]}

    newest = table.groupby("city")[TIME_COL].max().reindex(ACTIVE_CITIES)
    old = [c for c in ACTIVE_CITIES if not newest[c] >= now - pd.Timedelta(hours=MAX_FEATURE_AGE)]
    if old:
        errors.append(f"forecast: no recent features for {', '.join(old)}")
    fresh = table[~table["city"].isin(old)]
    if fresh.empty:
        return {"table": table, "errors": errors}

    made, models, problems = make_forecasts(fresh, now)
    made = to_log_schema(made.assign(run_id=state["run_id"], made_at=now), FORECAST_LEDGER)
    past, made = made[made["target_time"] <= now], made[made["target_time"] > now]
    try:
        ledger = load_log(FORECAST_LEDGER)
    except Exception as exc:
        # nothing is written then: we could overwrite older forecasts without knowing it
        log.exception("Forecast Agent could not read the ledger")
        return {"table": table, "forecasts": correct(made, find_gaps(fresh, past)), "models": models,
                "errors": errors + problems + [f"forecast ledger: {type(exc).__name__}: {exc}"]}

    keys = ["city", "metric", "feature_time"]
    known = pd.MultiIndex.from_frame(ledger[keys])
    new = made[~pd.MultiIndex.from_frame(made[keys]).isin(known)]
    append_log(new, FORECAST_LEDGER)
    # no model at all is normal in the first days, but a model that disappeared is a fault
    lost = [m for m in METRICS if m not in models and not any(p.startswith(f"forecast {m}:") for p in problems)
            and ledger.loc[ledger["metric"] == m, "model"].ne("naive").any()]
    if lost:
        problems.append(f"forecast: the registered model is gone for {', '.join(lost)}")
    ledger = pd.concat([f for f in (ledger, new) if not f.empty], ignore_index=True)
    coming = ledger[(ledger["target_time"] > now) & ledger["city"].isin(fresh["city"].unique())]
    # the ledger comes first: it holds what was really said yesterday. `past` is only for the very first run
    gaps = find_gaps(fresh, pd.concat([ledger, past], ignore_index=True))
    log.info("Forecast Agent: %d new forecasts, %d cover the next 24 hours", len(new), len(coming))
    return {"table": table, "ledger": ledger, "forecasts": correct(coming.reset_index(drop=True), gaps),
            "models": models, "memory": {**state["memory"], "gaps": gaps}, "errors": errors + problems}
