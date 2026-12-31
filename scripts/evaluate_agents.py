"""
scripts/evaluate_agents.py
--------------------------
How good are the agents? A test on past data, written to reports/agent_performance.md.

  ALERTS  The 4 test weeks of the training pipeline are replayed. For every city and day: did the rules find a
          hazard in the FORECASTS, and was there really one in the OBSERVED values?
              precision = share of the alerts that were right      (low = false alarms)
              recall    = share of the real hazards that were announced (low = missed dangers)
          The naive forecast goes through the same rules, for comparison.
  DRIFT   (a) How often would the Drift Agent have complained on normal days, with the textbook limit of 0.25
              and with the learned limit?
          (b) Does it notice faults that are planted on purpose, for example a sensor that shows 8 degrees too much?

Needs data/processed/features_model.parquet (run_feature_pipeline). Takes some minutes, because the models are
trained again for every week.
"""
from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd

from scripts.run_training_pipeline import REPORTS, compare, load_table, pick_winners
from src.agents.forecast_agent import as_metric
from src.agents.hazards import RULES, level_of
from src.forecasting.evaluation import METRICS, clip_predictions
from src.monitoring.drift import KEY_FEATURES, PSI_FLOOR, data_drift
from src.utils.cities import get_city
from src.utils.config import TIME_COL

log = logging.getLogger(__name__)

FAULTS = {
    "temperature sensor shows 8 °C too much": ("temperature_c", lambda s: s + 8),
    "humidity stuck at one value": ("humidity_pct", lambda s: s * 0 + s.iloc[0]),
    "AQI doubled (wrong unit)": ("aqi_us", lambda s: s * 2),
    "wind in km/h instead of m/s": ("wind_speed_ms", lambda s: s * 3.6),
}


# ---------------------------------------------------------------- alerts
def replay_weeks(table: pd.DataFrame, weeks: int) -> pd.DataFrame:
    """Rows of (city, time, metric, actual, forecast, naive) for the test hours of the last `weeks` weeks."""
    newest, parts = table.loc[table["is_train_ready"], TIME_COL].max(), []
    for back in range(weeks):
        past = table[table[TIME_COL] <= newest - pd.Timedelta(days=7 * back)].reset_index(drop=True)
        scores, fitted, split = compare(past)
        winners, rows = pick_winners(scores), split["test"]
        predictions = {n: clip_predictions(fitted[n].predict(past)).loc[rows.index] for n in {"naive", *winners.values()}}
        for metric in METRICS:
            parts.append(pd.DataFrame({
                "city": rows["city"], "time": rows[TIME_COL] + pd.Timedelta(hours=24), "metric": metric,
                "actual": as_metric(rows[list(METRICS[metric])], metric),
                "forecast": as_metric(predictions[winners[metric]], metric),
                "naive": as_metric(predictions["naive"], metric)}))
    return pd.concat(parts, ignore_index=True)


def alert_quality(replay: pd.DataFrame) -> pd.DataFrame:
    """One row per rule: days with a real hazard, and hits / false alarms / misses per city and day."""
    result = []
    for rule in RULES:
        g = replay[replay["metric"] == rule.metric].dropna()
        day = g["time"].dt.tz_convert("Asia/Karachi").dt.date
        levels = pd.DataFrame({c: g[c].map(lambda v: level_of(rule, v)) for c in ("actual", "forecast", "naive")})
        daily = levels.groupby([g["city"], day]).max()
        row = {"hazard": rule.hazard, "days": len(daily), "real": int((daily["actual"] > 0).sum())}
        for who in ("forecast", "naive"):
            hit = int(((daily[who] > 0) & (daily["actual"] > 0)).sum())
            said = int((daily[who] > 0).sum())
            row.update({f"{who}_alerts": said, f"{who}_precision": hit / said if said else np.nan,
                        f"{who}_recall": hit / row["real"] if row["real"] else np.nan,
                        f"{who}_same_level": float((daily[who] == daily["actual"])[daily["actual"] > 0].mean())})
        result.append(row)
    return pd.DataFrame(result)


# ---------------------------------------------------------------- drift
def normal_days(table: pd.DataFrame, model_age_days: int, days: int = 30) -> dict:
    """Run the data drift check for each of the last `days` days with a model of the given age."""
    newest, rows = table[TIME_COL].max(), []
    for back in range(days):
        now = newest - pd.Timedelta(days=back)
        until = str(now - pd.Timedelta(days=model_age_days))
        rows += data_drift(table[table[TIME_COL] <= now], {m: until for m in set(KEY_FEATURES.values())})
    checks = pd.DataFrame(rows)
    return {"model_age_days": model_age_days, "checks": len(checks),
            "textbook": float((checks["score"] > PSI_FLOOR).mean()), "learned": float(checks["is_drift"].mean())}


def planted_faults(table: pd.DataFrame, fault_days=(1, 3, 5, 7)) -> pd.DataFrame:
    """Damage the last days of one feature in one city. Is it reported, although it was not before?"""
    newest, rows = table[TIME_COL].max(), []
    until = {m: str(newest - pd.Timedelta(days=7)) for m in set(KEY_FEATURES.values())}
    before = {(r["city"], r["metric"]): r["is_drift"] for r in data_drift(table, until)}
    for name, (feature, damage) in FAULTS.items():
        for city in sorted(table["city"].unique()):
            row = {"fault": name, "city": get_city(city).name, "before": before[(city, feature)]}
            for days in fault_days:
                broken = table.copy()
                where = (broken["city"] == city) & (broken[TIME_COL] > newest - pd.Timedelta(days=days))
                broken.loc[where, feature] = damage(broken.loc[where, feature])
                row[f"{days} d"] = next(r["is_drift"] for r in data_drift(broken[broken["city"] == city], until)
                                        if r["metric"] == feature)
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- report
def percent(value: float) -> str:
    return "-" if pd.isna(value) else f"{value:.0%}"


def write_report(replay: pd.DataFrame, quality: pd.DataFrame, normal: list[dict], faults: pd.DataFrame) -> str:
    start, end = replay["time"].min(), replay["time"].max()
    lines = ["# Agent performance", "", "Written by `scripts/evaluate_agents.py`. Do not edit by hand.", "",
             f"## Alert quality, {start:%d %b} to {end:%d %b %Y}", "",
             "One case = one city and one day. Same level = share of the real hazards where the severity was right too.", "",
             "| Hazard | Cases | Real hazards | Alerts | Precision | Recall | Same level | Naive precision | Naive recall |",
             "|---" * 9 + "|"]
    for r in quality.itertuples():
        lines.append(f"| {r.hazard} | {r.days} | {r.real} | {r.forecast_alerts} | {percent(r.forecast_precision)} | "
                     f"{percent(r.forecast_recall)} | {percent(r.forecast_same_level)} | {percent(r.naive_precision)} | "
                     f"{percent(r.naive_recall)} |")
    lines += ["", "A dash means that it cannot be calculated: the hazard did not happen, or there was no alert.", "",
              "## Drift: complaints on normal days", "",
              "The data drift check, repeated for each of the last 30 days.", "",
              "| Age of the model | Checks | Drift with the textbook limit 0.25 | Drift with the learned limit |", "|---|---|---|---|"]
    lines += [f"| {n['model_age_days']} d | {n['checks']} | {n['textbook']:.0%} | {n['learned']:.0%} |" for n in normal]
    days = [c for c in faults if c.endswith(" d")]
    lines += ["", "## Drift: planted faults", "", "Reported after this many days with the fault (model 7 days old). "
              "\"Before\" = drift was already reported without the fault, so the case proves nothing.", "",
              "| Fault | City | Before | " + " | ".join(days) + " |", "|---" * (3 + len(days)) + "|"]
    for r in faults.to_dict("records"):
        lines.append(f"| {r['fault']} | {r['city']} | {'yes' if r['before'] else 'no'} | "
                     + " | ".join("yes" if r[d] else "no" for d in days) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Test the agents on past data")
    parser.add_argument("--weeks", type=int, default=4)
    args = parser.parse_args()
    table = load_table()
    normal = [normal_days(table, age) for age in (1, 7, 14)]
    faults = planted_faults(table)
    replay = replay_weeks(table, args.weeks)
    text = write_report(replay, alert_quality(replay), normal, faults)
    (REPORTS / "agent_performance.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
