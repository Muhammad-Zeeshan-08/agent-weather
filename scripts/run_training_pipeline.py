"""
scripts/run_training_pipeline.py
--------------------------------
The TRAINING job (daily on GitHub Actions, or by hand):

  1. load features + targets (local file, or the Feature Store when STORAGE_BACKEND=hopsworks)
  2. split by time: train | gap | validation | gap | test
  3. train SARIMAX, Ridge, RandomForest and LSTM on the training part, score them and the naive baseline
  4. per metric: the model with the smallest validation RMSE is the winner
  5. score the registered model on the same validation rows. The winner replaces it only if its RMSE is
     smaller there (and it beats the naive baseline); equal or worse, or just newer data, is not enough.
     An accepted winner is trained again on ALL labelled rows, so it also knows the newest weeks
  6. repeat the comparison on earlier weeks, to see if the result is stable (only for the report)
  7. write reports/model_metrics.json, reports/model_comparison.md and the SHAP plots of the winners
  8. add one row per metric to the training log in the store (for the Drift Agent and the dashboard)

Usage:
    python -m scripts.run_training_pipeline
    python -m scripts.run_training_pipeline --skip-shap --no-register
"""
from __future__ import annotations

import argparse
import json
import logging
import time

import numpy as np
import pandas as pd

from src.forecasting.baseline import NaiveModel
from src.forecasting.classical_ml import ClassicalModel
from src.forecasting.deep_learning import LstmModel
from src.forecasting.evaluation import METRICS, score_predictions, skill, time_split
from src.forecasting.registry import load_evaluation_copy, save_if_better
from src.forecasting.statistical import SarimaxModel
from src.preprocessing.feature_engineering import FEATURE_PATH, HORIZON
from src.storage.schemas import FEATURES_FG_NAME, TRAINING_LOG
from src.storage.store import _backend, append_log, load_features
from src.utils.cities import ACTIVE_CITIES
from src.utils.config import BASE_DIR, TIME_COL

log = logging.getLogger(__name__)
REPORTS = BASE_DIR / "reports"
MIN_COVERAGE = 0.8   # a model must predict at least this share of the validation and of the test rows

# name -> function that makes a new, untrained model
FAMILIES = {
    "naive": NaiveModel,
    "sarimax": SarimaxModel,
    "ridge": lambda: ClassicalModel("ridge"),
    "random_forest": lambda: ClassicalModel("random_forest"),
    "lstm": LstmModel,
}


def load_table(cities=ACTIVE_CITIES) -> pd.DataFrame:
    if _backend() == "local":
        if not FEATURE_PATH.exists():
            raise FileNotFoundError(f"{FEATURE_PATH} not found. Run first:\n"
                                    "  python -m scripts.run_feature_pipeline")
        table = pd.read_parquet(FEATURE_PATH)
    else:
        table = load_features(FEATURES_FG_NAME)
    table[TIME_COL] = pd.to_datetime(table[TIME_COL], utc=True).astype("datetime64[ns, UTC]")
    table = table[table["city"].isin(cities)]
    if table.empty:
        raise RuntimeError("No feature rows found for the active cities")
    return table.sort_values(["city", TIME_COL]).reset_index(drop=True)


def compare(table: pd.DataFrame, families=FAMILIES, val_days: int = 14, test_days: int = 7):
    """Train every family once. Returns (scores[period][metric][model], fitted models, parts).

    All models are scored on the SAME rows. After a hole in the data the LSTM has no prediction for up to
    47 hours. Scoring it only on the remaining rows would compare it with a naive RMSE of other days.
    A model that misses too many rows is left out, so that it cannot shrink the comparison for the rest."""
    parts = time_split(table, val_days, test_days)
    scores = {"val": {m: {} for m in METRICS}, "test": {m: {} for m in METRICS}}
    fitted, predictions = {}, {}
    for name, make in families.items():
        started = time.time()
        fitted[name] = make().fit(parts["train"])
        predictions[name] = fitted[name].predict(table)
        log.info("%-13s trained in %.0f s", name, time.time() - started)

    usable = {period: pd.DataFrame({name: p.loc[parts[period].index].notna().all(axis=1)
                                    for name, p in predictions.items()}) for period in ("val", "test")}
    kept = []
    for name in families:
        coverage = min(ok[name].mean() for ok in usable.values())
        if name == "naive" or coverage >= MIN_COVERAGE:
            kept.append(name)
        else:
            log.warning("%s is left out: it predicts only %.0f %% of the rows", name, coverage * 100)
    for period, ok in usable.items():
        rows = parts[period][ok[kept].all(axis=1)]
        log.info("%s: scored %d of %d rows", period, len(rows), len(parts[period]))
        for name in kept:
            for metric, values in score_predictions(rows, predictions[name]).items():
                scores[period][metric][name] = values
    for period in scores:
        for metric in METRICS:
            naive = scores[period][metric]["naive"]["rmse"]
            for values in scores[period][metric].values():
                values["skill"] = skill(values["rmse"], naive)
    return scores, fitted, parts


def pick_winners(scores: dict) -> dict[str, str]:
    """Smallest validation RMSE per metric. The naive baseline and models without a score cannot win."""
    winners = {}
    for metric, by_model in scores["val"].items():
        rmse = {n: s["rmse"] for n, s in by_model.items() if n != "naive" and pd.notna(s["rmse"])}
        if not rmse:
            raise RuntimeError(f"No model has a validation score for {metric}")
        winners[metric] = min(rmse, key=rmse.get)
    return winners


def scores_by_city(rows: pd.DataFrame, fitted: dict, winners: dict, table: pd.DataFrame) -> dict:
    """Winner against naive inside each city. R2 over both cities together looks too good for AQI, because
    knowing that Lahore has more smog than Karachi already explains a large part of the differences."""
    predictions = {name: fitted[name].predict(table) for name in {"naive", *winners.values()}}
    result = {metric: {} for metric in winners}
    for metric, name in winners.items():
        usable = rows[predictions[name].loc[rows.index].notna().all(axis=1)]
        for city, part in usable.groupby("city"):
            own, naive = (score_predictions(part, predictions[n])[metric] for n in (name, "naive"))
            result[metric][city] = {**own, "skill": skill(own["rmse"], naive["rmse"])}
    return result


def rolling_weeks(table: pd.DataFrame, scores: dict, families=FAMILIES, weeks: int = 4,
                  val_days: int = 14, test_days: int = 7) -> dict:
    """Repeat the whole comparison as if today were 1, 2, ... test periods earlier.

    One test week can be lucky. Here every week gets its own training, its own winners and its own test
    days. The numbers are only for the report, nothing is chosen with them. `scores` = the newest week.
    """
    newest = table.loc[table["is_train_ready"], TIME_COL].max()
    runs = [scores]
    for back in range(1, weeks):
        past = table[table[TIME_COL] <= newest - pd.Timedelta(days=back * test_days)].reset_index(drop=True)
        try:
            runs.append(compare(past, families, val_days, test_days)[0])
        except ValueError as exc:
            log.warning("Only %d test weeks are possible: %s", back, exc)
            break
    result = {}
    for metric in METRICS:
        week = [(pick_winners(run)[metric], run["test"][metric]) for run in runs]
        n = [s[name]["n"] for name, s in week]
        own = np.sqrt(np.average([s[name]["rmse"] ** 2 for name, s in week], weights=n))
        naive = np.sqrt(np.average([s["naive"]["rmse"] ** 2 for _, s in week], weights=n))
        result[metric] = {"winners": [name for name, _ in week], "skills": [s[name]["skill"] for name, s in week],
                          "rmse": float(own), "naive_rmse": float(naive), "skill": skill(own, naive)}
    return result


def compare_with_champion(metric: str, new_model, table: pd.DataFrame, val: pd.DataFrame) -> dict | None:
    """Score the registered model and the new one on the same validation rows. None = nothing to compare with.

    Both are copies that were trained without these days, see registry.py.
    """
    current = load_evaluation_copy(metric)
    if current is None:
        return None
    model, info = current
    if pd.Timestamp(info["evaluation_until"]) + pd.Timedelta(hours=HORIZON) >= val[TIME_COL].min():
        return {"problem": "the current model was trained on some of these validation days"}
    predictions = [m.predict(table).loc[val.index] for m in (new_model, model)]
    usable = pd.concat([p[METRICS[metric]].notna().all(axis=1) for p in predictions], axis=1).all(axis=1)
    if usable.mean() < MIN_COVERAGE:
        return {"problem": f"both models can predict only {usable.mean():.0%} of the validation rows"}
    rows = val[usable]
    new, old = (score_predictions(rows, p)[metric]["rmse"] for p in predictions)
    return {"new_rmse": new, "current_rmse": old, "rows": int(len(rows)), "current_model": info["model"]}


def register_winners(table: pd.DataFrame, scores: dict, winners: dict, fitted: dict, parts: dict,
                     families=FAMILIES) -> dict:
    """Offer every winner to the registry. A winner that is accepted makes its forecasts with a copy that is
    trained again on all labelled rows. `fitted` holds the copies that were scored."""
    labelled = table[table["is_train_ready"]]
    final = {name: families[name]().fit(labelled) for name in sorted(set(winners.values()))}
    return {metric: save_if_better(metric, final[name], fitted[name], scores["val"][metric][name],
                                   comparison=compare_with_champion(metric, fitted[name], table, parts["val"]),
                                   evaluation_until=str(parts["train"][TIME_COL].max()),
                                   trained_until=str(labelled[TIME_COL].max()),
                                   trained_rows=int(len(labelled)))
            for metric, name in winners.items()}


def training_rows(result: dict, trained_at: pd.Timestamp, importance: pd.DataFrame | None = None) -> list[dict]:
    """The rows for the training log: winner, scores, registry decision and the top SHAP features."""
    rows = []
    for metric, name in result["winners"].items():
        decision, score = result["registry"][metric], result["val"][metric]
        top = {}
        if importance is not None:
            target = METRICS[metric][0].replace("target_", "")
            best = importance[importance["target"] == target].nlargest(10, "importance")
            top = dict(zip(best["feature"], best["importance"].astype(float).round(4)))
        rows.append({"trained_at": trained_at, "metric": metric, "winner": name, "val_rmse": score[name]["rmse"],
                     "naive_rmse": score["naive"]["rmse"], "skill": score[name]["skill"],
                     "registered": decision["registered"], "reason": decision["reason"],
                     "top_features": json.dumps(top)})
    return rows


def comparison_markdown(result: dict) -> str:
    """The tables for the report, written from the numbers so they can never disagree."""
    meta = result["meta"]
    lines = ["# Model comparison", "",
             "Written by `scripts/run_training_pipeline.py`. Do not edit by hand.", ""]
    lines += [f"- **{name}**: {p['rows']} rows, {p['from']} to {p['to']}" for name, p in meta["parts"].items()]
    lines += ["", "Skill = how much smaller the RMSE is than the naive RMSE (0.10 = 10 % better, "
              "negative = worse than naive).", "", "## Winners (chosen on validation only)", "",
              "| Metric | Winner | Val RMSE | Val naive | Val skill | Test RMSE | Test naive | Test skill |",
              "|---|---|---|---|---|---|---|---|"]
    for metric, name in result["winners"].items():
        v, t = result["val"][metric], result["test"][metric]
        lines.append(f"| {metric} | {name} | {v[name]['rmse']:.3f} | {v['naive']['rmse']:.3f} | "
                     f"{v[name]['skill']:+.2f} | {t[name]['rmse']:.3f} | {t['naive']['rmse']:.3f} | "
                     f"{t[name]['skill']:+.2f} |")
    for period, title in (("val", "Validation"), ("test", "Test")):
        lines += ["", f"## {title}: RMSE / MAE / R2", ""]
        names = list(next(iter(result[period].values())))
        lines += ["| Metric | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
        for metric, by_model in result[period].items():
            cells = []
            for s in by_model.values():
                r2 = "-" if pd.isna(s["r2"]) else f"{s['r2']:.2f}"
                cells.append(f"{s['rmse']:.3f} / {s['mae']:.3f} / {r2}")
            lines.append(f"| {metric} | " + " | ".join(cells) + " |")
    if result.get("test_by_city"):
        lines += ["", "## Test: the winner in each city", "", "| Metric | Winner | City | RMSE | Skill | R2 |",
                  "|---|---|---|---|---|---|"]
    for metric, cities in result.get("test_by_city", {}).items():
        for city, s in cities.items():
            r2 = "-" if pd.isna(s["r2"]) else f"{s['r2']:.2f}"
            lines.append(f"| {metric} | {result['winners'][metric]} | {city} | {s['rmse']:.3f} | {s['skill']:+.2f} | {r2} |")
    if result.get("rolling"):
        count = len(result["rolling"]["aqi_us"]["skills"])
        lines += ["", f"## Is it stable? {count} test weeks", "",
                  "The whole comparison repeated with every date moved back by one test week at a time. Each week "
                  "has its own winner, chosen on its own validation days. A week without rain has no skill (-).", "",
                  "| Metric | RMSE | Naive RMSE | Skill over all weeks | Skill per week, newest first |", "|---|---|---|---|---|"]
        for metric, s in result["rolling"].items():
            cells = [f"{'-' if pd.isna(v) else format(v, '+.2f')} {name}" for name, v in zip(s["winners"], s["skills"])]
            lines.append(f"| {metric} | {s['rmse']:.3f} | {s['naive_rmse']:.3f} | {s['skill']:+.2f} | {', '.join(cells)} |")
    lines += ["", "`wind_dir_deg` errors are degrees along the shorter way round. For `rain_probability` "
              "RMSE is the square root of the Brier score, and R2 near 0 means \"no better than always "
              "saying the average rain chance\"."]
    return "\n".join(lines) + "\n"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Train, compare and register the 24 h models")
    parser.add_argument("--val-days", type=int, default=14)
    parser.add_argument("--test-days", type=int, default=7)
    parser.add_argument("--weeks", type=int, default=4, help="Test weeks for the stability table (1 = skip)")
    parser.add_argument("--skip-shap", action="store_true")
    parser.add_argument("--no-register", action="store_true", help="Only compare, do not save models")
    args = parser.parse_args()

    table = load_table()
    log.info("Loaded %d rows | cities=%s", len(table), sorted(table["city"].unique()))
    scores, fitted, parts = compare(table, val_days=args.val_days, test_days=args.test_days)
    winners = pick_winners(scores)

    result = {"meta": {"parts": {name: {"rows": int(len(p)), "from": str(p[TIME_COL].min()),
                                        "to": str(p[TIME_COL].max())} for name, p in parts.items()}},
              "winners": winners, "val": scores["val"], "test": scores["test"],
              "test_by_city": scores_by_city(parts["test"], fitted, winners, table)}
    if args.weeks > 1:
        result["rolling"] = rolling_weeks(table, scores, weeks=args.weeks, val_days=args.val_days,
                                          test_days=args.test_days)
    if not args.no_register:
        result["registry"] = register_winners(table, scores, winners, fitted, parts)

    REPORTS.mkdir(exist_ok=True)
    clean = json.loads(json.dumps(result), parse_constant=lambda _: None)  # NaN is not valid JSON
    (REPORTS / "model_metrics.json").write_text(json.dumps(clean, indent=2), encoding="utf-8")
    text = comparison_markdown(result)
    (REPORTS / "model_comparison.md").write_text(text, encoding="utf-8")
    print(text)

    importance = None
    if not args.skip_shap:
        from src.forecasting.shap_explain import explain_winners
        importance = explain_winners(fitted, winners, table, parts, REPORTS / "shap")
        importance.round(5).to_csv(REPORTS / "shap" / "importance.csv", index=False)

    if not args.no_register:
        append_log(training_rows(result, pd.Timestamp.now(tz="UTC"), importance), TRAINING_LOG)


if __name__ == "__main__":
    main()
