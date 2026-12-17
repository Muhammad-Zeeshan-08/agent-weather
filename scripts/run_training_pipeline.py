"""
Day 5: train baseline + statistical + classical + MLP on features_model.parquet.

Usage:
  python -m scripts.run_training_pipeline
  python -m scripts.run_training_pipeline --cities karachi lahore --test-hours 48
"""
from __future__ import annotations

import argparse
import json
import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from src.forecasting.baseline import predict_naive
from src.forecasting.classical_ml import feature_columns, train_one
from src.forecasting.deep_learning import train_mlp
from src.forecasting.evaluation import regression_metrics, time_train_test_split
from src.forecasting.shap_explain import explain_rf
from src.forecasting.statistical import train_statistical
from src.utils.config import BASE_DIR

log = logging.getLogger(__name__)

FEATURE_PATH = BASE_DIR / "data" / "processed" / "features_model.parquet"
REPORT_PATH = BASE_DIR / "reports" / "model_metrics.json"
MODEL_DIR = BASE_DIR / "models"
SHAP_DIR = BASE_DIR / "reports" / "shap"

# Brief metrics (use clean target_* columns produced in Day 3)
TARGETS = [
    "target_temperature_c_24h",
    "target_humidity_pct_24h",
    "target_precip_mm_24h",
    "target_uv_index_24h",
    "target_wind_speed_ms_24h",
    "target_aqi_us_24h",
]


def _load(cities: list[str] | None) -> pd.DataFrame:
    if not FEATURE_PATH.exists():
        raise FileNotFoundError(
            f"Missing {FEATURE_PATH}. Run Day 3 pipeline first."
        )
    df = pd.read_parquet(FEATURE_PATH)
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    
    # keeps only rows that have complete lag features AND valid 24h targets
    if "is_train_ready" in df.columns:
        df = df[df["is_train_ready"]].copy()
    if cities:
        df = df[df["city"].isin([c.lower() for c in cities])].copy()
    # prefer strong cities
    if df.empty:
        raise RuntimeError("No rows after city filter")
    return df.sort_values(["city", "timestamp_utc"]).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cities", nargs="+", default=["karachi", "lahore"])
    parser.add_argument("--test-hours", type=int, default=48)
    parser.add_argument("--skip-shap", action="store_true")
    args = parser.parse_args()

    df = _load(args.cities)
    log.info("Loaded %d rows | cities=%s", len(df), sorted(df["city"].unique()))

    train, test = time_train_test_split(df, test_hours=args.test_hours)
    log.info("Train=%d Test=%d", len(train), len(test))

    results: dict = {"targets": {}, "meta": {
        "train_rows": len(train),
        "test_rows": len(test),
        "cities": sorted(df["city"].unique().tolist()),
        "test_hours": args.test_hours,
    }}

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    for target in TARGETS:
        if target not in df.columns:
            log.warning("Skip missing target %s", target)
            continue

        # underlying observed column name for naive lag (without target_ prefix / _24h)
        # naive uses the contemporaneous clean metric when available
        base = target.replace("target_", "").replace("_24h", "")
        # map to column present in frame
        obs_col = base if base in df.columns else target

        row: dict = {}

        # 1) Naive baseline on test indices using full df order is tricky;
        #    evaluate naive: pred = obs shifted 24h within city on test rows via merge keys
        if obs_col in train.columns:
            # build naive predictions aligned to test by (city, timestamp - 24h)
            te = test[["city", "timestamp_utc", target]].copy()
            tr_obs = train[["city", "timestamp_utc", obs_col]].copy()
            tr_obs = tr_obs.rename(columns={obs_col: "naive_pred"})
            te["ts_lag"] = te["timestamp_utc"] - pd.Timedelta(hours=24)
            merged = te.merge(
                tr_obs,
                left_on=["city", "ts_lag"],
                right_on=["city", "timestamp_utc"],
                how="left",
                suffixes=("", "_tr"),
            )
            y_true = merged[target].to_numpy()
            y_pred = merged["naive_pred"].to_numpy()
            row["naive"] = regression_metrics(y_true, y_pred)

        # 2) Statistical
        try:
            stat = train_statistical(train, test, target)
            row["statistical"] = regression_metrics(stat["y_true"], stat["y_pred"])
        except Exception as e:
            log.error("Statistical failed for %s: %s", target, e)
            row["statistical"] = {"error": str(e)}

        # 3) Ridge
        try:
            ridge = train_one(train, test, target, model_kind="ridge")
            row["ridge"] = regression_metrics(ridge["y_true"], ridge["y_pred"])
            with open(MODEL_DIR / f"ridge_{target}.pkl", "wb") as f:
                pickle.dump({"model": ridge["model"], "features": ridge["features"]}, f)
        except Exception as e:
            log.error("Ridge failed for %s: %s", target, e)
            row["ridge"] = {"error": str(e)}

        # 4) RandomForest + optional SHAP
        try:
            rf = train_one(train, test, target, model_kind="rf")
            row["random_forest"] = regression_metrics(rf["y_true"], rf["y_pred"])
            with open(MODEL_DIR / f"rf_{target}.pkl", "wb") as f:
                pickle.dump({"model": rf["model"], "features": rf["features"]}, f)
            if not args.skip_shap:
                feats = rf["features"]
                X_te = test[feats].replace([np.inf, -np.inf], np.nan).fillna(0.0)
                explain_rf(rf["model"], X_te, SHAP_DIR, title=target.replace("target_", "")[:40])
        except Exception as e:
            log.error("RF failed for %s: %s", target, e)
            row["random_forest"] = {"error": str(e)}

        # 5) MLP (deep family stand-in)
        try:
            mlp = train_mlp(train, test, target)
            row["mlp"] = regression_metrics(mlp["y_true"], mlp["y_pred"])
            with open(MODEL_DIR / f"mlp_{target}.pkl", "wb") as f:
                pickle.dump({"model": mlp["model"], "features": mlp["features"]}, f)
        except Exception as e:
            log.error("MLP failed for %s: %s", target, e)
            row["mlp"] = {"error": str(e)}

        results["targets"][target] = row
        log.info("%s -> %s", target, {k: v for k, v in row.items() if isinstance(v, dict)})

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    log.info("Saved metrics -> %s", REPORT_PATH)
    log.info("Models dir -> %s", MODEL_DIR)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    main()
