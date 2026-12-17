"""
scripts/run_feature_pipeline.py
-------------------------------
Historical pipeline (Day 3 + Day 4 in one command):

    raw history  ->  keep active cities  ->  clean + impute  ->  features + 24h targets  ->  files
                                                                                   (optionally) feature store

Usage:
    python -m scripts.run_feature_pipeline
    python -m scripts.run_feature_pipeline --history data/raw/history.parquet --cities karachi lahore
    python -m scripts.run_feature_pipeline --save-store
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from src.preprocessing.cleaning import clean_dataset
from src.preprocessing.feature_engineering import build_feature_table
from src.storage.schemas import FEATURES_FG_NAME
from src.utils.cities import ACTIVE_CITIES, get_city
from src.utils.config import BASE_DIR

log = logging.getLogger(__name__)

PROCESSED = BASE_DIR / "data" / "processed"
DEFAULT_HISTORY = BASE_DIR / "data" / "raw" / "history.parquet"


def run_pipeline(history_path: Path = DEFAULT_HISTORY,
                 cities=ACTIVE_CITIES,
                 clean_out: Path = PROCESSED / "clean_history.parquet",
                 features_out: Path = PROCESSED / "features_model.parquet",
                 report_out: Path = BASE_DIR / "reports" / "cleaning_report.json",
                 save_store: bool = False) -> dict:
    """Returns a small summary dict (also used by the tests)."""
    if not history_path.exists():
        raise FileNotFoundError(f"{history_path} not found. Run first:\n"
                                "  python -m src.ingestion.historical_backfill --days 30")
    keep = [get_city(c).key for c in cities]
    raw = pd.read_parquet(history_path)
    if "city" not in raw.columns:
        raise ValueError("History file has no 'city' column")

    raw["city"] = raw["city"].astype(str).str.strip().str.lower()
    dropped = raw.loc[~raw["city"].isin(keep), "city"].value_counts().to_dict()
    if dropped:
        log.warning("Ignoring rows of cities that are not active: %s", dropped)
    raw = raw[raw["city"].isin(keep)]
    if raw.empty:
        raise ValueError(f"No rows left for active cities {keep}")

    clean, report = clean_dataset(raw)
    clean_out.parent.mkdir(parents=True, exist_ok=True)
    tmp = clean_out.with_suffix(".tmp")
    clean.to_parquet(tmp, index=False)
    tmp.replace(clean_out)
    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

    feats = build_feature_table(clean)
    features_out.parent.mkdir(parents=True, exist_ok=True)
    tmp = features_out.with_suffix(".tmp")
    feats.to_parquet(tmp, index=False)
    tmp.replace(features_out)

    backend = None
    if save_store:
        from src.storage.store import save_features
        ready = feats[feats["is_train_ready"] | feats["is_forecast_ready"]]  # never save NaN-feature rows
        backend = save_features(ready, FEATURES_FG_NAME)

    summary = {
        "cities": sorted(feats["city"].unique().tolist()),
        "rows": int(len(feats)),
        "per_city": {c: {"rows": int(len(g)), "train_ready": int(g["is_train_ready"].sum()),
                         "forecast_ready": int(g["is_forecast_ready"].sum())}
                     for c, g in feats.groupby("city")},
        "ignored_cities": dropped,
        "store_backend": backend,
    }
    return summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Raw history -> clean -> features + targets")
    parser.add_argument("--history", type=Path, default=DEFAULT_HISTORY)
    parser.add_argument("--cities", nargs="+", default=list(ACTIVE_CITIES))
    parser.add_argument("--save-store", action="store_true", help="Also save feature rows via store.py")
    args = parser.parse_args()

    summary = run_pipeline(args.history, args.cities, save_store=args.save_store)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

