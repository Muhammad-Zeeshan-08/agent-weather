"""
scripts/run_feature_pipeline.py
----------------------------
One-command Day 3 pipeline:

1. Load historical raw data
2. Clean + impute          (src.preprocessing.cleaning.clean_dataset)
3. Build features + 24h targets
4. Optionally save to Feature Store

Usage:
    python -m scripts.run_day3_pipeline
    python -m scripts.run_day3_pipeline --history data/raw/history_7day_verified.parquet
    python -m scripts.run_day3_pipeline --save-store
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from src.preprocessing.cleaning import clean_dataset
from src.preprocessing.feature_engineering import build_features
from src.utils.config import BASE_DIR

log = logging.getLogger(__name__)

DEFAULT_HISTORY = BASE_DIR / "data" / "raw" / "history_7day_verified.parquet"
FALLBACK_HISTORY = BASE_DIR / "data" / "raw" / "history.parquet"
CLEAN_OUT = BASE_DIR / "data" / "processed" / "clean_history.parquet"
FEATURE_OUT = BASE_DIR / "data" / "processed" / "features_model.parquet"
REPORT_OUT = BASE_DIR / "reports" / "cleaning_report.json"


def main() -> None:
    parser = argparse.ArgumentParser(description="Day 3: clean -> features -> targets")
    parser.add_argument("--history", type=Path, default=None)
    parser.add_argument(
        "--save-store",
        action="store_true",
        help="Also push feature table via store.py",
    )
    args = parser.parse_args()

    history = args.history
    if history is None:
        history = DEFAULT_HISTORY if DEFAULT_HISTORY.exists() else FALLBACK_HISTORY

    if not history.exists():
        raise FileNotFoundError(
            f"History file not found: {history}\n"
            "Run first:\n"
            "  python -m src.ingestion.historical_backfill --days 7"
        )

    log.info("=== DAY 3 PIPELINE ===")
    log.info("Loading raw history: %s", history)
    raw = pd.read_parquet(history)
    log.info("Raw shape: %s | cities: %s", raw.shape, sorted(raw["city"].unique().tolist()) if "city" in raw.columns else "n/a")

    # 1. Cleaning
    log.info("Running cleaning ...")
    clean_df, report = clean_dataset(raw)

    CLEAN_OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = CLEAN_OUT.with_suffix(".tmp")
    clean_df.to_parquet(tmp, index=False)
    tmp.replace(CLEAN_OUT)
    log.info("Cleaned table -> %s", CLEAN_OUT)

    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    log.info("Cleaning report -> %s", REPORT_OUT)

    for city, info in report.get("cities", {}).items():
        log.info(
            "%s: %d -> %d rows | grid+%d | complete=%d",
            city,
            info.get("rows_in", 0),
            info.get("rows_out", 0),
            info.get("hours_added_by_grid", 0),
            info.get("complete_rows", 0),
        )

    # 2. Features + targets
    log.info("Building features + 24h targets ...")
    feat_df = build_features(clean_path=CLEAN_OUT, out_path=FEATURE_OUT)

    # 3. Optional store
    if args.save_store:
        from src.storage.store import save_features

        backend = save_features(feat_df)
        log.info("Features saved to storage backend: %s", backend)

    log.info("=== DAY 3 DONE ===")
    log.info("Model rows: %d", len(feat_df))
    log.info("Cities: %s", sorted(feat_df["city"].unique().tolist()))
    log.info("Feature file: %s", FEATURE_OUT)
    log.info("Target columns: %s", [c for c in feat_df.columns if c.startswith("target_")])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    main()
