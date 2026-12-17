"""
scripts/run_hourly_pipeline.py
------------------------------
The HOURLY job (run by GitHub Actions, or by hand):

  1. fetch the current snapshot of every active city
  2. save it to the RAW feature group (fixed schema)
  3. read the recent raw history (plus the rows just fetched, so we never depend on the
     store having finished writing)
  4. clean + impute -> features + targets
  5. save every feature row that is complete (train_ready or forecast_ready) to the FEATURES group

Re-running is safe: rows are keyed by (city, hour), so the same hour is updated, not duplicated.
Exit code 1 if some city failed (the cities that worked are still saved).

Needs at least ~96 hours of raw history in the store first:
    python -m src.ingestion.historical_backfill --days 30 --save-store
"""
from __future__ import annotations

import logging
import sys

import pandas as pd

from src.ingestion.snapshot import fetch_all_current_snapshots
from src.preprocessing.cleaning import clean_dataset
from src.preprocessing.feature_engineering import build_feature_table
from src.storage.schemas import FEATURES_FG_NAME, RAW_FG_NAME, to_raw_schema
from src.storage.store import load_features, save_features
from src.utils.cities import ACTIVE_CITIES, get_city
from src.utils.config import TIME_COL

log = logging.getLogger(__name__)

LOOKBACK_HOURS = 96   # 24 (lag) + 24 (rolling) + 24 (target) + margin


def run(cities=ACTIVE_CITIES, now: pd.Timestamp | None = None,
        lookback_hours: int = LOOKBACK_HOURS, fetch=fetch_all_current_snapshots) -> dict:
    keep = [get_city(c).key for c in cities]

    # 1-2. current data -> raw store
    snapshot, failures = fetch(keep, now=now) if now is not None else fetch(keep)
    raw_rows = to_raw_schema(snapshot)
    raw_backend = save_features(raw_rows, RAW_FG_NAME)

    # 3. recent raw history + the rows we just fetched (the fresh rows win on the same hour)
    stored = load_features(RAW_FG_NAME)
    history = raw_rows if stored.empty else pd.concat([to_raw_schema(stored), raw_rows], ignore_index=True)
    history["city"] = history["city"].astype(str).str.lower()
    history[TIME_COL] = pd.to_datetime(history[TIME_COL], utc=True)
    history = (history[history["city"].isin(keep)]
               .drop_duplicates(["city", TIME_COL], keep="last"))
    newest = history[TIME_COL].max()
    history = history[history[TIME_COL] > newest - pd.Timedelta(hours=lookback_hours)]

    # 4. clean + features
    clean, _ = clean_dataset(history)
    feats = build_feature_table(clean)

    # 5. save only complete rows: a row with NaN lags must never overwrite a good stored row
    ready = feats[feats["is_train_ready"] | feats["is_forecast_ready"]]
    feature_backend = save_features(ready, FEATURES_FG_NAME) if not ready.empty else None
    if ready.empty:
        log.warning("No complete feature rows yet. Backfill more history first.")

    latest = ready[ready["is_forecast_ready"]].sort_values(TIME_COL).groupby("city").tail(1)
    return {
        "raw_backend": raw_backend, "feature_backend": feature_backend,
        "raw_rows_saved": int(len(raw_rows)), "feature_rows_saved": int(len(ready)),
        "cities_ok": sorted(snapshot["city"].unique().tolist()), "failures": failures,
        "latest_forecast_hour": {r.city: str(getattr(r, TIME_COL)) for r in latest.itertuples()},
    }


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    result = run()
    for key, value in result.items():
        print(f"{key}: {value}")
    return 1 if result["failures"] else 0


if __name__ == "__main__":
    sys.exit(main())
