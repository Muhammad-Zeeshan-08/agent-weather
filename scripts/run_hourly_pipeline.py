"""
scripts/run_hourly_pipeline.py
------------------------------
The HOURLY job (run by GitHub Actions, or by hand):

  1. fetch the current snapshot of every active city
  2. read the recent raw history and look for missing hours. GitHub often starts scheduled jobs
     hours late, so the snapshot alone leaves holes. Missing hours are fetched from the history APIs
  3. save snapshot + refilled hours to the RAW feature group (one insert, fixed schema)
  4. clean + impute -> features + targets
  5. save every feature row that is complete (train_ready or forecast_ready) to the FEATURES group

Re-running is safe: rows are keyed by (city, hour), so the same hour is updated, not duplicated.
Exit code 1 if some city has no recent data or no fresh forecast row. Counting saved rows is not enough:
after a hole, old rows are still saved for days while the newest hour is missing. A green run must mean
that every city can be forecast now. Whatever was fetched is still saved.

Needs at least ~96 hours of raw history in the store first:
    python -m src.ingestion.historical_backfill --days 30 --save-store
"""
from __future__ import annotations

import logging
import sys

import pandas as pd

from src.ingestion.historical_backfill import fetch_history
from src.ingestion.snapshot import fetch_all_current_snapshots
from src.preprocessing.cleaning import clean_dataset
from src.preprocessing.feature_engineering import build_feature_table
from src.storage.schemas import FEATURES_FG_NAME, RAW_COLUMNS, RAW_FG_NAME, to_raw_schema
from src.storage.store import load_features, save_features
from src.utils.cities import ACTIVE_CITIES, get_city
from src.utils.config import TIME_COL

log = logging.getLogger(__name__)

LOOKBACK_HOURS = 96   # 24 (lag) + 24 (rolling) + 24 (target) + margin
KEYS = ["city", TIME_COL]
# Open-Meteo sometimes does not answer the first tries. 4 tries x 30 s + pauses of 5, 10 and 20 s = 155 s per source.
# At worst (2 cities x 3 sources, all dead) this takes 16 minutes, and the workflow is stopped after 25. The refill
# must stay below that limit, because the new hour is saved after it.
REFILL_REQUEST = {"retries": 4, "timeout": 30, "wait": 5}
MAX_AGE_HOURS = 2     # a city whose newest raw row or forecast row is older than this counts as failed


def missing_hours(history: pd.DataFrame, cities, end: pd.Timestamp, lookback_hours: int) -> pd.DataFrame:
    """The (city, hour) pairs that should exist in the lookback window but do not.
    A stored row with empty columns counts as missing too, so that it is fetched again."""
    hours = pd.date_range(end=end, periods=lookback_hours, freq="h")
    expected = pd.MultiIndex.from_product([cities, hours], names=KEYS)
    have = pd.MultiIndex.from_frame(history.dropna(subset=RAW_COLUMNS)[KEYS])
    return expected.difference(have).to_frame(index=False)


def refill(gaps: pd.DataFrame, lookback_hours: int) -> pd.DataFrame:
    """Fetch the missing hours from the history APIs. A failure here is only a warning,
    because the next run will try again.

    OpenWeather history is optional here: its columns have no lag features, so the Open-Meteo part alone
    is enough to forecast from the current hour. The empty columns are refilled by a later run."""
    try:
        fetched, failed = fetch_history(days=lookback_hours // 24 + 1, cities=sorted(gaps["city"].unique()),
                                        optional=("OpenWeather air history",), **REFILL_REQUEST)
    except Exception as exc:
        log.warning("Could not refill missing hours: %s", exc)
        return pd.DataFrame(columns=RAW_COLUMNS)
    if failed:
        log.warning("Refill failed for some cities: %s", failed)
    return gaps.merge(to_raw_schema(fetched), on=KEYS, how="inner")[RAW_COLUMNS]


def keep_known_values(refilled: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    """A refilled row must never replace a stored value with an empty one."""
    new, old = refilled.set_index(KEYS), history.set_index(KEYS)
    return new.combine_first(old.loc[old.index.intersection(new.index)]).reset_index()[RAW_COLUMNS]


def run(cities=ACTIVE_CITIES, now: pd.Timestamp | None = None,
        lookback_hours: int = LOOKBACK_HOURS, fetch=fetch_all_current_snapshots) -> dict:
    keep = [get_city(c).key for c in cities]

    # 1. current data (if every city fails we can still try the history APIs below)
    try:
        snapshot, failures = fetch(keep, now=now) if now is not None else fetch(keep)
        raw_rows = to_raw_schema(snapshot)
        newest = raw_rows[TIME_COL].max()
    except RuntimeError as exc:
        log.error("Snapshot failed for every city: %s", exc)
        failures = {c: str(exc) for c in keep}
        raw_rows = pd.DataFrame(columns=RAW_COLUMNS)
        newest = (pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)).floor("h")

    # 2. recent raw history + the rows we just fetched (the fresh rows win on the same hour)
    try:
        stored = load_features(RAW_FG_NAME)
    except Exception:
        if not raw_rows.empty:
            save_features(raw_rows, RAW_FG_NAME)   # never lose the hour that was already fetched
        raise
    history = pd.concat([to_raw_schema(f) for f in (stored, raw_rows) if not f.empty] or [raw_rows],
                        ignore_index=True)
    history["city"] = history["city"].astype(str).str.lower()
    history[TIME_COL] = pd.to_datetime(history[TIME_COL], utc=True)
    history = (history[history["city"].isin(keep)]
               .drop_duplicates(["city", TIME_COL], keep="last"))
    history = history[history[TIME_COL] > newest - pd.Timedelta(hours=lookback_hours)]

    gaps = missing_hours(history, keep, newest, lookback_hours)
    refilled = refill(gaps, lookback_hours) if not gaps.empty else pd.DataFrame(columns=RAW_COLUMNS)
    if not refilled.empty:
        refilled = keep_known_values(refilled, history)
    log.info("Missing hours in the last %d h: %d, refilled: %d", lookback_hours, len(gaps), len(refilled))

    # 3. one insert only: two inserts in a row would start two Hopsworks jobs on the same group
    new_rows = [f for f in (raw_rows, refilled) if not f.empty]
    if not new_rows:
        raise RuntimeError("No new data from the live or the history APIs")
    to_save = pd.concat(new_rows, ignore_index=True)
    raw_backend = save_features(to_save, RAW_FG_NAME)
    history = pd.concat([f for f in (history, refilled) if not f.empty], ignore_index=True)

    age = newest - history.groupby("city")[TIME_COL].max().reindex(keep)
    stale = [c for c in keep if pd.isna(age[c]) or age[c] > pd.Timedelta(hours=MAX_AGE_HOURS)]

    # 4. clean + features
    clean, _ = clean_dataset(history)
    feats = build_feature_table(clean)

    # 5. save only complete rows: a row with NaN lags must never overwrite a good stored row
    ready = feats[feats["is_train_ready"] | feats["is_forecast_ready"]]
    feature_backend = save_features(ready, FEATURES_FG_NAME) if not ready.empty else None
    if ready.empty:
        log.warning("No complete feature rows yet. Backfill more history first.")

    latest = ready[ready["is_forecast_ready"]].sort_values(TIME_COL).groupby("city").tail(1)
    fresh = set(latest.loc[latest[TIME_COL] >= newest - pd.Timedelta(hours=MAX_AGE_HOURS), "city"])
    return {
        "raw_backend": raw_backend, "feature_backend": feature_backend,
        "raw_rows_saved": int(len(to_save)), "hours_missing": int(len(gaps)),
        "hours_refilled": int(len(refilled)), "feature_rows_saved": int(len(ready)),
        "cities_ok": sorted(raw_rows["city"].unique().tolist()), "failures": failures,
        "stale_cities": stale, "cities_without_fresh_forecast_row": [c for c in keep if c not in fresh],
        "latest_forecast_hour": {r.city: str(getattr(r, TIME_COL)) for r in latest.itertuples()},
    }


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    result = run()
    for key, value in result.items():
        print(f"{key}: {value}")
    if result["cities_without_fresh_forecast_row"]:
        log.error("No fresh forecast row for %s: too many hours are missing and they could not be refilled",
                  result["cities_without_fresh_forecast_row"])
    return 1 if result["stale_cities"] or result["cities_without_fresh_forecast_row"] else 0


if __name__ == "__main__":
    sys.exit(main())
