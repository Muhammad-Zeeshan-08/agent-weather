"""
src/ingestion/snapshot.py
-------------------------
Fetches current data across active cities, merges 3 primary sources + optional AQICN,
and persists to the Feature Store.

it stricts primary-source failure policy prevents silently saving incomplete/broken rows, and it uses ACTIVE_CITIES from your cities.py.

Run:  python -m src.ingestion.snapshot
"""
import argparse
import logging
import pandas as pd

from src.ingestion.air_quality_api import (
    fetch_aqicn_current,
    fetch_openmeteo_air,
    fetch_openweather_air_current,
)
from src.ingestion.weather_api import fetch_openweather_current
from src.utils.cities import ACTIVE_CITIES, get_city
from src.utils.config import TIME_COL

log = logging.getLogger(__name__)


def _add_city(df: pd.DataFrame, city: str) -> pd.DataFrame:
    if df is None or df.empty:
        raise ValueError(f"Source returned no rows for {city}")
    result = df.copy()
    result["city"] = city
    return result


def _fetch_openmeteo_air_latest(city: str) -> pd.DataFrame:
    """past_days=0 with forecast_days=1 still returns all hours since 00:00 UTC today;
    keep only the latest available hour so outer merge doesn't create historical NaN rows."""
    df = fetch_openmeteo_air(past_days=1, city=city)
    if df.empty:
        return df
    return df.sort_values(TIME_COL).tail(1).reset_index(drop=True)


def fetch_current_snapshot(city: str = "karachi") -> pd.DataFrame:
    location = get_city(city)
    city_key = location.key

    primary_sources = [
        ("OpenWeather weather", lambda: fetch_openweather_current(city=city_key)),
        ("OpenWeather air", lambda: fetch_openweather_air_current(city=city_key)),
        ("Open-Meteo air", lambda: _fetch_openmeteo_air_latest(city=city_key)),
    ]

    frames = []
    failures = []

    for name, fetcher in primary_sources:
        try:
            frame = fetcher()
            frames.append(_add_city(frame, city_key))
            log.info("%s succeeded for %s", name, city_key)
        except Exception as exc:
            failures.append(f"{name}: {type(exc).__name__}: {exc}")
            log.error("%s failed for %s: %s", name, city_key, exc)

    # Primary-source failure must be visible for this city.
    if failures:
        raise RuntimeError(
            f"Primary source failure for {city_key}: " + " | ".join(failures)
        )

    result = frames[0]
    for other in frames[1:]:
        result = result.merge(other, on=["city", TIME_COL], how="outer")

    # AQICN is optional. Soft-fail fetcher returns an empty frame on any error.
    aqicn = fetch_aqicn_current(city=city_key)
    if aqicn is not None and not aqicn.empty:
        aqicn = _add_city(aqicn, city_key)
        target_ts = result[TIME_COL].max()
        if aqicn[TIME_COL].iloc[0] == target_ts:
            result = result.merge(aqicn, on=["city", TIME_COL], how="left")
            log.info("AQICN accepted and merged for %s", city_key)
        else:
            log.warning(
                "AQICN hour (%s) != primary snapshot hour (%s) for %s; skipping AQICN merge",
                aqicn[TIME_COL].iloc[0],
                target_ts,
                city_key,
            )
    else:
        log.info("AQICN not included for %s", city_key)

    return result.sort_values(["city", TIME_COL]).reset_index(drop=True)


def fetch_all_current_snapshots(cities=ACTIVE_CITIES) -> pd.DataFrame:
    frames = []

    for city in cities:
        try:
            frames.append(fetch_current_snapshot(city))
        except Exception:
            log.exception("Snapshot failed for city %s", city)

    if not frames:
        raise RuntimeError("No city snapshot could be collected")

    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--cities", nargs="+", default=list(ACTIVE_CITIES))
    parser.add_argument("--save", action="store_true", help="Persist snapshot via store.py")
    args = parser.parse_args()

    snap = fetch_all_current_snapshots(args.cities)
    print(snap.T)

    if args.save:
        from src.storage.store import save_features
        backend = save_features(snap)
        log.info("Snapshot saved (%d rows) to backend: %s", len(snap), backend)
