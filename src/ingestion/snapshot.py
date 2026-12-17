"""
src/ingestion/snapshot.py
-------------------------
Fetches CURRENT data for every active city and returns ONE aligned row per city:
    OpenWeather weather + OpenWeather air + Open-Meteo weather + Open-Meteo air (+ optional AQICN)

Rules:
  * The snapshot hour is the current UTC hour. Every source is aligned to it. A source may be
    at most 1 hour behind (e.g. Open-Meteo has not published the new hour yet); older = failure.
  * The 4 primary sources are mandatory. If one fails, that city fails (we never save a half row).
  * A failing city does not stop the other cities, and the caller gets a failure report.
  * AQICN is optional (soft-fail). It is stripped again by store.py before saving.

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
from src.ingestion.weather_api import fetch_openmeteo_weather, fetch_openweather_current
from src.utils.cities import ACTIVE_CITIES, get_city
from src.utils.config import TIME_COL

log = logging.getLogger(__name__)

TOLERANCE = pd.Timedelta(hours=1)


def _align_to_hour(frame: pd.DataFrame, target_hour: pd.Timestamp, source: str, city: str) -> pd.DataFrame:
    """Take the newest row of `frame` that is not after target_hour and not older than
    TOLERANCE, give it the label target_hour, and return it as a single-row DataFrame."""
    if frame is None or frame.empty:
        raise ValueError(f"{source} returned no rows for {city}")
    recent = frame.loc[(frame[TIME_COL] <= target_hour) & (frame[TIME_COL] >= target_hour - TOLERANCE)]
    if recent.empty:
        newest = frame[TIME_COL].max()
        raise ValueError(f"{source} has no row within {TOLERANCE} of {target_hour} (newest: {newest})")
    row = recent.sort_values(TIME_COL).tail(1).copy()
    if row[TIME_COL].iloc[0] != target_hour:
        log.warning("%s for %s is %s old; using it for hour %s",
                    source, city, target_hour - row[TIME_COL].iloc[0], target_hour)
    row[TIME_COL] = target_hour
    row["city"] = city
    return row.reset_index(drop=True)


def fetch_current_snapshot(city: str = "karachi", now: pd.Timestamp | None = None) -> pd.DataFrame:
    location = get_city(city)
    key = location.key
    target_hour = (pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)).floor("h")

    primary_sources = [
        ("OpenWeather weather", lambda: fetch_openweather_current(city=key)),
        ("OpenWeather air", lambda: fetch_openweather_air_current(city=key)),
        ("Open-Meteo weather", lambda: fetch_openmeteo_weather(past_days=1, city=key)),
        ("Open-Meteo air", lambda: fetch_openmeteo_air(past_days=1, city=key)),
    ]

    frames, failures = [], []
    for name, fetcher in primary_sources:
        try:
            frames.append(_align_to_hour(fetcher(), target_hour, name, key))
            log.info("%s succeeded for %s", name, key)
        except Exception as exc:
            failures.append(f"{name}: {type(exc).__name__}: {exc}")
            log.error("%s failed for %s: %s", name, key, exc)

    if failures:
        raise RuntimeError(f"Primary source failure for {key}: " + " | ".join(failures))

    result = frames[0]
    for other in frames[1:]:
        result = result.merge(other, on=["city", TIME_COL], how="outer")  # 1 row each -> 1 row

    # AQICN is optional: any problem just means "not included".
    aqicn = fetch_aqicn_current(city=key)
    if aqicn is not None and not aqicn.empty:
        try:
            aqicn = _align_to_hour(aqicn, target_hour, "AQICN", key)
            result = result.merge(aqicn, on=["city", TIME_COL], how="left")
            log.info("AQICN merged for %s", key)
        except ValueError as exc:
            log.warning("AQICN skipped for %s: %s", key, exc)
    else:
        log.info("AQICN not included for %s", key)

    return result.sort_values(["city", TIME_COL]).reset_index(drop=True)


def fetch_all_current_snapshots(cities=ACTIVE_CITIES, now: pd.Timestamp | None = None):
    """Returns (DataFrame with one row per successful city, {city: error message}).
    Raises only if NO city succeeded."""
    frames, failures = [], {}
    for city in cities:
        try:
            frames.append(fetch_current_snapshot(city, now=now))
        except Exception as exc:
            failures[str(city)] = f"{type(exc).__name__}: {exc}"
            log.error("Snapshot failed for city %s: %s", city, exc)

    if not frames:
        raise RuntimeError("No city snapshot could be collected: " + " | ".join(
            f"{c}: {m}" for c, m in failures.items()))

    return pd.concat(frames, ignore_index=True), failures


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--cities", nargs="+", default=list(ACTIVE_CITIES))
    parser.add_argument("--save", action="store_true", help="Persist snapshot via store.py")
    args = parser.parse_args()

    snap, failed = fetch_all_current_snapshots(args.cities)
    print(snap.T)
    if failed:
        print("\nFAILED CITIES:", failed)

    if args.save:
        from src.storage.schemas import RAW_FG_NAME, to_raw_schema
        from src.storage.store import save_features
        backend = save_features(to_raw_schema(snap), RAW_FG_NAME)
        log.info("Snapshot saved (%d rows) to backend: %s", len(snap), backend)
