"""
src/ingestion/historical_backfill.py
------------------------------------
Multi-city historical backfill (1..92 days) merging:
  1. Open-Meteo recent weather
  2. Open-Meteo air quality
  3. OpenWeather historical air pollution
(AQICN is excluded: its free API is current-only and its terms limit storing its data.)

All three sources are mandatory for a city. If one fails, THAT city is reported as failed and
skipped (a half-filled history would silently hurt training), but other cities still continue.
The hourly job may mark a source as `optional`: then its columns stay empty and are fetched again later.

Run:  python -m src.ingestion.historical_backfill --days 7
"""
from src.storage.schemas import RAW_FG_NAME, to_raw_schema
import argparse
import logging
import sys

import pandas as pd

from src.ingestion.air_quality_api import (
    fetch_openmeteo_air,
    fetch_openweather_air_history,
)
from src.ingestion.weather_api import fetch_openmeteo_weather
from src.utils.cities import ACTIVE_CITIES, get_city
from src.utils.config import RAW_DIR, TIME_COL

log = logging.getLogger(__name__)
RAW_HISTORY_PATH = RAW_DIR / "history.parquet"   # same folder from any working directory


def _ensure_city(df: pd.DataFrame, city_key: str) -> pd.DataFrame:
    if df is None or df.empty:
        raise ValueError(f"Returned empty DataFrame for {city_key}")
    out = df.copy()
    out["city"] = city_key
    return out


def _fetch_city_history(key: str, days: int, start: pd.Timestamp, end: pd.Timestamp,
                        optional: tuple[str, ...] = (), **request) -> pd.DataFrame:
    sources = [
        ("Open-Meteo weather", lambda: fetch_openmeteo_weather(past_days=days, city=key, **request)),
        ("Open-Meteo air", lambda: fetch_openmeteo_air(past_days=days, city=key, **request)),
        ("OpenWeather air history", lambda: fetch_openweather_air_history(start=start, end=end, city=key,
                                                                          **request)),
    ]

    frames, failures = [], []
    for name, fetcher in sources:
        try:
            frame = _ensure_city(fetcher(), key)
            # Keep only the requested UTC window: start inclusive, end exclusive.
            frame = frame.loc[(frame[TIME_COL] >= start) & (frame[TIME_COL] < end)].copy()
            if frame.empty:
                raise ValueError(f"No rows within requested UTC window for {key}")
            frames.append(frame)
            log.info("[%s] %s succeeded (%d rows within requested window)", key, name, len(frame))
        except Exception as exc:
            log.error("[%s] %s failed: %s", key, name, exc)
            if name not in optional:
                failures.append(f"{name}: {type(exc).__name__}: {exc}")

    if failures:
        raise RuntimeError(f"Historical backfill failed for {key}: " + " | ".join(failures))

    merged = frames[0]
    for other in frames[1:]:
        merged = merged.merge(other, on=["city", TIME_COL], how="outer")
    return merged


def fetch_history(days: int = 7, cities=ACTIVE_CITIES, optional: tuple[str, ...] = (), **request):
    """Returns (DataFrame, {city: error message}). Raises only if NO city succeeded.
    `request` goes to http.get_json, for example retries=2, timeout=20."""
    if isinstance(days, bool) or not isinstance(days, int) or days < 1 or days > 92:
        raise ValueError(
            "days must be an integer between 1 and 92 "
            "for the current Open-Meteo air-quality request"
        )

    end = pd.Timestamp.now(tz="UTC").floor("h")
    start = end - pd.Timedelta(days=days)

    all_cities, failures = [], {}
    for city_key in cities:
        key = get_city(city_key).key
        try:
            all_cities.append(_fetch_city_history(key, days, start, end, optional, **request))
        except Exception as exc:
            failures[key] = str(exc)
            log.error("City %s skipped: %s", key, exc)

    if not all_cities:
        raise RuntimeError("No historical data collected for any city: " + " | ".join(
            f"{c}: {m}" for c, m in failures.items()))

    result = (
        pd.concat(all_cities, ignore_index=True)
        .drop_duplicates(subset=["city", TIME_COL])
        .sort_values(["city", TIME_COL])
        .reset_index(drop=True)
    )
    # Enforce the requested window on the final merged dataset too.
    result = result.loc[(result[TIME_COL] >= start) & (result[TIME_COL] < end)].reset_index(drop=True)
    return result, failures


def quality_report(df: pd.DataFrame) -> None:
    print("\n=== Historical Backfill Quality Report ===")
    print(f"Total rows: {len(df)}")
    print(f"Cities: {df['city'].unique().tolist()}")
    print(f"Time range (UTC): {df[TIME_COL].min()} -> {df[TIME_COL].max()}")

    duplicates = df.duplicated(subset=["city", TIME_COL]).sum()
    print(f"Duplicate city-hours: {duplicates}")

    print("\nRows per city:")
    print(df.groupby("city")[TIME_COL].agg(["count", "min", "max"]))

    missing = df.isna().mean().mul(100).round(1)
    missing = missing[missing > 0]
    if missing.empty:
        print("\nMissing values: 0.0% across all columns")
    else:
        print("\nMissing values (%):")
        print(missing.to_string())


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=7, help="Number of past days (1..92)")
    parser.add_argument("--cities", nargs="+", default=list(ACTIVE_CITIES))
    parser.add_argument("--save-store", action="store_true", help="Also write to Feature Store via store.py")
    args = parser.parse_args()

    df_history, failures = fetch_history(days=args.days, cities=args.cities)
    quality_report(df_history)

    RAW_HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_history.to_parquet(RAW_HISTORY_PATH, index=False)
    log.info("Saved multi-city historical dataset -> %s", RAW_HISTORY_PATH)

    if args.save_store:
        from src.storage.store import save_features
        # backend = save_features(df_history)
        backend = save_features(to_raw_schema(df_history), RAW_FG_NAME)
        log.info("Saved backfill to Feature Store backend: %s", backend)

    if failures:
        print("\nCITIES THAT FAILED (not in the file):")
        for city, message in failures.items():
            print(f"  - {city}: {message}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
