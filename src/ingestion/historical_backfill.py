"""
src/ingestion/historical_backfill.py
------------------------------------
Multi-city historical backfill (1..92 days) merging:
  1. Open-Meteo recent weather
  2. Open-Meteo air quality
  3. OpenWeather historical air pollution
(Excludes AQICN per API archiving/redistribution terms.)

Run:  python -m src.ingestion.historical_backfill --days 7
"""
import argparse
import logging
from pathlib import Path
import pandas as pd

from src.ingestion.air_quality_api import (
    fetch_openmeteo_air,
    fetch_openweather_air_history,
)
from src.ingestion.weather_api import fetch_openmeteo_weather
from src.utils.cities import ACTIVE_CITIES, get_city
from src.utils.config import TIME_COL

log = logging.getLogger(__name__)
RAW_HISTORY_PATH = Path("data/raw/history.parquet")


def _ensure_city(df: pd.DataFrame, city_key: str) -> pd.DataFrame:
    if df is None or df.empty:
        raise ValueError(f"Returned empty DataFrame for {city_key}")
    out = df.copy()
    out["city"] = city_key
    return out



def fetch_history(days: int = 7, cities=ACTIVE_CITIES) -> pd.DataFrame:
    if isinstance(days, bool) or not isinstance(days, int) or days < 1 or days > 92:
        raise ValueError(
            "days must be an integer between 1 and 92 "
            "for the current Open-Meteo air-quality request"
        )

    end = pd.Timestamp.now(tz="UTC").floor("h")
    start = end - pd.Timedelta(days=days)
    all_cities = []

    for city_key in cities:
        location = get_city(city_key)
        key = location.key
        city_frames = []
        failures = []

        sources = [
            ("Open-Meteo weather", lambda: fetch_openmeteo_weather(past_days=days, city=key)),
            ("Open-Meteo air", lambda: fetch_openmeteo_air(past_days=days, city=key)),
            (
                "OpenWeather air history",
                lambda: fetch_openweather_air_history(start=start, end=end, city=key),
            ),
        ]

        for name, fetcher in sources:
            try:
                frame = fetcher()
                frame = _ensure_city(frame, key)

                # Keep only the exact requested UTC window.
                # Start is inclusive; end is exclusive.
                frame = frame.loc[
                    (frame[TIME_COL] >= start)
                    & (frame[TIME_COL] < end)
                ].copy()

                if frame.empty:
                    raise ValueError(
                        f"No rows within requested UTC window for {key}"
                    )

                city_frames.append(frame)

                log.info(
                    "[%s] %s succeeded (%d rows within requested window)",
                    key,
                    name,
                    len(frame),
                )

            except Exception as exc:
                failures.append(f"{name}: {type(exc).__name__}: {exc}")
                log.error("[%s] %s failed: %s", key, name, exc)

        if failures:
            raise RuntimeError(
                f"Historical backfill failed for {key}: " + " | ".join(failures)
            )

        merged = city_frames[0]
        for other in city_frames[1:]:
            merged = merged.merge(other, on=["city", TIME_COL], how="outer")

        all_cities.append(merged)

    if not all_cities:
        raise RuntimeError("No historical data collected for any city")

    result = (
        pd.concat(all_cities, ignore_index=True)
        .drop_duplicates(subset=["city", TIME_COL])
        .sort_values(["city", TIME_COL])
        .reset_index(drop=True)
    )

    # Enforce the requested window on the final merged dataset too.
    result = result.loc[
        (result[TIME_COL] >= start)
        & (result[TIME_COL] < end)
    ].reset_index(drop=True)

    return result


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


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=7, help="Number of past days (1..92)")
    parser.add_argument("--cities", nargs="+", default=list(ACTIVE_CITIES))
    parser.add_argument("--save-store", action="store_true", help="Also write to Feature Store via store.py")
    args = parser.parse_args()

    df_history = fetch_history(days=args.days, cities=args.cities)
    quality_report(df_history)

    RAW_HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_history.to_parquet(RAW_HISTORY_PATH, index=False)
    log.info("Saved multi-city historical dataset -> %s", RAW_HISTORY_PATH)

    if args.save_store:
        from src.storage.store import save_features
        backend = save_features(df_history)
        log.info("Saved backfill to Feature Store backend: %s", backend)