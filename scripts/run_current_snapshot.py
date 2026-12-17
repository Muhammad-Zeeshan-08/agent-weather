"""Fetch the current snapshot for all active cities and save it. Exit code 1 if any city failed
(so a GitHub Actions run turns red), but the cities that worked are still saved."""
import logging
import sys

from src.ingestion.snapshot import fetch_all_current_snapshots
from src.storage.schemas import RAW_FG_NAME, to_raw_schema
from src.storage.store import save_features


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    df, failures = fetch_all_current_snapshots()

    print("\nCollected current snapshots:")
    print(df.to_string(index=False))

    backend = save_features(to_raw_schema(df), RAW_FG_NAME)
    print(f"\nSaved using backend: {backend}")
    print(f"Rows collected: {len(df)}")
    print(f"Cities saved: {sorted(df['city'].unique())}")

    if failures:
        print("\nCITIES THAT FAILED (not saved):")
        for city, message in failures.items():
            print(f"  - {city}: {message}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())