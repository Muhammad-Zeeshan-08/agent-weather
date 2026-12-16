import logging

from src.ingestion.snapshot import fetch_all_current_snapshots
from src.storage.store import save_features


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    df = fetch_all_current_snapshots()

    print("\nCollected current snapshots:")
    print(df.to_string(index=False))

    backend = save_features(df)

    print(f"\nSaved successfully using backend: {backend}")
    print(f"Rows collected: {len(df)}")
    print(f"Cities: {sorted(df['city'].unique())}")


if __name__ == "__main__":
    main()