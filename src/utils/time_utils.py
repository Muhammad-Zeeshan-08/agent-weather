"""
src/utils/time_utils.py
-----------------------
Time rule of this project: everything is UTC and rounded down to the hour.
"""
import pandas as pd


def to_utc_hour(values, unit: str | None = None) -> pd.Series:
    """Convert unix seconds (unit="s") or time strings to UTC timestamps floored to the hour."""
    ts = pd.Series(pd.to_datetime(values, unit=unit, utc=True)).dt.floor("h")
    # force one fixed precision so merges between different sources always line up
    return ts.astype("datetime64[ns, UTC]")


def drop_future(df: pd.DataFrame, time_col: str) -> pd.DataFrame:
    """Remove rows after the current hour. The forecast API also returns the rest of today,
    and those are predictions, not observations."""
    now = pd.Timestamp.now(tz="UTC").floor("h")
    return df[df[time_col] <= now].reset_index(drop=True)
