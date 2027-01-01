"""
Making a Feature Store (FS) Gateway: One place that knows WHERE features are saved. The rest of the project only calls:
    save_features(df)      -> saves, returns the name of the backend that was used
    load_features()        -> returns a DataFrame (sorted by city and time)
    append_log(rows, name) -> adds rows to one of the log tables in schemas.LOG_TABLES
    load_log(name)         -> all rows of that log table, oldest first
    hold_logs(), save_held_logs() -> collect the log rows of one run, then save and check them one table after the other

Which backend is used is chosen with the STORAGE_BACKEND environment variable:

    local       (default) -> Parquet file in data/processed/. Use here for development.
    hopsworks             -> Hopsworks Feature Store. If it fails, we RAISE (fail loudly). This will Use on GitHub Actions and for the final submission.
    Fallback    (auto)    -> try Hopsworks, fall back to local with a loud WARNING. Only for my own machine while Hopsworks is blocked.
"""
from src.storage.schemas import LOG_TABLES, to_log_schema
import logging
import os
import time
from functools import lru_cache
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

load_dotenv()

log = logging.getLogger(__name__)

# ---------------------------------------------------------------- paths & names
BASE_DIR = Path(__file__).resolve().parents[2]
PROCESSED_DIR = BASE_DIR / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

LOCAL_PATH = PROCESSED_DIR / "features_multicity.parquet"
TIME_COL = "timestamp_utc"                          # the one time column every DataFrame must have
PRIMARY_KEYS = ["city", TIME_COL]                   # composite key so multiple cities survive the same hour
DEFAULT_FG_NAME = "agentweather_multicity_features" # new FG name avoids schema conflict with single-city FG


# ---------------------------------------------------------------- validation & compliance
def _storage_safe(df: pd.DataFrame) -> pd.DataFrame:
    """Exclude AQICN columns before persistent storage per AQICN API terms."""
    excluded = [
        col for col in df.columns
        if str(col).strip().lower().endswith("_aqicn")
        or str(col).strip().lower() == "station_aqicn"
    ]
    return df.drop(columns=excluded, errors="ignore")


def _prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Make every DataFrame look the same before saving, whatever backend is used."""
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]  # normalize column names first

    required = {"city", TIME_COL}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required storage columns: {sorted(missing)}")

    if df["city"].isna().any():
        raise ValueError("city cannot be null")

    df["city"] = df["city"].astype(str).str.strip().str.lower()
    if df["city"].eq("").any():
        raise ValueError("city cannot be empty")

    df[TIME_COL] = pd.to_datetime(df[TIME_COL], utc=True).dt.floor("h")  # one row per city-hour

    # ensuring Hopsworks composite primary-key upsert:
    df = df.drop_duplicates(subset=PRIMARY_KEYS, keep="last")
    return df.sort_values(PRIMARY_KEYS).reset_index(drop=True)


# ---------------------------------------------------------------- local backend
def _local_path(fg_name: str) -> Path:
    """One local file PER feature group. The default (raw) group keeps the old file name, so
    raw rows and engineered features (different columns) never get mixed in one file."""
    if fg_name == DEFAULT_FG_NAME:
        return LOCAL_PATH
    return LOCAL_PATH.with_name(f"{fg_name}.parquet")


def _save_local(df: pd.DataFrame, fg_name: str = DEFAULT_FG_NAME) -> None:
    path = _local_path(fg_name)
    if path.exists():
        old = pd.read_parquet(path)
        df = pd.concat([old, df], ignore_index=True)
        df = _prepare(df)  # dedupe + sort again after merging old and new rows

    # Atomic write (2 steps) so existing file stays safe if interrupted:
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)  # S1: write to temp file first
    os.replace(tmp, path)            # S2: swap temp file with original
    log.info("Saved %d rows locally -> %s", len(df), path)


def _load_local(fg_name: str = DEFAULT_FG_NAME) -> pd.DataFrame:
    path = _local_path(fg_name)
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)


# ---------------------------------------------------------------- hopsworks backend
@lru_cache(maxsize=1)
def _feature_store():
    import hopsworks  # imported here so the local backend works even if this import breaks

    key = os.getenv("HOPSWORKS_API_KEY")
    if not key:
        raise RuntimeError("HOPSWORKS_API_KEY is not set")
    project = hopsworks.login(
        api_key_value=key,
        project=os.getenv("HOPSWORKS_PROJECT_NAME") or None,
    )
    return project.get_feature_store()


def _save_hopsworks(df: pd.DataFrame, fg_name: str) -> None:
    fs = _feature_store()
    fg = fs.get_or_create_feature_group(
        name=fg_name,
        version=1,
        primary_key=PRIMARY_KEYS,
        event_time=TIME_COL,
        description="Multi-city weather and AQI hourly features",
        online_enabled=False,
        time_travel_format="HUDI",
    )
    if os.getenv("HOPSWORKS_WAIT", "0") == "1":       # stay until the rows are stored, so the next step can read them
        _insert_and_wait(fg, df, fg_name)
    else:
        fg.insert(df, write_options={"wait_for_job": False})
    log.info("Saved %d rows to Hopsworks feature group '%s'", len(df), fg_name)


def _load_hopsworks(fg_name: str) -> pd.DataFrame:
    fg = _feature_store().get_feature_group(name=fg_name, version=1)
    return fg.read()


# ---------------------------------------------------------------- public functions
def _backend() -> str:
    b = os.getenv("STORAGE_BACKEND", "local").lower()
    if b not in {"local", "hopsworks", "auto"}:
        raise ValueError(f"STORAGE_BACKEND must be local, hopsworks or auto (got '{b}')")
    return b


def save_features(df: pd.DataFrame, fg_name: str = DEFAULT_FG_NAME) -> str:
    """Save features. Returns 'hopsworks' or 'local' so callers can log what really happened."""
    df = _storage_safe(df)
    df = _prepare(df)
    backend = _backend()

    if backend == "local":
        _save_local(df, fg_name)
        return "local"

    try:
        _save_hopsworks(df, fg_name)
        return "hopsworks"
    except Exception as e:
        if backend == "hopsworks":
            raise
        log.warning("Hopsworks save failed (%s: %s). Using LOCAL fallback.", type(e).__name__, e)
        _save_local(df, fg_name)
        return "local"


def load_features(fg_name: str = DEFAULT_FG_NAME) -> pd.DataFrame:
    """Load features sorted by city and time. Empty DataFrame if nothing is stored yet."""
    backend = _backend()

    if backend == "local":
        df = _load_local(fg_name)
    else:
        try:
            df = _load_hopsworks(fg_name)
        except Exception as e:
            if backend == "hopsworks":
                raise
            log.warning("Hopsworks load failed (%s: %s). Using LOCAL fallback.", type(e).__name__, e)
            df = _load_local(fg_name)

    if df.empty:
        return df

    df = df.copy()
    df[TIME_COL] = pd.to_datetime(df[TIME_COL], utc=True)
    return df.sort_values(PRIMARY_KEYS).reset_index(drop=True)


# ---------------------------------------------------------------- log tables
# Our Hopsworks project has 6 CPUs, so only a few jobs fit at the same time. A job that finds no free CPU fails at
# once ("exceeded quota"). The other jobs of a run need about 2 minutes each, so a quick retry would fail as well.
SAVE_WAITS = (60, 120, 240)   # seconds before the 2nd, 3rd and 4th try


def _insert_and_wait(fg, df: pd.DataFrame, name: str) -> None:
    """Insert and stay until the job has written the rows. Sending the same rows again is safe: the keys are equal."""
    for attempt, wait in enumerate((*SAVE_WAITS, None), start=1):
        try:
            fg.insert(df, write_options={"wait_for_job": True})
            return
        except Exception as exc:
            if wait is None:
                raise
            log.warning("Saving '%s' failed (try %d/%d, %s: %s). Next try in %d s", name, attempt,
                        len(SAVE_WAITS) + 1, type(exc).__name__, exc, wait)
            time.sleep(wait)


def _log_group(name: str):
    table = LOG_TABLES[name]
    return _feature_store().get_or_create_feature_group(
        name=name, version=1, primary_key=table["keys"], event_time=table["time"],
        description="AgentWeather log table", online_enabled=False, time_travel_format="HUDI")


# Every insert starts a Hopsworks job with its own CPUs. Five logs in one minute used all 6 CPUs, the next job was refused,
# and nobody noticed. So the agents only hand in their rows, and at the end of the run one job works at a time.
CHECKS, CHECK_PAUSE = 4, 15       # new rows can need a moment until they are readable: look 4 times, every 15 s
_held: dict[str, pd.DataFrame] | None = None      # None = append_log() saves at once


def hold_logs() -> None:
    """From now on append_log() only collects the rows for Hopsworks. save_held_logs() must follow."""
    global _held
    _held = {}


def _not_stored(df: pd.DataFrame, name: str, checks: int = 1) -> pd.DataFrame:
    """The rows of `df` whose keys cannot be read back from the table."""
    keys = LOG_TABLES[name]["keys"]
    for check in range(1, checks + 1):
        stored = pd.MultiIndex.from_frame(load_log(name)[keys])
        rest = df[~pd.MultiIndex.from_frame(df[keys]).isin(stored)]
        if rest.empty or check == checks:
            return rest
        time.sleep(CHECK_PAUSE)


def save_held_logs() -> list[str]:
    """Save the collected rows, one table after the other, and read them back. Only rows that are still missing are sent
    again, after the pauses of SAVE_WAITS. Returns one error text per log that is not complete in the end."""
    global _held
    waiting, _held = _held or {}, None
    reasons = {}
    for pause in (0, *SAVE_WAITS):
        if not waiting:
            break
        if pause:
            log.warning("Logs not complete: %s. Next try in %d s", reasons, pause)
            time.sleep(pause)
        for name in list(waiting):
            try:
                if pause:                 # the rows of the last try may have arrived in the meantime
                    waiting[name] = _not_stored(waiting[name], name)
                if not waiting[name].empty:
                    _log_group(name).insert(waiting[name], write_options={"wait_for_job": True})
                    waiting[name] = _not_stored(waiting[name], name, CHECKS)
            except Exception as exc:
                reasons[name] = f"{type(exc).__name__}: {exc}"
                continue
            if waiting[name].empty:
                del waiting[name]
                log.info("Log '%s' is complete in Hopsworks", name)
            else:
                reasons[name] = "the job finished, but the rows cannot be read"
    return [f"log {name}: {len(df)} rows are not confirmed in Hopsworks ({reasons[name]})" for name, df in waiting.items()]


def append_log(rows, name: str, wait: bool = False) -> int:
    """Add rows to a log table. A row with the same keys as a stored row replaces it. Returns the row count.

    Hopsworks takes the rows at once, but a job writes them to the table later. wait=True stays until this job is
    done, tries again if it fails, and raises an error if no try worked."""
    table = LOG_TABLES[name]
    df = to_log_schema(rows, name).drop_duplicates(table["keys"], keep="last")
    if df.empty:
        return 0
    if _backend() == "hopsworks":
        if _held is not None and not wait:
            _held[name] = pd.concat([_held[name], df], ignore_index=True) if name in _held else df
            return len(df)
        fg = _log_group(name)
        if wait:
            _insert_and_wait(fg, df, name)
        else:
            fg.insert(df, write_options={"wait_for_job": False})
        log.info("Saved %d rows to Hopsworks log '%s'", len(df), name)
        return len(df)

    path = _local_path(name)
    if path.exists():
        df_all = pd.concat([pd.read_parquet(path), df], ignore_index=True)
        df_all = to_log_schema(df_all, name).drop_duplicates(table["keys"], keep="last")
    else:
        df_all = df
    tmp = path.with_suffix(".tmp")
    df_all.to_parquet(tmp, index=False)
    os.replace(tmp, path)
    return len(df)


def load_log(name: str) -> pd.DataFrame:
    """All rows of a log table, oldest first. Empty (with the right columns) if nothing was logged yet.
    A store that does not answer raises an error, so "no rows" and "no connection" are never mixed up."""
    if _backend() == "hopsworks":
        fg = _feature_store().get_feature_group(name=name, version=1)   # None if it does not exist yet
        try:
            df = pd.DataFrame() if fg is None else fg.read()
        except Exception as exc:
            # the table was created, but the job behind the first insert has not written anything
            if "No hudi properties found" not in str(exc):
                raise
            log.warning("Hopsworks log '%s' exists but has no data yet", name)
            df = pd.DataFrame()
    else:
        df = _load_local(name)
    df = to_log_schema(df, name).sort_values(LOG_TABLES[name]["time"])
    return df.drop_duplicates(LOG_TABLES[name]["keys"], keep="last").reset_index(drop=True)


# ---------------------------------------------------------------- quick manual test
if __name__ == "__main__":
    import tempfile  # the demo writes to a throw-away folder, never to the real data files

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    LOCAL_PATH = Path(tempfile.mkdtemp()) / "demo.parquet"
    os.environ["STORAGE_BACKEND"] = "local"

    test = pd.DataFrame({
        "city": ["karachi"],
        TIME_COL: [pd.Timestamp.now(tz="UTC")],
        "temperature": [28.5],
        "humidity": [65],
        "aqi": [3],
        "aqi_aqicn": [85],
    })

    print("saved to:", save_features(test))
    print(load_features().tail())
