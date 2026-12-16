"""
src/utils/config.py
-------------------
Settings used by every module: shared constants, folders, and a safe way to read API keys.
Keys live in the .env file (never in code, never on GitHub).
"""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()  # copies the lines of .env into environment variables

# This file is src/utils/config.py -> parents[2] is the project root
BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = BASE_DIR / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

TIME_COL = "timestamp_utc"  # every DataFrame in this project uses this name for time


def require_env(name: str) -> str:
    """Return an environment variable or stop with a clear message (never print the value)."""
    value = os.getenv(name)
    if not value or not value.strip(): # so that accidental spaces in .env don't break our API calls
        raise RuntimeError(f"{name} is missing. Add it to your .env file.")
    return value
