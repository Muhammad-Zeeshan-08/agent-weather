# this file directly use: hopsworks.login() & Feature Group
import os
import sys
import time

import pandas as pd
from dotenv import load_dotenv

load_dotenv()

FG_NAME = "agentweather_roundtrip_hudi"
KEYS = ["city", "timestamp_utc"]
HOURS = pd.date_range("2026-01-01 00:00", periods=3, freq="h", tz="UTC")


def make_frame(temp_offset: float) -> pd.DataFrame:
    return pd.DataFrame({
        "city": "roundtrip_test",
        "timestamp_utc": HOURS,
        "temperature_c": [20.0 + temp_offset, 21.0 + temp_offset, 22.0 + temp_offset],
    })


def read_back(fg, expected_first_temp: float, retries: int = 8, delay: int = 15) -> pd.DataFrame:
    for attempt in range(1, retries + 1):
        try:
            df = fg.read()
            df = df[df["city"] == "roundtrip_test"].copy()
            if len(df) == 3:
                df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
                df = df.sort_values(KEYS).reset_index(drop=True)
                if df["temperature_c"].iloc[0] == expected_first_temp:
                    return df
        except Exception:
            pass
        print(f"Waiting for Hopsworks offline materialization (attempt {attempt}/{retries})...")
        time.sleep(delay)
    return pd.DataFrame()

def wait_for_materialization(fg, timeout_sec: int = 150) -> None:
    job = fg.materialization_job
    if not job:
        return
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        state = str(job.get_state()).upper()
        if state in {"FINISHED", "SUCCEEDED", "FAILED", "KILLED"}:
            return
        time.sleep(10)

def main() -> int:
    import hopsworks

    key = os.getenv("HOPSWORKS_API_KEY")
    if not key:
        print("FAIL: HOPSWORKS_API_KEY is not set")
        return 1

    project = hopsworks.login(api_key_value=key, project=os.getenv("HOPSWORKS_PROJECT_NAME") or None)
    fs = project.get_feature_store()
    fg = fs.get_or_create_feature_group(
        name=FG_NAME,
        version=1,
        primary_key=KEYS,
        event_time="timestamp_utc",
        description="Hudi round-trip test for AgentWeather storage",
        online_enabled=False,
        time_travel_format="HUDI",
        stream=False,
    )

    fg.insert(make_frame(0.0), write_options={"wait_for_job": False})
    first = read_back(fg, expected_first_temp=20.0)
    ok_insert = len(first) == 3 and list(first["temperature_c"]) == [20.0, 21.0, 22.0]
    print(f"Insert + read back: rows={len(first)} -> {'OK' if ok_insert else 'MISMATCH'}")

    wait_for_materialization(fg)  # Wait for job 1 to fully exit before starting job 2

    fg.insert(make_frame(5.0), write_options={"wait_for_job": False})
    second = read_back(fg, expected_first_temp=25.0)
    ok_upsert = len(second) == 3 and list(second["temperature_c"]) == [25.0, 26.0, 27.0]
    print(f"Upsert (same keys, new values): rows={len(second)} -> {'OK' if ok_upsert else 'MISMATCH'}")

    if ok_insert and ok_upsert:
        print("PASS: Hopsworks round trip works.")
        return 0
    print("FAIL: see the lines above.")
    return 1


if __name__ == "__main__":
    sys.exit(main())