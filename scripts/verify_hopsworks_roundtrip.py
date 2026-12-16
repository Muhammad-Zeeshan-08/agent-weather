"""
Real Hopsworks proof: insert -> WAIT for the write job -> read back -> compare, then insert a
changed row for the same key and check it is UPDATED, not duplicated (primary-key upsert).

Run it where Hopsworks imports work (GitHub Actions / Codespaces / WSL):
    python -m scripts.verify_hopsworks_roundtrip
Needs HOPSWORKS_API_KEY (and optionally HOPSWORKS_PROJECT_NAME). Uses a separate test feature
group, so your real data is never touched. Exit code 0 = PASS, 1 = FAIL.
"""
import os
import sys

import pandas as pd
from dotenv import load_dotenv

load_dotenv()

# FG_NAME = "agentweather_roundtrip_test" # B.c it was already created as DELTA. We must not reuse it
FG_NAME = "agentweather_roundtrip_hudi"
KEYS = ["city", "timestamp_utc"]
HOURS = pd.date_range("2026-01-01 00:00", periods=3, freq="h", tz="UTC")


def make_frame(temp_offset: float) -> pd.DataFrame:
    return pd.DataFrame({
        "city": "roundtrip_test",
        "timestamp_utc": HOURS,
        "temperature_c": [20.0 + temp_offset, 21.0 + temp_offset, 22.0 + temp_offset],
    })


def read_back(fg) -> pd.DataFrame:
    df = fg.read()
    df = df[df["city"] == "roundtrip_test"].copy()
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    return df.sort_values(KEYS).reset_index(drop=True)


def main() -> int:
    import hopsworks

    key = os.getenv("HOPSWORKS_API_KEY")
    if not key:
        print("FAIL: HOPSWORKS_API_KEY is not set")
        return 1

    project = hopsworks.login(api_key_value=key, project=os.getenv("HOPSWORKS_PROJECT_NAME") or None)
    fs = project.get_feature_store()
    # fg = fs.get_or_create_feature_group(
    #     name=FG_NAME, version=1, primary_key=KEYS, event_time="timestamp_utc",
    #     description="Round-trip test for AgentWeather storage", online_enabled=False,
    # )
    fg = fs.get_or_create_feature_group(
        name=FG_NAME,
        version=1,
        primary_key=KEYS,
        event_time="timestamp_utc",
        description="Hudi streaming round-trip test for AgentWeather storage",
        online_enabled=False,
        time_travel_format="HUDI",
        stream=True,
    )
    

    fg.insert(make_frame(0.0), write_options={"wait_for_job": True})
    first = read_back(fg)
    ok_insert = len(first) == 3 and list(first["temperature_c"]) == [20.0, 21.0, 22.0]
    print(f"Insert + read back: rows={len(first)} -> {'OK' if ok_insert else 'MISMATCH'}")

    fg.insert(make_frame(5.0), write_options={"wait_for_job": True})
    second = read_back(fg)
    ok_upsert = len(second) == 3 and list(second["temperature_c"]) == [25.0, 26.0, 27.0]
    print(f"Upsert (same keys, new values): rows={len(second)} -> {'OK' if ok_upsert else 'MISMATCH'}")

    if ok_insert and ok_upsert:
        print("PASS: Hopsworks round trip works.")
        return 0
    print("FAIL: see the lines above.")
    return 1


if __name__ == "__main__":
    sys.exit(main())