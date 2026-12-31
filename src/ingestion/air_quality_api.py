import logging
import math
import os
import pandas as pd

from src.utils.cities import get_city
from src.utils.config import TIME_COL, require_env
from src.utils.http import get_json
from src.utils.time_utils import drop_future, to_utc_hour

log = logging.getLogger(__name__)

OW_AIR_URL = "https://api.openweathermap.org/data/2.5/air_pollution"
OW_AIR_HISTORY_URL = ("https://api.openweathermap.org/data/2.5/air_pollution/history")
AQICN_FEED_URL = "https://api.waqi.info/feed/geo:{lat};{lon}/"
AQICN_SEARCH_URL = "https://api.waqi.info/search/"
OM_AIR_URL = ("https://air-quality-api.open-meteo.com/v1/air-quality")

OM_AIR_HOURLY = {
    "us_aqi": "us_aqi_om",
    "pm2_5": "pm25_om",
    "pm10": "pm10_om",
    "nitrogen_dioxide": "no2_om",
    "ozone": "o3_om",
    "sulphur_dioxide": "so2_om",
    "carbon_monoxide": "co_om",
}

AQICN_COLUMNS = [
    "city",
    TIME_COL,
    "aqi_aqicn",
    "pm25_aqicn",
    "pm10_aqicn",
    "no2_aqicn",
    "o3_aqicn",
    "so2_aqicn",
    "co_aqicn",
    "station_aqicn",
]

def _to_float(val) -> float:
    """Safe scalar conversion to float (avoids Pylance pd.to_numeric overload warnings)."""
    if val is None or isinstance(val, bool):
        return float("nan")
    try:
        return float(val)
    except (TypeError, ValueError):
        return float("nan")

# ------------------------------------------------------------------ OpenWeather Air
def parse_openweather_air(data: dict, city: str = "karachi") -> pd.DataFrame:
    city_key = city.strip().lower()
    rows = []
    for item in data.get("list", []):
        c = item["components"]
        rows.append({
            "city": city_key,
            TIME_COL: item["dt"],
            "aqi_ow": item["main"]["aqi"],
            "pm25_ow": c.get("pm2_5"),
            "pm10_ow": c.get("pm10"),
            "no2_ow": c.get("no2"),
            "o3_ow": c.get("o3"),
            "so2_ow": c.get("so2"),
            "co_ow": c.get("co"),
        })
    cols = ["city", TIME_COL, "aqi_ow", "pm25_ow", "pm10_ow", "no2_ow", "o3_ow", "so2_ow", "co_ow"]
    df = pd.DataFrame(rows, columns=cols)
    if not df.empty:
        df[TIME_COL] = to_utc_hour(df[TIME_COL], unit="s").array
    return df

def fetch_openweather_air_current(city: str = "karachi") -> pd.DataFrame:
    location = get_city(city)
    params = {
        "lat": location.latitude,
        "lon": location.longitude,
        "appid": require_env("OPENWEATHER_API_KEY"),
    }
    return parse_openweather_air(get_json(OW_AIR_URL, params), city=location.key)

def fetch_openweather_air_history(
    start: pd.Timestamp,
    end: pd.Timestamp,
    city: str = "karachi",
    chunk_days: int = 7,
    **request,
) -> pd.DataFrame:
    if chunk_days <= 0:
        raise ValueError("chunk_days must be greater than 0")

    location = get_city(city)
    key = require_env("OPENWEATHER_API_KEY")
    parts, t = [], start
    while t < end:
        t_next = min(t + pd.Timedelta(days=chunk_days), end)
        params = {
            "lat": location.latitude,
            "lon": location.longitude,
            "appid": key,
            "start": int(t.timestamp()),
            "end": int(t_next.timestamp()),
        }
        parts.append(parse_openweather_air(get_json(OW_AIR_HISTORY_URL, params, **request), city=location.key))
        t = t_next
    df = pd.concat(parts, ignore_index=True) if parts else parse_openweather_air({}, city=location.key)
    return df.drop_duplicates(subset=["city", TIME_COL]).reset_index(drop=True)

# ------------------------------------------------------------------ AQICN (Optional / Soft-Fail)
def empty_aqicn_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=AQICN_COLUMNS)

def _km_between(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (
        math.sin((p2 - p1) / 2) ** 2
        + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    )
    return 6371 * 2 * math.asin(math.sqrt(a))

def parse_aqicn(
    payload: dict,
    city: str = "karachi",
    now: pd.Timestamp | None = None,
) -> pd.DataFrame:
    location = get_city(city)

    if payload.get("status") != "ok":
        raise ValueError(f"AQICN returned status={payload.get('status')!r}")

    data = payload.get("data")
    if not isinstance(data, dict):
        raise ValueError("AQICN response has no valid data object")

    city_data = data.get("city") or {}
    geo = city_data.get("geo")
    if not geo or len(geo) < 2:
        raise ValueError("AQICN station coordinates are missing")

    station_lat, station_lon = float(geo[0]), float(geo[1])
    distance = _km_between(
        location.latitude,
        location.longitude,
        station_lat,
        station_lon,
    )
    if distance > location.aqicn_max_distance_km:
        raise ValueError(
            f"AQICN station is {distance:.1f} km from {location.name}; "
            f"maximum allowed is {location.aqicn_max_distance_km:.1f} km"
        )

    time_data = data.get("time") or {}
    if time_data.get("iso"):
        observed_at = pd.Timestamp(time_data["iso"])
        if observed_at.tzinfo is None:
            raise ValueError("AQICN ISO timestamp has no UTC offset")
        observed_at = observed_at.tz_convert("UTC")
    else:
        # time["v"] is the station's LOCAL time written as if it were UTC, so it is NOT safe.
        raise ValueError("AQICN response has no ISO timestamp with a UTC offset")

    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    now = now.tz_convert("UTC")

    age = now - observed_at
    if age < pd.Timedelta(minutes=-5):
        raise ValueError("AQICN observation timestamp is in the future")

    max_age_hours = float(os.getenv("AQICN_MAX_AGE_HOURS", "6"))
    max_age = pd.Timedelta(hours=max_age_hours)
    if age > max_age:
        raise ValueError(
            f"AQICN station data is stale: age={age}, maximum allowed={max_age}"
        )

    iaqi = data.get("iaqi") or {}

    def pollutant(name: str) -> float:
        return _to_float((iaqi.get(name) or {}).get("v"))

    row = {
        "city": location.key,
        TIME_COL: observed_at.floor("h"),
        "aqi_aqicn": _to_float(data.get("aqi")),
        "pm25_aqicn": pollutant("pm25"),
        "pm10_aqicn": pollutant("pm10"),
        "no2_aqicn": pollutant("no2"),
        "o3_aqicn": pollutant("o3"),
        "so2_aqicn": pollutant("so2"),
        "co_aqicn": pollutant("co"),
        "station_aqicn": city_data.get("name"),
    }
    return pd.DataFrame([row], columns=AQICN_COLUMNS)

def fetch_aqicn_current(city: str = "karachi") -> pd.DataFrame:
    location = get_city(city)
    try:
        token = require_env("AQICN_API_TOKEN")
        url = AQICN_FEED_URL.format(lat=location.latitude, lon=location.longitude)
        payload = get_json(url, {"token": token})
        return parse_aqicn(payload, city=location.key)
    except Exception as exc:
        log.warning(
            "AQICN skipped for %s: %s: %s",
            location.name,
            type(exc).__name__,
            exc,
        )
        return empty_aqicn_frame()

def search_aqicn_stations(keyword: str = "karachi") -> pd.DataFrame:
    payload = get_json(
        AQICN_SEARCH_URL,
        {"keyword": keyword, "token": require_env("AQICN_API_TOKEN")},
    )
    rows = [
        {
            "uid": item.get("uid"),
            "name": item.get("station", {}).get("name"),
            "geo": item.get("station", {}).get("geo"),
            "aqi": item.get("aqi"),
        }
        for item in payload.get("data", [])
    ]
    return pd.DataFrame(rows, columns=["uid", "name", "geo", "aqi"])

# ------------------------------------------------------------------ Open-Meteo Air
def parse_openmeteo_air(data: dict, city: str = "karachi") -> pd.DataFrame:
    df = pd.DataFrame(data["hourly"])
    df[TIME_COL] = to_utc_hour(df.pop("time")).array
    df = df.rename(columns=OM_AIR_HOURLY)[[TIME_COL, *OM_AIR_HOURLY.values()]]
    df.insert(0, "city", city.strip().lower())
    return df

def fetch_openmeteo_air(past_days: int = 7, city: str = "karachi", **request) -> pd.DataFrame:
    location = get_city(city)
    params = {
        "latitude": location.latitude,
        "longitude": location.longitude,
        "hourly": ",".join(OM_AIR_HOURLY),
        "past_days": min(past_days, 92),
        "forecast_days": 1,
        "timezone": "UTC",
    }
    df = parse_openmeteo_air(get_json(OM_AIR_URL, params, **request), city=location.key)
    return drop_future(df, TIME_COL)