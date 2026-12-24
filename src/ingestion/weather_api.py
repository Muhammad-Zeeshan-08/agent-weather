"""
src/ingestion/weather_api.py
----------------------------
Weather fetchers. Each source has TWO functions:
    parse_xxx(json, city) -> pure function, turns the API's JSON into a DataFrame (easy to test offline)
    fetch_xxx(..., city)  -> calls the API, then parse_xxx

Column suffix tells the source:  _ow = OpenWeather,  _om = Open-Meteo.
Units: temperature degC, humidity %, precipitation mm, wind speed m/s, wind direction degrees.
"""
import pandas as pd

from src.utils.cities import get_city
from src.utils.config import TIME_COL, require_env
from src.utils.http import get_json
from src.utils.time_utils import drop_future, to_utc_hour

OPENWEATHER_URL = "https://api.openweathermap.org/data/2.5/weather"
OPENMETEO_URL = "https://api.open-meteo.com/v1/forecast"

OM_HOURLY = {  # Open-Meteo name -> our column name
    "temperature_2m": "temp_om",
    "relative_humidity_2m": "humidity_om",
    "precipitation": "precip_om",
    "precipitation_probability": "precip_prob_om",
    "uv_index": "uv_om",
    "wind_speed_10m": "wind_speed_om",
    "wind_direction_10m": "wind_dir_om",
}


# ------------------------------------------------------------------ OpenWeather (current)
def parse_openweather_current(data: dict, city: str = "karachi") -> pd.DataFrame:
    """One row. OpenWeather leaves out the "rain" key when it is dry, so missing rain = 0.0 mm."""
    return pd.DataFrame([{
        "city": city.strip().lower(),
        TIME_COL: to_utc_hour([data["dt"]], unit="s").iloc[0],
        "temp_ow": data["main"]["temp"],
        "humidity_ow": data["main"]["humidity"],
        "pressure_ow": data["main"].get("pressure"),
        "wind_speed_ow": data.get("wind", {}).get("speed"),
        "wind_dir_ow": data.get("wind", {}).get("deg"),
        "precip_ow": data.get("rain", {}).get("1h", 0.0),
        "clouds_ow": data.get("clouds", {}).get("all"),
    }])


def fetch_openweather_current(city: str = "karachi") -> pd.DataFrame:
    location = get_city(city)
    params = {
        "lat": location.latitude,
        "lon": location.longitude,
        "units": "metric",
        "appid": require_env("OPENWEATHER_API_KEY"),
    }
    return parse_openweather_current(get_json(OPENWEATHER_URL, params), city=location.key)


# ------------------------------------------------------------------ Open-Meteo (recent history)
def parse_openmeteo_weather(data: dict, city: str = "karachi") -> pd.DataFrame:
    """Open-Meteo sends columns as parallel lists, so DataFrame(data["hourly"]) works directly."""
    df = pd.DataFrame(data["hourly"])
    df[TIME_COL] = to_utc_hour(df.pop("time")).array
    df = df.rename(columns=OM_HOURLY)[[TIME_COL, *OM_HOURLY.values()]]
    df.insert(0, "city", city.strip().lower())
    return df


def fetch_openmeteo_weather(past_days: int = 7, city: str = "karachi", **request) -> pd.DataFrame:
    """Past `past_days` days (max 92) up to the current hour. Values are model-based
    (weather analysis), not readings of a physical station: mention this in your report."""
    location = get_city(city)
    params = {
        "latitude": location.latitude,
        "longitude": location.longitude,
        "hourly": ",".join(OM_HOURLY),      # comma-separated string, as the docs show
        "past_days": min(past_days, 92),
        "forecast_days": 1,
        "timezone": "UTC",                  # so every time we get is already UTC
        "wind_speed_unit": "ms",            # default is km/h; OpenWeather is m/s, so match it
    }
    df = parse_openmeteo_weather(get_json(OPENMETEO_URL, params, **request), city=location.key)
    return drop_future(df, TIME_COL)


if __name__ == "__main__":
    print(fetch_openweather_current("karachi").T, "\n")
    print(fetch_openmeteo_weather(1, "karachi").tail(3).T)