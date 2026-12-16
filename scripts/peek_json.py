# prints the raw JSON; the key is never shown
import json, sys
from src.utils.config import LATITUDE as LAT, LONGITUDE as LON, require_env
from src.utils.http import get_json

which = sys.argv[1]
if which == "weather":
    data = get_json("https://api.openweathermap.org/data/2.5/weather",
                    {"lat": LAT, "lon": LON, "units": "metric",
                     "appid": require_env("OPENWEATHER_API_KEY")})
elif which == "air":
    data = get_json("https://api.openweathermap.org/data/2.5/air_pollution",
                    {"lat": LAT, "lon": LON, "appid": require_env("OPENWEATHER_API_KEY")})
elif which == "aqicn":
    data = get_json(f"https://api.waqi.info/feed/geo:{LAT};{LON}/",
                    {"token": require_env("AQICN_API_TOKEN")})
print(json.dumps(data, indent=2))