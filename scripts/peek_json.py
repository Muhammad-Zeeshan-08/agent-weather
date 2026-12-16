"""
Print the raw JSON of an API for a city. The key is never shown.
Run:  python -m scripts.peek_json weather [city]
      python -m scripts.peek_json air [city]
      python -m scripts.peek_json aqicn [city]
      python -m scripts.peek_json search karachi      (list AQICN stations matching a word)
"""
import json
import sys

from src.utils.cities import ACTIVE_CITIES, get_city
from src.utils.config import require_env
from src.utils.http import get_json

if len(sys.argv) < 2:
    raise SystemExit("Use: weather | air | aqicn | search  [city or keyword]")

which = sys.argv[1]
if which == "search":
    if len(sys.argv) < 3:
        raise SystemExit("Use: python -m scripts.peek_json search <keyword>")
    data = get_json("https://api.waqi.info/search/",
                    {"keyword": sys.argv[2], "token": require_env("AQICN_API_TOKEN")})
else:
    city = get_city(sys.argv[2] if len(sys.argv) > 2 else ACTIVE_CITIES[0])
    if which == "weather":
        data = get_json("https://api.openweathermap.org/data/2.5/weather",
                        {"lat": city.latitude, "lon": city.longitude, "units": "metric",
                         "appid": require_env("OPENWEATHER_API_KEY")})
    elif which == "air":
        data = get_json("https://api.openweathermap.org/data/2.5/air_pollution",
                        {"lat": city.latitude, "lon": city.longitude,
                         "appid": require_env("OPENWEATHER_API_KEY")})
    elif which == "aqicn":
        data = get_json(f"https://api.waqi.info/feed/geo:{city.latitude};{city.longitude}/",
                        {"token": require_env("AQICN_API_TOKEN")})
    else:
        raise SystemExit("Use: weather | air | aqicn | search")
print(json.dumps(data, indent=2))
