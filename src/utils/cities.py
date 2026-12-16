from dataclasses import dataclass

@dataclass(frozen=True)  # makes instances read-only (immutable) after they are created, means cant modify or delete a field/attribute later
class City:
    key: str
    name: str
    country: str
    latitude: float
    longitude: float
    timezone: str
    aqicn_max_distance_km: float = 50.0

CITIES = {
    "karachi": City(
        key="karachi",
        name="Karachi",
        country="Pakistan",
        latitude=24.8607,
        longitude=67.0011,
        timezone="Asia/Karachi",
    ),
    "lahore": City(
        key="lahore",
        name="Lahore",
        country="Pakistan",
        latitude=31.5204,
        longitude=74.3587,
        timezone="Asia/Karachi",
    ),
    "riyadh": City(
        key="riyadh",
        name="Riyadh",
        country="Saudi Arabia",
        latitude=24.7136,
        longitude=46.6753,
        timezone="Asia/Riyadh",
    ),
    "istanbul": City(
        key="istanbul",
        name="Istanbul",
        country="Türkiye",
        latitude=41.0082,
        longitude=28.9784,
        timezone="Europe/Istanbul",
    ),
}

ACTIVE_CITIES = ("karachi", "lahore")

# ACTIVE_CITIES = ("karachi", "lahore", "riyadh")
# If Lahore is unsuitable, change to:
# ACTIVE_CITIES = ("karachi", "riyadh", "istanbul")

def get_city(city_key: str) -> City:
    key = city_key.strip().lower()

    try:
        return CITIES[key]
    except KeyError:
        available = ", ".join(CITIES)
        raise ValueError(
            f"Unknown city {city_key!r}. Available cities: {available}"
        ) from None
