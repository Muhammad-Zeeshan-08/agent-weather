"""
src/forecasting/near_term.py
----------------------------
Correct the next hours with what was measured just now.

Every forecast is made 24 hours ahead. So the forecast for 2 PM today was made from the data of 2 PM yesterday and
does not know what happened since then. On 31 December Karachi had an AQI of 88 at 1 PM, but the forecast for 2 PM
said 68. The model was not broken, it only had old news.

    gap        = last measured value - what the model had said for that hour
    corrected  = forecast + gap * (1 - hours ahead / FADE_HOURS)     (nothing left after FADE_HOURS)

The gap counts almost fully for the next hour and then fades out. The forecast for 24 hours ahead gets no
correction: it was made from the newest measurement, so it knows the news already.

FADE_HOURS were chosen on two test weeks and checked on the two weeks after them (scripts/evaluate_agents.py).
Rain, UV and wind direction are not corrected: there the gap of now says nothing useful about the next hours.
The Forecast Ledger keeps the uncorrected forecasts, so model drift still judges the model itself.
"""
from __future__ import annotations

import pandas as pd

from src.utils.config import TIME_COL

FADE_HOURS = {"aqi_us": 24, "humidity_pct": 16, "temperature_c": 12, "wind_speed_ms": 12}
LIMITS = {"aqi_us": (0, 500), "humidity_pct": (0, 100), "wind_speed_ms": (0, None)}


def find_gaps(table: pd.DataFrame, forecasts: pd.DataFrame) -> list[dict]:
    """The newest gap per city and metric. `forecasts` needs city, metric, target_time and forecast;
    if an hour is in there twice, the first row counts."""
    gaps = []
    for city, g in table.groupby("city"):
        last = g.sort_values(TIME_COL).iloc[-1]
        said = forecasts[(forecasts["city"] == city) & (forecasts["target_time"] == last[TIME_COL])]
        said = said.drop_duplicates("metric").set_index("metric")["forecast"]
        for metric in FADE_HOURS:
            gap = last[metric] - said.get(metric, float("nan"))
            if pd.notna(gap):
                gaps.append({"city": city, "metric": metric, "hour": str(last[TIME_COL]), "gap": round(float(gap), 3)})
    return gaps


def fade(hours_ahead: pd.Series, metric: str) -> pd.Series:
    """Which share of the gap is left after so many hours?"""
    return (1 - hours_ahead / FADE_HOURS[metric]).clip(0, 1)


def correct(forecasts: pd.DataFrame, gaps: list[dict]) -> pd.DataFrame:
    """The same rows with a corrected `forecast` column. Without a gap nothing changes."""
    result = forecasts.copy()
    for g in gaps:
        here = (result["city"] == g["city"]) & (result["metric"] == g["metric"])
        hours = (result.loc[here, "target_time"] - pd.Timestamp(g["hour"])).dt.total_seconds() / 3600
        value = result.loc[here, "forecast"] + g["gap"] * fade(hours, g["metric"])
        result.loc[here, "forecast"] = value.clip(*LIMITS.get(g["metric"], (None, None)))
    return result
