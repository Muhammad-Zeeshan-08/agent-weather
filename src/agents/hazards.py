"""
src/agents/hazards.py
---------------------
The fixed rules of the Alert Agent: from which value on is a forecast dangerous?

Plain thresholds, no machine learning and no LLM. A warning must be predictable and easy to explain.

Where the limits come from:
    AQI          US EPA categories (101 = unhealthy for sensitive groups, 151, 201, 301)
    UV           WHO UV index (6 = high, 8 = very high, 11 = extreme)
    wind         Beaufort scale in m/s (10.8 = strong breeze, 17.2 = gale, 24.5 = storm)
    rain         mm in one hour (2.5 = moderate, 7.6 = heavy, 50 = violent)
    temperature  own choice for Pakistan (40 C is the usual heatwave limit in the plains)
    humidity     own choice (95 % = fog and damp likely, 20 % = very dry air)
Rain probability and wind direction are not dangerous by themselves, so they have no rule. They are used in the texts.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

SEVERITY = {1: "advisory", 2: "warning", 3: "severe", 4: "extreme"}

WHOLE_NUMBERS = ("aqi_us", "uv_index")      # these two scales only have whole numbers


@dataclass(frozen=True)
class Rule:
    hazard: str
    metric: str
    unit: str
    limits: tuple[float, ...]     # limit of level 1, level 2, ...
    above: bool = True            # True: dangerous when high. False: dangerous when low
    factor: float = 1             # from the stored unit to the unit people know (m/s -> km/h). The limits are not changed


RULES = (
    Rule("unhealthy air", "aqi_us", "AQI", (101, 151, 201, 301)),
    Rule("heat", "temperature_c", "°C", (35, 40, 45)),
    Rule("cold", "temperature_c", "°C", (10, 4, 0), above=False),
    Rule("strong sun", "uv_index", "UV", (6, 8, 11)),
    Rule("strong wind", "wind_speed_ms", "km/h", (10.8, 17.2, 24.5), factor=3.6),
    Rule("heavy rain", "precip_mm", "mm/h", (2.5, 7.6, 50)),
    Rule("very humid air", "humidity_pct", "%", (95,)),
    Rule("very dry air", "humidity_pct", "%", (20, 10), above=False),
)

# The template texts. They are used when the LLM fails, and as the facts it may use.
ADVICE = {
    "unhealthy air": {
        "public": "Limit long outdoor activity and keep windows closed.",
        "sensitive": "Children, older people and people with asthma or heart disease should stay indoors and keep medicine close.",
        "outdoor": "Wear a well-fitting N95 mask and take breaks indoors."},
    "heat": {
        "public": "Drink water often and avoid the midday sun.",
        "sensitive": "Older people, small children and pregnant women should stay in a cool room.",
        "outdoor": "Move heavy work to the early morning and rest in the shade every hour."},
    "cold": {
        "public": "Dress in warm layers, above all at night and in the early morning.",
        "sensitive": "Keep babies, older people and people with lung disease warm. Never burn coal in a closed room.",
        "outdoor": "Wear gloves and a warm cap, and plan breaks in a warm place."},
    "strong sun": {
        "public": "Use sunscreen, a hat and sunglasses around midday.",
        "sensitive": "Children and people with sensitive skin should stay out of the midday sun.",
        "outdoor": "Cover arms and neck, and work in the shade when possible."},
    "strong wind": {
        "public": "Secure loose things on roofs and balconies and keep away from old trees and billboards.",
        "sensitive": "Older people should avoid walking outside, and people with asthma should watch out for dust.",
        "outdoor": "Stop work on ladders, scaffolding and cranes, and stay out of small boats."},
    "heavy rain": {
        "public": "Avoid flooded streets and keep away from electric poles.",
        "sensitive": "Older people and people with limited mobility should postpone trips.",
        "outdoor": "Stop electrical work outside and stay out of trenches and underpasses."},
    "very humid air": {
        "public": "Fog is possible. Drive slowly with low beam lights.",
        "sensitive": "People with asthma or joint pain should stay in a dry room.",
        "outdoor": "Watch out for slippery surfaces and poor visibility."},
    "very dry air": {
        "public": "Drink enough water and be careful with open fire.",
        "sensitive": "People with asthma or dry eyes and skin should use moisturiser and keep medicine close.",
        "outdoor": "Drink water regularly and protect yourself from dust."},
}


def level_of(rule: Rule, value: float) -> int:
    """0 = no danger, 1 = first limit reached, 2 = second limit ..."""
    if pd.isna(value):
        return 0
    if rule.metric in WHOLE_NUMBERS:
        value = round(value)
    return sum(value >= limit if rule.above else value <= limit for limit in rule.limits)


def find_hazards(forecasts: pd.DataFrame) -> list[dict]:
    """At most one hazard per city and rule, for the worst hour of the next 24. The most dangerous comes first."""
    found = []
    for (city, metric), g in forecasts.groupby(["city", "metric"]):
        for rule in (r for r in RULES if r.metric == metric):
            levels = g["forecast"].map(lambda v: level_of(rule, v))
            if levels.max() == 0:
                continue
            worst = g.loc[g["forecast"].idxmax() if rule.above else g["forecast"].idxmin()]
            hours = g.loc[levels > 0, "target_time"]
            value = round(float(worst["forecast"]) * rule.factor, 0 if metric in WHOLE_NUMBERS or rule.factor != 1 else 1)
            found.append({"city": city, "metric": metric, "hazard": rule.hazard, "level": int(levels.max()),
                          "severity": SEVERITY[int(levels.max())], "value": value,
                          "unit": rule.unit, "starts": hours.min(), "ends": hours.max(),
                          "peak_time": worst["target_time"]})
    return sorted(found, key=lambda h: (-h["level"], h["city"], h["hazard"]))
