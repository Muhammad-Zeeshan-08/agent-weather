"""
src/agents/weather_report_agent.py
----------------------------------
Weather Report Agent: one short news-style report from the forecasts and the alerts.

It runs only once per day and after a new alert (report_reason decides, graph.py asks it). Same safety nets as
the alerts: second model, check of the answer, template text.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.agents.llm import LanguageModel, check_numbers
from src.agents.state import AgentState, clock, local_time
from src.storage.schemas import REPORTS_LOG
from src.storage.store import append_log
from src.utils.cities import get_city

log = logging.getLogger(__name__)

DAILY_HOUR = 6                      # the daily report is due from 6 AM in Pakistan
WORDS = (60, 260)
COMPASS = ("north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west")


def report_reason(state: AgentState) -> str | None:
    """Why a report has to be written now, or None."""
    if state.get("new_alerts"):
        return "new alert"
    if state.get("force_report"):
        return "manual"
    last, now = state["memory"]["last_report_at"], local_time(state["now"])
    # "not written today yet", instead of "it is 6 AM now": GitHub often starts the jobs hours late
    if now.hour >= DAILY_HOUR and (last is None or local_time(last).date() < now.date()):
        return "daily"
    return None


def aqi_word(value: float) -> str:
    for limit, word in ((50, "good"), (100, "moderate"), (150, "unhealthy for sensitive groups"),
                        (200, "unhealthy"), (300, "very unhealthy")):
        if value <= limit:
            return word
    return "hazardous"


def city_facts(forecasts: pd.DataFrame, city_key: str) -> dict:
    """The next 24 hours of one city as a few rounded numbers."""
    city = get_city(city_key)
    g = forecasts[forecasts["city"] == city_key]
    series = {m: x.set_index("target_time")["forecast"].sort_index() for m, x in g.groupby("metric")}
    facts = {"city": city.name}
    if "temperature_c" in series:
        t = series["temperature_c"]
        facts.update(low=round(t.min()), low_time=clock(t.idxmin(), city.timezone),
                     high=round(t.max()), high_time=clock(t.idxmax(), city.timezone))
    if "aqi_us" in series:
        a = series["aqi_us"]
        facts.update(aqi=round(a.max()), aqi_time=clock(a.idxmax(), city.timezone), aqi_word=aqi_word(round(a.max())))
    if "rain_probability" in series:
        facts["rain_chance"] = round(series["rain_probability"].max() * 100)
    if "precip_mm" in series:
        facts["rain_mm"] = round(series["precip_mm"].max(), 1)
    if "humidity_pct" in series:
        facts.update(humidity_low=round(series["humidity_pct"].min()), humidity_high=round(series["humidity_pct"].max()))
    if "uv_index" in series:
        facts["uv"] = round(series["uv_index"].max())
    if "wind_speed_ms" in series:
        facts["wind_kmh"] = round(series["wind_speed_ms"].max() * 3.6)
    if "wind_dir_deg" in series:
        rad = np.deg2rad(series["wind_dir_deg"])      # average as a vector, not as plain degrees
        degrees = np.rad2deg(np.arctan2(np.sin(rad).mean(), np.cos(rad).mean())) % 360
        facts["wind_from"] = COMPASS[int((degrees + 22.5) // 45) % 8]
    return facts


def facts_text(f: dict) -> str:
    """The facts of one city in plain sentences: the input of the LLM and at the same time the template report."""
    s = []
    if "high" in f:
        s.append(f"In {f['city']}, temperatures range from {f['low']}°C (around {f['low_time']}) to {f['high']}°C "
                 f"(around {f['high_time']}).")
    if "aqi" in f:
        s.append(f"The air quality index in {f['city']} reaches {f['aqi']}, which is {f['aqi_word']}, around {f['aqi_time']}.")
    if "rain_chance" in f:
        amount = f", with up to {f['rain_mm']:g} mm in one hour" if f.get("rain_mm", 0) >= 0.1 else ""
        s.append(f"The highest chance of rain in any hour is {f['rain_chance']}%{amount}.")
    if "humidity_high" in f:
        s.append(f"Humidity stays between {f['humidity_low']}% and {f['humidity_high']}%.")
    if "wind_kmh" in f:
        s.append(f"Wind blows from the {f.get('wind_from', 'changing directions')} with up to {f['wind_kmh']} km/h.")
    if "uv" in f:
        s.append(f"The UV index peaks at {f['uv']}.")
    return " ".join(s)


def template_report(cities: list[dict], alerts: list[dict], date: str) -> str:
    head = f"Weather report for {date}: the next 24 hours in {' and '.join(f['city'] for f in cities)}"
    parts = [head] + [facts_text(f) for f in cities]
    if alerts:
        parts.append("Active alerts: " + "; ".join(
            f"{a['severity']} for {a['hazard']} in {get_city(a['city']).name}" for a in alerts) + ".")
    else:
        parts.append("There are no hazard alerts for the next 24 hours.")
    return "\n\n".join(parts)


def make_weather_report_agent(llm: LanguageModel):
    def weather_report_agent(state: AgentState) -> dict:
        now, memory = state["now"], dict(state["memory"])
        date = local_time(now).strftime("%d %B %Y").lstrip("0")
        cities = [city_facts(state["forecasts"], c) for c in sorted(state["forecasts"]["city"].unique())]
        facts = template_report(cities, state.get("alerts", []), date)
        prompt = ("You are the weather editor of a newspaper in Pakistan. Write one short news-style report "
                  "from ONLY these facts:\n"
                  f"{facts}\n\n"
                  "Rules: first line = a headline without markdown. Then 2 or 3 paragraphs, 100 to 180 words in total, plain "
                  "English. Start with what matters most to people. Mention every city and every active alert. Do not "
                  "add numbers, places or events that are not in the facts, and do not guess the reasons. Write all "
                  "numbers as digits, for example 88. We do not know the clouds, so do not write about clear, sunny or cloudy skies.")

        def check(text: str) -> str:
            words = len(text.split())
            if not WORDS[0] <= words <= WORDS[1]:
                raise ValueError(f"the report has {words} words")
            missing = [f["city"] for f in cities if f["city"].lower() not in text.lower()]
            if missing:
                raise ValueError(f"the report does not mention {', '.join(missing)}")
            check_numbers(text, facts)
            return text

        text = llm.ask("weather_report", prompt, check)
        author = "llm" if text else "template"
        report = text or facts
        reason = report_reason(state) or "manual"
        append_log([{"run_id": state["run_id"], "written_at": now, "reason": reason, "report": report,
                     "written_by": author}], REPORTS_LOG)
        log.info("Weather Report Agent: report written by %s (%s)", author, reason)
        memory["last_report_at"] = str(now)
        return {"report": report, "memory": memory}
    return weather_report_agent
