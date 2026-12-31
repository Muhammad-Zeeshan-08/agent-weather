"""
src/agents/alert_agent.py
-------------------------
Alert Agent: fixed rules find the hazards (hazards.py), then a text is written for three groups of people:
the general public, sensitive groups and outdoor workers.

Lahore has bad air almost every winter day. Without a memory it would get the same alert 24 times a day. So an
alert is NEW only if this hazard, at this level or higher, was not announced in the last 24 hours. If the danger
lasts for days, people get one fresh alert per day. If it gets worse, they get a new one at once.
"""
from __future__ import annotations

import json
import logging

import pandas as pd

from src.agents.hazards import ADVICE, find_hazards
from src.agents.llm import LanguageModel, check_numbers
from src.agents.state import AgentState, clock
from src.storage.schemas import ALERTS_LOG
from src.storage.store import append_log
from src.utils.cities import get_city

log = logging.getLogger(__name__)

GROUPS = ("public", "sensitive", "outdoor")
QUIET_HOURS = 24        # do not repeat the same alert within this time
MAX_LENGTH = 400        # characters per message


def describe(hazard: dict) -> str:
    """The facts of a hazard in one sentence. This is also the start of the template text."""
    city = get_city(hazard["city"])
    word = "down to" if hazard["hazard"] in ("cold", "very dry air") else "up to"
    return (f"{hazard['severity'].capitalize()} for {city.name}: {hazard['hazard']}, {word} {hazard['value']:g} "
            f"{hazard['unit']} around {clock(hazard['peak_time'], city.timezone)}.")


def template_texts(hazard: dict) -> dict[str, str]:
    return {group: f"{describe(hazard)} {ADVICE[hazard['hazard']][group]}" for group in GROUPS}


def write_texts(hazard: dict, llm: LanguageModel) -> tuple[dict[str, str], str]:
    """(text per group, who wrote it)"""
    facts = describe(hazard) + " Advice: " + json.dumps(ADVICE[hazard["hazard"]])
    prompt = ("You write short public weather alerts for a city in Pakistan. Use ONLY these facts:\n"
              f"{facts}\n\n"
              "Write one alert for each group: public (everyone), sensitive (children, older people, people who are "
              "ill) and outdoor (outdoor workers). Each alert has 2 short sentences in plain English: what is "
              "coming and when, then what to do. Write numbers as digits. Do not add numbers, places or times that are not in the facts.\n"
              'Answer with JSON only: {"public": "...", "sensitive": "...", "outdoor": "..."}')

    def check(answer: str) -> dict[str, str]:
        texts = json.loads(answer)      # JSONDecodeError is a ValueError
        if not isinstance(texts, dict) or any(not isinstance(texts.get(g), str) or not texts[g].strip() for g in GROUPS):
            raise ValueError("a text for one of the three groups is missing")
        for group in GROUPS:
            if len(texts[group]) > MAX_LENGTH:
                raise ValueError(f"the {group} text is too long")
            check_numbers(texts[group], facts)
        return {g: texts[g].strip() for g in GROUPS}

    texts = llm.ask("alert", prompt, check, as_json=True)
    return (texts, "llm") if texts else (template_texts(hazard), "template")


def is_new(hazard: dict, sent: dict[str, str]) -> bool:
    """`sent` = {"lahore|unhealthy air|2": time of the alert}. A higher level also counts as already told."""
    return not any(f"{hazard['city']}|{hazard['hazard']}|{level}" in sent for level in range(hazard["level"], 5))


def still_fits(old: dict, hazard: dict, now: pd.Timestamp) -> bool:
    """Can the text of the last run stay? Not if its numbers no longer agree with the forecast on the same page."""
    peak = pd.Timestamp(old["peak_time"])
    return (old["level"] == hazard["level"] and peak > now and abs(peak - hazard["peak_time"]) <= pd.Timedelta(hours=3)
            and abs(old["value"] - hazard["value"]) <= 0.05 * abs(old["value"]))


def make_alert_agent(llm: LanguageModel):
    def alert_agent(state: AgentState) -> dict:
        now, memory = state["now"], dict(state["memory"])
        sent = {k: t for k, t in memory["sent_alerts"].items()
                if now - pd.Timestamp(t) < pd.Timedelta(hours=QUIET_HOURS)}
        previous = {(a["city"], a["hazard"]): a for a in memory["active_alerts"]}

        alerts, new_alerts = [], []
        for hazard in find_hazards(state["forecasts"]):
            old = previous.get((hazard["city"], hazard["hazard"]))
            if is_new(hazard, sent):
                texts, author = write_texts(hazard, llm)
                alert = {**hazard, **texts, "written_by": author, "issued_at": now, "run_id": state["run_id"],
                         "alert_id": f"{state['run_id']}-{hazard['city']}-{hazard['hazard'].replace(' ', '-')}"}
                new_alerts.append(alert)
                sent[f"{hazard['city']}|{hazard['hazard']}|{hazard['level']}"] = str(now)
            elif old and still_fits(old, hazard, now):
                alert = {**old, "starts": hazard["starts"], "ends": hazard["ends"]}
            else:       # already announced, but the old text no longer fits: show the current facts, send nothing
                alert = {**hazard, **template_texts(hazard), "written_by": "template",
                         "issued_at": old["issued_at"] if old else now, "run_id": state["run_id"],
                         "alert_id": old["alert_id"] if old else ""}
            alerts.append(alert)

        append_log(new_alerts, ALERTS_LOG)
        log.info("Alert Agent: %d active alerts, %d of them new", len(alerts), len(new_alerts))
        memory.update(sent_alerts=sent, active_alerts=json.loads(json.dumps(alerts, default=str)))
        return {"alerts": alerts, "new_alerts": new_alerts, "memory": memory}
    return alert_agent
