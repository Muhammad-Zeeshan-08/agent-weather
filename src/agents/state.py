"""
src/agents/state.py
-------------------
The shared state: one dictionary that travels through the LangGraph graph. Each agent reads what it needs
and returns only the keys it changed. `memory` is the part that survives until the next run.
"""
from __future__ import annotations

import operator
from typing import Annotated, TypedDict

import pandas as pd


class AgentState(TypedDict, total=False):
    run_id: str
    now: pd.Timestamp
    force_report: bool                          # write a report even if it is not due
    memory: dict                                # saved in the Forecast Ledger, see monitoring/ledger.py
    memory_ok: bool                             # False: the last state could not be read
    table: pd.DataFrame                         # recent feature rows
    ledger: pd.DataFrame                        # all forecasts so far, including the new ones
    forecasts: pd.DataFrame                     # forecasts for the next 24 hours -> Alert, Weather Report
    models: dict[str, dict]                     # metric -> info of the registered model -> Drift
    alerts: list[dict]                          # all alerts that are valid now
    new_alerts: list[dict]                      # only those that were not active before
    report: str | None
    drift: list[dict]
    errors: Annotated[list[str], operator.add]  # every agent adds to this list, nobody overwrites it


def local_time(moment, city_timezone: str = "Asia/Karachi") -> pd.Timestamp:
    return pd.Timestamp(moment).tz_convert(city_timezone)


def clock(moment, city_timezone: str = "Asia/Karachi") -> str:
    """A time for people, for example '3 PM Thursday'."""
    t = local_time(moment, city_timezone)
    return f"{t.hour % 12 or 12} {'AM' if t.hour < 12 else 'PM'} {t.day_name()}"
