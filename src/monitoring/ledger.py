"""
src/monitoring/ledger.py
------------------------
The memory of the agents between two runs.

Every GitHub Actions run starts on an empty machine. So the shared state is written to the Forecast Ledger
at the end of a run and read again at the start of the next one. The ledger has two tables:

    agentweather_forecast_ledger   every forecast (time, metric, value, which model made it)
    agentweather_ledger_state      what the agents must remember, as one JSON text per run:
        sent_alerts     when each alert was announced, so the same alert is not sent every hour
        active_alerts   the alerts that are valid now, with their texts
        gaps            newest measurement minus forecast, to correct the next hours (near_term.py)
        last_report_at  when the last weather report was written
        last_retrain_at when the Drift Agent last started a training run
"""
from __future__ import annotations

import json
import logging

import pandas as pd

from src.storage.schemas import LEDGER_STATE
from src.storage.store import append_log, load_log

log = logging.getLogger(__name__)

EMPTY_MEMORY = {"sent_alerts": {}, "active_alerts": [], "gaps": [], "last_report_at": None, "last_retrain_at": None}


def load_memory() -> tuple[dict, bool]:
    """(memory of the last run, is it reliable). Not reliable = the store did not answer."""
    try:
        rows = load_log(LEDGER_STATE)
    except Exception as exc:
        log.warning("Could not read the saved state (%s: %s). Starting without memory.", type(exc).__name__, exc)
        return dict(EMPTY_MEMORY), False
    if rows.empty:
        return dict(EMPTY_MEMORY), True
    return {**EMPTY_MEMORY, **json.loads(rows["state_json"].iloc[-1])}, True


def save_memory(run_id: str, now: pd.Timestamp, memory: dict, errors: list[str]) -> None:
    append_log([{"run_id": run_id, "saved_at": now, "errors": "; ".join(errors),
                 "state_json": json.dumps(memory, default=str)}], LEDGER_STATE, wait=True)    # without it the next run forgets
