"""
src/agents/drift_agent.py
-------------------------
Drift Agent: runs the checks of monitoring/drift.py, logs every result, and if something drifted it starts the
training workflow on GitHub and opens an issue for the team.

Drift does not disappear one hour later. Without a pause every hourly run would start another training, so there
is at most one per 12 hours, and none if the daily training has just finished.

The `action` column of the drift log says what really happened:
    none               the score is below the threshold
    training started   GitHub accepted the start of the training workflow
    waiting            drift, but a training ran in the last 12 hours
    start failed       drift, but GitHub refused. The next run tries again
    logged only        drift, but the agents do not run on GitHub
"""
from __future__ import annotations

import logging

import pandas as pd

from src.agents.state import AgentState
from src.monitoring import github_actions
from src.monitoring.drift import data_drift, model_drift
from src.storage.schemas import DRIFT_LOG, TRAINING_LOG
from src.storage.store import append_log, load_log

log = logging.getLogger(__name__)

PAUSE_HOURS = 12


def last_training(memory: dict) -> pd.Timestamp | None:
    """The last training this agent started, or the last finished one. Whatever is newer."""
    times = [pd.Timestamp(memory["last_retrain_at"])] if memory["last_retrain_at"] else []
    finished = load_log(TRAINING_LOG)
    if not finished.empty:
        times.append(finished["trained_at"].max())
    return max(times, default=None)


def react(events: list[dict], state: AgentState, memory: dict) -> str:
    """Decide what to do about drift and do it. Returns the action for the log."""
    now = state["now"]
    if not github_actions.on_github():
        return "logged only"
    if not state.get("memory_ok", True):
        return "waiting"            # we do not know when the last training was, so better start none
    last = last_training(memory)
    if last is not None and now - last < pd.Timedelta(hours=PAUSE_HOURS):
        return "waiting"
    started = github_actions.start_training()
    if started:
        memory["last_retrain_at"] = str(now)
    lines = [f"- {e['drift_type']} drift, {e['metric']} ({e['city']}): score {e['score']:.2f}, "
             f"limit {e['threshold']:.2f}. {e['details']}" for e in events]
    result = "The training workflow was started." if started else "The training workflow could NOT be started."
    github_actions.tell_team("Drift detected", f"Checked at {now:%Y-%m-%d %H:%M} UTC. {result}\n\n" + "\n".join(lines))
    return "training started" if started else "start failed"


def drift_agent(state: AgentState) -> dict:
    now, memory = state["now"], dict(state["memory"])
    if state.get("table") is None:
        return {"drift": []}        # the Forecast Agent already reported that there are no features
    try:
        trained_until = {metric: info["trained_until"] for metric, info in state.get("models", {}).items()}
        rows = data_drift(state["table"], trained_until)
        if state.get("ledger") is not None:
            rows += model_drift(state["ledger"], state["table"], now)
        events = [r for r in rows if r["is_drift"]]
        action = react(events, state, memory) if events else "none"
        rows = [{**r, "run_id": state["run_id"], "checked_at": now, "action": action if r["is_drift"] else "none"}
                for r in rows]
        append_log(rows, DRIFT_LOG)
    except Exception as exc:
        log.exception("Drift Agent failed")
        return {"drift": [], "memory": memory, "errors": [f"drift: {type(exc).__name__}: {exc}"]}
    log.info("Drift Agent: %d checks, %d drift events, action: %s", len(rows), len(events), action)
    return {"drift": rows, "memory": memory}
