"""
scripts/run_agents.py
---------------------
Runs the agent graph once. On GitHub Actions this happens every hour, right after the ingestion.

  1. wait until the new features can be read (Hopsworks needs some minutes after an insert)
  2. load the shared state of the last run from the Forecast Ledger
  3. run the graph: Forecast -> Alert -> (Weather Report) -> Drift
  4. save all logs one after the other and check them, then save the new shared state

Usage:
    python -m scripts.run_agents
    python -m scripts.run_agents --report           # write a weather report even if it is not due

Exit code 1 if an agent reported an error or a log could not be saved, so that a broken run is red on GitHub. A failed LLM call is not an
error: the template text was used, and the call is in the failure log.
"""
from __future__ import annotations

import argparse
import logging
import sys
import time

import pandas as pd

from src.agents.forecast_agent import load_table
from src.agents.graph import build_graph
from src.agents.llm import LanguageModel
from src.monitoring.ledger import load_memory, save_memory
from src.storage.schemas import AGENT_CALLS
from src.storage.store import append_log, hold_logs, save_held_logs
from src.utils.config import TIME_COL

log = logging.getLogger(__name__)


def wait_for_features(minutes: float, pause: int = 30) -> None:
    """Wait until the row of the current hour is readable. If it does not come, continue with older rows."""
    wanted = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=20)).floor("h")
    stop = time.time() + minutes * 60
    while time.time() < stop:
        newest = load_table().groupby("city")[TIME_COL].max().min()
        if newest >= wanted:
            return
        log.info("Newest features are from %s, waiting for %s", newest, wanted)
        time.sleep(pause)
    log.warning("The newest hour did not appear in time, continuing with the rows that are there")


def run(now: pd.Timestamp | None = None, force_report: bool = False, client=None) -> dict:
    now = pd.Timestamp.now(tz="UTC").floor("s") if now is None else pd.Timestamp(now)
    run_id = now.strftime("%Y%m%d-%H%M%S")
    llm = LanguageModel(run_id, client)
    memory, memory_ok = load_memory()
    hold_logs()
    try:
        state = build_graph(llm).invoke({"run_id": run_id, "now": now, "force_report": force_report,
                                         "memory": memory, "memory_ok": memory_ok,
                                         # a green run must mean that the agents remember
                                         "errors": [] if memory_ok else ["memory: the saved state could not be read"]})
    finally:            # also after a crash: what was done until then must be in the logs
        append_log(llm.calls, AGENT_CALLS)
        problems = save_held_logs()
        for problem in problems:
            log.error(problem)
    state = {**state, "errors": state["errors"] + problems}
    if memory_ok:
        save_memory(run_id, now, state["memory"], state["errors"])
    return {**state, "calls": llm.calls}


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(description="Run the four agents once")
    parser.add_argument("--report", action="store_true", help="Write a weather report even if it is not due")
    parser.add_argument("--wait", type=float, default=0, help="Minutes to wait for the features of this hour")
    args = parser.parse_args()

    if args.wait:
        wait_for_features(args.wait)
    state = run(force_report=args.report)
    forecasts = state.get("forecasts")
    if forecasts is not None:
        print(forecasts.pivot_table("forecast", "metric", ["city"], aggfunc=["min", "max"]).round(2).to_string())
    for alert in state.get("alerts", []):
        print(f"\n[{alert['severity']}] {alert['public']}")
    if state.get("report"):
        print(f"\n{state['report']}")
    print(f"\nLLM calls: {len(state['calls'])}, not ok: {sum(c['status'] != 'ok' for c in state['calls'])}")
    print(f"Drift events: {sum(d['is_drift'] for d in state.get('drift', []))} of {len(state.get('drift', []))} checks")
    for error in state["errors"]:
        log.error(error)
    return 1 if state["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
