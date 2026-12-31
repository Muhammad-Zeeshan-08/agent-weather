"""Opens the real dashboard without a browser (Streamlit AppTest) and checks what it shows."""
import json

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import scripts.run_agents as run_agents
import src.storage.store as store
from dashboard import data
from src.utils.config import BASE_DIR
from tests.test_agents import NOW, agents, save_history  # noqa: F401  (agents is a fixture)


@pytest.fixture
def open_page(agents):  # noqa: F811
    agents.setattr(data, "FEATURE_PATH", BASE_DIR / "does-not-exist.parquet")
    agents.setenv("DASHBOARD_NOW", str(NOW))

    def run():
        st.cache_data.clear()
        page = AppTest.from_file(str(BASE_DIR / "dashboard" / "app.py"), default_timeout=60).run()
        assert not page.exception
        return page
    return run


def texts(page) -> str:
    return " ".join(str(e.value) for kind in ("markdown", "caption", "info", "success", "warning", "error", "subheader")
                    for e in getattr(page, kind))


def test_the_page_opens_before_the_first_run_of_the_agents(open_page):
    page = open_page()
    assert "no forecast for the next 24 hours yet" in texts(page) and not page.error


def test_the_page_shows_forecast_alerts_report_and_failed_calls(open_page):
    save_history()
    run_agents.run(NOW)
    page = open_page()
    shown = texts(page)
    for part in ("Advisory: unhealthy air in Karachi", "Outdoor workers", "Weather report for 16 December 2026",
                 "°C", "km/h", "failed = API error"):
        assert part in shown, part
    page.selectbox[0].select("lahore").run()
    assert not page.exception and "unhealthy air in Lahore" in texts(page)


def test_a_store_that_does_not_answer_gives_a_message_and_no_crash(open_page, agents):  # noqa: F811
    def broken(*args):
        raise ConnectionError("no network")
    agents.setattr(data, "load_features", broken)
    agents.setattr(data, "load_log", broken)
    assert "Some data could not be loaded" in open_page().error[0].value


def test_only_alerts_that_are_still_valid_are_active():
    alerts = [{"ends": str(NOW + pd.Timedelta(hours=h))} for h in (-3, 2)]
    state = pd.DataFrame({"state_json": [json.dumps({"active_alerts": alerts})]})
    assert data.active_alerts(state, NOW) == alerts[1:]


def test_top_features_prefer_the_training_log_over_the_saved_file():
    log = pd.DataFrame([{"metric": "aqi_us", "winner": "ridge", "trained_at": NOW, "top_features": '{"pm25": 2.0}'}])
    top, source = data.top_features(log, "aqi_us")
    assert list(top["feature"]) == ["pm25"] and source.startswith("ridge, trained 16 Dec")
    assert "saved report" in data.top_features(pd.DataFrame(), "aqi_us")[1]
