"""Opens the real dashboard without a browser (Streamlit AppTest) and checks what it shows."""
import json

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import scripts.run_agents as run_agents
import src.storage.store as store
from dashboard import data, look, words
from src.agents.hazards import RULES, SEVERITY, find_hazards
from src.utils.cities import ACTIVE_CITIES
from src.utils.config import BASE_DIR
from tests.test_agents import NOW, agents, save_history  # noqa: F401  (agents is a fixture)


@pytest.fixture
def open_page(agents):  # noqa: F811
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


def test_the_weather_page_speaks_plain_words(open_page):
    save_history()
    run_agents.run(NOW)
    page = open_page()
    shown = texts(page)
    for part in ("Advisory: unhealthy air", "People who work outside", "Weather report for 16 December 2026", "What do I need today?",
                 "Umbrella", "°C", "km/h", "Bad for sensitive people"):
        assert part in shown, part
    for technical in ("temperature_c", "m/s", "LLM", "naive", "GROQ"):
        assert technical not in shown, technical
    page.radio(key="city").set_value("lahore").run()
    assert not page.exception and "<div class='place'>Lahore" in texts(page)
    for choice in ("air", "rain", "wind"):
        page.radio(key="chart_en").set_value(choice).run()
        assert not page.exception
    page.radio(key="language").set_value("ur").run()
    assert not page.exception
    for part in ("dir='rtl'", "لاہور", "آلودہ ہوا", "چھتری", "موسم کا حال"):
        assert part in texts(page), part


def test_the_technical_page_shows_agents_models_drift_and_failures(open_page):
    save_history()
    run_agents.run(NOW)
    page = open_page()
    page.radio(key="place").set_value("behind").run()
    assert not page.exception
    shown = texts(page)
    for part in ("Forecast Agent", "Alerts that were sent", "What drives the forecast?", "failed = API error",
                 "Model behind the current forecast: **Same as yesterday**"):
        assert part in shown, part
    assert "That is not the model behind the current forecast" in shown         # the saved report has another winner


def test_the_page_uses_the_correction_of_the_last_run():
    ledger = pd.DataFrame([{"city": "karachi", "metric": "aqi_us", "target_time": NOW + pd.Timedelta(hours=h), "forecast": 68.0}
                           for h in (-1, 1, 12, 30)])
    gaps = [{"city": "karachi", "metric": "aqi_us", "hour": str(NOW), "gap": 24.0}]
    tables = {"ledger": ledger, "state": pd.DataFrame({"state_json": [json.dumps({"gaps": gaps})]})}
    assert data.next_24h(tables, NOW)["forecast"].tolist() == [91.0, 80.0]
    tables["state"] = pd.DataFrame()                      # no run was saved yet
    assert data.next_24h(tables, NOW)["forecast"].tolist() == [68.0, 68.0]


def test_everyday_questions_and_cleanest_hours():
    hours = pd.DataFrame({"rain_probability": 0.5, "precip_mm": 0.2, "aqi_us": 120.0, "temperature_c": 20.0, "uv_index": 1.0},
                         index=pd.date_range("2026-12-17 00:00", periods=24, freq="h", tz="UTC"))
    hours.iloc[4, 2], hours.iloc[5, 2], hours.iloc[6, 2], hours.iloc[20, 2] = 60, 60, 60, 1      # the last one is at 1 AM in Pakistan
    assert [n[2] for n in words.needs(hours, "en", NOW)] == ["Yes", "Maybe", "No", "No"]
    start, end, aqi = words.cleanest_hours(hours)
    assert (words.short_hour(start, "en"), words.short_hour(end, "en"), aqi) == ("9 AM", "12 PM", 60)


def test_every_hazard_and_every_word_exists_in_both_languages():
    assert set(words.TEXT["en"]) == set(words.TEXT["ur"])
    assert set(words.GO_OUT["en"]) == set(words.GO_OUT["ur"]) == set(look.GO_OUT) == {None, 0, *SEVERITY}
    assert set(words.ADVICE_UR) == set(words.HAZARDS_UR) == {r.hazard for r in RULES}
    assert all(set(a) == {"public", "sensitive", "outdoor"} for a in words.ADVICE_UR.values())
    assert set(words.SEVERITY_UR) == set(SEVERITY.values()) and set(words.CITY["ur"]) == set(ACTIVE_CITIES)


def test_text_of_the_language_model_cannot_add_html():
    assert "<script>" not in look.news("<script>x</script>", ["<script>y</script>"], "")


def test_a_store_that_does_not_answer_gives_a_message_and_no_crash(open_page, agents):  # noqa: F811
    def broken(*args):
        raise ConnectionError("no network")
    agents.setattr(data, "read_features", broken)
    agents.setattr(data, "load_log", broken)
    assert "Some data could not be loaded" in open_page().error[0].value


def test_only_alerts_that_are_still_valid_are_active():
    alerts = [{"ends": str(NOW + pd.Timedelta(hours=h))} for h in (-3, 2)]
    state = pd.DataFrame({"state_json": [json.dumps({"active_alerts": alerts})]})
    assert data.active_alerts(state, NOW) == alerts[1:]


def test_top_features_prefer_the_training_log_over_the_saved_file():
    log = pd.DataFrame([{"metric": "aqi_us", "winner": "ridge", "trained_at": NOW, "top_features": '{"pm25": 2.0}'}])
    top, model, source = data.top_features(log, "aqi_us")
    assert list(top["feature"]) == ["pm25"] and model == "ridge" and source == "training of 16 Dec 2026"
    assert data.top_features(pd.DataFrame(), "aqi_us")[2] == "saved training report"


def _hours(**values):
    calm = {"rain_probability": 0.0, "precip_mm": 0.0, "aqi_us": 60.0, "temperature_c": 20.0, "uv_index": 2.0,
            "humidity_pct": 50.0, "wind_speed_ms": 2.0, "wind_dir_deg": 90.0}
    return pd.DataFrame({**calm, **values}, index=pd.date_range(NOW.floor("h") + pd.Timedelta(hours=1), periods=24, freq="h", name="target_time"))


def _answer(hours, late=False, lang="en"):
    """Goes through the real rules of hazards.py, like the page does."""
    long = hours.reset_index().melt("target_time", var_name="metric", value_name="forecast").assign(city="karachi")
    return words.go_out(hours, find_hazards(long), late, NOW, lang)


@pytest.mark.parametrize("values, level, answer", [
    ({}, 0, "Yes, no warnings"), ({"aqi_us": 100.4}, 0, "Yes, no warnings"), ({"aqi_us": 101.0}, 1, "Yes, but with care"),
    ({"aqi_us": 160.0}, 2, "Only with extra care"), ({"aqi_us": 250.0}, 3, "Better avoid the worst hours"),
    ({"aqi_us": 320.0}, 4, "No, better stay inside"), ({"temperature_c": 41.0, "aqi_us": 120.0}, 2, "Only with extra care")])
def test_the_answer_at_the_top_follows_the_warning_limits(values, level, answer):
    assert _answer(_hours(**values))[:2] == (level, answer)
    assert _answer(_hours(**values), lang="ur")[:2] == (level, words.GO_OUT["ur"][level])


def test_the_answer_is_never_yes_when_data_is_old_or_missing():
    unknown = (None, "We cannot say right now")
    hole, empty = _hours().drop(_hours().index[5]), _hours()
    empty.iloc[3, 2] = None
    assert _answer(_hours(), late=True)[:2] == _answer(hole)[:2] == _answer(empty)[:2] == unknown
    level, answer, lines = _answer(_hours(aqi_us=320.0), late=True)      # a known danger is still shown
    assert level == 4 and words.TEXT["en"]["unsure"] in lines


def test_the_worst_danger_comes_first_and_brings_the_existing_advice():
    _, _, lines = _answer(_hours(temperature_c=41.0, aqi_us=120.0))
    assert lines[0].startswith("Heat. Worst around") and lines[1].startswith("Unhealthy air. Worst around")
    assert lines[2:4] == [words.ADVICE["heat"]["public"], words.ADVICE["heat"]["sensitive"]]


def test_the_answer_stands_above_the_tv_screen_and_agrees_with_the_warnings(open_page, agents):  # noqa: F811
    save_history()
    run_agents.run(NOW)
    shown = texts(open_page())
    assert shown.index("Is it safe to go outside?") < shown.index("class='tv'")
    assert "Yes, but with care" in shown and "No danger is expected" not in shown
    agents.setattr(data, "active_alerts", lambda state, now: [])        # the alerts of the last run are not readable
    shown = texts(open_page())
    assert "Yes, but with care" in shown and "No danger is expected" not in shown
