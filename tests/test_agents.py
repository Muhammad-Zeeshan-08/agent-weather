"""Tests for the four agents and their graph. No internet, no LLM, everything in a temp folder."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import scripts.run_agents as run_agents
import src.agents.forecast_agent as fa
import src.storage.store as store
from src.agents.alert_agent import is_new, still_fits, template_texts, write_texts
from src.agents.graph import after_alert, after_forecast
from src.agents.hazards import ADVICE, RULES, find_hazards, level_of
from src.agents.llm import LanguageModel, check_numbers
from src.agents.weather_report_agent import city_facts, report_reason
from src.forecasting.near_term import correct, find_gaps
from src.monitoring import github_actions
from src.preprocessing.cleaning import clean_dataset
from src.preprocessing.feature_engineering import build_feature_table
from src.storage.schemas import (AGENT_CALLS, ALERTS_LOG, DRIFT_LOG, FEATURES_FG_NAME, FORECAST_LEDGER, LEDGER_STATE,
                                 REPORTS_LOG)
from src.utils.config import TIME_COL
from tests.test_pipelines import raw_history

NOW = pd.Timestamp("2026-12-16 10:20", tz="UTC")       # 3:20 PM in Pakistan


def save_history(until=NOW.floor("h"), hours=200, **overrides):
    raw = pd.concat([raw_history(c, hours, until, seed=i, **overrides) for i, c in enumerate(("karachi", "lahore"))])
    table = build_feature_table(clean_dataset(raw)[0])
    store.save_features(table[table["is_train_ready"] | table["is_forecast_ready"]], FEATURES_FG_NAME)
    return table


@pytest.fixture
def agents(tmp_path, monkeypatch):
    """Empty local store, no registered models, not on GitHub, no Groq key."""
    monkeypatch.setattr(store, "LOCAL_PATH", tmp_path / "raw.parquet")
    monkeypatch.setattr(fa, "FEATURE_PATH", tmp_path / "none.parquet")
    monkeypatch.setattr(fa, "load_champion", lambda metric: None)
    monkeypatch.setattr(fa.make_forecasts, "__defaults__", (lambda metric: None,))
    monkeypatch.setenv("STORAGE_BACKEND", "local")
    for name in ("GROQ_API_KEY", "GITHUB_TOKEN", "GITHUB_REPOSITORY"):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


class FakeGroq:
    """Answers with the given texts one after the other. An Exception in the list is raised."""
    def __init__(self, *answers):
        self.answers, self.requests = list(answers), []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **request):
        self.requests.append(request)
        answer = self.answers.pop(0) if self.answers else TimeoutError("no answer")
        if isinstance(answer, Exception):
            raise answer
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=answer))])


def hazard(level=2, city="lahore", name="unhealthy air", **extra):
    return {"city": city, "metric": "aqi_us", "hazard": name, "level": level, "severity": "warning", "value": 180.0,
            "unit": "AQI", "starts": NOW, "ends": NOW, "peak_time": NOW + pd.Timedelta(hours=3), **extra}


def forecast_rows(metric, values, city="karachi"):
    times = pd.date_range(NOW.ceil("h"), periods=len(values), freq="h")
    return pd.DataFrame({"city": city, "metric": metric, "target_time": times, "forecast": np.asarray(values, float)})


# ------------------------------------------------------------------ rules
@pytest.mark.parametrize("name, value, level", [
    ("unhealthy air", 100.4, 0), ("unhealthy air", 100.6, 1), ("unhealthy air", 151, 2), ("unhealthy air", 301, 4),
    ("heat", 34.9, 0), ("heat", 40, 2), ("cold", 10.1, 0), ("cold", 4, 2), ("cold", -1, 3), ("strong sun", 7.6, 2),
    ("strong wind", 10.8, 1), ("heavy rain", 50, 3), ("very dry air", 9, 2), ("very humid air", 94.9, 0),
    ("heat", float("nan"), 0)])
def test_hazard_limits(name, value, level):
    assert level_of(next(r for r in RULES if r.hazard == name), value) == level


def test_every_metric_with_a_danger_has_a_rule_and_every_rule_has_advice():
    assert {r.metric for r in RULES} == {"aqi_us", "temperature_c", "uv_index", "wind_speed_ms", "precip_mm", "humidity_pct"}
    for rule in RULES:
        assert set(ADVICE[rule.hazard]) == {"public", "sensitive", "outdoor"}


def test_find_hazards_uses_the_worst_hour_and_puts_the_most_dangerous_first():
    rows = pd.concat([forecast_rows("aqi_us", [90, 120, 160, 110]), forecast_rows("temperature_c", [12, 9, 3, 11], "lahore"),
                      forecast_rows("aqi_us", [250, 210], "lahore")])
    found = find_hazards(rows)
    assert [(h["city"], h["hazard"], h["level"]) for h in found] == [
        ("lahore", "unhealthy air", 3), ("karachi", "unhealthy air", 2), ("lahore", "cold", 2)]
    start = NOW.ceil("h")
    assert found[1]["value"] == 160 and found[1]["peak_time"] == start + pd.Timedelta(hours=2)
    assert (found[1]["starts"], found[1]["ends"]) == (start + pd.Timedelta(hours=1), start + pd.Timedelta(hours=3))
    assert found[2]["value"] == 3


def test_wind_alerts_use_the_unit_that_people_know():
    found = find_hazards(forecast_rows("wind_speed_ms", [5, 12]))
    assert (found[0]["value"], found[0]["unit"], found[0]["level"]) == (43, "km/h", 1)


# ------------------------------------------------------------------ language model
def test_second_model_is_used_and_every_attempt_is_logged():
    llm = LanguageModel("r1", FakeGroq(TimeoutError("slow"), "hello"), ["big", "small"])
    assert llm.ask("alert", "question") == "hello"
    assert [(c["model"], c["status"]) for c in llm.calls] == [("big", "failed"), ("small", "ok")]
    assert llm.calls[0]["error"].startswith("TimeoutError") and llm.calls[1]["response"] == "hello"
    assert all(c["prompt"] == "question" and c["run_id"] == "r1" for c in llm.calls)


def test_a_dead_api_is_not_asked_forever():
    client = FakeGroq()
    llm = LanguageModel("r1", client, ["big", "small"])
    assert [llm.ask("alert", "q") for _ in range(5)] == [None] * 5
    assert len(client.requests) == 4                                   # 2 questions x 2 models
    assert [c["status"] for c in llm.calls] == ["failed"] * 4 + ["skipped"] * 3


def test_rejected_answers_do_not_count_as_a_dead_api():
    def never(text):
        raise ValueError("bad")
    llm = LanguageModel("r1", FakeGroq(*["x"] * 6), ["big", "small"])
    for _ in range(3):
        assert llm.ask("alert", "q", never) is None
    assert [c["status"] for c in llm.calls] == ["rejected"] * 6


def test_missing_key_is_logged_as_skipped(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", " ")
    llm = LanguageModel("r1")
    assert llm.ask("alert", "q") is None and llm.calls[0]["status"] == "skipped"


def test_invented_numbers_are_rejected():
    facts = "AQI up to 180 around 6 PM, 3.4 m/s, PM2.5 is high"
    check_numbers("AQI 180 at 6 PM, wind about 3 m/s in the next 24 hours. PM2.5 and PM10 hurt.", facts)
    with pytest.raises(ValueError, match="190"):
        check_numbers("AQI may reach 190", facts)


# ------------------------------------------------------------------ alert texts
def test_good_llm_alert_is_used_and_bad_ones_fall_back_to_the_template():
    good = json.dumps({"public": "Air is bad, AQI 180.", "sensitive": "Stay inside.", "outdoor": "Wear a mask."})
    texts, author = write_texts(hazard(), LanguageModel("r", FakeGroq(good), ["m"]))
    assert author == "llm" and texts["public"] == "Air is bad, AQI 180."

    for bad in ("no json", json.dumps({"public": "only one"}), json.dumps(["a"]), good.replace("180", "480"),
                good.replace("Stay", "Stay " * 100), json.dumps({"public": 1, "sensitive": "a", "outdoor": "b"})):
        llm = LanguageModel("r", FakeGroq(bad), ["m"])
        texts, author = write_texts(hazard(), llm)
        assert author == "template" and texts == template_texts(hazard()) and llm.calls[0]["status"] == "rejected"


def test_the_same_alert_is_new_only_once_but_a_higher_level_is_new_again():
    sent = {"lahore|unhealthy air|2": str(NOW)}
    assert not is_new(hazard(level=2), sent) and not is_new(hazard(level=1), sent)
    assert is_new(hazard(level=3), sent) and is_new(hazard(city="karachi"), sent) and is_new(hazard(name="cold"), sent)


# ------------------------------------------------------------------ routing
def test_routing_of_the_graph():
    assert after_forecast({}) == "drift" and after_forecast({"forecasts": pd.DataFrame()}) == "drift"
    assert after_forecast({"forecasts": forecast_rows("aqi_us", [1])}) == "alert"
    today, yesterday = {"last_report_at": str(NOW)}, {"last_report_at": str(NOW - pd.Timedelta(days=1))}
    assert after_alert({"now": NOW, "memory": today, "new_alerts": []}) == "drift"
    assert after_alert({"now": NOW, "memory": today, "new_alerts": [hazard()]}) == "weather_report"
    assert after_alert({"now": NOW, "memory": yesterday, "new_alerts": []}) == "weather_report"


def test_daily_report_is_due_from_six_in_the_morning_in_pakistan():
    memory = {"last_report_at": "2026-12-15 03:00:00+00:00"}
    assert report_reason({"now": pd.Timestamp("2026-12-16 00:59", tz="UTC"), "memory": memory}) is None      # 5:59 AM
    assert report_reason({"now": pd.Timestamp("2026-12-16 01:00", tz="UTC"), "memory": memory}) == "daily"   # 6:00 AM
    assert report_reason({"now": NOW, "memory": {"last_report_at": None}}) == "daily"


def test_wind_direction_is_averaged_as_a_vector():
    assert city_facts(forecast_rows("wind_dir_deg", [350, 10]), "karachi")["wind_from"] == "north"


# ------------------------------------------------------------------ the whole graph
def test_a_full_run_without_models_and_without_llm(agents):
    save_history()
    state = run_agents.run(NOW)
    assert state["errors"] == [] and len(state["memory"]["gaps"]) == 2 * 4      # corrected already in the first run

    ledger = store.load_log(FORECAST_LEDGER)
    assert len(ledger) == 2 * 8 * 24 and set(ledger["model"]) == {"naive"}
    assert ledger["target_time"].min() == NOW.ceil("h") and ledger["target_time"].max() == NOW.floor("h") + pd.Timedelta(days=1)
    assert ((ledger["target_time"] - ledger["feature_time"]) == pd.Timedelta(hours=24)).all()

    alerts, reports = store.load_log(ALERTS_LOG), store.load_log(REPORTS_LOG)
    assert set(alerts["hazard"]) == {"unhealthy air"} and set(alerts["written_by"]) == {"template"}   # AQI peak = 120
    assert len(reports) == 1 and reports["reason"][0] == "new alert" and "Lahore" in reports["report"][0]
    assert set(store.load_log(AGENT_CALLS)["status"]) == {"skipped"}


def test_the_next_run_remembers_alerts_and_report_and_never_changes_a_forecast(agents):
    save_history()
    run_agents.run(NOW)
    first = store.load_log(FORECAST_LEDGER)

    later = NOW + pd.Timedelta(hours=3)                # GitHub was two hours late
    save_history(later.floor("h"), hours=203, us_aqi_om=130.0)
    state = run_agents.run(later)
    second = store.load_log(FORECAST_LEDGER)
    assert len(second) == len(first) + 2 * 8 * 3       # only the three new hours
    keys = ["city", "metric", "feature_time"]
    merged = first.merge(second, on=keys)
    assert (merged["run_id_x"] == merged["run_id_y"]).all() and (merged["forecast_x"] == merged["forecast_y"]).all()
    assert state["new_alerts"] == [] and state["alerts"] and state.get("report") is None
    assert len(store.load_log(REPORTS_LOG)) == 1 and len(store.load_log(LEDGER_STATE)) == 2


def test_the_next_hours_follow_the_newest_measurement():
    """Karachi on 31 December: measured 88, but the forecast for that hour (made a day before) said 68."""
    last = NOW.floor("h")
    table = pd.DataFrame({"city": "karachi", TIME_COL: [last - pd.Timedelta(hours=1), last], "aqi_us": [50.0, 88.0],
                          "temperature_c": [20.0, np.nan], "humidity_pct": 50.0, "wind_speed_ms": 1.0})
    said = pd.DataFrame({"city": "karachi", "metric": ["aqi_us", "aqi_us", "temperature_c", "wind_speed_ms"],
                         "target_time": last, "forecast": [68.0, 10.0, 20.0, 4.0]})
    gaps = {g["metric"]: g for g in find_gaps(table, said)}
    assert {m: g["gap"] for m, g in gaps.items()} == {"aqi_us": 20.0, "wind_speed_ms": -3.0}   # the first row counts

    coming = pd.concat([forecast_rows("aqi_us", [70] * 24), forecast_rows("wind_speed_ms", [2, 2]), forecast_rows("uv_index", [3])])
    after = correct(coming, list(gaps.values()))
    aqi = after.loc[after["metric"] == "aqi_us", "forecast"].to_numpy()
    assert aqi[0] == pytest.approx(70 + 20 * 23 / 24) and aqi[-1] == 70 and (np.diff(aqi) < 0).all()
    assert after.loc[after["metric"] == "wind_speed_ms", "forecast"].iloc[0] == 0          # never below zero
    assert after.loc[after["metric"] == "uv_index", "forecast"].tolist() == [3]
    assert coming["forecast"].iloc[0] == 70                                                # the input is not changed


def test_the_correction_reaches_the_alerts_but_not_the_ledger(agents):
    save_history()
    run_agents.run(NOW)
    later = NOW + pd.Timedelta(hours=1)
    save_history(later.floor("h"), hours=201, us_aqi_om=260.0)
    state = run_agents.run(later)
    ledger = store.load_log(FORECAST_LEDGER)
    now_said = ledger[(ledger["metric"] == "aqi_us") & (ledger["target_time"] > later)].sort_values("target_time")
    shown = state["forecasts"].query("metric == 'aqi_us'").sort_values("target_time")
    assert now_said["forecast"].iloc[0] < 150 < shown["forecast"].iloc[0]
    assert {g["metric"] for g in state["memory"]["gaps"]} == {"aqi_us", "temperature_c", "humidity_pct", "wind_speed_ms"}


def test_a_lasting_hazard_is_announced_again_after_a_day_and_a_worse_one_at_once(agents):
    save_history()
    run_agents.run(NOW)
    worse = NOW + pd.Timedelta(hours=1)
    save_history(worse.floor("h"), hours=201, us_aqi_om=260.0)
    assert {a["severity"] for a in run_agents.run(worse)["new_alerts"]} == {"severe"}
    assert run_agents.run(worse + pd.Timedelta(hours=2))["new_alerts"] == []
    next_day = worse + pd.Timedelta(hours=24)
    save_history(next_day.floor("h"), hours=225, us_aqi_om=260.0)
    assert len(run_agents.run(next_day)["new_alerts"]) == 2


def test_old_text_is_refreshed_when_its_peak_is_over(agents):
    save_history()
    peak = min(pd.Timestamp(a["peak_time"]) for a in run_agents.run(NOW)["alerts"])
    later = peak + pd.Timedelta(minutes=20)
    save_history(later.floor("h"), hours=220)
    state = run_agents.run(later)
    assert state["alerts"] and all(pd.Timestamp(a["peak_time"]) > later for a in state["alerts"])


@pytest.mark.parametrize("change, fits", [
    ({}, True), ({"value": 184}, True), ({"value": 160}, False), ({"level": 1}, False),
    ({"peak_time": NOW + pd.Timedelta(hours=9)}, False)])
def test_an_alert_text_stays_only_while_its_numbers_fit(change, fits):
    old = {**hazard(), "peak_time": str(hazard()["peak_time"])}
    assert still_fits(old, hazard(**change), NOW) is fits


@pytest.mark.parametrize("text", ["The index reaches one hundred sixty-five.", "Fourteen percent humidity.", "Clear skies in Karachi.",
                                  "A sunny day with 88 AQI."])
def test_number_words_and_invented_skies_are_rejected(text):
    """All of this passed the digit check in the first live run with Groq."""
    with pytest.raises(ValueError, match="words that are not in the facts"):
        check_numbers(text, "AQI 88, humidity 14%, AQI 165")


def test_normal_words_pass_the_check():
    check_numbers("Both cities stay dry. One mask per person, AQI 88. Often windy.", "AQI 88")


def test_a_model_that_disappears_is_an_error_but_no_model_at_all_is_not(agents):
    save_history()
    assert run_agents.run(NOW)["errors"] == []
    ledger = store.load_log(FORECAST_LEDGER)
    ledger["model"] = ledger["model"].where(ledger["metric"] != "uv_index", "ridge")
    agents.setattr(fa, "load_log", lambda name: ledger)
    assert run_agents.run(NOW + pd.Timedelta(minutes=5))["errors"] == ["forecast: the registered model is gone for uv_index"]


def test_a_broken_model_is_replaced_by_naive_and_reported(agents):
    class Broken:
        def predict(self, table):
            raise RuntimeError("cannot predict")
    save_history()
    agents.setattr(fa.make_forecasts, "__defaults__", (lambda m: (Broken(), {}) if m == "aqi_us" else None,))
    state = run_agents.run(NOW)
    assert state["errors"] == ["forecast aqi_us: RuntimeError: cannot predict"]
    assert len(state["forecasts"]) == 2 * 8 * 24                       # still a complete forecast


def test_old_features_give_an_error_and_no_forecast(agents):
    save_history(NOW.floor("h") - pd.Timedelta(hours=8))
    state = run_agents.run(NOW)
    assert "no recent features for karachi, lahore" in state["errors"][0]
    assert state.get("forecasts") is None and store.load_log(FORECAST_LEDGER).empty


def test_unreadable_state_does_not_overwrite_the_memory(agents):
    save_history()
    real = store.load_log

    def broken(name):
        if name == LEDGER_STATE:
            raise ConnectionError("store down")
        return real(name)
    agents.setattr("src.monitoring.ledger.load_log", broken)
    assert run_agents.run(NOW)["memory_ok"] is False
    assert real(LEDGER_STATE).empty


def test_an_old_store_file_does_not_hide_the_newer_feature_file(agents, tmp_path):
    save_history(NOW.floor("h") - pd.Timedelta(days=10))               # left over from an older run
    path = tmp_path / "features_model.parquet"
    raw = pd.concat([raw_history(c, 200, NOW.floor("h")) for c in ("karachi", "lahore")])
    build_feature_table(clean_dataset(raw)[0]).to_parquet(path, index=False)
    agents.setattr(fa, "FEATURE_PATH", path)
    assert run_agents.run(NOW)["errors"] == []


# ------------------------------------------------------------------ GitHub
@pytest.fixture
def github(agents):
    """Pretend to run on GitHub with drift in the data. Collects the requests instead of sending them."""
    sent = []

    def call(method, path, **kwargs):
        sent.append((method, path))
        return SimpleNamespace(json=lambda: [])
    agents.setenv("GITHUB_TOKEN", "t")
    agents.setenv("GITHUB_REPOSITORY", "me/repo")
    agents.setattr(github_actions, "_call", call)
    row = {"drift_type": "data", "city": "karachi", "metric": "aqi_us", "score": 3.0, "threshold": 1.0,
           "is_drift": True, "details": "x"}
    agents.setattr("src.agents.drift_agent.data_drift", lambda *a: [dict(row)])
    save_history()
    return sent


def test_drift_starts_the_training_workflow_once_and_tells_the_team(github):
    run_agents.run(NOW)
    assert github == [("POST", "actions/workflows/training.yml/dispatches"), ("GET", "issues"), ("POST", "issues")]
    run_agents.run(NOW + pd.Timedelta(hours=1))
    assert len(github) == 3                                             # 12 hours pause
    run_agents.run(NOW + pd.Timedelta(hours=2))
    assert list(store.load_log(DRIFT_LOG)["action"]) == ["training started", "waiting", "waiting"]


def test_a_refused_start_is_logged_and_tried_again(github, agents):
    import requests

    def refuse(method, path, **kwargs):
        github.append(path)
        raise requests.HTTPError("403")
    agents.setattr(github_actions, "_call", refuse)
    run_agents.run(NOW)
    run_agents.run(NOW + pd.Timedelta(hours=1))
    assert list(store.load_log(DRIFT_LOG)["action"]) == ["start failed"] * 2
    assert github.count("actions/workflows/training.yml/dispatches") == 2


def test_no_second_training_right_after_the_daily_one(github):
    store.append_log([{"trained_at": NOW - pd.Timedelta(hours=2), "metric": "aqi_us"}], "agentweather_training_log")
    run_agents.run(NOW)
    assert github == [] and list(store.load_log(DRIFT_LOG)["action"]) == ["waiting"]


def test_a_log_that_is_not_saved_makes_the_run_red_but_the_memory_is_kept(agents):
    save_history()
    agents.setattr(run_agents, "save_held_logs", lambda: ["log agentweather_agent_calls: 2 rows are not confirmed"])
    agents.setattr("sys.argv", ["run_agents"])
    assert run_agents.main() == 1
    assert "2 rows are not confirmed" in store.load_log(LEDGER_STATE)["errors"].iloc[-1]


def test_logs_are_saved_even_if_an_agent_crashes(agents):
    def crash(llm):
        def invoke(state):
            llm.calls.append({"call_id": "c1", "run_id": state["run_id"], "called_at": NOW, "status": "ok"})
            raise RuntimeError("crash")
        return SimpleNamespace(invoke=invoke)
    saved = []
    agents.setattr(run_agents, "build_graph", crash)
    agents.setattr(run_agents, "save_held_logs", lambda: saved.append(len(store.load_log(AGENT_CALLS))) or [])
    with pytest.raises(RuntimeError, match="crash"):
        run_agents.run(NOW)
    assert saved == [1]
