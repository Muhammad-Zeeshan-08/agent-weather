"""
dashboard/app.py
----------------
The public dashboard: a weather report for Karachi and Lahore, and a look behind the scenes.

    streamlit run dashboard/app.py

Where the data comes from: STORAGE_BACKEND=local reads the files in data/processed, hopsworks reads the Feature
Store. On Streamlit Community Cloud the settings are entered under "Secrets".
"""
import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))           # Streamlit only knows the folder of this file, not src/

st.set_page_config(page_title="AgentWeather", page_icon="⛅", layout="wide")
try:
    for name in ("STORAGE_BACKEND", "HOPSWORKS_API_KEY", "HOPSWORKS_PROJECT_NAME"):
        if name in st.secrets:
            os.environ[name] = str(st.secrets[name])
except FileNotFoundError:                   # no secrets file on my own computer: .env is used
    pass

from dashboard import charts, data          # noqa: E402  (needs the path and the settings from above)
from src.agents.state import clock, local_time          # noqa: E402
from src.agents.weather_report_agent import city_facts  # noqa: E402
from src.utils.cities import ACTIVE_CITIES, get_city    # noqa: E402

ICONS = {1: "🟡", 2: "🟠", 3: "🔴", 4: "🟣"}
FORECAST_METRICS = ["temperature_c", "aqi_us", "rain_probability", "precip_mm", "humidity_pct", "uv_index",
                    "wind_speed_ms", "wind_dir_deg"]


@st.cache_data(ttl=600, show_spinner="Loading the newest forecasts ...")
def load():
    return data.load_everything()


def forecast_rows(tables: dict, city: str, metric: str, now: pd.Timestamp) -> pd.DataFrame:
    """Observed last 24 hours + forecast next 24 hours of one metric, ready for the chart."""
    ledger, features = tables["ledger"], tables["features"]
    coming = data.with_local_time(data.next_24h(ledger, now), "target_time")
    coming = coming[(coming["city"] == city) & (coming["metric"] == metric)]
    parts = [pd.DataFrame({"time": coming["time"], "value": coming["forecast"], "kind": "forecast"})]
    if not features.empty and metric != "rain_probability":
        seen = data.history(features, city, 1)
        parts.insert(0, pd.DataFrame({"time": seen["time"], "value": seen[metric], "kind": "observed"}))
    rows = pd.concat(parts, ignore_index=True).sort_values("time")
    return rows.assign(value=rows["value"] * 100) if metric == "rain_probability" else rows


def show_alert(alert: dict) -> None:
    with st.container(border=True):
        st.markdown(f"{ICONS[int(alert['level'])]} **{alert['severity'].capitalize()}: {alert['hazard']} in "
                    f"{get_city(alert['city']).name}** · up to {clock(alert['ends'])}")
        columns = st.columns(3)
        for column, (group, name) in zip(columns, (("public", "Everyone"), ("sensitive", "Sensitive groups"),
                                                   ("outdoor", "Outdoor workers"))):
            column.caption(name)
            column.write(alert[group])


def forecast_tab(tables: dict, city: str, now: pd.Timestamp) -> None:
    coming = data.next_24h(tables["ledger"], now)
    coming = coming[coming["city"] == city] if not coming.empty else coming
    if coming.empty:
        st.info("There is no forecast for the next 24 hours yet. It appears after the next run of the agents.")
        return

    facts = city_facts(coming, city)
    tiles = [("Temperature", f"{facts['low']} to {facts['high']} °C", f"warmest around {facts['high_time']}"),
             ("Air quality (AQI)", f"{facts['aqi']}", facts["aqi_word"]),
             ("Rain", f"{facts['rain_chance']} %", f"highest chance in one hour, up to {facts['rain_mm']:g} mm"),
             ("Humidity", f"{facts['humidity_low']} to {facts['humidity_high']} %", "lowest and highest"),
             ("UV index", f"{facts['uv']}", "highest value"),
             ("Wind", f"{facts['wind_kmh']} km/h", f"strongest, from the {facts['wind_from']}")]
    for column, (name, value, note) in zip(st.columns(3) + st.columns(3), tiles):
        with column.container(border=True):
            st.caption(name)
            st.markdown(f"### {value}")
            st.caption(note)

    alerts = [a for a in data.active_alerts(tables["state"], now) if a["city"] == city]
    st.subheader("Alerts")
    if alerts:
        for alert in alerts:
            show_alert(alert)
    else:
        st.success("No hazard is expected in the next 24 hours.", icon="✅")

    if not tables["reports"].empty:
        report = tables["reports"].iloc[-1]
        st.subheader("Weather report")
        headline, _, body = report["report"].partition("\n")
        with st.container(border=True):
            st.markdown(f"#### {headline.strip('# *')}")
            st.write(body)
            author = "a language model, checked against the forecasts" if report["written_by"] == "llm" else "a fixed template"
            st.caption(f"Written {clock(report['written_at'])} by {author}")

    st.subheader("Hour by hour")
    st.caption("Grey = observed, blue = forecast, dashed line = now. All times are Pakistan time.")
    local_now = local_time(now).tz_localize(None)
    for start in range(0, len(FORECAST_METRICS), 2):
        for column, metric in zip(st.columns(2), FORECAST_METRICS[start:start + 2]):
            rows = forecast_rows(tables, city, metric, now)
            column.markdown(f"**{charts.title(metric)}**")
            column.altair_chart(charts.forecast_chart(rows, metric, local_now), width="stretch")
    with st.expander("The forecast as a table"):
        table = data.with_local_time(coming, "target_time").pivot_table("forecast", "time", "metric")
        st.dataframe(table[[m for m in FORECAST_METRICS if m in table]].round(2), width="stretch")
        used = coming.sort_values("feature_time").groupby("metric")["model"].last()
        st.caption("Models used: " + ", ".join(f"{m} = {name}" for m, name in used.items()))


def activity_tab(tables: dict, now: pd.Timestamp) -> None:
    alerts, reports, calls, state = (tables[k] for k in ("alerts", "reports", "calls", "state"))
    day = now - pd.Timedelta(days=1)
    recent = calls[calls["called_at"] > day] if not calls.empty else calls
    columns = st.columns(4)
    columns[0].metric("Last run of the agents", clock(state["saved_at"].iloc[-1]) if not state.empty else "never")
    columns[1].metric("Active alerts", len(data.active_alerts(state, now)))
    columns[2].metric("LLM calls in 24 hours", len(recent))
    columns[3].metric("of them not usable", int((recent["status"] != "ok").sum()) if len(recent) else 0)

    st.subheader("Alerts that were sent")
    if alerts.empty:
        st.info("No alert was sent so far.")
    else:
        show = data.with_local_time(alerts, "issued_at").iloc[::-1]
        st.dataframe(show[["time", "city", "severity", "hazard", "value", "unit", "public", "sensitive", "outdoor", "written_by"]],
                     hide_index=True, width="stretch")
    st.subheader("Weather reports")
    if reports.empty:
        st.info("No report was written so far.")
    for r in data.with_local_time(reports, "written_at").iloc[::-1].head(5).itertuples() if not reports.empty else ():
        with st.expander(f"{r.time:%d %b, %I:%M %p} · {r.reason} · written by {r.written_by}"):
            st.write(r.report)
    st.subheader("Calls to the language model")
    if calls.empty:
        st.info("The language model was not asked so far.")
    else:
        show = data.with_local_time(calls, "called_at").iloc[::-1].head(200)
        st.dataframe(show[["time", "agent", "model", "status", "latency_ms", "response", "error", "prompt"]],
                     hide_index=True, width="stretch")


def eda_tab(tables: dict, city: str) -> None:
    features = tables["features"]
    if features.empty:
        st.info("The feature store could not be read.")
    else:
        names = {charts.title(m): m for m in ("aqi_us", "pm25", "temperature_c", "humidity_pct", "precip_mm", "uv_index",
                                              "wind_speed_ms", "wind_dir_deg")}
        left, right = st.columns([2, 1])
        metric = names[left.selectbox("Metric", list(names))]
        days = {"30 days": 30, "90 days": 90, "7 days": 7}[right.selectbox("Period", ["30 days", "90 days", "7 days"])]
        rows = data.history(features, city, days)
        st.markdown(f"**{charts.title(metric)} in {get_city(city).name}, every hour**")
        st.altair_chart(charts.history_chart(rows, metric), width="stretch")
        left, right = st.columns(2)
        left.markdown("**How often does each value occur?**")
        left.altair_chart(charts.distribution_chart(rows, metric), width="stretch")
        right.markdown("**A typical day** (line = middle, band = 80 % of the days)")
        right.altair_chart(charts.daily_cycle_chart(rows, metric), width="stretch")
    st.subheader("From the EDA notebook")
    for picture in data.pictures("eda"):
        with st.expander(picture.stem[3:].replace("_", " ").capitalize()):
            st.image(str(picture))


def models_tab(tables: dict) -> None:
    st.subheader("What drives the forecast?")
    names = {charts.title(m): m for m in FORECAST_METRICS}
    metric = names[st.selectbox("Forecast of", list(names))]
    top, source = data.top_features(tables["training"], metric)
    if top.empty:
        st.info("The winning model of this metric is SARIMAX. It only reads the past of the metric itself, so there are "
                "no features to explain.")
    else:
        st.altair_chart(charts.importance_chart(top), width="stretch")
        st.caption(f"Model: {source}. A long bar = this input changes the forecast a lot.")
    short = {"rain_probability": "rain", "wind_dir_deg": "wind_dir_sin"}.get(metric, metric)
    for picture in data.pictures("shap"):
        if picture.stem == f"shap_summary_{short}_24h":
            with st.expander("SHAP plot of the saved training report"):
                st.image(str(picture))
                st.caption("One dot = one hour. Right = pushes tomorrow's value up. Red = the input was high.")

    st.subheader("Is the model better than \"tomorrow = today\"?")
    scores = data.saved_scores()
    if not scores.empty:
        percent = st.column_config.NumberColumn(format="percent")
        st.dataframe(scores.round(3), hide_index=True, width="stretch",
                     column_config={"better_than_naive": percent, "four_weeks": percent})
        st.caption("Saved training report. `better_than_naive` is the newest test week, `four_weeks` repeats the test over "
                   "four weeks. Negative = the simple guess was better.")
    training = tables["training"]
    if not training.empty:
        st.markdown("**Newest training runs**")
        show = data.with_local_time(training, "trained_at").iloc[::-1].head(40)
        st.dataframe(show[["time", "metric", "winner", "val_rmse", "naive_rmse", "skill", "registered", "reason"]].round(3),
                     hide_index=True, width="stretch")


def monitoring_tab(tables: dict) -> None:
    drift = tables["drift"]
    st.subheader("Drift checks of the last run")
    if drift.empty:
        st.info("No drift check was logged so far. It needs a registered model.")
    else:
        latest = data.latest_drift(drift)
        events = latest[latest["is_drift"]]
        if events.empty:
            st.success(f"All {len(latest)} checks are below their limits.", icon="✅")
        else:
            st.warning(f"{len(events)} of {len(latest)} checks are above their limit. Action: {events['action'].iloc[0]}.", icon="⚠️")
        for kind, text in (("data", "Data drift: do the last 7 days look like the training data?"),
                           ("model", "Model drift: are the forecasts as good as in validation?")):
            part = latest[latest["drift_type"] == kind]
            if not part.empty:
                st.markdown(f"**{text}**")
                st.altair_chart(charts.drift_chart(part), width="stretch")
        st.markdown("**Drift events**")
        show = data.with_local_time(drift[drift["is_drift"]], "checked_at").iloc[::-1].head(200)
        st.dataframe(show[["time", "drift_type", "city", "metric", "score", "threshold", "action", "details"]].round(2),
                     hide_index=True, width="stretch")

    st.subheader("How good were the finished forecasts?")
    table = data.accuracy(tables["ledger"], tables["features"])
    if table.empty:
        st.info("A forecast can be checked 24 hours after it was made. Come back tomorrow.")
    else:
        st.dataframe(table.round(2), hide_index=True, width="stretch")
        st.caption("Average absolute error. `naive_error` = the error of \"tomorrow = today\" for the same hours.")

    st.subheader("Failed agent calls")
    calls = tables["calls"]
    failed = calls[calls["status"] != "ok"] if not calls.empty else calls
    if failed.empty:
        st.success("No failed calls.", icon="✅")
    else:
        st.caption("failed = API error, rejected = the answer did not pass our check, skipped = not asked. "
                   "In all three cases people got the template text.")
        show = data.with_local_time(failed, "called_at").iloc[::-1].head(200)
        st.dataframe(show[["time", "agent", "model", "status", "error", "latency_ms", "response"]], hide_index=True, width="stretch")
    if not tables["state"].empty:
        broken = tables["state"][tables["state"]["errors"] != ""]
        if not broken.empty:
            st.markdown("**Runs with an error**")
            st.dataframe(data.with_local_time(broken, "saved_at").iloc[::-1][["time", "errors"]], hide_index=True, width="stretch")


def main() -> None:
    tables, problems = load()
    now = pd.Timestamp(os.getenv("DASHBOARD_NOW") or pd.Timestamp.now(tz="UTC"))    # fixed time for tests only

    st.title("⛅ AgentWeather")
    left, right = st.columns([3, 1], vertical_alignment="bottom")
    left.markdown("Weather and air quality for the next 24 hours, made by machine learning models and four agents.")
    city = right.selectbox("City", ACTIVE_CITIES, format_func=lambda c: get_city(c).name)
    if problems:
        st.error("Some data could not be loaded: " + ", ".join(problems) + ". Please try again in some minutes.")
    if not tables["ledger"].empty:
        made = tables["ledger"]["made_at"].max()
        if now - made > pd.Timedelta(hours=8):
            st.warning(f"The newest forecast is from {local_time(made):%d %b, %I %p}. The hourly job may be delayed.", icon="⏰")

    tabs = st.tabs(["Forecast", "Agent activity", "Data (EDA)", "Models (SHAP)", "Drift and failures"])
    with tabs[0]:
        forecast_tab(tables, city, now)
    with tabs[1]:
        activity_tab(tables, now)
    with tabs[2]:
        eda_tab(tables, city)
    with tabs[3]:
        models_tab(tables)
    with tabs[4]:
        monitoring_tab(tables)
    st.caption("Data: Open-Meteo and OpenWeather. This is a student project, not an official warning service. For official "
               "warnings see the Pakistan Meteorological Department.")


main()
