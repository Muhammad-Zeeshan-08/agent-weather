"""
dashboard/app.py
----------------
The public dashboard. Two parts:
    "The weather"          for everybody: plain words first, English or Urdu, no technical names
    "Behind the forecast"  for people who want to check the work: agents, data, models, drift, failures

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

from dashboard import charts, data, look, words    # noqa: E402  (needs the path and the settings from above)
from src.agents.hazards import RULES, find_hazards                # noqa: E402
from src.agents.state import local_time      # noqa: E402
from src.agents.weather_report_agent import city_facts  # noqa: E402
from src.utils.cities import ACTIVE_CITIES, get_city    # noqa: E402
from src.utils.config import TIME_COL                   # noqa: E402

PLACES = {"weather": "The weather", "behind": "Behind the forecast"}
# what people can choose -> the metrics of its charts
CHARTS = {"temperature": ["temperature_c"], "air": ["aqi_us"], "rain": ["rain_probability", "precip_mm"],
          "humidity": ["humidity_pct"], "sun": ["uv_index"], "wind": ["wind_speed_ms", "wind_dir_deg"]}
METRICS = [m for group in CHARTS.values() for m in group]
MODELS = {"sarimax": "SARIMAX", "random_forest": "Random Forest", "ridge": "Ridge regression", "lstm": "LSTM",
          "naive": "Same as yesterday"}
WIND_UR = {"north": "شمال", "north-east": "شمال مشرق", "east": "مشرق", "south-east": "جنوب مشرق", "south": "جنوب",
           "south-west": "جنوب مغرب", "west": "مغرب", "north-west": "شمال مغرب"}


@st.cache_data(ttl=600, show_spinner="Loading the newest forecasts ...")
def load():
    return data.load_everything()


def html(text: str, lang: str = "en") -> None:
    st.markdown(look.block(text, lang), unsafe_allow_html=True)      # look.py escapes every text


def table(rows: pd.DataFrame, names: dict[str, str], **extra) -> None:
    """A table with readable column names. `names` = column -> title, in this order."""
    rows = rows[list(names)].copy()
    if "metric" in rows:
        rows["metric"] = rows["metric"].map(lambda m: charts.LABELS[m][0] if m in charts.LABELS else m)
    for column in {"model", "winner", "used_now"} & set(rows):
        rows[column] = rows[column].map(lambda m: MODELS.get(m, m))
    if "city" in rows:
        rows["city"] = rows["city"].str.capitalize()
    st.dataframe(rows.rename(columns=names), hide_index=True, width="stretch", **extra)


# ---------------------------------------------------------------- the weather
def sky(rain: float, aqi: float, moment, lang: str) -> tuple[str, str]:
    """(picture, word). We have no cloud data, so the page never says "sunny" or "cloudy"."""
    if rain >= .4:
        return "rain", words.SKY[lang]["rain"]
    if aqi > 150:
        return "smog", words.SKY[lang]["smog"]
    return ("sun" if 7 <= local_time(moment).hour < 18 else "moon"), words.SKY[lang]["dry"]


def tv_screen(tables: dict, hours: pd.DataFrame, facts: dict, city: str, now: pd.Timestamp, lang: str) -> None:
    t = words.TEXT[lang]
    seen = data.measured_now(tables["features"], city)
    if seen is not None and now - seen[TIME_COL] <= pd.Timedelta(hours=6) and seen[["temperature_c", "aqi_us"]].notna().all():
        moment, note, temperature, aqi = seen[TIME_COL], t["now"], seen["temperature_c"], seen["aqi_us"]
        rain = 1.0 if seen["precip_mm"] >= 0.1 else 0.0
    else:
        first = hours.iloc[0]
        moment, note, temperature, aqi, rain = hours.index[0], t["forecast_at"], first["temperature_c"], first["aqi_us"], first["rain_probability"]
    icon, dry = sky(rain, aqi, moment, lang)
    comma = words.COMMA[lang]

    peak = hours["aqi_us"].max()
    wind = hours["wind_speed_ms"].max() * 3.6
    direction = facts["wind_from"] if lang == "en" else WIND_UR[facts["wind_from"]]
    up = t["up_to"]
    rows = [
        (t["temperature"], f"{facts['low']} – {facts['high']} °C", ""),
        (t["air"], f"{peak:.0f}", look.tag(words.word("aqi_us", peak, lang), look.AIR[words.aqi_level(peak)])),
        (t["rain"], f"{facts['rain_chance']} %", f"{up} {look.number(format(facts['rain_mm'], 'g') + ' mm')}" if facts["rain_mm"] else ""),
        (t["humidity"], f"{facts['humidity_low']} – {facts['humidity_high']} %", f"{t['mostly']} {words.word('humidity_pct', hours['humidity_pct'].median(), lang).lower()}"),
        (t["sun"], f"{facts['uv']}", words.word("uv_index", facts["uv"], lang)),
        (t["wind"], f"{wind:.0f} km/h", f"{words.word('wind_kmh', wind, lang)}{comma}{direction}")]
    temps = hours["temperature_c"]
    bar = " &nbsp;·&nbsp; ".join(f"{t[name]} {look.number(f'{temps[at]:.0f} °C')} {words.when(at, now, lang)}"
                                 for name, at in (("warmest", temps.idxmax()), ("coldest", temps.idxmin())))
    html(look.tv(words.city_name(get_city(city), lang), f"{words.word('temperature_c', temperature, lang)}{comma}{dry}", icon,
                 f"{temperature:.0f}°", f"{note.format(time=words.when(moment, now, lang))}{comma}{words.ltr(f'AQI {aqi:.0f}')}",
                 rows, f"{t['coming']}: {bar}", f"{words.ltr(f'{local_time(now):%d %b %Y}')}{comma}{words.when(now, now, lang)}"), lang)


def hazards_ahead(coming: pd.DataFrame, alerts: list[dict], city: str) -> list[dict]:
    """The dangers in the numbers on this page (fixed rules) and the alerts of the last run. The same danger counts once."""
    found = {}
    for h in find_hazards(coming[coming["city"] == city]) + alerts:
        if h["hazard"] not in found or h["level"] > found[h["hazard"]]["level"]:
            found[h["hazard"]] = h
    return list(found.values())


def alert_cards(alerts: list[dict], now: pd.Timestamp, lang: str) -> None:
    t = words.TEXT[lang]
    html(look.title(t["alerts"]), lang)
    if not alerts:
        html(f"<div class='fine'>{t['no_alert']}</div>", lang)
    groups = [(g, t[g]) for g in ("public", "sensitive", "outdoor")]
    for a in alerts:
        value = words.ltr(f"{a['value']:g} {a['unit']}")
        html(look.alert(words.alert_words(a, lang), int(a["level"]), t["alert_until"].format(time=words.when(a["ends"], now, lang)),
                        t["worst"].format(time=words.when(a["peak_time"], now, lang), value=value), groups), lang)


def hour_strip(hours: pd.DataFrame, lang: str) -> None:
    boxes = []
    for moment, row in hours.iloc[::3].iterrows():
        icon, _ = sky(row["rain_probability"], row["aqi_us"], moment, lang)
        air = words.aqi_level(row["aqi_us"])
        boxes.append(look.hour(words.short_hour(moment, lang), icon, f"{row['temperature_c']:.0f}°", f"{row['rain_probability']:.0%}",
                               f"AQI {row['aqi_us']:.0f}", look.AIR[air]))
    html(f"<div class='strip'>{''.join(boxes)}</div><p class='small'>{words.TEXT[lang]['steps_note']}</p>", lang)


def chart_rows(tables: dict, hours: pd.DataFrame, city: str, metric: str) -> pd.DataFrame:
    """Measured last 24 hours + forecast next 24 hours of one metric, in the unit people know."""
    coming = data.with_local_time(hours[[metric]].reset_index(), "target_time")
    parts = [pd.DataFrame({"time": coming["time"], "value": coming[metric] * data.SHOWN_AS.get(metric, 1), "kind": "forecast"})]
    if not tables["features"].empty and metric != "rain_probability":
        seen = data.history(tables["features"], city, 1)
        parts.insert(0, pd.DataFrame({"time": seen["time"], "value": seen[metric], "kind": "measured"}))
    return pd.concat(parts, ignore_index=True).sort_values("time")


def alert_limits(metric: str, rows: pd.DataFrame) -> list[tuple[float, str]]:
    """The alert limits that are inside or close to the drawn values."""
    low, high = rows["value"].min(), rows["value"].max()
    room = (high - low) * .3
    result = []
    for rule in (r for r in RULES if r.metric == metric):
        for limit in (x * rule.factor for x in rule.limits):
            if low - room <= limit <= high + room:
                result.append((limit, f"{limit:g}: alert for {rule.hazard}"))
    return result


def report_card(tables: dict, hours: pd.DataFrame, city: str, now: pd.Timestamp, lang: str) -> None:
    t = words.TEXT[lang]
    made = tables["ledger"]["made_at"].max()
    if lang == "ur":
        html(look.title(t["report"]) + look.news(words.city_name(get_city(city), lang), [words.urdu_report(hours, words.city_name(get_city(city), lang), now)],
                                                 t["by_template"].format(time=words.when(made, now, lang))), lang)
    elif not tables["reports"].empty:
        report = tables["reports"].iloc[-1]
        headline, _, body = report["report"].partition("\n")
        note = t["by_llm" if report["written_by"] == "llm" else "by_template"]
        html(look.title(t["report"]) + look.news(headline.strip("# *"), [p.strip() for p in body.split("\n") if p.strip()],
                                                 note.format(time=words.when(report["written_at"], now, lang))))


def weather_page(tables: dict, city: str, now: pd.Timestamp, lang: str) -> None:
    t = words.TEXT[lang]
    coming = data.next_24h(tables, now)
    hours = data.by_hour(coming, city)
    if hours.empty or not set(METRICS) <= set(hours):
        st.info(t["empty"])
        return
    made = tables["ledger"]["made_at"].max()
    late = now - made > pd.Timedelta(hours=8)
    alerts = [a for a in data.active_alerts(tables["state"], now) if a["city"] == city]
    level, answer, lines = words.go_out(hours[METRICS], hazards_ahead(coming, alerts, city), late, now, lang)
    html(look.go_out(t["go_out"], level, answer, lines), lang)
    if late:
        st.warning(t["late"].format(time=words.when(made, now, lang)), icon="⏰")

    tv_screen(tables, hours, city_facts(coming, city), city, now, lang)
    if alerts or level == 0:                # "no danger is expected" must never contradict the answer at the top
        alert_cards(alerts, now, lang)

    cards = [look.card(*need) for need in words.needs(hours, lang, now)]
    clean = words.cleanest_hours(hours)
    if clean:
        start, end, aqi = clean
        cards.append(look.card("air", t["outside"], t["until"].format(a=words.short_hour(start, lang), b=words.short_hour(end, lang)),
                               f"{words.ltr(f'AQI {aqi:.0f}')}{words.COMMA[lang]}{words.word('aqi_us', aqi, lang)}"))
    html(look.title(t["needs"]) + f"<div class='cards'>{''.join(cards)}</div>", lang)

    html(look.title(t["steps"]), lang)
    hour_strip(hours, lang)

    html(look.title(t["chart"]), lang)
    choice = st.radio(t["choose"], list(CHARTS), format_func=t.get, horizontal=True, key=f"chart_{lang}")
    local_now = local_time(now).tz_localize(None)
    for metric in CHARTS[choice]:
        rows = chart_rows(tables, hours, city, metric)
        if len(CHARTS[choice]) > 1:
            st.markdown(f"**{charts.title(metric)}**")
        st.altair_chart(charts.forecast_chart(rows, metric, local_now, alert_limits(metric, rows)), width="stretch")
    html(f"<p class='small'>{t['chart_note']}</p>", lang)
    with st.expander(t["table"]):
        shown = data.with_local_time(hours.reset_index(), "target_time")
        shown = shown.assign(time=shown["time"].dt.strftime("%a %-I %p"), **{m: shown[m] * f for m, f in data.SHOWN_AS.items()})
        st.dataframe(shown[["time", *METRICS]].round(1).rename(columns={"time": "Time", **{m: charts.title(m) for m in METRICS}}),
                     hide_index=True, width="stretch")

    report_card(tables, hours, city, now, lang)
    with st.expander(t["help"]):
        st.markdown(look.block(f"\n\n{words.HELP[lang]}\n\n", lang), unsafe_allow_html=True)


# ---------------------------------------------------------------- behind the forecast
def agents_tab(tables: dict, now: pd.Timestamp) -> None:
    st.write("Four small programs (agents) work one after the other every time new data arrives. Each one passes its result to the next.")
    html("<div class='cards'>" + "".join(
        look.card(icon, name, what, why) for icon, name, what, why in (
            ("sun", "1. Forecast Agent", "Calculates", "The best model of each metric says what comes in the next 24 hours."),
            ("smog", "2. Alert Agent", "Warns", "Fixed limits decide if something is dangerous. A language model only helps with the wording."),
            ("rain", "3. Weather Report Agent", "Writes", "One report per day, and a new one after a new alert."),
            ("air", "4. Drift Agent", "Checks", "Are the models still good? If not, it starts a new training."))) + "</div>")
    alerts, reports, calls, state = (tables[k] for k in ("alerts", "reports", "calls", "state"))
    recent = calls[calls["called_at"] > now - pd.Timedelta(days=1)] if not calls.empty else calls
    st.write("")
    columns = st.columns(4)
    columns[0].metric("Last run", words.when(state["saved_at"].iloc[-1], now, "en") if not state.empty else "never")
    columns[1].metric("Active alerts", len(data.active_alerts(state, now)))
    columns[2].metric("Language model asked (24 h)", len(recent))
    columns[3].metric("Answers not used (24 h)", int((recent["status"] != "ok").sum()) if len(recent) else 0)

    st.subheader("Alerts that were sent")
    if alerts.empty:
        st.info("No alert was sent so far.")
    else:
        table(data.with_local_time(alerts, "issued_at").iloc[::-1],
              {"time": "Sent", "city": "City", "severity": "Level", "hazard": "Danger", "value": "Worst value", "unit": "Unit",
               "public": "For everyone", "sensitive": "For sensitive people", "outdoor": "For outdoor workers", "written_by": "Written by"})
    st.subheader("Weather reports")
    if reports.empty:
        st.info("No report was written so far.")
    else:
        for r in data.with_local_time(reports, "written_at").iloc[::-1].head(5).itertuples():
            with st.expander(f"{r.time:%d %b, %I:%M %p}, reason: {r.reason}, written by: {r.written_by}"):
                st.write(r.report)
    st.subheader("Calls to the language model")
    if calls.empty:
        st.info("The language model was not asked so far.")
    else:
        table(data.with_local_time(calls, "called_at").iloc[::-1].head(200),
              {"time": "Time", "agent": "Agent", "model": "Language model", "status": "Status", "latency_ms": "Milliseconds",
               "response": "Answer", "error": "Error", "prompt": "Question"})


def data_tab(tables: dict, city: str) -> None:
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



def models_tab(tables: dict, now: pd.Timestamp) -> None:
    used = data.models_in_use(data.next_24h(tables, now))
    st.subheader("What drives the forecast?")
    metric = st.selectbox("Forecast of", METRICS, format_func=charts.title)
    top, explained, source = data.top_features(tables["training"], metric)
    if metric in used:
        st.markdown(f"Model behind the current forecast: **{MODELS.get(used[metric], used[metric])}**")
    if used.get(metric) in ("sarimax", "naive"):
        st.info("This model only reads the past of the metric itself, so there are no other inputs to explain.")
    elif top.empty:
        st.info("There is no explanation for this metric yet. It is made by the training pipeline.")
    if not top.empty:
        name = MODELS.get(explained, explained)
        if metric in used and used[metric] != explained:
            st.warning(f"The chart below explains the **{name}** model of the {source}. That is not the model behind the current "
                       "forecast, because every training chooses its own winner.", icon="ℹ️")
        st.altair_chart(charts.importance_chart(top), width="stretch")
        st.caption(f"Explained model: {name} ({source}). A long bar = this input changes the forecast a lot.")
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
        scores = scores.assign(used_now=scores["metric"].map(used).fillna("-"))
        table(scores.round(3), {"metric": "Forecast of", "winner": "Winner in this report", "used_now": "Used now", "rmse": "Error (RMSE)",
                                "naive_rmse": "Error of tomorrow = today", "mae": "Average error (MAE)", "r2": "R²",
                                "better_than_naive": "Better by, newest week", "four_weeks": "Better by, 4 weeks"},
              column_config={"Better by, newest week": percent, "Better by, 4 weeks": percent})
        st.caption("Test days of the saved training report. Negative = the simple guess was better.")
    training = tables["training"]
    if not training.empty:
        st.markdown("**Newest training runs**")
        table(data.with_local_time(training, "trained_at").iloc[::-1].head(40).round(3),
              {"time": "Trained", "metric": "Forecast of", "winner": "Winner", "val_rmse": "Error (RMSE)", "naive_rmse": "Error of tomorrow = today",
               "skill": "Better by", "registered": "Used from then on", "reason": "Reason"})


def checks_tab(tables: dict) -> None:
    drift = tables["drift"]
    st.subheader("Do the models still fit the weather?")
    if drift.empty:
        st.info("No drift check was logged so far. It needs a registered model.")
    else:
        latest = data.latest_drift(drift)
        events = latest[latest["is_drift"]]
        if events.empty:
            st.success(f"All {len(latest)} checks are below their limits.", icon="✅")
        else:
            st.warning(f"{len(events)} of {len(latest)} checks are above their limit. Action: {events['action'].iloc[0]}.", icon="⚠️")
            st.write("This is called drift: the last 7 days look different from the days the models learned from. The usual reason is "
                     "the season, for example the first cold and dry week of winter. It can also be a broken source. In both cases "
                     "the answer is a new training with newer data.")
        for kind, text in (("data", "Does the weather of the last 7 days look like the training data?"),
                           ("model", "Are the forecasts as good as in the test before?")):
            part = latest[latest["drift_type"] == kind]
            if not part.empty:
                st.markdown(f"**{text}**")
                st.altair_chart(charts.drift_chart(part), width="stretch")
        if drift["is_drift"].any():
            st.markdown("**All drift events**")
            table(data.with_local_time(drift[drift["is_drift"]], "checked_at").iloc[::-1].head(200).round(2),
                  {"time": "Time", "drift_type": "Type", "city": "City", "metric": "Value", "details": "What changed", "score": "Score",
                   "threshold": "Limit", "action": "Action"})

    st.subheader("How good were the finished forecasts?")
    finished = data.accuracy(tables["ledger"], tables["features"])
    if finished.empty:
        st.info("A forecast can be checked 24 hours after it was made. Come back tomorrow.")
    else:
        table(finished.round(2), {"metric": "Forecast of", "finished": "Checked hours", "our_error": "Our error",
                                  "naive_error": "Error of tomorrow = today", "validation_error": "Expected error"})
        st.caption("Average distance between the forecast made 24 hours before and the measurement, in °C, %, mm, m/s or AQI points. The "
                   "weather page is closer in the first hours, because it corrects the forecast with the newest measurement.")

    st.subheader("Failed agent calls")
    calls = tables["calls"]
    failed = calls[calls["status"] != "ok"] if not calls.empty else calls
    if failed.empty:
        st.success("No failed calls.", icon="✅")
    else:
        st.caption("failed = API error, rejected = the answer did not pass our check, skipped = not asked. "
                   "In all three cases people got the template text.")
        table(data.with_local_time(failed, "called_at").iloc[::-1].head(200),
              {"time": "Time", "agent": "Agent", "model": "Language model", "status": "Status", "error": "Error",
               "latency_ms": "Milliseconds", "response": "Answer"})
    if not tables["state"].empty:
        broken = tables["state"][tables["state"]["errors"] != ""]
        if not broken.empty:
            st.markdown("**Runs with an error**")
            table(data.with_local_time(broken, "saved_at").iloc[::-1], {"time": "Time", "errors": "Error"})


def behind_page(tables: dict, city: str, now: pd.Timestamp) -> None:
    html(look.title(PLACES["behind"]))
    tabs = st.tabs(["The agents", "The data (EDA)", "The models (SHAP)", "Drift and failures"])
    with tabs[0]:
        agents_tab(tables, now)
    with tabs[1]:
        data_tab(tables, city)
    with tabs[2]:
        models_tab(tables, now)
    with tabs[3]:
        checks_tab(tables)


def main() -> None:
    now = pd.Timestamp(os.getenv("DASHBOARD_NOW") or pd.Timestamp.now(tz="UTC"))    # fixed time for tests only
    left, middle, right, last = st.columns([5, 3, 3, 2], vertical_alignment="center")
    place = left.radio("Page", list(PLACES), format_func=PLACES.get, horizontal=True, key="place", label_visibility="collapsed")
    city = middle.radio("City", ACTIVE_CITIES, format_func=lambda c: get_city(c).name, horizontal=True, key="city", label_visibility="collapsed")
    lang = right.radio("Language", list(words.LANGUAGES), format_func=words.LANGUAGES.get, horizontal=True, key="language", label_visibility="collapsed")
    st.markdown(look.css(last.toggle("Large text", key="large")), unsafe_allow_html=True)

    tables, problems = load()
    if problems:
        st.error("Some data could not be loaded: " + ", ".join(problems) + ". Please try again in some minutes.")
    if place == "weather":
        weather_page(tables, city, now, lang)
    else:
        behind_page(tables, city, now)
    html(f"<p class='small'>{words.TEXT[lang]['official']}</p>", lang)


main()
