"""
dashboard/charts.py
-------------------
All charts of the dashboard (Altair). Rules: measured = grey, forecast = blue, one axis per chart.
"""
from __future__ import annotations

import altair as alt
import pandas as pd

INK, GREY, BLUE, RED = "#14183a", "#7d8296", "#2f5fd0", "#dc3c3d"

# metric -> (title, unit, decimals)
LABELS = {
    "aqi_us": ("Air quality (AQI)", "", 0), "temperature_c": ("Temperature", "°C", 1),
    "precip_mm": ("Rain amount", "mm", 1), "rain_probability": ("Chance of rain", "%", 0),
    "humidity_pct": ("Humidity", "%", 0), "uv_index": ("UV index", "", 1),
    "wind_speed_ms": ("Wind speed", "km/h", 0), "wind_dir_deg": ("Wind direction", "°", 0),
    "pm25": ("PM2.5", "µg/m³", 0),
}
COMPASS = "datum.value == 0 ? 'N' : datum.value == 90 ? 'E' : datum.value == 180 ? 'S' : datum.value == 270 ? 'W' : 'N'"


def title(metric: str) -> str:
    name, unit, _ = LABELS[metric]
    return f"{name} ({unit})" if unit else name


def _finish(chart, height: int):
    return (chart.properties(height=height, background="transparent").configure_view(strokeWidth=0)
            .configure_axis(grid=True, gridColor="#ececec", domainColor="#cfcfcf", tickColor="#cfcfcf",
                            labelColor="#3d456f", titleColor="#3d456f", labelFontSize=13, titleFontSize=13)
            .configure_legend(labelColor=INK, title=None, orient="top"))


def forecast_chart(rows: pd.DataFrame, metric: str, now: pd.Timestamp, limits_shown: list[tuple[float, str]] = ()):
    """rows: time, value, kind ('measured' / 'forecast'). limits_shown: (value, text) of the alert limits that are near the data."""
    limits = {"wind_dir_deg": [0, 360], "rain_probability": [0, 100], "humidity_pct": [0, 100]}
    axis = alt.Axis(title=None, tickCount=4)
    if metric == "wind_dir_deg":
        axis = alt.Axis(title=None, values=[0, 90, 180, 270, 360], labelExpr=COMPASS)
    if metric in limits:
        scale = alt.Scale(domain=limits[metric])
    elif metric in ("precip_mm", "uv_index"):       # 0.0008 mm of rain must not look like a storm
        scale = alt.Scale(domain=[0, max(3 if metric == "uv_index" else 1, rows["value"].max())])
    else:
        scale = alt.Scale(zero=metric != "temperature_c", nice=True)
    base = alt.Chart(rows).encode(
        x=alt.X("time:T", title=None, axis=alt.Axis(format="%-I %p", tickCount=5, grid=False)),
        y=alt.Y("value:Q", axis=axis, scale=scale),
        color=alt.Color("kind:N", scale=alt.Scale(domain=["measured", "forecast"], range=[GREY, BLUE]), legend=None),
        tooltip=[alt.Tooltip("time:T", title="Time", format="%a %-I %p"), alt.Tooltip("kind:N", title="Type"),
                 alt.Tooltip("value:Q", title=title(metric), format=f".{LABELS[metric][2]}f")])
    # an angle jumps from 359 to 0 degrees, and a line would draw a wall there. So only dots for wind direction
    marks = base.mark_point(filled=True, size=28) if metric == "wind_dir_deg" else (
        base.mark_line(strokeWidth=3) + base.mark_point(filled=True, size=200, opacity=0))
    line = alt.Chart(pd.DataFrame({"time": [now]})).mark_rule(color="#b5b5b5", strokeDash=[3, 3]).encode(x="time:T")
    chart = line + marks
    if limits_shown:
        table = pd.DataFrame(limits_shown, columns=["value", "text"])
        chart += alt.Chart(table).mark_rule(color=RED, strokeWidth=1).encode(y="value:Q")
        chart += alt.Chart(table).mark_text(align="left", dx=4, dy=-7, color=INK, fontSize=12).encode(
            x=alt.value(0), y="value:Q", text="text:N")
    return _finish(chart, 300)


def history_chart(rows: pd.DataFrame, metric: str):
    point = alt.Chart(rows).mark_line(strokeWidth=1.5, color=BLUE).encode(
        x=alt.X("time:T", title=None, axis=alt.Axis(grid=False)),
        y=alt.Y(f"{metric}:Q", title=title(metric), scale=alt.Scale(zero=False)))
    hover = alt.Chart(rows).mark_point(size=60, opacity=0).encode(
        x="time:T", y=f"{metric}:Q", tooltip=[alt.Tooltip("time:T", title="Time", format="%d %b, %-I %p"),
                                              alt.Tooltip(f"{metric}:Q", title=title(metric), format=".1f")])
    return _finish(point + hover, 260)


def distribution_chart(rows: pd.DataFrame, metric: str):
    return _finish(alt.Chart(rows).mark_bar(color=BLUE, cornerRadiusEnd=4, binSpacing=2).encode(
        x=alt.X(f"{metric}:Q", bin=alt.Bin(maxbins=25), title=title(metric), axis=alt.Axis(grid=False)),
        y=alt.Y("count()", title="Hours"),
        tooltip=[alt.Tooltip(f"{metric}:Q", bin=alt.Bin(maxbins=25), title=title(metric)),
                 alt.Tooltip("count()", title="Hours")]), 220)


def daily_cycle_chart(rows: pd.DataFrame, metric: str):
    hourly = rows.assign(hour=rows["time"].dt.hour).groupby("hour")[metric].quantile([.1, .5, .9]).unstack().reset_index()
    hourly.columns = ["hour", "low", "middle", "high"]
    base = alt.Chart(hourly).encode(x=alt.X("hour:Q", title="Hour of the day in Pakistan", axis=alt.Axis(grid=False),
                                            scale=alt.Scale(domain=[0, 23])))
    tip = [alt.Tooltip("hour:Q", title="Hour"), alt.Tooltip("middle:Q", title="Typical", format=".1f"),
           alt.Tooltip("low:Q", title="Low (10 %)", format=".1f"), alt.Tooltip("high:Q", title="High (90 %)", format=".1f")]
    band = base.mark_area(color=BLUE, opacity=0.18).encode(
        y=alt.Y("low:Q", title=title(metric), scale=alt.Scale(zero=False)), y2="high:Q")
    return _finish(band + base.mark_line(color=BLUE, strokeWidth=2).encode(y="middle:Q")
                   + base.mark_point(size=90, opacity=0).encode(y="middle:Q", tooltip=tip), 220)


def importance_chart(rows: pd.DataFrame):
    return _finish(alt.Chart(rows).mark_bar(color=BLUE, cornerRadiusEnd=4, height=14).encode(
        x=alt.X("importance:Q", title="Average push on the forecast (mean |SHAP|)", axis=alt.Axis(tickCount=5)),
        y=alt.Y("feature:N", sort="-x", title=None, axis=alt.Axis(grid=False, labelLimit=220, labelOverlap=False)),
        tooltip=["feature", alt.Tooltip("importance:Q", format=".3f")]), 28 * len(rows) + 40)


def drift_chart(rows: pd.DataFrame):
    """How much of its limit does every check use? 100 % = the limit."""
    rows = rows.assign(share=rows["score"] / rows["threshold"], state=rows["is_drift"].map({True: "drift", False: "ok"}),
                       name=rows["metric"].map(lambda m: LABELS[m][0]) + rows["city"].map(lambda c: "" if c == "all" else f", {c.capitalize()}"))
    bars = alt.Chart(rows).mark_bar(cornerRadiusEnd=4, height=12).encode(
        x=alt.X("share:Q", title="Score as a share of its limit", axis=alt.Axis(format="%", tickCount=6)),
        y=alt.Y("name:N", sort="-x", title=None, axis=alt.Axis(grid=False, labelLimit=220, labelOverlap=False)),
        color=alt.Color("state:N", scale=alt.Scale(domain=["ok", "drift"], range=[BLUE, RED]), legend=alt.Legend()),
        tooltip=["name", "drift_type", alt.Tooltip("score:Q", format=".2f"), alt.Tooltip("threshold:Q", format=".2f"),
                 "state", "details"])
    limit = alt.Chart(pd.DataFrame({"share": [1.0]})).mark_rule(color=INK, strokeDash=[4, 3]).encode(x="share:Q")
    return _finish(bars + limit, 24 * len(rows) + 90)
