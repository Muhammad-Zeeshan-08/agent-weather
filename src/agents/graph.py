"""
src/agents/graph.py
-------------------
The four agents as nodes of ONE LangGraph graph with a shared state.

    START -> forecast -> alert -> weather_report -> drift -> END
                |          |                          ^
                |          +-- no report is due ------+
                +-- no forecasts ---------------------+

The arrows with a condition are "conditional edges": after a node, a small function looks at the state and
returns the name of the next node.
"""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from src.agents.alert_agent import make_alert_agent
from src.agents.drift_agent import drift_agent
from src.agents.forecast_agent import forecast_agent
from src.agents.llm import LanguageModel
from src.agents.state import AgentState
from src.agents.weather_report_agent import make_weather_report_agent, report_reason


def after_forecast(state: AgentState) -> str:
    forecasts = state.get("forecasts")
    return "drift" if forecasts is None or forecasts.empty else "alert"


def after_alert(state: AgentState) -> str:
    return "weather_report" if report_reason(state) else "drift"


def build_graph(llm: LanguageModel):
    graph = StateGraph(AgentState)
    graph.add_node("forecast", forecast_agent)
    graph.add_node("alert", make_alert_agent(llm))
    graph.add_node("weather_report", make_weather_report_agent(llm))
    graph.add_node("drift", drift_agent)

    graph.add_edge(START, "forecast")
    graph.add_conditional_edges("forecast", after_forecast, ["alert", "drift"])
    graph.add_conditional_edges("alert", after_alert, ["weather_report", "drift"])
    graph.add_edge("weather_report", "drift")
    graph.add_edge("drift", END)
    return graph.compile()
