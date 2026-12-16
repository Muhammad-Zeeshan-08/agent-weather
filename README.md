# AgentWeather
Agentic multi-metric weather and AQI forecasting system for Karachi.
Work in progress. Built during the 10Pearls SHINE Internship, Cohort 10.

## Day 2 Limitations
* **AQICN Station Availability:** The returned AQICN stations were outside the configured 50 km distance limit for Karachi and Lahore. The optional AQICN integration safely skips these readings and logs warnings without interrupting the main ingestion pipeline.
* **Open-Meteo Historical Lookback:** The Open-Meteo Forecast API's `past_days` parameter has a maximum lookback of 92 days. Historical backfill is currently constrained by this API limit.
* **Hopsworks Integration:** Hopsworks authentication succeeds, but Feature Store initialization is not yet working in the current Windows environment. Local Parquet storage is currently used as the fallback backend. Hopsworks Feature Store integration remains pending verification.