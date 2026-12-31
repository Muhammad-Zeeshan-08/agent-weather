# AgentWeather

Agentic multi-metric weather and air-quality forecasting system (24 h ahead) for **Karachi and Lahore**.
Built during the 10Pearls SHINE Internship, Cohort 10.

![Dashboard](reports/dashboard/forecast.png)
![Dashboard in Urdu](reports/dashboard/urdu.png)

*The weather page with a replay of saved data (17 December 2026). It speaks English and Urdu. The technical part (agents, EDA, SHAP, drift) is one click away under "Behind the forecast".*

## How it works

```mermaid
flowchart LR
    A[Weather and air APIs] -->|every hour| B[Clean + features]
    B --> C[(Feature Store)]
    C -->|every day| D[Train 4 model families]
    D --> E[(Model Registry)]
    C --> F[Forecast Agent]
    E --> F
    F --> G[Alert Agent]
    G --> H[Weather Report Agent]
    G --> I[Drift Agent]
    H --> I
    I -->|drift| D
    F & G & H & I --> J[(Ledger + logs)]
    J --> K[Dashboard]
```

The full story with results, problems and limits: **[reports/final_report.md](reports/final_report.md)**

## Status

| Part | Status |
|---|---|
| Ingestion, 90-day backfill, features, Hopsworks Feature Store | Done, ran live on GitHub Actions on 31 December 2026 |
| Refill of missed hours | Done, tested offline. The live run had no missing hours |
| EDA for all metrics | Done: `notebooks/01`-`03`, plots in `reports/eda` |
| Models: naive, SARIMAX, Ridge, RandomForest, LSTM; registry; SHAP | Done and tested locally: `reports/model_comparison.md`. First live training run is open |
| Four agents in one LangGraph graph, ledger, call log, drift log | First live run on 31 December 2026: forecasts (naive, no model registered yet), alerts, report and logs on Hopsworks worked, 4 of 4 Groq answers used. The job was red because the project had no Models dataset; fixed. The second run was green, but the saved state was missing, so the agents started without memory; fixed, the next run is open |
| Drift starts the training workflow | Done, tested offline |
| Dashboard | Done, runs locally. Deployment is open |

## Data sources

| Source | Used for | Notes |
|---|---|---|
| Open-Meteo | Weather and air quality: history (up to 92 days) and current | No key. Model output, not station readings |
| OpenWeather | Current weather; current and historical air pollution | Free key. Historical weather is not free |
| AQICN (WAQI) | Optional current AQI from a nearby station | Skipped if the station is far (> 50 km) or older than 6 h; never stored |

## Model results

Improvement of the best model over the naive baseline ("tomorrow = now"), measured in RMSE.
The winner is chosen on 14 validation days; the test days come later. "4 test weeks" repeats the whole comparison,
including the choice of the winner, with all dates moved back by 1, 2 and 3 weeks.

| Metric | Winner now | Validation | Newest test week | 4 test weeks | Worst week |
|---|---|---|---|---|---|
| temperature_c | random_forest | +2 % | -1 % | +1 % | -2 % |
| humidity_pct | random_forest | +8 % | 0 % | +3 % | 0 % |
| precip_mm | lstm | +25 % | +46 % | +23 % | +9 % (2 weeks without rain) |
| rain_probability | ridge | +25 % | +34 % | +22 % | +13 % (2 weeks without rain) |
| uv_index | ridge | +1 % | +2 % | +1 % | +1 % |
| wind_speed_ms | lstm | +10 % | +7 % | +8 % | -2 % |
| wind_dir_deg | lstm | +3 % | +10 % | +4 % | -2 % |
| aqi_us | lstm | +9 % | +18 % | +3 % | **-50 %** |

- **The AQI gain is not stable.** The newest week looks good, but two weeks earlier the chosen model was much worse than the
  baseline. More history is needed before the AQI model can be trusted.
- Wind speed improves by 8 % over four weeks. Temperature, humidity and UV are almost the same 24 h later, so the baseline is
  already strong and the gain is small.
- The rain gain mostly shows that copying the last day is a bad rain forecast. R2 is near 0, so rain is still weak.
- R2 over both cities looks too good for AQI (0.76), because Lahore always has more smog. Inside each city it is -0.17
  (Karachi) and 0.12 (Lahore). `reports/model_comparison.md` lists every winner per city.
- All models are scored on the same rows. A model that cannot predict at least 80 % of them is left out.
- A new model replaces the registered one only if its validation RMSE is smaller on the same validation rows (and it beats
  the naive baseline). An equal or worse score, or only newer training data, changes nothing. To make this fair, each version
  also stores a copy that was trained without the validation days, and every training run scores that copy again.
- SHAP explains the model that won each metric (`reports/shap`). For the LSTM the values are an estimate.

## Known limitations and decisions
- **AQICN is optional.** The stations returned were outside the 50 km limit for Karachi and Lahore (once an Ahmedabad station, about 590 km away). Such readings are skipped with a warning, never merged, and AQICN columns are never stored (API terms).
- **Riyadh was removed.** In a 7-day sample its Open-Meteo US AQI reached 2745 (the scale ends at 500) and PM10 3263 ug/m3, while OpenWeather PM2.5 peaked near 106 against 602. The cleaning step marks such values missing (143 of 168 AQI hours).
- **Sources disagree** (e.g. Lahore PM2.5 mean 70 vs 125 ug/m3) and use different AQI scales (OpenWeather 1-5, US 0-500), so OpenWeather air columns are kept separately, not averaged. The AQI target is Open-Meteo's US AQI.
- **Only three autumn months of data**: no summer heat, no monsoon, 126 rainy hours. Results can change in other seasons.
- **GitHub starts "hourly" jobs only every 3 to 8 hours.** The job used to store just the newest hour, so holes made the 24 h lags empty and no feature rows were saved from about 21 December. Each run now tries to refill the missing hours of the last 4 days, with Open-Meteo alone if OpenWeather history does not answer, and fails if a city has no fresh forecast row. Tested offline; the one live run before this fix refilled nothing, because OpenWeather timed out. Older holes need the "Backfill history" workflow.
- **Open-Meteo `past_days` is limited to 92 days.** Longer history needs its archive endpoint.
- **Hopsworks on Windows:** Login works, but a Windows Application Control policy blocks a native DLL needed by `get_feature_store()`. Local development uses Parquet; Hopsworks is used from Linux on GitHub Actions.
- **Hopsworks is slow to show new rows.** The round-trip check failed several times on 17 December 2026 and passed on 31 December, but the update was visible only at the 6th of 8 tries. The agents therefore wait up to 8 minutes for the newest hour.
- **Alerts miss some hazards.** In a replay of 4 weeks the AQI alerts found 96 % of the bad days, but only 62 % of the cold and 12 % of the very dry days were announced. See `reports/agent_performance.md`.
- **Forecasts are made 24 hours ahead, so the near hours know nothing about today.** They are corrected with the newest measurement (`src/forecasting/near_term.py`). In the replay the AQI error 1 to 3 hours ahead fell from 22 to 4 points; after 12 hours the effect is small. The ledger keeps the uncorrected values. For very dry air the correction finds more cases (recall 11 % to 62 %) but gives more false alarms (precision 100 % to 66 %).
- **Drift detection is slow.** It compares whole weeks, so a broken sensor is found after 5 to 7 days or not at all.

## Setup
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
copy .env.example .env        # fill in your keys; never commit .env
```

## Run
```powershell
python -m pytest -q
python -m src.ingestion.historical_backfill --days 90 --save-store   # raw history (+ raw feature group)
python -m scripts.run_feature_pipeline                               # clean -> features + targets (files)
python -m scripts.run_feature_pipeline --save-store                  # ...and save to the features group
python -m scripts.run_hourly_pipeline                                # the hourly job (live APIs)
python -m scripts.run_training_pipeline                              # train, compare, register, SHAP (about 3 minutes)
python -m scripts.run_agents                                         # forecast, alerts, weather report, drift check
python -m scripts.evaluate_agents                                    # backtest of alerts and drift (some minutes)
streamlit run dashboard/app.py                                       # dashboard on http://localhost:8501
```

The agents need a fresh feature row, so run the backfill and the feature pipeline (or the hourly job) before `run_agents`.
Without `GROQ_API_KEY` the alerts and the report use the template texts.

## GitHub Actions
| Workflow | When | Needs |
|---|---|---|
| Hourly pipeline (ingestion, then agents) | every hour if the variable `HOURLY_ENABLED` is `true` | secrets `OPENWEATHER_API_KEY`, `HOPSWORKS_API_KEY`, `HOPSWORKS_PROJECT_NAME`, `GROQ_API_KEY` |
| Training pipeline | daily if `TRAINING_ENABLED` is `true`, and when the Drift Agent starts it | the two Hopsworks secrets |
| Backfill history, Hopsworks round-trip check | by hand | see the workflow files |
| Tests | every pull request | nothing |

## Deploy the dashboard
[Streamlit Community Cloud](https://share.streamlit.io): new app from this repository, main file `dashboard/app.py`, Python 3.11, and under "Secrets":
```toml
STORAGE_BACKEND = "hopsworks"
HOPSWORKS_API_KEY = "..."
HOPSWORKS_PROJECT_NAME = "..."
```

## Layout
- `src/ingestion` — fetchers, snapshot, backfill
- `src/preprocessing` — cleaning, features
- `src/forecasting` — models, evaluation, registry, SHAP
- `src/agents` — the four agents, the graph, hazard rules, LLM client
- `src/monitoring` — shared state, drift calculations, GitHub trigger
- `src/storage` — store, schemas, log tables
- `src/utils` — config, cities, http, time
- `scripts` — pipelines and helpers
- `dashboard` — Streamlit app
- `notebooks` — EDA, feature analysis, model experiments
- `tests` — offline unit and integration tests
- `reports` — methodology and schema documentation

## Note
An AI assistant (Claude) helped with parts of the code and documentation.
