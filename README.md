# AgentWeather

Agentic multi-metric weather and air-quality forecasting system (24 h ahead) for **Karachi and Lahore**.
Built during the 10Pearls SHINE Internship, Cohort 10. Work in progress.

## Status

| Part | Status |
|---|---|
| Ingestion: Open-Meteo, OpenWeather, optional AQICN, multi-city, current + history | Done, tested offline, live snapshot and 90-day backfill ready |
| Cleaning, fusion, imputation | Done: `reports/imputation_strategy.md` |
| Features + 24 h targets + row flags | Done: `reports/features_and_targets.md` |
| Storage gateway: local Parquet or Hopsworks, one file/group per feature group | Local and Hopsworks round-trip verified (insert, read-back, upsert) |
| Hourly pipeline (code + workflow) | Running on GitHub Actions; refills hours that the scheduler missed |
| EDA for all metrics | Done: `notebooks/01`-`03`, plots in `reports/eda` |
| Models: naive, SARIMAX, Ridge, RandomForest, LSTM | Done: `reports/model_comparison.md` |
| Best-model selection + registry, SHAP | Done and tested locally; the Hopsworks registry needs its first live run |
| Daily training workflow | Written: `training.yml`; needs its first live run |
| Agents, drift, dashboard | Next phase |

## Data sources

| Source | Used for | Notes |
|---|---|---|
| Open-Meteo | Weather and air quality: history (up to 92 days) and current | No key. Model output, not station readings |
| OpenWeather | Current weather; current and historical air pollution | Free key. Historical weather is not free |
| AQICN (WAQI) | Optional current AQI from a nearby station | Skipped if the station is far (> 50 km) or older than 6 h; never stored |

## Model results

Improvement of the best model over the naive baseline ("tomorrow = now"), measured in RMSE.
The winner is chosen on 14 validation days; the 7 test days come later and are not used for any choice.

| Metric | Winner | Validation | Test |
|---|---|---|---|
| temperature_c | random_forest | +2 % | -1 % |
| humidity_pct | random_forest | +9 % | 0 % |
| precip_mm | lstm | +25 % | +46 % |
| rain_probability | ridge | +25 % | +34 % |
| uv_index | random_forest | +1 % | +1 % |
| wind_speed_ms | lstm | +10 % | +7 % |
| wind_dir_deg | ridge | +4 % | +7 % |
| aqi_us | ridge | +14 % | +14 % |

- AQI, wind and rain improve in both periods. For temperature, humidity and UV the test week shows **no real gain** over the
  baseline: these values are almost the same 24 h later, so the baseline is already strong.
- The rain gain mostly shows that copying the last day is a bad rain forecast. R2 is near 0, so rain is still weak.
- A model is registered only if it beats the naive baseline and the current model. The registered version is trained again
  on all labelled rows with the same settings.

## Known limitations and decisions
- **AQICN is optional.** The stations returned were outside the 50 km limit for Karachi and Lahore (once an Ahmedabad station, about 590 km away). Such readings are skipped with a warning, never merged, and AQICN columns are never stored (API terms).
- **Riyadh was removed.** In a 7-day sample its Open-Meteo US AQI reached 2745 (the scale ends at 500) and PM10 3263 ug/m3, while OpenWeather PM2.5 peaked near 106 against 602. The cleaning step marks such values missing (143 of 168 AQI hours).
- **Sources disagree** (e.g. Lahore PM2.5 mean 70 vs 125 ug/m3) and use different AQI scales (OpenWeather 1-5, US 0-500), so OpenWeather air columns are kept separately, not averaged. The AQI target is Open-Meteo's US AQI.
- **Only three autumn months of data**: no summer heat, no monsoon, 126 rainy hours. Results can change in other seasons.
- **GitHub starts "hourly" jobs only every 3 to 8 hours.** The job used to store just the newest hour, so holes made the 24 h lags empty and no feature rows were saved from about 21 December. Each run now refills the missing hours of the last 4 days. Older holes need the "Backfill history" workflow.
- **Open-Meteo `past_days` is limited to 92 days.** Longer history needs its archive endpoint.
- **Hopsworks on Windows:** Login works, but a Windows Application Control policy blocks a native DLL needed by `get_feature_store()`. Local development uses Parquet; Hopsworks writes, reads, and upserts are verified on Linux via GitHub Actions (`hopsworks_check.yml`).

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
python -m scripts.run_training_pipeline                              # train, compare, register, SHAP (about 1 minute)
```

## Layout
- `src/ingestion` — fetchers, snapshot, backfill
- `src/preprocessing` — cleaning, features
- `src/forecasting` — models, evaluation, registry, SHAP
- `src/storage` — store, schemas
- `src/utils` — config, cities, http, time
- `scripts` — pipelines and helpers
- `notebooks` — EDA, feature analysis, model experiments
- `tests` — offline unit and integration tests
- `reports` — methodology and schema documentation

## Note
An AI assistant (Claude) helped with parts of the code and documentation.
