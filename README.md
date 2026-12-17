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
| Hourly pipeline (code + workflow) | Code + offline tests done; ready for live scheduled runs |
| Models, agents, drift, dashboard, daily training | Next phase |

## Data sources

| Source | Used for | Notes |
|---|---|---|
| Open-Meteo | Weather and air quality: history (up to 92 days) and current | No key. Model output, not station readings |
| OpenWeather | Current weather; current and historical air pollution | Free key. Historical weather is not free |
| AQICN (WAQI) | Optional current AQI from a nearby station | Skipped if the station is far (> 50 km) or older than 6 h; never stored |

## Known limitations and decisions
- **AQICN is optional.** The stations returned were outside the 50 km limit for Karachi and Lahore (once an Ahmedabad station, about 590 km away). Such readings are skipped with a warning, never merged, and AQICN columns are never stored (API terms).
- **Riyadh was removed.** In a 7-day sample its Open-Meteo US AQI reached 2745 (the scale ends at 500) and PM10 3263 ug/m3, while OpenWeather PM2.5 peaked near 106 against 602. The cleaning step marks such values missing (143 of 168 AQI hours).
- **Sources disagree** (e.g. Lahore PM2.5 mean 70 vs 125 ug/m3) and use different AQI scales (OpenWeather 1-5, US 0-500), so OpenWeather air columns are kept separately, not averaged. The AQI target is Open-Meteo's US AQI.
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
```

## Layout
- `src/ingestion` — fetchers, snapshot, backfill
- `src/preprocessing` — cleaning, features
- `src/storage` — store, schemas
- `src/utils` — config, cities, http, time
- `scripts` — pipelines and helpers
- `tests` — offline unit and integration tests
- `reports` — methodology and schema documentation
