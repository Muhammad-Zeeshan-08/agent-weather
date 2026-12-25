# AgentWeather

Agentic multi-metric weather and air-quality forecasting system (24 h ahead) for **Karachi and Lahore**.
Built during the 10Pearls SHINE Internship, Cohort 10. Work in progress.

## Status

| Part | Status |
|---|---|
| Ingestion: Open-Meteo, OpenWeather, optional AQICN, multi-city, current + history | Done, tested offline, live snapshot and 90-day backfill ready |
| Cleaning, fusion, imputation | Done: `reports/imputation_strategy.md` |
| Features + 24 h targets + row flags | Done: `reports/features_and_targets.md` |
| Storage gateway: local Parquet or Hopsworks, one file/group per feature group | Local Parquet: tested. Hopsworks: **not currently verified**, the latest round-trip check failed (see "Known limitations") |
| Hourly pipeline (code + workflow) | Running on GitHub Actions. The refill of missed hours is tested offline; it still needs a successful live run |
| EDA for all metrics | Done: `notebooks/01`-`03`, plots in `reports/eda` |
| Models: naive, SARIMAX, Ridge, RandomForest, LSTM | Done: `reports/model_comparison.md` |
| Best-model selection + registry, SHAP of the winners | Done and tested locally; the Hopsworks registry needs its first live run |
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
- **The Hopsworks integration is not currently verified.** The round-trip check (`hopsworks_check.yml`: insert, read back, upsert) has passed before, on 16 December 2026 and last on 17 December at 08:25 UTC. None of the five later runs that day passed: two failed and three stopped at the 10-minute limit. In the latest run (17 December, 13:56 UTC) the insert was read back, but the upsert was not. The cause is not known yet. The check must pass again before the Hopsworks jobs are relied on.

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
