# AgentWeather: final report

10Pearls SHINE Internship, Cohort 10 · Muhammad Zeeshan

AgentWeather forecasts temperature, rain (amount and chance), humidity, UV index, wind (speed and direction) and the air
quality index for Karachi and Lahore, 24 hours ahead. Four agents turn the forecasts into alerts and a weather report, and
watch if the models are still good. Everything runs on GitHub Actions, Hopsworks, Groq and Streamlit.

Numbers in this report come from [model_comparison.md](model_comparison.md) and [agent_performance.md](agent_performance.md).
Both files are written by scripts, on 90 days of history up to 17 December 2026.

## 1. Architecture

```mermaid
flowchart TD
    A[Open-Meteo] --> C[Hourly ingestion]
    B[OpenWeather] --> C
    C --> D[Clean, impute, build features]
    D --> E[(Hopsworks Feature Store)]
    E --> F[Daily training: SARIMAX, Ridge, Random Forest, LSTM]
    F --> G[(Model Registry)]
    E --> H[Forecast Agent]
    G --> H
    H --> I[Alert Agent]
    I -->|new alert or once a day| J[Weather Report Agent]
    I -->|nothing new| K[Drift Agent]
    J --> K
    K -->|drift| F
    H & I & J & K --> L[(Forecast Ledger and logs)]
    L --> M[Streamlit dashboard]
    E --> M
```

## 2. Data sources

| Source | Used for |
|---|---|
| Open-Meteo | Weather and air quality, history and current. Main source of every target |
| OpenWeather | Air pollution as extra features, current weather |
| AQICN | Optional. The nearest stations were more than 50 km away, so its values are skipped |

The sources are not averaged. For Lahore their PM2.5 means were 70 and 125 µg/m³, and they use different AQI scales. An average
would be a number that nobody measured. Open-Meteo has priority and the OpenWeather values are separate features.
Open-Meteo values are model output, not station readings. This limits how "true" our target is.

## 3. Missing values

Full rules: [imputation_strategy.md](imputation_strategy.md). In short: impossible values become missing, gaps up to 3 hours are
filled (linear, or circular for wind direction), longer gaps stay empty. Missing hours are fetched again from the history
APIs in the next hourly run. The newest 24 hours have no target yet and are used only for forecasting.

## 4. Models

Every model gets the same time-based split: training, 24 h gap, 14 days validation, 24 h gap, 7 days test. The winner of each
metric has the smallest validation RMSE. It replaces the registered model only if it is better on the same validation rows.
The baseline is naive: the value from 24 hours before the target.

| Metric | Winner | Better than naive, newest test week | Over 4 test weeks |
|---|---|---|---|
| Temperature | Random Forest | -1 % | +1 % |
| Humidity | Random Forest | 0 % | +3 % |
| Rain amount | LSTM | +46 % | +23 % |
| Chance of rain | Ridge | +34 % | +22 % |
| UV index | Ridge | +2 % | +1 % |
| Wind speed | LSTM | +7 % | +8 % |
| Wind direction | LSTM | +10 % | +4 % |
| AQI | LSTM | +18 % | +3 % (one week: -50 %) |

What I learned from this table:

- "Same as yesterday" is hard to beat for temperature, humidity and UV.
- One good week proves little. AQI looks great in the newest week and was much worse than naive two weeks earlier.
- The rain gain is mostly a weak baseline. R2 is near 0 and there were only 126 rainy hours.

SHAP explains the winner of each metric (`reports/shap`, dashboard, "Behind the forecast"). For AQI the strongest inputs are the current AQI,
the city and PM2.5.

## 5. Agents

| Agent | Decision | LLM? | If something fails |
|---|---|---|---|
| Forecast | Best registered model per metric, fills every missing hour of the next 24 | no | naive forecast, marked in the ledger |
| Alert | Fixed limits for all six metrics, three groups of readers | wording only | second model, then template text |
| Weather Report | Runs once a day and after a new alert | wording only | second model, then template text |
| Drift | PSI and error ratio against a limit | no | run becomes red, next run tries again |

The LLM never decides whether there is a danger. Its text is rejected if it contains a number that is not in the facts.

### Alert quality

Replay of 20 November to 17 December: 56 cases (2 cities, 28 days). Rules applied to the forecasts, compared with the same rules
applied to the observed values.

| Hazard | Real cases | Precision | Recall | Naive precision | Naive recall |
|---|---|---|---|---|---|
| Unhealthy air | 46 | 88 % | 96 % | 94 % | 96 % |
| Cold | 8 | 100 % | 62 % | 86 % | 75 % |
| Very humid air | 7 | 75 % | 43 % | 57 % | 57 % |
| Very dry air | 8 | 100 % | 12 % | 78 % | 88 % |

- The AQI alerts work well, but bad air happens on most days, so this is not a hard test. Naive is as good.
- **The other alerts miss too much.** The models are trained for a small average error, so they avoid extreme values, and a
  hazard is an extreme value. For very dry air the simple baseline is clearly better.
- Heat, strong sun, strong wind and heavy rain did not happen in these four weeks. Their rules are tested only with
  made-up values, not with real cases.

### Next hours

A forecast that was made 24 hours ago does not know today's weather. On 31 December the page showed a measured AQI of 88 in Karachi
and then a forecast of 68 for the next hour. Now the difference between the newest measurement and its forecast is added to the
next hours and fades out (AQI after 24 hours, humidity 16, temperature and wind speed 12). Same four weeks, asked every hour:

| Metric | Error 1 to 3 h ahead, before | after | 4 to 12 h, before | after |
|---|---|---|---|---|
| AQI | 22.2 | 4.3 | 22.1 | 12.8 |
| Humidity (%) | 8.1 | 3.5 | 8.1 | 6.9 |
| Temperature (°C) | 0.94 | 0.47 | 0.95 | 0.86 |
| Wind speed (m/s) | 0.55 | 0.38 | 0.55 | 0.54 |

Alerts for the next 6 hours, unhealthy air: precision 87 % to 98 %, recall 92 % to 97 %. Very dry air: recall 11 % to 62 %, but precision
100 % to 66 %. The fading times were chosen with the same weeks, so new weeks can be a little worse. The table in the section above is
about the forecasts 24 hours ahead and did not change.

### Drift detection

- **The textbook PSI limit of 0.25 does not work here.** With a model that is one day old, 71 % of the checks would have been "drift". One
  week of weather is always different from three months. The limit is therefore learned: the live week must be stranger
  than every week in the training data. That leaves 10 %, and about half of those are the real cooling in Lahore.
- **It is slow.** Planted sensor faults (AQI doubled, wind in the wrong unit) were found after 5 to 7 days, because the check
  looks at 7 days together. A sensor that showed 8 °C too much was **not** found: in December it pushed the values back
  towards the warm training data.
- Model drift needs finished forecasts, so its first result comes about two days after the first live run.

### LLM failures

The fallback chain is tested with a fake API: timeouts, invalid JSON, missing texts, invented numbers, missing key.
**First live run (31 December 2026):** 4 calls, 4 answers used. One run is too small for a failure rate. It also showed two holes in the
check: the model wrote numbers as words ("eighty-eight"), which the digit check does not see, and it invented "clear skies" although we have
no cloud data. Both are rejected now.

## 6. Issues and fixes

| Issue | Fix |
|---|---|
| The naive baseline used a value 48 h old and the split had no gap, so early scores were too good | Correct baseline, 24 h gaps, all old scores thrown away |
| GitHub starts "hourly" jobs only every 3 to 8 hours. Holes made the lag features empty, and the job was green although it saved nothing | Refill missing hours, and fail if a city has no fresh forecast row |
| One slow API (OpenWeather history) also blocked the good Open-Meteo data | OpenWeather is optional in the refill, with a time limit |
| Hopsworks shows new rows only after some minutes | The agents wait up to 8 minutes, then use the newest rows they can read |
| Lahore would get the same smog alert 24 times a day | An alert is new only once in 24 h, or when it gets worse |
| Drift would start a new training every hour | At most one training per 12 hours, and none right after the daily one |
| A forecast could be overwritten by a later one, which would make the errors look better | Rows in the ledger never change |
| The forecast for the next hour was made from the data of yesterday, so the line jumped at "now" | Correct the next hours with the newest measurement (`near_term.py`) |
| First live run: a new Hopsworks project has no "Models" dataset, so all eight metrics reported an error | An empty registry means "no model yet"; the first training creates the dataset |
| An alert kept its old text while the forecast had already changed, so one page showed two different numbers | The text is renewed when its numbers no longer fit |

## 7. What is verified and what is not

| Part | Status on 31 December 2026 |
|---|---|
| Hopsworks round trip, 90-day backfill, hourly ingestion | Ran live on GitHub Actions, green |
| Refill of missing hours | Tested offline. The live run had no missing hours to refill |
| Training and Model Registry on Hopsworks | Tested locally only |
| Four agents, drift trigger, GitHub issue | Tested locally and offline only |
| Groq texts | Tested with a fake API only |
| Dashboard | Tested locally. Not deployed yet |

## 8. Next steps

1. Choose alert limits per metric with the replay (for example warn already near the limit), to miss fewer hazards.
2. Add a fast sensor check (jumps, stuck values) next to the 7-day drift check.
3. Collect a full year of data. Three autumn months contain no heatwave and no monsoon.
