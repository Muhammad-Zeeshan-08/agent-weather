# Agent performance

Written by `scripts/evaluate_agents.py`. Do not edit by hand.

## Alert quality of the forecasts 24 hours ahead, 20 Nov to 17 Dec 2026

One case = one city and one day. Same level = share of the real hazards where the severity was right too.

| Hazard | Cases | Real hazards | Alerts | Precision | Recall | Same level | Naive precision | Naive recall |
|---|---|---|---|---|---|---|---|---|
| unhealthy air | 56 | 46 | 50 | 88% | 96% | 78% | 94% | 96% |
| heat | 56 | 0 | 0 | - | - | - | - | - |
| cold | 56 | 8 | 5 | 100% | 62% | 62% | 86% | 75% |
| strong sun | 56 | 0 | 0 | - | - | - | - | - |
| strong wind | 56 | 0 | 0 | - | - | - | - | - |
| heavy rain | 56 | 0 | 0 | - | - | - | - | - |
| very humid air | 56 | 7 | 4 | 75% | 43% | 43% | 57% | 57% |
| very dry air | 56 | 8 | 1 | 100% | 12% | 12% | 78% | 88% |

A dash means that it cannot be calculated: the hazard did not happen, or there was no alert.

## Next hours: correction with the newest measurement

Average absolute error of the same forecasts, seen some hours before. Plain = made 24 hours ahead and never changed. Corrected = what the alerts and the dashboard use (`src/forecasting/near_term.py`).

| Metric | Hours ahead | Plain | Corrected | Smaller by |
|---|---|---|---|---|
| aqi_us | 1 to 3 | 22.19 | 4.27 | 81% |
| aqi_us | 4 to 12 | 22.11 | 12.75 | 42% |
| aqi_us | 13 to 24 | 22.23 | 20.44 | 8% |
| humidity_pct | 1 to 3 | 8.05 | 3.52 | 56% |
| humidity_pct | 4 to 12 | 8.08 | 6.86 | 15% |
| humidity_pct | 13 to 24 | 8.25 | 8.17 | 1% |
| temperature_c | 1 to 3 | 0.94 | 0.47 | 50% |
| temperature_c | 4 to 12 | 0.95 | 0.86 | 10% |
| temperature_c | 13 to 24 | 0.97 | 0.97 | 0% |
| wind_speed_ms | 1 to 3 | 0.55 | 0.38 | 32% |
| wind_speed_ms | 4 to 12 | 0.55 | 0.54 | 3% |
| wind_speed_ms | 13 to 24 | 0.56 | 0.56 | 0% |

Is a limit reached in the next 6 hours? Asked again every hour.

| Hazard | Forecasts | Hours with a hazard ahead | Precision | Recall |
|---|---|---|---|---|
| unhealthy air | plain | 937 | 87% | 92% |
| unhealthy air | corrected | 937 | 98% | 97% |
| very humid air | plain | 65 | 49% | 31% |
| very humid air | corrected | 65 | 50% | 45% |
| very dry air | plain | 80 | 100% | 11% |
| very dry air | corrected | 80 | 66% | 62% |
| cold | plain | 76 | 92% | 61% |
| cold | corrected | 76 | 96% | 70% |

## Drift: complaints on normal days

The data drift check, repeated for each of the last 30 days.

| Age of the model | Checks | Drift with the textbook limit 0.25 | Drift with the learned limit |
|---|---|---|---|
| 1 d | 420 | 71% | 10% |
| 7 d | 420 | 75% | 24% |
| 14 d | 420 | 76% | 33% |

## Drift: planted faults

Reported after this many days with the fault (model 7 days old). "Before" = drift was already reported without the fault, so the case proves nothing.

| Fault | City | Before | 1 d | 3 d | 5 d | 7 d |
|---|---|---|---|---|---|---|
| temperature sensor shows 8 °C too much | Karachi | yes | no | no | no | no |
| temperature sensor shows 8 °C too much | Lahore | yes | no | no | no | no |
| humidity stuck at one value | Karachi | no | no | no | yes | yes |
| humidity stuck at one value | Lahore | yes | yes | yes | yes | yes |
| AQI doubled (wrong unit) | Karachi | no | no | no | no | yes |
| AQI doubled (wrong unit) | Lahore | no | no | no | no | yes |
| wind in km/h instead of m/s | Karachi | no | no | no | no | yes |
| wind in km/h instead of m/s | Lahore | no | no | no | yes | yes |
