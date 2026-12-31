# Agent performance

Written by `scripts/evaluate_agents.py`. Do not edit by hand.

## Alert quality, 20 Nov to 17 Dec 2026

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
