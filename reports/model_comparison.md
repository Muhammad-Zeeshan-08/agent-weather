# Model comparison

Written by `scripts/run_training_pipeline.py`. Do not edit by hand.

- **train**: 2952 rows, 2026-09-19 07:00:00+00:00 to 2026-11-23 06:00:00+00:00
- **val**: 636 rows, 2026-11-25 01:00:00+00:00 to 2026-12-08 06:00:00+00:00
- **test**: 336 rows, 2026-12-09 07:00:00+00:00 to 2026-12-16 06:00:00+00:00

Skill = how much smaller the RMSE is than the naive RMSE (0.10 = 10 % better, negative = worse than naive).

## Winners (chosen on validation only)

| Metric | Winner | Val RMSE | Val naive | Val skill | Test RMSE | Test naive | Test skill |
|---|---|---|---|---|---|---|---|
| temperature_c | random_forest | 1.142 | 1.170 | +0.02 | 1.713 | 1.694 | -0.01 |
| humidity_pct | random_forest | 11.511 | 12.580 | +0.08 | 14.899 | 14.897 | -0.00 |
| precip_mm | lstm | 0.067 | 0.089 | +0.25 | 0.093 | 0.171 | +0.46 |
| rain_probability | ridge | 0.134 | 0.177 | +0.25 | 0.211 | 0.318 | +0.34 |
| uv_index | ridge | 0.174 | 0.177 | +0.01 | 0.298 | 0.305 | +0.02 |
| wind_speed_ms | lstm | 0.623 | 0.694 | +0.10 | 0.826 | 0.887 | +0.07 |
| wind_dir_deg | lstm | 64.418 | 66.748 | +0.03 | 66.752 | 74.157 | +0.10 |
| aqi_us | lstm | 28.740 | 31.658 | +0.09 | 20.597 | 25.081 | +0.18 |

## Validation: RMSE / MAE / R2

| Metric | naive | sarimax | ridge | random_forest | lstm |
|---|---|---|---|---|---|
| temperature_c | 1.170 / 0.836 / 0.95 | 1.205 / 0.870 / 0.95 | 1.171 / 0.797 / 0.95 | 1.142 / 0.783 / 0.95 | 1.241 / 0.966 / 0.94 |
| humidity_pct | 12.580 / 7.127 / 0.69 | 12.662 / 7.399 / 0.69 | 11.876 / 6.807 / 0.72 | 11.511 / 7.288 / 0.74 | 12.377 / 8.267 / 0.70 |
| precip_mm | 0.089 / 0.013 / -0.71 | 0.073 / 0.023 / -0.13 | 0.068 / 0.024 / -0.01 | 0.069 / 0.011 / -0.01 | 0.067 / 0.016 / 0.04 |
| rain_probability | 0.177 / 0.031 / -0.70 | 0.136 / 0.044 / 0.01 | 0.134 / 0.043 / 0.03 | 0.136 / 0.030 / 0.00 | 0.134 / 0.031 / 0.03 |
| uv_index | 0.177 / 0.050 / 0.99 | 0.223 / 0.076 / 0.98 | 0.174 / 0.054 / 0.99 | 0.174 / 0.053 / 0.99 | 0.176 / 0.051 / 0.99 |
| wind_speed_ms | 0.694 / 0.527 / 0.41 | 0.663 / 0.516 / 0.46 | 0.667 / 0.491 / 0.46 | 0.667 / 0.499 / 0.45 | 0.623 / 0.464 / 0.52 |
| wind_dir_deg | 66.748 / 49.195 / - | 68.915 / 52.547 / - | 64.792 / 47.647 / - | 65.375 / 47.794 / - | 64.418 / 48.032 / - |
| aqi_us | 31.658 / 22.637 / 0.84 | 31.884 / 22.850 / 0.84 | 28.910 / 21.736 / 0.87 | 40.220 / 29.705 / 0.75 | 28.740 / 20.777 / 0.87 |

## Test: RMSE / MAE / R2

| Metric | naive | sarimax | ridge | random_forest | lstm |
|---|---|---|---|---|---|
| temperature_c | 1.694 / 1.296 / 0.91 | 1.563 / 1.169 / 0.92 | 1.757 / 1.355 / 0.90 | 1.713 / 1.346 / 0.91 | 2.137 / 1.722 / 0.86 |
| humidity_pct | 14.897 / 10.449 / 0.42 | 15.095 / 10.835 / 0.40 | 14.397 / 10.321 / 0.46 | 14.899 / 10.269 / 0.42 | 16.950 / 12.889 / 0.25 |
| precip_mm | 0.171 / 0.042 / -2.47 | 0.091 / 0.028 / 0.03 | 0.092 / 0.020 / -0.00 | 0.093 / 0.019 / -0.02 | 0.093 / 0.016 / -0.03 |
| rain_probability | 0.318 / 0.101 / -1.23 | 0.209 / 0.073 / 0.04 | 0.211 / 0.061 / 0.02 | 0.216 / 0.062 / -0.03 | 0.218 / 0.049 / -0.04 |
| uv_index | 0.305 / 0.083 / 0.96 | 0.323 / 0.110 / 0.95 | 0.298 / 0.093 / 0.96 | 0.301 / 0.096 / 0.96 | 0.305 / 0.086 / 0.96 |
| wind_speed_ms | 0.887 / 0.689 / -0.33 | 0.749 / 0.561 / 0.05 | 0.865 / 0.682 / -0.27 | 0.862 / 0.674 / -0.26 | 0.826 / 0.639 / -0.16 |
| wind_dir_deg | 74.157 / 57.333 / - | 70.182 / 55.218 / - | 71.032 / 53.418 / - | 74.160 / 57.159 / - | 66.752 / 49.378 / - |
| aqi_us | 25.081 / 20.914 / 0.64 | 25.094 / 20.927 / 0.64 | 23.099 / 18.738 / 0.70 | 28.164 / 23.196 / 0.55 | 20.597 / 17.229 / 0.76 |

## Test: the winner in each city

| Metric | Winner | City | RMSE | Skill | R2 |
|---|---|---|---|---|---|
| temperature_c | random_forest | karachi | 1.705 | -0.02 | 0.77 |
| temperature_c | random_forest | lahore | 1.722 | +0.00 | 0.64 |
| humidity_pct | random_forest | karachi | 18.156 | -0.01 | -0.03 |
| humidity_pct | random_forest | lahore | 10.692 | +0.02 | 0.14 |
| precip_mm | lstm | karachi | 0.011 | +0.60 | -0.04 |
| precip_mm | lstm | lahore | 0.131 | +0.45 | -0.05 |
| rain_probability | ridge | karachi | 0.109 | +0.47 | -0.01 |
| rain_probability | ridge | lahore | 0.277 | +0.31 | -0.01 |
| uv_index | ridge | karachi | 0.199 | +0.00 | 0.99 |
| uv_index | ridge | lahore | 0.372 | +0.03 | 0.91 |
| wind_speed_ms | lstm | karachi | 0.923 | +0.12 | -0.31 |
| wind_speed_ms | lstm | lahore | 0.717 | -0.04 | -0.73 |
| wind_dir_deg | lstm | karachi | 68.450 | +0.07 | - |
| wind_dir_deg | lstm | lahore | 65.009 | +0.13 | - |
| aqi_us | lstm | karachi | 18.303 | +0.23 | -0.17 |
| aqi_us | lstm | lahore | 22.660 | +0.14 | 0.12 |

## Is it stable? 4 test weeks

The whole comparison repeated with every date moved back by one test week at a time. Each week has its own winner, chosen on its own validation days. A week without rain has no skill (-).

| Metric | RMSE | Naive RMSE | Skill over all weeks | Skill per week, newest first |
|---|---|---|---|---|
| temperature_c | 1.305 | 1.315 | +0.01 | -0.01 random_forest, -0.02 ridge, +0.11 ridge, +0.09 ridge |
| humidity_pct | 12.933 | 13.296 | +0.03 | -0.00 random_forest, +0.03 random_forest, +0.03 ridge, +0.07 ridge |
| precip_mm | 0.101 | 0.132 | +0.23 | +0.46 lstm, +0.09 random_forest, - lstm, - lstm |
| rain_probability | 0.182 | 0.234 | +0.22 | +0.34 ridge, +0.13 lstm, - random_forest, - random_forest |
| uv_index | 0.240 | 0.243 | +0.01 | +0.02 ridge, +0.01 ridge, +0.03 ridge, +0.01 ridge |
| wind_speed_ms | 0.715 | 0.777 | +0.08 | +0.07 lstm, +0.11 sarimax, -0.02 sarimax, +0.15 sarimax |
| wind_dir_deg | 67.508 | 70.372 | +0.04 | +0.10 lstm, +0.04 lstm, -0.02 lstm, +0.03 random_forest |
| aqi_us | 29.652 | 30.602 | +0.03 | +0.18 lstm, +0.10 random_forest, -0.50 lstm, +0.05 ridge |

`wind_dir_deg` errors are degrees along the shorter way round. For `rain_probability` RMSE is the square root of the Brier score, and R2 near 0 means "no better than always saying the average rain chance".
