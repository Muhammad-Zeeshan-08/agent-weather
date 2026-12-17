# Features, targets and row flags (Day 4)

Generated from `src/preprocessing/feature_engineering.py`, so it matches the code.

## Rules
1. **No leakage**: a feature at hour t uses only hour t or earlier (tested by changing the future and checking the features do not move).
2. **Wind direction is circular**: used and predicted as sin/cos; convert back with `wind_dir_from_sin_cos`.
3. **Targets** are the value 24 hours ahead. `target_rain_24h` is 1 when precipitation is at least 0.1 mm in that hour.
4. **Newest 24 h of each city have no target** but are KEPT: `is_forecast_row` (input of the live forecast).
5. **Training** uses only `is_train_ready` rows (target exists and every feature is present). Splits must be by time, never random.
6. Everything is computed per city; cities never mix.

## Row flags
| Flag | Meaning |
|---|---|
| `is_forecast_row` | one of the newest 24 hours of that city (no target possible) |
| `has_target` | all target columns present |
| `is_train_ready` | has_target and all features present and not a forecast row |
| `is_forecast_ready` | forecast row with all features present |

## Targets (10)
`target_temperature_c_24h`, `target_humidity_pct_24h`, `target_precip_mm_24h`, `target_precip_prob_pct_24h`, `target_rain_24h`, `target_uv_index_24h`, `target_wind_speed_ms_24h`, `target_wind_dir_sin_24h`, `target_wind_dir_cos_24h`, `target_aqi_us_24h`

## Time (9)
`hour`, `day`, `dayofweek`, `month`, `is_weekend`, `hour_sin`, `hour_cos`, `dow_sin`, `dow_cos`

## Current values (wind direction as sin/cos) (22)
`temperature_c`, `humidity_pct`, `precip_mm`, `precip_prob_pct`, `uv_index`, `wind_speed_ms`, `aqi_us`, `pm25`, `pm10`, `no2`, `o3`, `so2`, `co`, `aqi_ow`, `pm25_ow`, `pm10_ow`, `no2_ow`, `o3_ow`, `so2_ow`, `co_ow`, `wind_dir_sin`, `wind_dir_cos`

## Lags (1,3,6,24 h ago) (40)
`temperature_c_lag1`, `temperature_c_lag3`, `temperature_c_lag6`, `temperature_c_lag24`, `humidity_pct_lag1`, `humidity_pct_lag3`, `humidity_pct_lag6`, `humidity_pct_lag24`, `precip_mm_lag1`, `precip_mm_lag3`, `precip_mm_lag6`, `precip_mm_lag24`, `precip_prob_pct_lag1`, `precip_prob_pct_lag3`, `precip_prob_pct_lag6`, `precip_prob_pct_lag24`, `uv_index_lag1`, `uv_index_lag3`, `uv_index_lag6`, `uv_index_lag24`, `wind_speed_ms_lag1`, `wind_speed_ms_lag3`, `wind_speed_ms_lag6`, `wind_speed_ms_lag24`, `aqi_us_lag1`, `aqi_us_lag3`, `aqi_us_lag6`, `aqi_us_lag24`, `pm25_lag1`, `pm25_lag3`, `pm25_lag6`, `pm25_lag24`, `wind_dir_sin_lag1`, `wind_dir_sin_lag3`, `wind_dir_sin_lag6`, `wind_dir_sin_lag24`, `wind_dir_cos_lag1`, `wind_dir_cos_lag3`, `wind_dir_cos_lag6`, `wind_dir_cos_lag24`

## Rolling statistics (strict full windows) (53)
`temperature_c_roll3_mean`, `temperature_c_roll3_std`, `temperature_c_roll6_mean`, `temperature_c_roll6_std`, `temperature_c_roll24_mean`, `temperature_c_roll24_std`, `humidity_pct_roll3_mean`, `humidity_pct_roll3_std`, `humidity_pct_roll6_mean`, `humidity_pct_roll6_std`, `humidity_pct_roll24_mean`, `humidity_pct_roll24_std`, `precip_mm_roll3_mean`, `precip_mm_roll3_std`, `precip_mm_roll6_mean`, `precip_mm_roll6_std`, `precip_mm_roll24_mean`, `precip_mm_roll24_std`, `precip_prob_pct_roll3_mean`, `precip_prob_pct_roll3_std`, `precip_prob_pct_roll6_mean`, `precip_prob_pct_roll6_std`, `precip_prob_pct_roll24_mean`, `precip_prob_pct_roll24_std`, `uv_index_roll3_mean`, `uv_index_roll3_std`, `uv_index_roll6_mean`, `uv_index_roll6_std`, `uv_index_roll24_mean`, `uv_index_roll24_std`, `wind_speed_ms_roll3_mean`, `wind_speed_ms_roll3_std`, `wind_speed_ms_roll6_mean`, `wind_speed_ms_roll6_std`, `wind_speed_ms_roll24_mean`, `wind_speed_ms_roll24_std`, `aqi_us_roll3_mean`, `aqi_us_roll3_std`, `aqi_us_roll6_mean`, `aqi_us_roll6_std`, `aqi_us_roll24_mean`, `aqi_us_roll24_std`, `pm25_roll3_mean`, `pm25_roll3_std`, `pm25_roll6_mean`, `pm25_roll6_std`, `pm25_roll24_mean`, `pm25_roll24_std`, `wind_dir_sin_roll6_mean`, `wind_dir_sin_roll24_mean`, `wind_dir_cos_roll6_mean`, `wind_dir_cos_roll24_mean`, `precip_mm_roll24_sum`

## Rate of change (1 h) (6)
`temperature_c_roc1`, `humidity_pct_roc1`, `wind_speed_ms_roc1`, `uv_index_roc1`, `aqi_us_roc1`, `pm25_roc1`

**Total features: 130**
