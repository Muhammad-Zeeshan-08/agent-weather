# Missing-value and fusion strategy (Day 3)

This file is generated from the constants in `src/preprocessing/cleaning.py`, so it matches the code.

## Source fusion
| Group | Rule |
|---|---|
| Weather (temperature, humidity, rain, rain probability, UV, wind) | Open-Meteo is the single primary source. It is the only source with history AND live data. |
| Air quality (US AQI, PM2.5, PM10, NO2, O3, SO2, CO) | Open-Meteo is primary; `aqi_us` is the AQI target (0-500 scale). |
| OpenWeather air pollution (`*_ow`) | Kept as SEPARATE columns, never averaged: its levels differ strongly from Open-Meteo. |
| OpenWeather current weather, AQICN | Not model columns (current-only data). AQICN is never stored. |

Open-Meteo raw name -> clean name: `temp_om`->`temperature_c`, `humidity_om`->`humidity_pct`, `precip_om`->`precip_mm`, `precip_prob_om`->`precip_prob_pct`, `uv_om`->`uv_index`, `wind_speed_om`->`wind_speed_ms`, `wind_dir_om`->`wind_dir_deg`, `us_aqi_om`->`aqi_us`, `pm25_om`->`pm25`, `pm10_om`->`pm10`, `no2_om`->`no2`, `o3_om`->`o3`, `so2_om`->`so2`, `co_om`->`co`.

## Cleaning steps (in order)
1. **Validate**: city + timezone-aware UTC time are required; duplicate (city, hour) rows are removed (last one wins).
2. **Hourly grid**: every city gets a row for every hour between its first and last observation.
3. **Plausibility**: values outside the range below are physically impossible or not valid on the scale -> set to NaN and counted.
4. **Impute**: only gaps up to the limit AND with a real value on both sides are filled. Longer gaps stay empty (never partly filled). The first and last hours are never extrapolated.
5. **Flags**: `n_imputed` = how many values of that hour were filled; `is_complete` = all target columns have a value.

## Rules per column
| Column | Method | Max gap | Valid range |
|---|---|---|---|
| `temperature_c` | linear | 3 h | -50 to 60 |
| `humidity_pct` | linear | 3 h | 0 to 100 |
| `uv_index` | linear | 3 h | 0 to 20 |
| `wind_speed_ms` | linear | 3 h | 0 to 75 |
| `wind_dir_deg` | circular | 3 h | 0 to 360 |
| `precip_mm` | ffill | 3 h | 0 to 200 |
| `precip_prob_pct` | ffill | 3 h | 0 to 100 |
| `aqi_us` | linear | 6 h | 0 to 500 |
| `pm25` | linear | 6 h | 0 to 1000 |
| `pm10` | linear | 6 h | 0 to 2000 |
| `no2` | linear | 6 h | 0 to 1000 |
| `o3` | linear | 6 h | 0 to 1000 |
| `so2` | linear | 6 h | 0 to 1000 |
| `co` | linear | 6 h | 0 to 50000 |
| `aqi_ow` | ffill | 3 h | 1 to 5 |
| `pm25_ow` | linear | 6 h | 0 to 1000 |
| `pm10_ow` | linear | 6 h | 0 to 2000 |
| `no2_ow` | linear | 6 h | 0 to 1000 |
| `o3_ow` | linear | 6 h | 0 to 1000 |
| `so2_ow` | linear | 6 h | 0 to 1000 |
| `co_ow` | linear | 6 h | 0 to 50000 |

Method meaning: **linear** = straight line between the last and the next real value; **ffill** = repeat the last real value; **circular** = interpolate sin/cos, then convert back to degrees (350 -> 10 goes through 0, not 180).
