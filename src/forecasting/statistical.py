"""
src/forecasting/statistical.py
------------------------------
Statistical family: SARIMAX, one small model per city and target.

SARIMAX = ARIMA + "X" (extra known inputs). In this project the X part is the daily cycle, written as
sin/cos waves of the hour of day (Fourier terms). The usual way, a seasonal ARIMA with period 24,
needs a state of more than 24 numbers and takes minutes per fit. The waves give the same daily
shape in about one second.

    smooth quantities (temperature, humidity, ...)   order (2,1,1): start from the current level
    rain amount and rain yes/no                      order (2,0,1): return to the long-run average

One fit, many forecasts: the parameters are learned on the training period only. Afterwards the
fitted model walks through all hours (Kalman filter) and at every hour t gives its forecast for t+24,
using only the values up to t.
"""
from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.forecasting.baseline import EVENT_TARGETS, current_values
from src.forecasting.evaluation import MODEL_TARGETS
from src.preprocessing.feature_engineering import HORIZON
from src.utils.config import TIME_COL

log = logging.getLogger(__name__)

SMOOTH_ORDER, EVENT_ORDER = (2, 1, 1), (2, 0, 1)
N_WAVES = 3  # waves with periods of 24, 12 and 8 hours


def daily_waves(hours: pd.DatetimeIndex) -> np.ndarray:
    """The X input: a constant plus sin/cos waves of the hour of day."""
    angle = 2 * np.pi * np.asarray(hours.hour) / 24
    cols = [np.ones(len(hours))]
    for k in range(1, N_WAVES + 1):
        cols += [np.sin(k * angle), np.cos(k * angle)]
    return np.column_stack(cols)


def _hourly(table: pd.DataFrame, city: str) -> pd.DataFrame:
    """Observed values of one city with one row per hour (missing hours become NaN)."""
    rows = table[table["city"] == city]
    return current_values(rows).set_axis(pd.DatetimeIndex(rows[TIME_COL])).sort_index().asfreq("h")


def _build(series: pd.Series, order) -> SARIMAX:
    return SARIMAX(series.to_numpy(), exog=daily_waves(series.index), order=order)


def forecast_24h(series: pd.Series, order, params: np.ndarray) -> pd.Series:
    """For every hour t: the forecast of t+24 made with the values up to t.

    The filtered state at t holds everything the model knows. Moving it 24 steps ahead means
    multiplying it 24 times by the transition matrix, then adding the daily wave of hour t+24.
    """
    result = _build(series, order).filter(params)
    ssm = result.model.ssm
    move_24 = np.linalg.matrix_power(ssm["transition"], HORIZON)
    waves = daily_waves(series.index + pd.Timedelta(hours=HORIZON))
    beta = params[:waves.shape[1]]
    values = ssm["design"][0] @ move_24 @ result.filter_results.filtered_state + waves @ beta
    return pd.Series(values, index=series.index)


class SarimaxModel:
    name = "sarimax"

    def __init__(self, targets=MODEL_TARGETS, maxiter: int = 100):
        self.targets, self.maxiter = list(targets), maxiter
        self.params: dict[tuple[str, str], np.ndarray] = {}

    @staticmethod
    def order(target: str):
        return EVENT_ORDER if target in EVENT_TARGETS else SMOOTH_ORDER

    def fit(self, train: pd.DataFrame) -> "SarimaxModel":
        for city in sorted(train["city"].unique()):
            observed = _hourly(train, city)
            for target in self.targets:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")  # start-value notes of the optimiser
                    result = _build(observed[target], self.order(target)).fit(disp=0, maxiter=self.maxiter)
                if not result.mle_retvals.get("converged", True):
                    log.info("SARIMAX %s/%s stopped at %d iterations", city, target, self.maxiter)
                self.params[(city, target)] = np.asarray(result.params)
        return self

    def predict(self, table: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(np.nan, index=table.index, columns=self.targets)
        for city in table["city"].unique():
            observed = _hourly(table, city)
            rows = table.index[table["city"] == city]
            for target in self.targets:
                forecast = forecast_24h(observed[target], self.order(target), self.params[(city, target)])
                out.loc[rows, target] = forecast.reindex(table.loc[rows, TIME_COL]).to_numpy()
        return out
