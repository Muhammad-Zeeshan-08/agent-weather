"""
src/forecasting/deep_learning.py
--------------------------------
Deep learning family: one LSTM (PyTorch) that predicts all targets together.

The classical models get hand-made lags. The LSTM gets the last 48 hours as a sequence and decides
by itself what to remember:

    48 hours x input columns  ->  LSTM (32 memory cells)  ->  last hidden state  ->  9 outputs

The network predicts the CHANGE from now to t+24, and we add the current value back
(see baseline.change_base). That is much easier to learn than the full level.

With this little data the result depends on the random start, so three networks are trained and
their predictions are averaged.

Early stopping uses the last 10 % of the TRAINING period. The validation period stays untouched, so
the comparison with the other models is fair.
"""
from __future__ import annotations

import copy
import logging

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.forecasting.baseline import change_base
from src.forecasting.evaluation import MODEL_TARGETS
from src.preprocessing.cleaning import OPENWEATHER_AIR
from src.preprocessing.feature_engineering import CURRENT_VALUES, HORIZON
from src.utils.config import TIME_COL

log = logging.getLogger(__name__)

# OpenWeather air columns are left out: one missing hour there would make 48 windows unusable
SEQUENCE_COLUMNS = [c for c in CURRENT_VALUES if c not in OPENWEATHER_AIR] + ["hour_sin", "hour_cos"]
WINDOW = 48


class LstmNet(nn.Module):
    def __init__(self, n_inputs: int, n_outputs: int, hidden: int = 32):
        super().__init__()
        self.lstm = nn.LSTM(n_inputs, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(hidden, n_outputs))

    def forward(self, x):
        output, _ = self.lstm(x)          # output of every hour
        return self.head(output[:, -1])   # only the last hour is used


def make_windows(table: pd.DataFrame, window: int = WINDOW) -> tuple[np.ndarray, np.ndarray]:
    """Return (sequences, positions): sequences[i] = the `window` hours that end at row positions[i].

    A window is used only if it has every hour and no missing value.
    """
    sequences, positions = [], []
    location = pd.Series(np.arange(len(table)), index=table.index)
    for city, g in table.groupby("city"):
        g = g.sort_values(TIME_COL)
        values = g[SEQUENCE_COLUMNS].astype("float32").assign(is_lahore=float(city == "lahore"))
        values.index = pd.DatetimeIndex(g[TIME_COL])
        where = pd.Series(location[g.index].to_numpy(), index=values.index)
        values, where = values.asfreq("h"), where.asfreq("h")     # missing hours become NaN rows
        if len(values) < window:
            continue
        arr = values.to_numpy("float32")
        all_windows = np.lib.stride_tricks.sliding_window_view(arr, window, axis=0).transpose(0, 2, 1)
        good = ~np.isnan(all_windows).any(axis=(1, 2))
        sequences.append(all_windows[good])
        positions.append(where.to_numpy()[window - 1:][good].astype(int))
    if not sequences:
        return np.empty((0, window, len(SEQUENCE_COLUMNS) + 1), "float32"), np.empty(0, int)
    return np.concatenate(sequences), np.concatenate(positions)


class LstmModel:
    name = "lstm"

    def __init__(self, hidden: int = 32, max_epochs: int = 40, patience: int = 6, seeds=(1, 2, 3)):
        self.hidden, self.max_epochs, self.patience, self.seeds = hidden, max_epochs, patience, seeds

    def fit(self, train: pd.DataFrame) -> "LstmModel":
        x, rows = make_windows(train)
        change = (train[MODEL_TARGETS] - change_base(train)[MODEL_TARGETS]).to_numpy("float32")[rows]
        times = train[TIME_COL].to_numpy()[rows]

        # the newest 10 % of the training hours decide when to stop, again with a 24 h gap
        unique_hours = np.unique(times)
        stop_from = unique_hours[int(len(unique_hours) * 0.9)]
        fit_part = times < stop_from - np.timedelta64(HORIZON, "h")
        stop_part = times >= stop_from

        # scale with the statistics of the fitting part only
        self.x_mean = x[fit_part].mean(axis=(0, 1))
        self.x_std = x[fit_part].std(axis=(0, 1)) + 1e-6
        self.y_mean, self.y_std = change[fit_part].mean(axis=0), change[fit_part].std(axis=0) + 1e-6
        x = torch.from_numpy((x - self.x_mean) / self.x_std)
        y = torch.from_numpy((change - self.y_mean) / self.y_std)
        parts = x[fit_part], y[fit_part], x[stop_part], y[stop_part]
        self.nets = [self._train_one(seed, *parts) for seed in self.seeds]
        return self

    def _train_one(self, seed: int, x_fit, y_fit, x_stop, y_stop) -> LstmNet:
        torch.manual_seed(seed)
        net = LstmNet(x_fit.shape[2], y_fit.shape[1], self.hidden)
        optimizer = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
        loss_fn = nn.SmoothL1Loss()  # like squared error, but calmer about rare extreme hours
        best_loss, best_weights, bad_epochs = float("inf"), None, 0

        for epoch in range(1, self.max_epochs + 1):
            net.train()
            for batch in torch.randperm(len(x_fit)).split(64):
                optimizer.zero_grad()
                loss_fn(net(x_fit[batch]), y_fit[batch]).backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                optimizer.step()
            net.eval()
            with torch.no_grad():
                loss = loss_fn(net(x_stop), y_stop).item()
            if loss < best_loss:
                best_loss, best_weights, bad_epochs = loss, copy.deepcopy(net.state_dict()), 0
            else:
                bad_epochs += 1
                if bad_epochs == self.patience:
                    break
        net.load_state_dict(best_weights)
        log.info("LSTM seed %d stopped after %d epochs, best loss %.4f", seed, epoch, best_loss)
        return net.eval()

    def predict(self, table: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(np.nan, index=table.index, columns=MODEL_TARGETS)
        x, rows = make_windows(table)
        if len(rows) == 0:
            return out
        x = torch.from_numpy((x - self.x_mean) / self.x_std)
        with torch.no_grad():
            change = torch.stack([net(x) for net in self.nets]).mean(dim=0).numpy()
        now = change_base(table)[MODEL_TARGETS].to_numpy(float)[rows]
        out.iloc[rows] = now + change * self.y_std + self.y_mean
        return out
