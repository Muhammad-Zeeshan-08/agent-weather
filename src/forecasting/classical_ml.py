"""
src/forecasting/classical_ml.py
-------------------------------
Classical ML family: Ridge (linear) and RandomForest (many decision trees).

Each is ONE shared model with several outputs: it reads the features of hour t and predicts all
targets at once, instead of nine separate pipelines.

  Ridge          a weighted sum of the features. Needs scaled inputs. The penalty `alpha` keeps the
                 weights small, which matters here because many features are nearly copies of each
                 other (temperature now, 1 h ago, 3 h ago, ...).
  RandomForest   averages 200 trees. Finds non-linear rules, needs no scaling, but can never predict
                 a value outside the range it saw in training.

Both predict the change from now to t+24 (see baseline.change_base), and we add the current value back.
Rain yes/no is a 0/1 target, so the predicted number is read as a probability.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.forecasting.baseline import change_base
from src.forecasting.evaluation import MODEL_TARGETS
from src.preprocessing.feature_engineering import FEATURE_COLUMNS, HORIZON
from src.utils.config import TIME_COL

# These follow the calendar, not the weather. With only three autumn months of data the model would
# learn "month 12 = cold", which is a rule about this dataset and not about tomorrow.
SKIP = {"day", "month"}
INPUT_COLUMNS = [c for c in FEATURE_COLUMNS if c not in SKIP] + ["is_lahore"]


def make_inputs(table: pd.DataFrame) -> pd.DataFrame:
    """The model input: the engineered features plus which city the row belongs to."""
    X = table[[c for c in INPUT_COLUMNS if c != "is_lahore"]].astype(float)
    X["is_lahore"] = (table["city"] == "lahore").astype(float)
    return X[INPUT_COLUMNS]


class ClassicalModel:
    def __init__(self, kind: str):
        if kind == "ridge":
            # try each alpha on later slices of the training period, never on random rows
            folds = TimeSeriesSplit(n_splits=4, gap=2 * HORIZON)  # 2 cities, so 48 rows = 24 hours
            self.model = GridSearchCV(make_pipeline(StandardScaler(), Ridge()),
                                      {"ridge__alpha": [100, 300, 1000, 3000, 10000, 30000]}, cv=folds,
                                      scoring="r2")
        elif kind == "random_forest":
            self.model = RandomForestRegressor(n_estimators=200, max_depth=12, min_samples_leaf=20,
                                               max_features=0.33, n_jobs=-1, random_state=42)
        else:
            raise ValueError(f"Unknown model kind: {kind}")
        self.name = kind

    def fit(self, train: pd.DataFrame) -> "ClassicalModel":
        train = train.sort_values([TIME_COL, "city"])  # the time folds need rows in time order
        self.model.fit(make_inputs(train), train[MODEL_TARGETS] - change_base(train)[MODEL_TARGETS])
        return self

    def predict(self, table: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(np.nan, index=table.index, columns=MODEL_TARGETS)
        X = make_inputs(table)
        ready = X.notna().all(axis=1)  # rows without full lags cannot be predicted
        if ready.any():
            out.loc[ready] = self.model.predict(X[ready]) + change_base(table)[MODEL_TARGETS][ready]
        return out
