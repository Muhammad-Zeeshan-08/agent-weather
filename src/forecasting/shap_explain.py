"""
src/forecasting/shap_explain.py
-------------------------------
SHAP explanations for the WINNING model of every metric.

SHAP splits one prediction into parts: how much did each feature push it up or down? The learned models
predict the CHANGE from now to t+24, so a red dot on the right means "a high value of this feature
pushes tomorrow's value above the current one". For rain it explains the predicted amount itself.

Every model type needs its own method:

    RandomForest   TreeExplainer       exact, follows the trees
    Ridge          LinearExplainer     exact, weight x (value - average value)
    LSTM           GradientExplainer   an estimate; the parts of all 48 hours are added up per input column
    SARIMAX        none                it only reads the past of the metric itself, so there are no features
"""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch
from torch import nn

matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt

from src.forecasting.classical_ml import ClassicalModel, make_inputs
from src.forecasting.deep_learning import SEQUENCE_COLUMNS, LstmModel, make_windows
from src.forecasting.evaluation import METRICS, MODEL_TARGETS

log = logging.getLogger(__name__)


def _explain_classical(model: ClassicalModel, target: str, background: pd.DataFrame, rows: pd.DataFrame):
    import shap  # slow import, only needed here

    X, i = make_inputs(rows).dropna(), MODEL_TARGETS.index(target)
    if model.name == "random_forest":
        return shap.TreeExplainer(model.model).shap_values(X)[:, :, i], X
    scaler, ridge = model.model.best_estimator_[0], model.model.best_estimator_[1]
    average = scaler.transform(make_inputs(background).dropna())
    explainer = shap.LinearExplainer((ridge.coef_[i], ridge.intercept_[i]), average)
    return explainer.shap_values(scaler.transform(X)), X


class _OneOutput(nn.Module):
    """The average of the networks for one target, in real units."""
    def __init__(self, model: LstmModel, i: int):
        super().__init__()
        self.nets, self.i = nn.ModuleList(model.nets), i
        self.mean, self.std = float(model.y_mean[i]), float(model.y_std[i])

    def forward(self, x):
        return torch.stack([net(x)[:, [self.i]] for net in self.nets]).mean(dim=0) * self.std + self.mean


def _explain_lstm(model: LstmModel, target: str, background: pd.DataFrame, table: pd.DataFrame,
                  rows: pd.DataFrame, samples: int):
    import shap

    def scaled(x):
        return torch.from_numpy((x - model.x_mean) / model.x_std)

    past, _ = make_windows(background)
    past = past[np.random.default_rng(42).choice(len(past), min(100, len(past)), replace=False)]
    x, positions = make_windows(table)      # the whole table, because a window starts 47 hours earlier
    x = x[np.isin(table.index[positions], rows.index)]
    explainer = shap.GradientExplainer(_OneOutput(model, MODEL_TARGETS.index(target)), scaled(past))
    values = np.asarray(explainer.shap_values(scaled(x), nsamples=samples, rseed=42)).reshape(x.shape)
    now = pd.DataFrame(x[:, -1], columns=SEQUENCE_COLUMNS + ["is_lahore"])   # the dot colour: value now
    return values.sum(axis=1), now


def explain(model, target: str, background: pd.DataFrame, table: pd.DataFrame, rows: pd.DataFrame,
            samples: int = 200) -> tuple[np.ndarray, pd.DataFrame] | None:
    """(SHAP values, feature values), both rows x features. None if the model has no features."""
    if isinstance(model, ClassicalModel):
        return _explain_classical(model, target, background, rows)
    if isinstance(model, LstmModel):
        return _explain_lstm(model, target, background, table, rows, samples)
    return None


def explain_winners(fitted: dict, winners: dict[str, str], table: pd.DataFrame, parts: dict, out_dir: Path,
                    max_rows: int = 200, samples: int = 200) -> pd.DataFrame:
    """Save one SHAP plot per target, for the model that won its metric.
    Returns the mean |SHAP| as rows of (target, model, feature, importance)."""
    import shap

    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("shap_summary_*.png"):
        old.unlink()                        # a plot of a former winner must not stay
    rows = parts["val"].sample(min(max_rows, len(parts["val"])), random_state=42)   # both cities, all hours

    importance = []
    for metric, name in winners.items():
        for target in METRICS[metric]:
            short = target.replace("target_", "")
            result = explain(fitted[name], target, parts["train"], table, rows, samples)
            if result is None:
                log.warning("No SHAP plot for %s: %s has no features", short, name)
                continue
            values, X = result
            importance.append(pd.DataFrame({"target": short, "model": name, "feature": X.columns,
                                            "importance": np.abs(values).mean(axis=0)}))
            plt.figure()
            shap.summary_plot(values, X, max_display=12, show=False)
            plt.title(f"What drives the forecast: {short} ({name})")
            plt.tight_layout()
            plt.savefig(out_dir / f"shap_summary_{short}.png", dpi=120, bbox_inches="tight")
            plt.close("all")
    log.info("Saved %d SHAP plots -> %s", len(importance), out_dir)
    if not importance:
        return pd.DataFrame(columns=["target", "model", "feature", "importance"])
    return pd.concat(importance).sort_values(["target", "importance"], ascending=[True, False], ignore_index=True)
