"""
src/forecasting/shap_explain.py
-------------------------------
SHAP explanations for the RandomForest.

SHAP splits one prediction into parts: how much did each feature push it up or down? The forest
predicts the CHANGE from now to t+24, so a red dot on the right means "a high value of this feature
pushes tomorrow's value above the current one". For rain it explains the predicted amount itself.
"""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt

from src.forecasting.classical_ml import ClassicalModel, make_inputs
from src.forecasting.evaluation import MODEL_TARGETS

log = logging.getLogger(__name__)


def explain_forest(forest: ClassicalModel, rows: pd.DataFrame, out_dir: Path,
                   max_rows: int = 200) -> pd.DataFrame:
    """Save one SHAP summary plot per target. Returns the mean |SHAP| of every feature and target."""
    import shap  # slow import, only needed here

    out_dir.mkdir(parents=True, exist_ok=True)
    X = make_inputs(rows).dropna()
    X = X.sample(min(max_rows, len(X)), random_state=42)  # both cities, all hours
    values = np.asarray(shap.TreeExplainer(forest.model).shap_values(X))  # rows x features x targets

    importance = {}
    for i, target in enumerate(MODEL_TARGETS):
        short = target.replace("target_", "")
        importance[short] = np.abs(values[:, :, i]).mean(axis=0)
        plt.figure()
        shap.summary_plot(values[:, :, i], X, max_display=12, show=False)
        plt.title(f"What drives the forecast: {short}")
        plt.tight_layout()
        plt.savefig(out_dir / f"shap_summary_{short}.png", dpi=120, bbox_inches="tight")
        plt.close("all")
    log.info("Saved %d SHAP plots -> %s", len(MODEL_TARGETS), out_dir)
    return pd.DataFrame(importance, index=X.columns)
