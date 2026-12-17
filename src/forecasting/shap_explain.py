"""
SHAP explanations for tree models (RandomForest). Optional if shap installed.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


def explain_rf(
    model: Any,
    X_sample: pd.DataFrame,
    out_dir: Path,
    title: str,
    max_rows: int = 200,
) -> Path | None:
    try:
        import shap
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log.warning("shap/matplotlib not installed — skipping SHAP for %s", title)
        return None

    out_dir.mkdir(parents=True, exist_ok=True)
    Xs = X_sample.head(max_rows)
    try:
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(Xs)
    except Exception as e:
        log.warning("SHAP failed for %s: %s", title, e)
        return None

    path = out_dir / f"shap_summary_{title}.png"
    plt.figure()
    shap.summary_plot(sv, Xs, show=False)
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    log.info("Saved SHAP plot -> %s", path)
    return path
