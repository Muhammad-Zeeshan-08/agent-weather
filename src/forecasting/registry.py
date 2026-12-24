"""
src/forecasting/registry.py
---------------------------
Model Registry gateway: one place that knows WHERE the best models live (same idea as storage/store.py).

    save_if_better(metric, model, scores)   -> registers the model only if it beats the current one
    load_champion(metric)                   -> (model, info) of the current best, or None

There is one registered model per metric ("agentweather_aqi_us", ...). Every accepted model becomes a
new version, so the newest version is always the current champion and older ones stay available.

The backend follows STORAGE_BACKEND: "hopsworks" = Hopsworks Model Registry, everything else = the
folder models/registry/ on this machine.

How "better" is decided: by SKILL on validation (how much smaller the RMSE is than the naive RMSE on
the same days). Raw RMSE would be unfair, because the validation days move forward with every daily
run and a calm week gives a small RMSE to any model.
"""
from __future__ import annotations

import json
import logging
import math
import tempfile
from functools import lru_cache
from pathlib import Path

import joblib

from src.storage.store import _backend
from src.utils.config import BASE_DIR

log = logging.getLogger(__name__)

LOCAL_REGISTRY = BASE_DIR / "models" / "registry"
MODEL_FILE, INFO_FILE = "model.joblib", "info.json"


def registry_name(metric: str) -> str:
    return f"agentweather_{metric}"


def _write_files(folder: Path, model, info: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, folder / MODEL_FILE, compress=3)
    (folder / INFO_FILE).write_text(json.dumps(info, indent=2), encoding="utf-8")


def _read_files(folder: Path):
    return (joblib.load(folder / MODEL_FILE),
            json.loads((folder / INFO_FILE).read_text(encoding="utf-8")))


# ---------------------------------------------------------------- local backend
def _local_newest(metric: str) -> Path | None:
    versions = [p for p in (LOCAL_REGISTRY / registry_name(metric)).glob("v*") if (p / INFO_FILE).exists()]
    return max(versions, key=lambda p: int(p.name[1:]), default=None)


# ---------------------------------------------------------------- hopsworks backend
@lru_cache(maxsize=1)
def _model_registry():
    import os

    import hopsworks

    key = os.getenv("HOPSWORKS_API_KEY")
    if not key:
        raise RuntimeError("HOPSWORKS_API_KEY is not set")
    project = hopsworks.login(api_key_value=key, project=os.getenv("HOPSWORKS_PROJECT_NAME") or None)
    return project.get_model_registry()


def _hopsworks_newest(metric: str):
    models = _model_registry().get_models(registry_name(metric)) or []
    return max(models, key=lambda m: m.version, default=None)


# ---------------------------------------------------------------- public functions
def current_skill(metric: str) -> float | None:
    """Validation skill of the current champion. None if nothing is registered yet."""
    if _backend() == "hopsworks":
        newest = _hopsworks_newest(metric)
        return None if newest is None else float(newest.training_metrics["skill"])
    folder = _local_newest(metric)
    if folder is None:
        return None
    return float(json.loads((folder / INFO_FILE).read_text(encoding="utf-8"))["skill"])


def save_if_better(metric: str, model, scores: dict, **details) -> dict:
    """Register `model` for `metric` if its validation skill beats naive AND the current champion.

    `scores` needs "skill" (plus rmse, mae, r2 for information). Returns the decision for the report.
    """
    new, current = float(scores["skill"]), current_skill(metric)
    decision = {"skill": new, "previous_skill": current, "registered": False}
    if not math.isfinite(new) or new <= 0:
        decision["reason"] = "not better than the naive baseline"
    elif current is not None and new <= current:
        decision["reason"] = "not better than the current model"
    else:
        info = {"metric": metric, "model": model.name, **scores, **details}
        decision["version"] = _register(metric, model, info)
        decision["registered"] = True
        decision["reason"] = "first model" if current is None else "better than the current model"
    log.info("Registry %s: %s (new %.3f, current %s)", metric, decision["reason"], new, current)
    return decision


def _register(metric: str, model, info: dict) -> int:
    if _backend() == "hopsworks":
        numbers = {k: float(v) for k, v in info.items()
                   if isinstance(v, (int, float)) and math.isfinite(v)}
        entry = _model_registry().python.create_model(
            name=registry_name(metric), metrics=numbers,
            description=f"{info['model']} for {metric}, 24 h ahead")
        with tempfile.TemporaryDirectory() as tmp:
            _write_files(Path(tmp), model, info)
            entry.save(tmp)
        return int(entry.version)

    newest = _local_newest(metric)
    version = 1 if newest is None else int(newest.name[1:]) + 1
    _write_files(LOCAL_REGISTRY / registry_name(metric) / f"v{version}", model, info)
    return version


def load_champion(metric: str):
    """(model, info) of the current best model, or None if nothing is registered yet."""
    if _backend() == "hopsworks":
        newest = _hopsworks_newest(metric)
        return None if newest is None else _read_files(Path(newest.download()))
    folder = _local_newest(metric)
    return None if folder is None else _read_files(folder)
