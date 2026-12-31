"""
src/forecasting/registry.py
---------------------------
Model Registry gateway: one place that knows WHERE the best models live (same idea as storage/store.py).

    save_if_better(metric, model, ...)   -> registers the model only if it beats the current one
    load_champion(metric)                -> (model, info) of the current best, or None
    load_evaluation_copy(metric)         -> (model, info) to score the current best again, or None

There is one registered model per metric ("agentweather_aqi_us", ...). Every accepted model becomes a
new version, so the newest version is always the current champion and older ones stay available.

The backend follows STORAGE_BACKEND: "hopsworks" = Hopsworks Model Registry, everything else = the
folder models/registry/ on this machine.

The replacement rule: a new model replaces the current one ONLY if its validation RMSE is smaller on the
SAME validation rows. An equal or worse score, or simply newer training data, is not enough. The score
that was stored when the current model was registered is never used for this: it belongs to other days,
and one lucky week would block all later models. The training job scores the current model again instead.

For that, every version holds two copies of the model:

    model.joblib        trained on ALL labelled rows. This one makes the forecasts.
    evaluation.joblib   the same recipe trained only on the training part of its run. It has never seen the
                        validation days of a later run, so both models are scored on days new to them.

A model must also beat the naive baseline. If a fair comparison is not possible, the current model stays.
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
MODEL_FILE, EVALUATION_FILE, INFO_FILE = "model.joblib", "evaluation.joblib", "info.json"
SAME_SCORE = 1e-6   # two runs on the same data differ by tiny rounding errors: that is an equal score


def registry_name(metric: str) -> str:
    return f"agentweather_{metric}"


def _write_files(folder: Path, model, evaluation_copy, info: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, folder / MODEL_FILE, compress=3)
    joblib.dump(evaluation_copy, folder / EVALUATION_FILE, compress=3)
    (folder / INFO_FILE).write_text(json.dumps(info, indent=2), encoding="utf-8")


def _read_files(folder: Path, model_file: str = MODEL_FILE):
    return (joblib.load(folder / model_file),
            json.loads((folder / INFO_FILE).read_text(encoding="utf-8")))


# ---------------------------------------------------------------- local backend
def _local_newest(metric: str) -> Path | None:
    versions = [p for p in (LOCAL_REGISTRY / registry_name(metric)).glob("v*") if (p / INFO_FILE).exists()]
    return max(versions, key=lambda p: int(p.name[1:]), default=None)


# ---------------------------------------------------------------- hopsworks backend
@lru_cache(maxsize=1)
def _project():
    import os

    import hopsworks

    key = os.getenv("HOPSWORKS_API_KEY")
    if not key:
        raise RuntimeError("HOPSWORKS_API_KEY is not set")
    return hopsworks.login(api_key_value=key, project=os.getenv("HOPSWORKS_PROJECT_NAME") or None)


@lru_cache(maxsize=1)
def _model_registry():
    return _project().get_model_registry()


def _is_missing(exc: Exception) -> bool:
    """A new Hopsworks project has no folder "Models", and get_model_registry() raises an error then."""
    return "No Models dataset exists" in str(exc)


def _registry_for_saving():
    """The registry. In a new project the folder "Models" is created first."""
    try:
        return _model_registry()
    except Exception as exc:
        if not _is_missing(exc):
            raise
        log.warning("The project has no Models dataset yet, creating it")
        _project().get_dataset_api().mkdir("Models")
        return _model_registry()


def _hopsworks_newest(metric: str):
    try:
        models = _model_registry().get_models(registry_name(metric)) or []
    except Exception as exc:
        if not _is_missing(exc):
            raise
        return None             # nothing was ever registered
    return max(models, key=lambda m: m.version, default=None)


# ---------------------------------------------------------------- public functions
def _champion_folder(metric: str) -> tuple[Path | None, int]:
    """(folder with the files, version number) of the current best model."""
    if _backend() == "hopsworks":
        newest = _hopsworks_newest(metric)
        return (None, 0) if newest is None else (Path(newest.download()), int(newest.version))
    newest = _local_newest(metric)
    return newest, 0 if newest is None else int(newest.name[1:])


def load_champion(metric: str):
    """(model, info) of the current best model, or None if nothing is registered yet."""
    folder, version = _champion_folder(metric)
    if folder is None:
        return None
    model, info = _read_files(folder)
    return model, {**info, "version": version}


def load_evaluation_copy(metric: str):
    """(evaluation copy, info) of the current best model, or None if there is none.

    A version without this file cannot be compared, so save_if_better() then keeps it.
    """
    folder, _ = _champion_folder(metric)
    if folder is None or not (folder / EVALUATION_FILE).exists():
        return None
    return _read_files(folder, EVALUATION_FILE)


def save_if_better(metric: str, model, evaluation_copy, scores: dict, comparison: dict | None = None,
                   **details) -> dict:
    """Register `model` for `metric` if it beats naive AND the current champion on the same rows.

    `scores` are the validation scores of the evaluation copy ("skill" is needed).
    `comparison` = {"new_rmse", "current_rmse", "rows"}: both models on the same validation rows, or
    {"problem": text} if that was not possible. It is needed as soon as a champion exists.
    Returns the decision for the report.
    """
    skill = float(scores["skill"])
    decision = {"skill": skill, **(comparison or {}), "registered": False}
    new, current = (float((comparison or {}).get(key, math.nan)) for key in ("new_rmse", "current_rmse"))
    champion = (_hopsworks_newest if _backend() == "hopsworks" else _local_newest)(metric)
    if not math.isfinite(skill) or skill <= 0:
        decision["reason"] = "not better than the naive baseline"
    elif champion and not (math.isfinite(new) and math.isfinite(current)):
        decision["reason"] = "kept the current model: no fair comparison on the same validation rows"
    elif champion and math.isclose(new, current, rel_tol=SAME_SCORE):
        decision["reason"] = "kept the current model: equal score"
    elif champion and new > current:
        decision["reason"] = "kept the current model: it scores better"
    else:
        decision["reason"] = "better than the current model" if champion else "first model"
        info = {"metric": metric, "model": model.name, **scores, **details}
        decision["version"] = _register(metric, model, evaluation_copy, info)
        decision["registered"] = True
    log.info("Registry %s: %s (skill %.3f, RMSE new %.4f, current %.4f)", metric, decision["reason"], skill, new, current)
    return decision


def _register(metric: str, model, evaluation_copy, info: dict) -> int:
    if _backend() == "hopsworks":
        numbers = {k: float(v) for k, v in info.items()
                   if isinstance(v, (int, float)) and math.isfinite(v)}
        entry = _registry_for_saving().python.create_model(
            name=registry_name(metric), metrics=numbers,
            description=f"{info['model']} for {metric}, 24 h ahead")
        with tempfile.TemporaryDirectory() as tmp:
            _write_files(Path(tmp), model, evaluation_copy, info)
            entry.save(tmp)
        return int(entry.version)

    newest = _local_newest(metric)
    version = 1 if newest is None else int(newest.name[1:]) + 1
    _write_files(LOCAL_REGISTRY / registry_name(metric) / f"v{version}", model, evaluation_copy, info)
    return version

