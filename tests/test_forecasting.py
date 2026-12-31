"""Tests for the split, the metrics and the models. Small synthetic data, no internet."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import scripts.run_training_pipeline as training
import src.forecasting.registry as registry
from src.forecasting.baseline import NaiveModel, change_base
from src.forecasting.classical_ml import INPUT_COLUMNS, ClassicalModel, make_inputs
from src.forecasting.deep_learning import SEQUENCE_COLUMNS, LstmModel, make_windows
from src.forecasting.evaluation import (METRICS, MODEL_TARGETS, circular_metrics, clip_predictions,
                                        regression_metrics, score_predictions, skill, time_split)
from src.forecasting.shap_explain import explain, explain_winners
from src.forecasting.statistical import SarimaxModel, _build, _hourly, daily_waves, forecast_24h
from src.preprocessing.cleaning import clean_dataset
from src.preprocessing.feature_engineering import FEATURE_COLUMNS, FLAG_COLUMNS, build_feature_table
from src.utils.config import TIME_COL
from tests.test_pipelines import raw_history


@pytest.fixture(scope="module")
def table() -> pd.DataFrame:
    """50 days of two synthetic cities, built with the real cleaning and feature code."""
    hours = 50 * 24
    raw = pd.concat([raw_history("karachi", hours), raw_history("lahore", hours, seed=1)], ignore_index=True)
    rng = np.random.default_rng(3)
    raw["precip_om"] = np.where(rng.random(len(raw)) < 0.05, 1.0, 0.0)
    raw["us_aqi_om"] += np.where(raw["city"] == "lahore", 80, 0) + rng.normal(0, 3, len(raw))
    clean, _ = clean_dataset(raw)
    return build_feature_table(clean)


# ------------------------------------------------------------------ split
def test_split_is_chronological_with_a_24h_gap(table):
    parts = time_split(table, val_days=7, test_days=5)
    day = pd.Timedelta(hours=24)
    for a, b in (("train", "val"), ("val", "test")):
        # the newest target of part a (its hour + 24) is older than the first hour of part b
        assert parts[a][TIME_COL].max() + day < parts[b][TIME_COL].min()
    assert parts["val"].groupby("city").size().to_dict() == {"karachi": 168, "lahore": 168}
    assert parts["test"].groupby("city").size().to_dict() == {"karachi": 120, "lahore": 120}


def test_split_needs_enough_history(table):
    with pytest.raises(ValueError, match="Not enough history"):
        time_split(table, val_days=40, test_days=10)


# ------------------------------------------------------------------ metrics
def test_regression_metrics_by_hand():
    m = regression_metrics([1, 2, 3, np.nan], [1, 2, 6, 5])
    assert m["n"] == 3 and m["mae"] == pytest.approx(1.0) and m["rmse"] == pytest.approx(np.sqrt(3))
    assert np.isnan(regression_metrics([0, 0], [0, 1])["r2"])      # constant truth: R2 is undefined


def test_wind_direction_error_goes_the_short_way_round():
    assert circular_metrics([350], [10])["mae"] == pytest.approx(20)
    assert circular_metrics([10], [350])["mae"] == pytest.approx(20)


def test_predictions_are_clipped_and_skill():
    p = clip_predictions(pd.DataFrame({"target_rain_24h": [-0.1, 1.4], "target_precip_mm_24h": [-1, 3]}))
    assert p["target_rain_24h"].tolist() == [0, 1] and p["target_precip_mm_24h"].tolist() == [0, 3]
    assert skill(8, 10) == pytest.approx(0.2) and np.isnan(skill(1, 0))


# ------------------------------------------------------------------ baseline
def test_naive_predicts_the_value_24h_before_the_target_time(table):
    pred = NaiveModel().fit(table).predict(table)
    assert list(sorted(pred.columns)) == sorted(MODEL_TARGETS)
    k = table[table["city"] == "karachi"].set_index(TIME_COL)
    p = pred.loc[table["city"] == "karachi", "target_temperature_c_24h"].set_axis(k.index)
    hour = k.index[100]
    # the target of `hour` is the value at hour+24; naive must answer with the value at `hour`
    assert k["target_temperature_c_24h"][hour] == k["temperature_c"][hour + pd.Timedelta(hours=24)]
    assert p[hour] == k["temperature_c"][hour]


def test_scores_cover_all_metrics(table):
    rows = time_split(table, 7, 5)["test"]
    scores = score_predictions(rows, NaiveModel().predict(table))
    assert set(scores) == set(METRICS) and all(s["n"] == len(rows) for s in scores.values())
    perfect = rows[MODEL_TARGETS]
    assert all(s["rmse"] == pytest.approx(0, abs=1e-5) for s in score_predictions(rows, perfect).values())


# ------------------------------------------------------------------ models
def small_models():
    return {
        "naive": NaiveModel,
        "sarimax": lambda: SarimaxModel(maxiter=5),
        "ridge": lambda: ClassicalModel("ridge"),
        "random_forest": lambda: ClassicalModel("random_forest"),
        "lstm": lambda: LstmModel(max_epochs=2, seeds=(1,)),
    }


@pytest.fixture(scope="module")
def fitted(table):
    train = time_split(table, 7, 5)["train"]
    return {name: make().fit(train) for name, make in small_models().items()}


def test_every_model_predicts_every_target_for_the_newest_hour(table, fitted):
    newest = table.groupby("city").tail(1).index
    for name, model in fitted.items():
        pred = model.predict(table)
        assert sorted(pred.columns) == sorted(MODEL_TARGETS), name
        assert pred.index.equals(table.index) and pred.loc[newest].notna().all(axis=None), name


def test_predictions_never_use_the_future(table, fitted):
    """Change everything after hour t: the forecasts made up to t must not move."""
    t = table[TIME_COL].sort_values().iloc[-200]
    changed = table.copy()
    future = changed[TIME_COL] > t
    numbers = [c for c in FEATURE_COLUMNS if c != "hour"] + ["wind_dir_deg"]
    changed[numbers] = changed[numbers].astype(float)
    changed.loc[future, numbers] = changed.loc[future, numbers] * 3 + 7
    for name, model in fitted.items():
        a = model.predict(table)[~future].to_numpy(float)
        b = model.predict(changed)[~future].to_numpy(float)
        np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-4, err_msg=name)


def test_models_survive_missing_hours(table, fitted):
    """The Feature Store only has complete rows, so hours can be missing between them."""
    holes = table.drop(index=table.index[[300, 301, 302, 900]])
    for name, model in fitted.items():
        assert model.predict(holes).iloc[-1].notna().all(), name


def test_model_inputs_have_no_target_flag_or_raw_angle(table):
    assert not [c for c in INPUT_COLUMNS if c.startswith("target_") or c in FLAG_COLUMNS]
    assert "wind_dir_deg" not in INPUT_COLUMNS
    assert make_inputs(table).columns.tolist() == INPUT_COLUMNS


def test_sarimax_shortcut_equals_the_official_forecast(table, fitted):
    """forecast_24h() uses matrix algebra for speed; statsmodels step by step must agree."""
    model, target = fitted["sarimax"], "target_temperature_c_24h"
    series = _hourly(table, "lahore")[target]
    fast = forecast_24h(series, model.order(target), model.params[("lahore", target)])
    past = series.iloc[:700]
    slow = _build(past, model.order(target)).filter(model.params[("lahore", target)]).forecast(
        24, exog=daily_waves(series.index[700:724]))
    assert fast.iloc[699] == pytest.approx(slow[-1], rel=1e-6)


def test_lstm_windows_end_at_their_own_row(table):
    x, rows = make_windows(table, window=48)
    i = len(rows) // 2
    temperature = SEQUENCE_COLUMNS.index("temperature_c")
    end = rows[i]
    np.testing.assert_allclose(x[i, :, temperature], table["temperature_c"].to_numpy()[end - 47:end + 1], rtol=1e-6)


def test_ridge_search_keeps_time_order_and_the_24h_gap(table):
    train = time_split(table, 7, 5)["train"].sort_values([TIME_COL, "city"])
    folds = list(ClassicalModel("ridge").model.cv.split(train))
    assert len(folds) == 4
    for fit_rows, check_rows in folds:
        newest, oldest = train[TIME_COL].iloc[fit_rows].max(), train[TIME_COL].iloc[check_rows].min()
        assert newest + pd.Timedelta(hours=24) < oldest


def test_lstm_early_stopping_keeps_the_24h_gap(table, monkeypatch):
    seen = {}

    def spy(self, seed, x_fit, y_fit, x_stop, y_stop):
        seen["fit"], seen["stop"] = len(x_fit), len(x_stop)
    monkeypatch.setattr(LstmModel, "_train_one", spy)
    train = time_split(table, 7, 5)["train"]
    LstmModel(seeds=(1,)).fit(train)
    n = len(make_windows(train)[1])
    assert seen["stop"] == pytest.approx(0.1 * n, abs=2)            # the newest 10 %
    assert seen["fit"] == n - seen["stop"] - 2 * 24                 # 24 hours of 2 cities are used by neither


# ------------------------------------------------------------------ SHAP
@pytest.mark.parametrize("name", ["ridge", "random_forest", "lstm"])
@pytest.mark.parametrize("target", ["target_temperature_c_24h", "target_aqi_us_24h"])
def test_shap_parts_add_up_to_the_prediction(table, fitted, name, target):
    """The parts of one row, minus the parts of another row, must equal the difference of the predictions.
    Values of another target would not add up."""
    parts = time_split(table, 7, 5)
    rows = parts["val"].iloc[::12]
    values, X = explain(fitted[name], target, parts["train"], table, rows, samples=1000)
    assert values.shape == X.shape == (len(rows), X.shape[1])
    change = (fitted[name].predict(table)[target] - change_base(table)[target]).loc[rows.index].to_numpy()
    parts_sum, change = values.sum(axis=1), change - change.mean()
    parts_sum = parts_sum - parts_sum.mean()
    if name == "lstm":          # its method is an estimate
        assert np.corrcoef(parts_sum, change)[0, 1] > 0.95
    else:
        np.testing.assert_allclose(parts_sum, change, atol=1e-6)


def test_shap_explains_the_winner_and_removes_old_plots(table, fitted, tmp_path):
    (tmp_path / "shap_summary_wind_speed_ms_24h.png").write_bytes(b"old")
    winners = {"temperature_c": "random_forest", "aqi_us": "ridge", "wind_speed_ms": "sarimax"}
    parts = time_split(table, 7, 5)
    result = explain_winners(fitted, winners, table, parts, tmp_path, max_rows=20)
    assert dict(result.groupby("target")["model"].first()) == {"temperature_c_24h": "random_forest", "aqi_us_24h": "ridge"}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["shap_summary_aqi_us_24h.png",
                                                          "shap_summary_temperature_c_24h.png"]
    rows = parts["val"].sample(20, random_state=42)
    values, X = explain(fitted["ridge"], "target_aqi_us_24h", parts["train"], table, rows)
    saved = result[result["target"] == "aqi_us_24h"].set_index("feature")["importance"]
    np.testing.assert_allclose(saved[X.columns], np.abs(values).mean(axis=0))


# ------------------------------------------------------------------ fair comparison
class ShiftModel:
    """A stand-in model: naive plus a fixed error, without predictions where `blind` is True."""
    def __init__(self, name, error, blind=lambda t: t.isna()):
        self.name, self.error, self.blind = name, error, blind

    def fit(self, train):
        self.newest_training_hour = train[TIME_COL].max()
        return self

    def predict(self, table):
        out = NaiveModel().predict(table)[MODEL_TARGETS] + self.error
        out.loc[self.blind(table[TIME_COL])] = np.nan
        return out


def test_all_models_are_scored_on_the_same_rows(table):
    start = time_split(table, 7, 5)["val"][TIME_COL].min()
    families = {"naive": NaiveModel, "full": lambda: ShiftModel("full", 0.1),
                "gap": lambda: ShiftModel("gap", 0.1, lambda t: (t >= start) & (t < start + pd.Timedelta(hours=24)))}
    scores, _, parts = training.compare(table, families, val_days=7, test_days=5)
    for by_model in scores["val"].values():
        assert {s["n"] for s in by_model.values()} == {len(parts["val"]) - 2 * 24}
        assert by_model["gap"]["rmse"] == pytest.approx(by_model["full"]["rmse"])   # same errors, same score


def test_a_model_that_misses_too_many_rows_cannot_win(table):
    start = time_split(table, 7, 5)["val"][TIME_COL].min()
    families = {"naive": NaiveModel, "full": lambda: ShiftModel("full", 5.0),
                "gap": lambda: ShiftModel("gap", 0.0, lambda t: (t >= start) & (t < start + pd.Timedelta(hours=72)))}
    scores, _, parts = training.compare(table, families, val_days=7, test_days=5)
    assert set(scores["val"]["aqi_us"]) == {"naive", "full"}
    assert scores["val"]["aqi_us"]["full"]["n"] == len(parts["val"])
    assert set(training.pick_winners(scores).values()) == {"full"}


def test_models_are_trained_on_the_training_part_only(table):
    _, fitted, parts = training.compare(table, {"naive": NaiveModel, "spy": lambda: ShiftModel("spy", 1.0)}, 7, 5)
    assert fitted["spy"].newest_training_hour == parts["train"][TIME_COL].max()


def test_scores_per_city(table):
    families = {"naive": NaiveModel, "shift": lambda: ShiftModel("shift", 0.0)}
    _, fitted, parts = training.compare(table, families, 7, 5)
    by_city = training.scores_by_city(parts["test"], fitted, {"aqi_us": "shift"}, table)["aqi_us"]
    for city, s in by_city.items():
        rows = parts["test"][parts["test"]["city"] == city]
        error = rows["target_aqi_us_24h"] - rows["aqi_us"]
        assert s["n"] == len(rows) and s["skill"] == pytest.approx(0)
        assert s["rmse"] == pytest.approx(np.sqrt((error ** 2).mean()))
    assert set(by_city) == {"karachi", "lahore"}


def test_rolling_weeks_use_earlier_test_days_and_stop_when_history_ends(table):
    starts = []

    class Spy(ShiftModel):
        def fit(self, train):
            starts.append(train[TIME_COL].max())
            return super().fit(train)
    families = {"naive": NaiveModel, "spy": lambda: Spy("spy", 0.0)}
    scores, _, _ = training.compare(table, families, 7, 5)
    result = training.rolling_weeks(table, scores, families, weeks=3, val_days=7, test_days=5)
    assert [starts[0] - s for s in starts] == [pd.Timedelta(days=d) for d in (0, 5, 10)]
    aqi = result["aqi_us"]
    assert aqi["winners"] == ["spy"] * 3 and aqi["skill"] == pytest.approx(0) and len(aqi["skills"]) == 3
    many = training.rolling_weeks(table, scores, families, weeks=50, val_days=7, test_days=5)
    assert 3 < len(many["aqi_us"]["skills"]) < 10        # 50 days of data end long before 50 periods


def test_winner_is_chosen_on_validation_and_needs_a_score():
    nan = float("nan")
    scores = {"val": {"aqi_us": {"naive": {"rmse": 1.0}, "a": {"rmse": nan}, "b": {"rmse": 5.0}, "c": {"rmse": 9.0}}},
              "test": {"aqi_us": {"naive": {"rmse": 1.0}, "a": {"rmse": 0.1}, "b": {"rmse": 9.0}, "c": {"rmse": 2.0}}}}
    assert training.pick_winners(scores) == {"aqi_us": "b"}
    with pytest.raises(RuntimeError, match="No model has a validation score"):
        training.pick_winners({"val": {"aqi_us": {"naive": {"rmse": 1.0}, "a": {"rmse": nan}}}})


# ------------------------------------------------------------------ registry
@pytest.fixture
def local_registry(tmp_path, monkeypatch):
    monkeypatch.setenv("STORAGE_BACKEND", "local")
    monkeypatch.setattr(registry, "LOCAL_REGISTRY", tmp_path)


def versus(new, current):
    """Both models on the same validation rows, as the training job passes it."""
    return {"new_rmse": new, "current_rmse": current, "rows": 100}


def test_registry_only_accepts_better_models(local_registry):
    def save(skill, comparison=None):
        return registry.save_if_better("aqi_us", NaiveModel(), NaiveModel(), {"skill": skill, "rmse": 1.0}, comparison)

    assert registry.load_champion("aqi_us") is None and registry.load_evaluation_copy("aqi_us") is None
    assert not save(-0.1)["registered"]                      # worse than naive
    assert not save(float("nan"))["registered"]
    assert save(0.10)["version"] == 1
    assert not save(0.05, versus(9.5, 9.0))["registered"]    # worse than the current one
    assert not save(-0.1, versus(8.0, 9.0))["registered"]    # better than the current one, worse than naive
    assert save(0.20, versus(8.0, 9.0))["version"] == 2
    model, info = registry.load_champion("aqi_us")
    assert model.name == "naive" and info["skill"] == 0.20


@pytest.mark.parametrize("family", ["ridge", "lstm"])        # the same family and another one: same rule
@pytest.mark.parametrize("new_rmse, replaced", [(9.99, True), (10.0, False), (10.0 - 1e-9, False), (10.01, False)],
                         ids=["better", "equal", "equal-after-rounding", "worse"])
def test_only_a_better_score_replaces_the_champion(local_registry, family, new_rmse, replaced):
    def save(name, comparison, until):
        return registry.save_if_better("aqi_us", Named(name), Named(name), {"skill": 0.2}, comparison, trained_until=until)

    save("ridge", None, "2026-12-01")
    decision = save(family, versus(new_rmse, 10.0), "2026-12-20")       # always trained on newer data
    assert decision["registered"] == replaced
    assert registry.load_champion("aqi_us")[1]["trained_until"] == ("2026-12-20" if replaced else "2026-12-01")


@pytest.mark.parametrize("comparison", [None, {"problem": "x"}, versus(float("nan"), 1.0), versus(1.0, float("nan"))])
def test_without_a_fair_comparison_the_champion_stays(local_registry, comparison):
    registry.save_if_better("aqi_us", Named("old"), Named("old"), {"skill": 0.1})
    decision = registry.save_if_better("aqi_us", Named("new"), Named("new"), {"skill": 0.9}, comparison)
    assert not decision["registered"] and "no fair comparison" in decision["reason"]


def test_registry_on_hopsworks_uses_the_same_rule(monkeypatch):
    """A small stand-in for the Hopsworks registry object, so the test needs no account."""
    versions = []

    class Entry:
        def __init__(self, name, metrics, description):
            self.name, self.training_metrics, self.version = name, metrics, None

        def save(self, folder):
            assert {p.name for p in Path(folder).iterdir()} == {"model.joblib", "evaluation.joblib", "info.json"}
            self.version = len(versions) + 1
            versions.append(self)

    class Registry:
        class python:
            create_model = staticmethod(lambda **kw: Entry(**kw))

        def get_models(self, name):
            return [v for v in versions if v.name == name]

    monkeypatch.setenv("STORAGE_BACKEND", "hopsworks")
    monkeypatch.setattr(registry, "_model_registry", lambda: Registry())
    save = lambda s, comparison=None: registry.save_if_better(
        "uv_index", NaiveModel(), NaiveModel(), {"skill": s, "r2": float("nan")}, comparison)
    assert save(0.1)["version"] == 1
    assert not save(0.1, versus(1.0, 1.0))["registered"] and not save(0.3, versus(1.1, 1.0))["registered"]
    assert save(0.3, versus(0.9, 1.0))["version"] == 2
    assert versions[-1].training_metrics == {"skill": 0.3}   # NaN is not sent


def test_a_new_hopsworks_project_has_no_model_and_gets_its_folder_at_the_first_save(monkeypatch):
    """First live run: the project had no "Models" dataset, so every metric reported an error."""
    created = []

    class Project:
        def get_model_registry(self):
            if not created:
                raise RuntimeError("No Models dataset exists in project x, Please enable the Serving service")
            return "registry"

        def get_dataset_api(self):
            return SimpleNamespace(mkdir=created.append)

    monkeypatch.setenv("STORAGE_BACKEND", "hopsworks")
    monkeypatch.setattr(registry, "_project", lambda: Project())
    registry._model_registry.cache_clear()
    assert registry.load_champion("uv_index") is None and registry.load_evaluation_copy("uv_index") is None
    assert created == []                                    # reading never creates anything
    assert registry._registry_for_saving() == "registry" and created == ["Models"]
    registry._model_registry.cache_clear()

    def down():
        raise ConnectionError("no network")
    monkeypatch.setattr(registry, "_project", down)
    with pytest.raises(ConnectionError):                    # a real fault is not hidden
        registry.load_champion("uv_index")


class Named(NaiveModel):
    def __init__(self, name):
        self.name = name


class Off(NaiveModel):
    """Every forecast is wrong by `error`; the first `missing` rows of the table get no forecast."""

    def __init__(self, name, error, missing=0):
        self.name, self.error, self.missing = name, error, missing

    def predict(self, features):
        out = features[MODEL_TARGETS] + self.error
        out.iloc[:self.missing] = np.nan
        return out


@pytest.fixture
def offer(table, local_registry):
    """Offer a model for aqi_us to the registry, with the real split and the real training-job code."""
    parts = time_split(table, 7, 5)

    def run(model, split=parts):
        scores = {"val": {"aqi_us": {model.name: {"skill": 0.05}}}}
        return training.register_winners(table, scores, {"aqi_us": model.name}, {model.name: model}, split,
                                         {model.name: lambda: model})["aqi_us"]
    run.parts = parts
    return run


@pytest.mark.parametrize("name", ["ridge", "lstm"])
@pytest.mark.parametrize("error, replaced", [(4.0, True), (5.0, False), (6.0, False)], ids=["better", "equal", "worse"])
def test_training_job_compares_on_the_same_rows(offer, name, error, replaced):
    offer(Off("ridge", 5.0))
    decision = offer(Off(name, error))
    assert decision["registered"] == replaced
    assert (decision["new_rmse"], decision["current_rmse"]) == pytest.approx((error, 5.0))
    assert decision["rows"] == len(offer.parts["val"])


def test_a_lucky_old_score_does_not_block_later_models(offer):
    """The stored skill is far better than anything later, but on today's rows the new model is better."""
    lucky = Off("lstm", 5.0)
    registry.save_if_better("aqi_us", lucky, lucky, {"skill": 0.99}, evaluation_until=str(offer.parts["train"][TIME_COL].max()))
    assert offer(Off("ridge", 4.0))["registered"]
    assert registry.load_champion("aqi_us")[1]["model"] == "ridge"


def test_rows_that_only_one_model_can_predict_are_left_out(offer, table):
    val = offer.parts["val"]
    first_val_row = table.index.get_loc(val.index[0])
    offer(Off("ridge", 5.0, missing=first_val_row + 10))
    decision = offer(Off("lstm", 4.0))
    assert decision["registered"] and decision["rows"] == len(val) - 10
    offer(Off("rf", 3.0, missing=first_val_row + len(val) // 2))           # too few shared rows
    assert registry.load_champion("aqi_us")[1]["model"] == "lstm"


def test_champion_that_saw_the_validation_days_is_not_replaced(offer, table):
    offer(Off("ridge", 5.0))
    earlier = time_split(table, 14, 5)                                     # validation starts a week earlier
    decision = offer(Off("lstm", 4.0), earlier)
    assert not decision["registered"] and "trained on some of these" in decision["problem"]


def test_evaluation_copy_is_the_scored_model_and_the_deployed_one_knows_all_rows(table, local_registry):
    families = {"ridge": lambda: ClassicalModel("ridge")}
    parts = time_split(table, 7, 5)
    scored = families["ridge"]().fit(parts["train"])
    training.register_winners(table, {"val": {"aqi_us": {"ridge": {"skill": 0.1}}}}, {"aqi_us": "ridge"},
                              {"ridge": scored}, parts, families)
    rows = parts["val"]
    copy, info = registry.load_evaluation_copy("aqi_us")
    pd.testing.assert_frame_equal(copy.predict(rows), scored.predict(rows))
    deployed, _ = registry.load_champion("aqi_us")
    full = families["ridge"]().fit(table[table["is_train_ready"]])
    pd.testing.assert_frame_equal(deployed.predict(rows), full.predict(rows))
    assert not np.allclose(deployed.predict(rows), copy.predict(rows))
    assert info["evaluation_until"] < info["trained_until"]


def test_old_version_without_evaluation_copy_stays(offer, local_registry, tmp_path):
    offer(Off("ridge", 5.0))
    next(tmp_path.rglob("evaluation.joblib")).unlink()
    assert not offer(Off("lstm", 4.0))["registered"]
    assert registry.load_champion("aqi_us")[1]["model"] == "ridge"


def test_newest_hopsworks_version_is_the_champion(monkeypatch, tmp_path):
    class Entry:
        def __init__(self, version):
            self.version, self.training_metrics = version, {"skill": version / 10}

        def download(self):
            registry._write_files(tmp_path / str(self.version), Named("ridge"), Named("copy"), {"model": "ridge", "v": self.version})
            return str(tmp_path / str(self.version))

    class Registry:
        def get_models(self, name):
            return [Entry(2), Entry(3), Entry(1)] if name == "agentweather_aqi_us" else []

    monkeypatch.setenv("STORAGE_BACKEND", "hopsworks")
    monkeypatch.setattr(registry, "_model_registry", lambda: Registry())
    model, info = registry.load_champion("aqi_us")
    assert model.name == "ridge" and info["v"] == 3
    assert registry.load_evaluation_copy("aqi_us")[0].name == "copy"
    assert registry.load_champion("uv_index") is None and registry.load_evaluation_copy("uv_index") is None


# ------------------------------------------------------------------ whole training job
def test_training_job_from_table_to_registered_models(table, local_registry):
    families = {k: v for k, v in small_models().items() if k != "sarimax"}
    scores, fitted, parts = training.compare(table, families, val_days=7, test_days=5)
    winners = training.pick_winners(scores)
    assert set(winners) == set(METRICS) and "naive" not in winners.values()
    decisions = training.register_winners(table, scores, winners, fitted, parts, families)
    for metric, d in decisions.items():
        assert d["registered"] == (scores["val"][metric][winners[metric]]["skill"] > 0)
        if d["registered"]:
            model, info = registry.load_champion(metric)
            assert info["model"] == winners[metric]
            assert model.predict(table).iloc[-1].notna().all()
    # the same data again: every score is equal, so nothing is replaced
    again = training.register_winners(table, scores, winners, fitted, parts, families)
    assert not any(d["registered"] for d in again.values())
    meta = {"parts": {n: {"rows": len(p), "from": "a", "to": "b"} for n, p in parts.items()}}
    by_city = training.scores_by_city(parts["test"], fitted, winners, table)
    text = training.comparison_markdown({"meta": meta, "winners": winners, "test_by_city": by_city, **scores})
    assert all(m in text for m in METRICS)
