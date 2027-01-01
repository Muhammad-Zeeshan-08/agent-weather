from types import SimpleNamespace

import pandas as pd
import pytest

import src.monitoring.ledger as ledger
import src.storage.store as store
from src.storage.schemas import AGENT_CALLS, ALERTS_LOG, LEDGER_STATE, LOG_TABLES, REPORTS_LOG
from src.storage.store import TIME_COL, load_features, save_features


@pytest.fixture
def isolated_local_store(tmp_path, monkeypatch):
    """Redirect store.py to a temporary Parquet file and force local backend."""
    temp_parquet = tmp_path / "test_features_multicity.parquet"
    monkeypatch.setattr(store, "LOCAL_PATH", temp_parquet)
    monkeypatch.setenv("STORAGE_BACKEND", "local")
    return temp_parquet


def test_save_and_load_multicity_strips_aqicn(isolated_local_store):
    ts = pd.Timestamp("2026-12-10 08:15:00", tz="UTC")

    df = pd.DataFrame({
        "city": ["Karachi", "LAHORE", "riyadh"],
        TIME_COL: [ts, ts, ts],
        "temp_ow": [28.0, 21.0, 25.0],
        "pm25_om": [45.0, 120.0, 35.0],
        "aqi_aqicn": [85, 90, 75],
        "pm25_aqicn": [42.0, 115.0, 33.0],
        "station_aqicn": ["US Consulate", "Mall Road", "Riyadh Central"],
    })

    backend = save_features(df)
    assert backend == "local"
    assert isolated_local_store.exists()

    loaded = load_features()

    # 1. All 3 cities survived for the exact same timestamp
    assert len(loaded) == 3
    assert set(loaded["city"]) == {"karachi", "lahore", "riyadh"}

    # 2. AQICN columns were stripped before saving
    assert not any(
        c.endswith("_aqicn") or c == "station_aqicn"
        for c in loaded.columns
    )

    # 3. No duplicate (city, timestamp_utc) pairs exist
    assert not loaded.duplicated(subset=["city", "timestamp_utc"]).any()


def test_composite_key_deduplication_on_append(isolated_local_store):
    ts = pd.Timestamp("2026-12-10 08:00:00", tz="UTC")

    first_batch = pd.DataFrame({
        "city": ["karachi", "lahore"],
        TIME_COL: [ts, ts],
        "temp_ow": [27.0, 20.0],
    })
    save_features(first_batch)

    # Second batch updates Karachi at the same hour and adds Riyadh
    second_batch = pd.DataFrame({
        "city": ["karachi", "riyadh"],
        TIME_COL: [ts, ts],
        "temp_ow": [29.5, 24.0],
    })
    save_features(second_batch)

    loaded = load_features()

    assert len(loaded) == 3
    assert set(loaded["city"]) == {"karachi", "lahore", "riyadh"}
    assert not loaded.duplicated(subset=["city", "timestamp_utc"]).any()

    # Karachi's temperature should reflect the latest update (29.5, not 27.0)
    karachi_temp = loaded.loc[loaded["city"] == "karachi", "temp_ow"].iloc[0]
    assert karachi_temp == 29.5


def test_each_feature_group_has_its_own_local_file(isolated_local_store):
    ts = pd.Timestamp("2026-12-10 08:00:00", tz="UTC")
    save_features(pd.DataFrame({"city": ["karachi"], TIME_COL: [ts], "temp_ow": [27.0]}))
    save_features(pd.DataFrame({"city": ["karachi"], TIME_COL: [ts], "hour": [8], "is_train_ready": [True]}),
                  "agentweather_model_features")

    raw, feats = load_features(), load_features("agentweather_model_features")
    assert list(raw.columns) == ["city", TIME_COL, "temp_ow"]          # raw file untouched by features
    assert "is_train_ready" in feats.columns and "temp_ow" not in feats.columns
    assert (isolated_local_store.parent / "agentweather_model_features.parquet").exists()


def test_demo_block_does_not_touch_the_real_store_file():
    import subprocess, sys
    from pathlib import Path
    real = store.LOCAL_PATH
    before = real.stat().st_mtime if real.exists() else None
    subprocess.run([sys.executable, "-m", "src.storage.store"], cwd=Path(store.__file__).resolve().parents[2],
                   capture_output=True, timeout=120)
    after = real.stat().st_mtime if real.exists() else None
    assert before == after

class _Group:
    """A Hopsworks feature group whose first insert was never written to the table."""
    def __init__(self, error):
        self.error, self.options = error, None

    def read(self):
        raise RuntimeError(self.error)

    def insert(self, df, write_options):
        self.options = write_options


def _use_group(monkeypatch, group):
    fs = SimpleNamespace(get_feature_group=lambda **kw: group, get_or_create_feature_group=lambda **kw: group)
    monkeypatch.setenv("STORAGE_BACKEND", "hopsworks")
    monkeypatch.setattr(store, "_feature_store", lambda: fs)


def test_a_created_but_empty_log_table_counts_as_empty_and_the_memory_is_saved_again(monkeypatch):
    """Live run of 31 December: the state could never be read, so it was never saved again."""
    group = _Group("No hudi properties found for featuregroup: ledger_state_1")
    _use_group(monkeypatch, group)
    memory, reliable = ledger.load_memory()
    assert reliable and memory == ledger.EMPTY_MEMORY
    ledger.save_memory("r1", pd.Timestamp("2026-12-31", tz="UTC"), memory, [])
    assert group.options == {"wait_for_job": True}


def test_a_store_that_is_down_is_still_an_error(monkeypatch):
    _use_group(monkeypatch, _Group("connection refused"))
    with pytest.raises(RuntimeError):
        store.load_log(LEDGER_STATE)
    assert ledger.load_memory()[1] is False


class _BusyGroup:
    """The job of every insert fails until the project has a free CPU again."""
    def __init__(self, failures):
        self.failures, self.rows = failures, []

    def insert(self, df, write_options):
        self.rows.append(df)
        if len(self.rows) <= self.failures:
            raise RuntimeError("The Hopsworks Job failed")


def _save_state():
    ledger.save_memory("r1", pd.Timestamp("2027-01-01", tz="UTC"), ledger.EMPTY_MEMORY, [])


def test_the_memory_is_saved_again_when_hopsworks_has_no_free_cpu(monkeypatch):
    """Live run of 1 January: 'exceeded quota: requests.cpu=6', because other jobs were still running."""
    group, pauses = _BusyGroup(failures=2), []
    _use_group(monkeypatch, group)
    monkeypatch.setattr(store.time, "sleep", pauses.append)
    _save_state()
    assert pauses == [60, 120]                       # long enough for the 2-minute jobs to finish
    assert len(group.rows) == 3
    assert all(df.equals(group.rows[0]) for df in group.rows)   # same key every time, so no double rows


def test_a_memory_that_can_never_be_saved_is_still_an_error(monkeypatch):
    group, pauses = _BusyGroup(failures=99), []
    _use_group(monkeypatch, group)
    monkeypatch.setattr(store.time, "sleep", pauses.append)
    with pytest.raises(RuntimeError):
        _save_state()
    assert len(group.rows) == 4 and sum(pauses) == 420


def test_other_logs_do_not_wait_for_their_job(monkeypatch):
    group = _Group("")
    _use_group(monkeypatch, group)
    store.append_log([{"run_id": "r1", "saved_at": pd.Timestamp("2027-01-01", tz="UTC")}], LEDGER_STATE)
    assert group.options == {"wait_for_job": False}


class _Hopsworks:
    """Log tables whose jobs can fail. script[name] = what happens to each insert: "ok", "refused", "lost", "late" or "half".
    half = only the first row is written, refused = no free CPU, lost = the job is green but nothing was written, late = refused, but the rows arrive later."""
    def __init__(self, **script):
        self.script, self.rows, self.sent, self.running = script, {}, [], 0

    def get_or_create_feature_group(self, name, **kw):
        self.rows.setdefault(name, [])
        return SimpleNamespace(insert=lambda df, write_options: self._insert(name, df, write_options))

    def get_feature_group(self, name, **kw):
        rows = self.rows.get(name)
        return None if rows is None else SimpleNamespace(read=lambda: pd.concat(rows) if rows else pd.DataFrame())

    def _insert(self, name, df, write_options):
        assert write_options == {"wait_for_job": True}         # one job at a time
        self.sent.append((name, len(df)))
        script = self.script.get(name.removeprefix("agentweather_"), [])
        step = script.pop(0) if len(script) > 1 else script[0] if script else "ok"
        if step in ("ok", "late"):
            self.rows[name].append(df)
        if step == "half":
            self.rows[name].append(df.head(1))
        if step in ("refused", "late"):
            raise RuntimeError("exceeded quota: requests.cpu=6")


@pytest.fixture
def hopsworks(monkeypatch):
    def use(**script):
        fake, fake.pauses = _Hopsworks(**script), []
        monkeypatch.setenv("STORAGE_BACKEND", "hopsworks")
        monkeypatch.setattr(store, "_feature_store", lambda: fake)
        monkeypatch.setattr(store.time, "sleep", fake.pauses.append)
        store.hold_logs()
        for name, key in ((ALERTS_LOG, "alert_id"), (REPORTS_LOG, "run_id"), (AGENT_CALLS, "call_id")):
            store.append_log([{key: f"{name}-{i}", LOG_TABLES[name]["time"]: pd.Timestamp("2027-01-01", tz="UTC")}
                              for i in range(2)], name)
        assert not fake.sent                                   # nothing starts while the agents work
        return fake
    yield use
    monkeypatch.setattr(store, "_held", None)


def test_all_logs_are_saved_one_after_the_other(hopsworks):
    fake = hopsworks()
    assert store.save_held_logs() == [] and fake.pauses == []
    assert fake.sent == [(ALERTS_LOG, 2), (REPORTS_LOG, 2), (AGENT_CALLS, 2)]
    store.append_log([{"alert_id": "x"}], ALERTS_LOG, wait=True)        # holding is over, this one is saved at once
    assert fake.sent[-1] == (ALERTS_LOG, 1)


def test_only_the_refused_log_is_sent_again(hopsworks):
    fake = hopsworks(agent_calls=["refused", "refused", "ok"])
    assert store.save_held_logs() == []
    assert fake.sent == [(ALERTS_LOG, 2), (REPORTS_LOG, 2)] + [(AGENT_CALLS, 2)] * 3 and fake.pauses == [60, 120]
    assert len(store.load_log(AGENT_CALLS)) == 2


def test_a_green_job_that_wrote_nothing_is_noticed(hopsworks):
    fake = hopsworks(weather_reports=["lost", "ok"])
    assert store.save_held_logs() == []
    assert fake.sent.count((REPORTS_LOG, 2)) == 2 and len(store.load_log(REPORTS_LOG)) == 2


def test_only_the_missing_row_is_sent_again(hopsworks):
    fake = hopsworks(agent_calls=["half", "ok"])
    assert store.save_held_logs() == []
    assert [n for log, n in fake.sent if log == AGENT_CALLS] == [2, 1] and len(store.load_log(AGENT_CALLS)) == 2


def test_rows_that_arrived_after_all_are_not_sent_twice(hopsworks):
    fake = hopsworks(alerts=["late", "ok"])
    assert store.save_held_logs() == []
    assert fake.sent.count((ALERTS_LOG, 2)) == 1


def test_a_row_that_was_written_twice_is_read_once(hopsworks):
    fake = hopsworks()
    store.save_held_logs()
    fake.rows[AGENT_CALLS] *= 2
    assert len(store.load_log(AGENT_CALLS)) == 2


def test_a_log_that_can_never_be_saved_is_reported_and_the_others_are_complete(hopsworks):
    fake = hopsworks(agent_calls=["refused"])
    problems = store.save_held_logs()
    assert len(problems) == 1 and "agent_calls: 2 rows" in problems[0] and "exceeded quota" in problems[0]
    assert fake.sent.count((AGENT_CALLS, 2)) == 4 and fake.pauses == [60, 120, 240]
    assert len(store.load_log(ALERTS_LOG)) == len(store.load_log(REPORTS_LOG)) == 2


# ------------------------------------------------------------------ raw rows and features of the hourly job
RAW, FEATURES = "agentweather_multicity_features", "agentweather_model_features"


@pytest.fixture
def feature_groups(monkeypatch):
    """Feature groups whose jobs follow a script. `events` shows what happened, in order."""
    def use(wait="1", **script):
        events = []

        def insert(name, df, write_options):
            assert write_options == {"wait_for_job": wait == "1"}
            steps = script.get(name.removeprefix("agentweather_"), [])
            ok = not steps or steps.pop(0) == "ok"
            events.append((name, "stored" if ok else "refused"))
            if not ok:
                raise RuntimeError("exceeded quota: requests.cpu=6")
        groups = SimpleNamespace(get_or_create_feature_group=lambda name, **kw: SimpleNamespace(
            insert=lambda df, write_options: insert(name, df, write_options)))
        monkeypatch.setenv("STORAGE_BACKEND", "hopsworks")
        monkeypatch.setenv("HOPSWORKS_WAIT", wait)
        monkeypatch.setattr(store, "_feature_store", lambda: groups)
        monkeypatch.setattr(store.time, "sleep", lambda seconds: events.append(("pause", seconds)))
        return events
    return use


ROW = pd.DataFrame({"city": ["karachi"], TIME_COL: [pd.Timestamp("2027-01-01 16:00", tz="UTC")]})


def test_a_refused_feature_job_is_tried_again(feature_groups):
    """Live run of 1 January, 9:42 PM: the features never arrived, and the agents worked with rows that were 5 hours old."""
    events = feature_groups(model_features=["refused", "refused", "ok"])
    for name in (RAW, FEATURES):
        assert save_features(ROW, name) == "hopsworks"
    assert events == [(RAW, "stored"), (FEATURES, "refused"), ("pause", 60), (FEATURES, "refused"), ("pause", 120),
                      (FEATURES, "stored")]


def test_features_that_can_never_be_saved_are_an_error(feature_groups):
    events = feature_groups(model_features=["refused"] * 9)
    with pytest.raises(RuntimeError, match="exceeded quota"):
        save_features(ROW, FEATURES)
    assert [e for e in events if e[0] == "pause"] == [("pause", 60), ("pause", 120), ("pause", 240)]


def test_saving_without_waiting_stays_possible(feature_groups):
    events = feature_groups(wait="0")
    save_features(ROW, FEATURES)
    assert events == [(FEATURES, "stored")]


def test_the_hourly_workflow_waits_for_its_saves():
    from pathlib import Path
    text = (Path(store.__file__).parents[2] / ".github/workflows/hourly_pipeline.yml").read_text(encoding="utf-8")
    assert 'HOPSWORKS_WAIT: "1"' in text and "needs: hourly" in text
