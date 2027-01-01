"""Tests for the shared API caller, using a fake requests.get (no internet)."""
import pytest
import requests

from src.utils import http


class FakeResponse:
    def __init__(self, status, payload=None):
        self.status_code, self._payload = status, payload or {}

    def json(self):
        return self._payload


def test_bad_key_stops_at_once_and_hides_the_key(monkeypatch):
    calls = []
    monkeypatch.setattr(http.requests, "get", lambda *a, **k: calls.append(1) or FakeResponse(401))
    with pytest.raises(http.ApiError) as err:
        http.get_json("https://api.example.com/x?appid=SECRET123", retries=3, wait=0)
    assert len(calls) == 1               # 401 is not retried
    assert "SECRET123" not in str(err.value)


def test_temporary_error_is_retried_then_succeeds(monkeypatch):
    answers = iter([FakeResponse(503), FakeResponse(200, {"ok": True})])
    monkeypatch.setattr(http.requests, "get", lambda *a, **k: next(answers))
    assert http.get_json("https://api.example.com/x", retries=3, wait=0) == {"ok": True}


def test_timeout_gives_up_after_all_retries(monkeypatch):
    def boom(*a, **k):
        raise requests.Timeout("slow")
    monkeypatch.setattr(http.requests, "get", boom)
    with pytest.raises(http.ApiError):
        http.get_json("https://api.example.com/x", retries=2, wait=0)


def test_refill_survives_three_timeouts_with_growing_pauses(monkeypatch):
    """Live run of 1 January: Open-Meteo did not answer two tries for Karachi, so 14 hours stayed missing."""
    from scripts.run_hourly_pipeline import REFILL_REQUEST
    calls, pauses = [], []

    def slow_start(*a, timeout, **k):
        calls.append(timeout)
        if len(calls) < 4:
            raise requests.ReadTimeout("slow")
        return FakeResponse(200, {"ok": True})
    monkeypatch.setattr(http.requests, "get", slow_start)
    monkeypatch.setattr(http.time, "sleep", pauses.append)
    assert http.get_json("https://api.example.com/x", **REFILL_REQUEST) == {"ok": True}
    assert pauses == [5, 10, 20]
