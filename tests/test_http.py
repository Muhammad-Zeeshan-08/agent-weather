"""Tests for the shared API caller, using a fake requests.get (no internet)."""
import pytest
import requests

from src.utils import http


class FakeResponse:
    def __init__(self, status, payload=None, headers=None):
        self.status_code, self._payload, self.headers = status, payload or {}, headers or {}

    def json(self):
        return self._payload


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    """A clock that only moves when the code sleeps. Returns the list of pauses."""
    now, pauses = [1_000_000.0], []

    def sleep(seconds):
        pauses.append(round(seconds))
        now[0] += seconds
    monkeypatch.setattr(http.time, "time", lambda: now[0])
    monkeypatch.setattr(http.time, "sleep", sleep)
    monkeypatch.setattr(http, "_closed_until", {})
    return pauses


def api(monkeypatch, *answers):
    """Every request takes the next answer, the last one repeats. Returns the list of requested URLs."""
    asked = []

    def get(url, **k):
        asked.append(url)
        return answers[min(len(asked), len(answers)) - 1]
    monkeypatch.setattr(http.requests, "get", get)
    return asked


OK = FakeResponse(200, {"ok": True})
WEATHER = "https://api.open-meteo.com/v1/forecast"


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


def test_refill_survives_three_timeouts_with_growing_pauses(monkeypatch, clock):
    """Live run of 1 January: Open-Meteo did not answer two tries for Karachi, so 14 hours stayed missing."""
    from scripts.run_hourly_pipeline import REFILL_REQUEST
    calls = []

    def slow_start(*a, timeout, **k):
        calls.append(timeout)
        if len(calls) < 4:
            raise requests.ReadTimeout("slow")
        return FakeResponse(200, {"ok": True})
    monkeypatch.setattr(http.requests, "get", slow_start)
    assert http.get_json("https://api.example.com/x", **REFILL_REQUEST) == {"ok": True}
    assert clock == [5, 10, 20]


# ------------------------------------------------------------------ HTTP 429
@pytest.mark.parametrize("headers, pause", [
    ({"Retry-After": "20", "X-RateLimit-Reset": "1000050"}, 20),          # Retry-After counts first
    ({"Retry-After": "Mon, 12 Jan 1970 13:47:10 GMT"}, 30),               # the same header as a date
    ({"X-RateLimit-Reset": "1000040", "X-RateLimit-Window": "60"}, 41),   # what Open-Meteo sends, plus 1 s
    ({"Retry-After": "soon"}, 65),                                        # not readable
    ({}, 65),
])
def test_refused_request_waits_as_long_as_the_api_says(monkeypatch, clock, headers, pause):
    asked = api(monkeypatch, FakeResponse(429, headers=headers), OK)
    assert http.get_json(WEATHER) == {"ok": True}
    assert clock == [pause] and len(asked) == 2


@pytest.mark.parametrize("answer", [
    FakeResponse(429, {"reason": "Hourly API request limit exceeded."}),       # no time given
    FakeResponse(429, {"reason": "Hourly API request limit exceeded."}, {"X-RateLimit-Reset": "1001800"}),
    # a real answer of Open-Meteo, 1 January 2027, on a cloud machine that had sent only a few requests itself
    FakeResponse(429, {"error": True, "reason": "Daily API request limit exceeded. Please try again tomorrow."},
                 {"Retry-After": "27814", "X-RateLimit-Limit": "10000.0", "X-RateLimit-Remaining": "0.0",
                  "X-RateLimit-Window": "86400"}),
])
def test_long_limit_stops_at_once_and_is_not_asked_again(monkeypatch, clock, answer):
    asked = api(monkeypatch, answer)
    for _ in range(4):       # live and history, two cities
        with pytest.raises(http.ApiError, match="429"):
            http.get_json(WEATHER, retries=4)
    assert len(asked) == 1 and clock == []


def test_daily_limit_without_retry_after_lasts_until_the_reset_time(monkeypatch, clock):
    daily = FakeResponse(429, {"reason": "Daily API request limit exceeded."},
                         {"X-RateLimit-Reset": "1027814", "X-RateLimit-Window": "86400"})
    asked = api(monkeypatch, daily, OK)
    with pytest.raises(http.ApiError):
        http.get_json(WEATHER)
    http.time.sleep(2 * 3600)        # longer than the fixed hour, but before the reset
    with pytest.raises(http.ApiError, match="Not asked"):
        http.get_json(WEATHER)
    assert len(asked) == 1
    http.time.sleep(6 * 3600)        # after the reset
    assert http.get_json(WEATHER) == {"ok": True}
    assert len(asked) == 2


def test_lasting_minute_limit_is_asked_once_per_wait(monkeypatch, clock):
    """Live run of 1 January: 14 weather requests in two minutes, all refused. Now it is 5, a minute apart."""
    asked = api(monkeypatch, FakeResponse(429))
    for retries in (3, 3, 4, 4):
        with pytest.raises(http.ApiError, match="429"):
            http.get_json(WEATHER, retries=retries)
    assert len(asked) == 5 and clock == [65] * 4


def test_next_city_works_when_the_limit_is_free_again(monkeypatch, clock):
    asked = api(monkeypatch, FakeResponse(429), FakeResponse(429), OK)
    with pytest.raises(http.ApiError):
        http.get_json(WEATHER)
    assert http.get_json(WEATHER) == {"ok": True}
    assert http.get_json(WEATHER) == {"ok": True}
    assert len(asked) == 4 and clock == [65, 65]


def test_refused_api_does_not_stop_the_other_apis(monkeypatch, clock):
    api(monkeypatch, FakeResponse(429, {"reason": "Daily API request limit exceeded."}), OK)
    with pytest.raises(http.ApiError):
        http.get_json(WEATHER)
    assert http.get_json("https://air-quality-api.open-meteo.com/v1/air-quality") == {"ok": True}
    assert clock == []


def test_log_shows_the_reason_but_never_the_key(monkeypatch, caplog):
    api(monkeypatch, FakeResponse(429, {"reason": "Minutely API request limit exceeded."}, {"Retry-After": "7"}), OK)
    with caplog.at_level("INFO"):
        http.get_json("https://api.example.com/x?appid=SECRET123", {"token": "SECRET456"})
    assert "Minutely API request limit exceeded." in caplog.text and "'Retry-After': '7'" in caplog.text
    assert "SECRET" not in caplog.text
