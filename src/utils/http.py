"""
src/utils/http.py
-----------------
One shared function for calling any API: timeout + retries + safe error messages.

HTTP 429 (too many requests) has its own rule, because a quick retry cannot help: wait once, as long as the
API says, and try again. If the wait would be too long (an hourly or daily limit), give up at once. Until the
wait is over, no other call in this run asks the same API.
"""
import logging
import re
import time
from email.utils import parsedate_to_datetime
from urllib.parse import urlsplit

import requests

log = logging.getLogger(__name__)

RETRY_STATUS = {429, 500, 502, 503, 504}  # "try again later" errors worth retrying
LIMIT_WAIT = 65        # seconds to wait after a 429 when the API does not say how long (most limits are per minute)
MAX_LIMIT_WAIT = 90    # a longer wait would use up the time of the hourly job
LONG_WAIT = 3600       # for an hourly or daily limit
_closed_until: dict[str, float] = {}   # API host -> time when it may be asked again after a 429


class ApiError(RuntimeError):
    """Our own error. Its message never contains the URL, because the URL holds the API key."""


def _limit_wait(response) -> tuple[float, str]:
    """After a 429: (seconds to wait, what the API said about it, for the log)."""
    headers = response.headers
    try:
        reason = str(response.json().get("reason") or "")[:200]
    except (ValueError, AttributeError):   # no JSON, or not an object
        reason = ""
    said = {name: headers[name] for name in ("Retry-After", "X-RateLimit-Limit", "X-RateLimit-Remaining",
                                             "X-RateLimit-Reset", "X-RateLimit-Window") if name in headers}
    about = f"reason: {reason or 'not given'}, headers: {said or 'none'}"

    try:
        after = headers["Retry-After"]
        wait = float(after) if after.strip().isdigit() else parsedate_to_datetime(after).timestamp() - time.time()
        return max(wait, 1), about
    except (KeyError, ValueError, TypeError):
        pass
    # A normal answer only describes the limit per minute, so a longer limit in the reason counts before the reset time.
    if re.search(r"hour|daily|day|month", reason, re.IGNORECASE):
        return LONG_WAIT, about
    try:
        return max(float(headers["X-RateLimit-Reset"]) - time.time() + 1, 1), about
    except (KeyError, ValueError):
        return LIMIT_WAIT, about


def get_json(url: str, params: dict | None = None, retries: int = 3,
             timeout: int = 60, wait: int = 3) -> dict:
    """GET a URL and return the JSON as a Python dict. Retries only temporary failures.

    The pause doubles after every failed try: wait, 2 x wait, 4 x wait ... seconds.
    After a 429 there is only one more try, see the top of this file."""
    host, name = urlsplit(url).netloc, url.split("?")[0]
    pause = _closed_until.pop(host, 0) - time.time()
    waited = pause > 0           # an earlier call was refused, so this call has already used its one wait
    if waited:
        if pause > MAX_LIMIT_WAIT:
            _closed_until[host] = time.time() + pause
            raise ApiError(f"Not asked, the limit of this API is still used up (HTTP 429) for {name}")
        log.info("Waiting %.0f s, the limit of %s was used up", pause, host)
        time.sleep(pause)

    for attempt in range(1, retries + 1):
        try:
            response = requests.get(url, params=params, timeout=timeout)
        except (requests.Timeout, requests.ConnectionError) as e:
            problem = type(e).__name__  # e.g. ReadTimeout. We do not print str(e): it has the URL.
        else:
            if response.status_code == 200:
                return response.json()
            if response.status_code not in RETRY_STATUS:
                # 401 = bad key, 404 = bad URL ... retrying will not help, stop now
                raise ApiError(f"HTTP {response.status_code} from {name}")
            problem = f"HTTP {response.status_code}"
            if response.status_code == 429:
                pause, about = _limit_wait(response)
                log.warning("Attempt %d/%d refused by %s (HTTP 429), %s", attempt, retries, host, about)
                if waited or attempt == retries or pause > MAX_LIMIT_WAIT:
                    _closed_until[host] = time.time() + pause
                    raise ApiError(f"Gave up after {attempt} attempts (HTTP 429) for {name}")
                log.info("Waiting %.0f s before the next try", pause)
                time.sleep(pause)
                waited = True
                continue

        log.warning("Attempt %d/%d failed (%s)", attempt, retries, problem)
        if attempt < retries:
            time.sleep(wait * 2 ** (attempt - 1))

    raise ApiError(f"Gave up after {retries} attempts ({problem}) for {name}")
