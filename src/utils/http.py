"""
src/utils/http.py
-----------------
One shared function for calling any API: timeout + retries + safe error messages.
"""
import logging
import time

import requests

log = logging.getLogger(__name__)

RETRY_STATUS = {429, 500, 502, 503, 504}  # "try again later" errors worth retrying


class ApiError(RuntimeError):
    """Our own error. Its message never contains the URL, because the URL holds the API key."""


def get_json(url: str, params: dict | None = None, retries: int = 3,
             timeout: int = 60, wait: int = 3) -> dict:
    """GET a URL and return the JSON as a Python dict. Retries only temporary failures.

    The pause doubles after every failed try: wait, 2 x wait, 4 x wait ... seconds."""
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
                raise ApiError(f"HTTP {response.status_code} from {url.split('?')[0]}")
            problem = f"HTTP {response.status_code}"

        log.warning("Attempt %d/%d failed (%s)", attempt, retries, problem)
        if attempt < retries:
            time.sleep(wait * 2 ** (attempt - 1))

    raise ApiError(f"Gave up after {retries} attempts ({problem}) for {url.split('?')[0]}")
