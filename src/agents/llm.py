"""
src/agents/llm.py
-----------------
The only place that talks to a language model (Groq, free API).

The LLM only writes wording. It never decides if there is a hazard. Three safety nets:

    1. two models: if the first one fails, the second one is asked
    2. every answer is checked by the agent (`check`). A text with a number that is not in the facts is
       rejected, because a wrong temperature in a warning is worse than a boring sentence
    3. if nothing usable comes back, ask() returns None and the agent uses its own template text

Every attempt is written to the agent call log with prompt, response, latency and status:
    ok | failed (API error, timeout) | rejected (answer did not pass the check) | skipped (not asked at all)
"""
from __future__ import annotations

import logging
import os
import re
import time
import uuid

import pandas as pd

log = logging.getLogger(__name__)

# https://console.groq.com/docs/models (production models). Can be changed without touching the code.
MODELS = [m.strip() for m in os.getenv("GROQ_MODELS", "openai/gpt-oss-120b,openai/gpt-oss-20b").split(",") if m.strip()]
TIMEOUT = 20
GIVE_UP_AFTER = 2       # questions in a row without any answer -> do not wait for a dead API again


class LanguageModel:
    def __init__(self, run_id: str, client=None, models=None):
        self.run_id, self.models = run_id, models or MODELS
        self.calls: list[dict] = []     # rows for the agent call log
        self._dead_questions = 0
        self._client = client
        if client is None and os.getenv("GROQ_API_KEY", "").strip():
            from groq import Groq
            self._client = Groq(timeout=TIMEOUT, max_retries=0)   # no hidden retries, we log each attempt

    def ask(self, agent: str, prompt: str, check=lambda text: text, as_json: bool = False):
        """Returns check(answer) of the first good answer, or None. `check` raises ValueError to reject."""
        if self._client is None or self._dead_questions >= GIVE_UP_AFTER:
            reason = "GROQ_API_KEY is not set" if self._client is None else "the API failed before in this run"
            self._log(agent, "", prompt, "", 0, "skipped", reason)
            return None

        answered = False
        for model in self.models:
            started = time.perf_counter()
            text = ""
            try:
                text = self._complete(model, prompt, as_json)
                answered = True
                result = check(text)
                status, error = "ok", ""
            except ValueError as exc:
                result, status, error = None, "rejected", str(exc)
            except Exception as exc:                       # every API problem ends in the fallback
                result, status, error = None, "failed", f"{type(exc).__name__}: {exc}"
            self._log(agent, model, prompt, text, (time.perf_counter() - started) * 1000, status, error)
            if status == "ok":
                self._dead_questions = 0
                return result
        self._dead_questions = 0 if answered else self._dead_questions + 1
        return None

    def _complete(self, model: str, prompt: str, as_json: bool) -> str:
        extra = {"response_format": {"type": "json_object"}} if as_json else {}
        if "gpt-oss" in model:
            extra["reasoning_effort"] = "low"       # short texts do not need long thinking
        answer = self._client.chat.completions.create(
            model=model, messages=[{"role": "user", "content": prompt}], temperature=0.3,
            max_completion_tokens=1500, **extra)
        return (answer.choices[0].message.content or "").strip()

    def _log(self, agent, model, prompt, response, latency_ms, status, error) -> None:
        if status != "ok":
            log.warning("LLM call of the %s agent %s (%s): %s", agent, status, model or "no model", error[:200])
        self.calls.append({"call_id": uuid.uuid4().hex, "run_id": self.run_id, "called_at": pd.Timestamp.now(tz="UTC"),
                           "agent": agent, "model": model, "prompt": prompt, "response": response,
                           "latency_ms": round(latency_ms), "status": status, "error": error[:500]})


def numbers_in(text: str) -> set[float]:
    """All numbers of a text. The names PM2.5 and PM10 are not numbers."""
    text = re.sub(r"PM\s?(2\.5|10)", " ", text, flags=re.IGNORECASE)
    return {float(n) for n in re.findall(r"\d+(?:\.\d+)?", text)}


# "eighty-eight" would walk past a check that only knows digits. Small words like "one" or "two" are normal English
NUMBER_WORDS = re.compile(r"\b(ten|eleven|twelve|(?:thir|four|fif|six|seven|eigh|nine)teen|(?:twen|thir|for|fif|six|seven|eigh|nine)ty|hundred)\b", re.I)
# we have no cloud data, so nobody may promise sunshine
SKY_WORDS = re.compile(r"\b(clear (?:skies|sky)|sunny|sunshine|cloud\w*|overcast|thunder\w*|snow\w*)\b", re.I)


def check_numbers(text: str, facts: str) -> None:
    """Reject a text with numbers or sky words that do not appear in the facts. Rounding to a whole number is fine."""
    words = {w.lower() for pattern in (NUMBER_WORDS, SKY_WORDS) for w in pattern.findall(text)}
    unknown = sorted(w for w in words if w not in facts.lower())
    if unknown:
        raise ValueError(f"words that are not in the facts: {unknown}")
    known = numbers_in(facts)
    known |= {float(round(n)) for n in known} | {24.0}
    invented = numbers_in(text) - known
    if invented:
        raise ValueError(f"numbers that are not in the facts: {sorted(invented)}")
