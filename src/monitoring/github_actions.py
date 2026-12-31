"""
src/monitoring/github_actions.py
--------------------------------
What the Drift Agent can do on GitHub: start the training workflow and tell the team.

Inside a workflow GitHub provides GITHUB_TOKEN and GITHUB_REPOSITORY. On my own computer they are missing,
and then nothing is started. The workflow file must allow it:  permissions: actions: write, issues: write
"""
from __future__ import annotations

import logging
import os

import requests

log = logging.getLogger(__name__)

TRAINING_WORKFLOW = "training.yml"
ISSUE_LABEL = "drift"


def on_github() -> bool:
    return bool(os.getenv("GITHUB_TOKEN") and os.getenv("GITHUB_REPOSITORY"))


def _call(method: str, path: str, **kwargs) -> requests.Response:
    url = f"https://api.github.com/repos/{os.environ['GITHUB_REPOSITORY']}/{path}"
    headers = {"Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}", "Accept": "application/vnd.github+json"}
    response = requests.request(method, url, headers=headers, timeout=30, **kwargs)
    response.raise_for_status()
    return response


def start_training() -> bool:
    """Start the training workflow on the branch this run uses. True if GitHub accepted it."""
    try:
        _call("POST", f"actions/workflows/{TRAINING_WORKFLOW}/dispatches",
              json={"ref": os.getenv("GITHUB_REF_NAME", "main")})
        return True
    except requests.RequestException as exc:
        log.error("Could not start the training workflow: %s", exc)
        return False


def tell_team(title: str, text: str) -> bool:
    """Open a GitHub issue (GitHub sends the e-mail). While one is still open, add a comment there instead."""
    try:
        open_issues = _call("GET", "issues", params={"labels": ISSUE_LABEL, "state": "open"}).json()
        if open_issues:
            _call("POST", f"issues/{open_issues[0]['number']}/comments", json={"body": text})
        else:
            _call("POST", "issues", json={"title": title, "body": text, "labels": [ISSUE_LABEL]})
        return True
    except requests.RequestException as exc:
        log.warning("Could not write the drift issue: %s", exc)
        return False
