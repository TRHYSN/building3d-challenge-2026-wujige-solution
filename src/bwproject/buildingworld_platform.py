from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import requests


def token_fingerprint(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()[:12]


def parse_my_submissions_response(payload: dict[str, Any]) -> dict[str, Any]:
    response = payload.get("response")
    if not isinstance(response, dict):
        return {"error": "missing_response", "team_name": None, "latest": None, "selected_ids": [], "submissions": []}

    submissions = response.get("submissions")
    if not isinstance(submissions, list):
        submissions = []

    selected_ids = [
        row.get("submission_id", "")
        for row in submissions
        if isinstance(row, dict) and row.get("selected") is True and row.get("submission_id")
    ]
    return {
        "error": response.get("error", ""),
        "team_name": response.get("team_name"),
        "latest": submissions[0] if submissions else None,
        "selected_ids": selected_ids,
        "submissions": submissions,
    }


def post_my_submissions(base_url: str, token: str, timeout_s: int = 60) -> dict[str, Any]:
    response = requests.post(
        f"{base_url.rstrip('/')}/my_submissions",
        headers={"Authorization": f"Bearer {token}"},
        timeout=timeout_s,
    )
    response.raise_for_status()
    return response.json()


def submit_zip(
    base_url: str,
    token: str,
    zip_path: str | Path,
    hub_model: str,
    submission_comment: str = "",
    timeout_s: int = 120,
) -> dict[str, Any]:
    path = Path(zip_path)
    with path.open("rb") as handle:
        response = requests.post(
            f"{base_url.rstrip('/')}/new_submission",
            headers={"Authorization": f"Bearer {token}"},
            files={"submission_file": (path.name, handle, "application/zip")},
            data={"hub_model": hub_model, "submission_comment": submission_comment},
            timeout=timeout_s,
        )
    response.raise_for_status()
    return response.json()


def poll_latest_submission(
    base_url: str,
    token: str,
    submission_id: str | None = None,
    poll_interval_s: int = 60,
    poll_max_attempts: int = 60,
    timeout_s: int = 60,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for attempt in range(1, poll_max_attempts + 1):
        payload = post_my_submissions(base_url, token, timeout_s=timeout_s)
        parsed = parse_my_submissions_response(payload)
        latest = parsed["latest"]
        rows.append({"attempt": attempt, "raw": payload, "latest": latest})
        if isinstance(latest, dict):
            same_submission = submission_id is None or latest.get("submission_id") == submission_id
            if same_submission and latest.get("status") in {"SUCCESS", "FAILED"}:
                break
        if attempt < poll_max_attempts:
            time.sleep(poll_interval_s)
    return rows


def decode_public_score(row: dict[str, Any] | None) -> dict[str, Any] | None:
    if not row:
        return None
    value = row.get("public_score")
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        decoded = json.loads(value)
    except json.JSONDecodeError:
        return None
    return decoded if isinstance(decoded, dict) else None
