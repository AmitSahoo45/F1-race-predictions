"""Wait inside GitHub Actions for upcoming forecast windows and dispatch the forecast run.

GitHub starts scheduled runs late (a median gap of about five hours for this
repository), so the forecast cron alone misses most 30-minute issuance windows.
Whenever this job starts, it plans dispatches inside every window that opens
within the next 5.5 hours (the job limit is six), sleeps until each one and
dispatches forecast.yml. Ticks are idempotent: the first successful attempt
issues the forecast and later attempts change nothing.

Set WAITER_DRY_RUN=1 to print the plan without sleeping or dispatching, and
WAITER_NOW=<ISO time> to plan as if at that time.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime, timedelta
from pathlib import Path

HORIZON = timedelta(hours=5, minutes=30)
# Attempts before each cutoff: three chances inside the 30-minute window.
OFFSETS = (timedelta(minutes=24), timedelta(minutes=14), timedelta(minutes=6))


def _utc(value: str) -> datetime:
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return stamp if stamp.tzinfo else stamp.replace(tzinfo=UTC)


def plan(site: dict, now: datetime) -> list[tuple[datetime, str]]:
    """Dispatch times inside each still-open window that starts within the horizon."""
    attempts = []
    for event in site.get("events", []):
        for target in event.get("targets", []):
            if target.get("state") != "scheduled" or target.get("forecast_id"):
                continue
            cutoff = _utc(target["cutoff_at"])
            if not now < cutoff <= now + HORIZON:
                continue
            label = f"{event['id']}/{target['target']}"
            attempts.extend((cutoff - offset, label) for offset in OFFSETS if cutoff - offset > now)
    return sorted(attempts)


def dispatch(repository: str, token: str) -> int:
    request = urllib.request.Request(
        f"https://api.github.com/repos/{repository}/actions/workflows/forecast.yml/dispatches",
        data=json.dumps({"ref": "main"}).encode("utf-8"),
        method="POST",
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "f1forecast-window-waiter",
        },
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.status


def main() -> int:
    override = os.environ.get("WAITER_NOW")
    now = _utc(override) if override else datetime.now(UTC)
    dry_run = os.environ.get("WAITER_DRY_RUN") == "1"
    site = json.loads(Path("site-data/site.json").read_text(encoding="utf-8"))
    attempts = plan(site, now)
    if not attempts:
        print("No forecast window opens within the next 5.5 hours.")
        return 0
    for at, label in attempts:
        print(f"Planned dispatch for {label} at {at.isoformat()}")
    if dry_run:
        return 0
    repository, token = os.environ["REPO"], os.environ["GH_TOKEN"]
    for at, label in attempts:
        delay = (at - datetime.now(UTC)).total_seconds()
        if delay > 0:
            time.sleep(delay)
        try:
            status = dispatch(repository, token)
            print(f"Dispatched forecast.yml for {label} at {datetime.now(UTC).isoformat()} (HTTP {status})")
        except (urllib.error.URLError, OSError) as exc:
            print(f"::warning title=Forecast dispatch failed::{label}: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
