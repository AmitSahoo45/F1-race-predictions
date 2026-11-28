"""Pinned public JSON adapter for retrospective, completed F1 weekends only.

This provider reads data files, never third-party Python or pickle. Its output
uses the same RawSession normalization and immutable archive as direct FastF1.
"""

# Pandas' stubs widen scalar/Series operations into incompatible unions here;
# the adapter validates JSON schemas and exercises normalization in offline tests.
# pyright: reportReturnType=false, reportAttributeAccessIssue=false, reportArgumentType=false, reportGeneralTypeIssues=false, reportOperatorIssue=false, reportCallIssue=false

from __future__ import annotations

import json
import os
import re
import subprocess
import threading
import time
import unicodedata
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from typing import Any, Literal, Protocol, cast
from urllib.parse import quote

import httpx
import numpy as np
import pandas as pd

from f1forecast.calendar import event_from_race
from f1forecast.identity import canonical_team_id
from f1forecast.providers import (
    JolpicaProvider,
    RawSession,
    SourceUnavailableError,
    SourceValidationError,
)

# Reviewed public revisions. Changing one requires revalidation of the overlap
# comparisons and creates a different set of immutable source-file identities.
COMMITS = {
    2022: "5d53d094e5004aab25537089ccaeadc529cbad3a",
    2023: "fcb91b207f8c0415f85b057f77d78600c5bba57f",
    2024: "c47beccd9fd3cd79c247370af9029a6f27f6dfc6",
    2025: "e6b8b8bbaa173ab1c5fb7740d65e2c56eb65a51a",
    2026: "f2c7692c87817a48fa7d85749f2767743d62be70",
}
# Earlier reviewed revisions still cited by archived snapshots. New imports always
# read COMMITS; a superseded revision stays verifiable for the files it supplied.
EARLIER_REVIEWED_COMMITS: dict[int, tuple[str, ...]] = {
    2026: ("47909a8691e6af8131594f8ebf34cd0737a1e614",),
}
# Mirror event folders that differ from Jolpica's raceName (NFC Unicode).
MIRROR_EVENT_FOLDERS: dict[tuple[int, int], str] = {
    (2026, 16): "Bahrain Grand Prix",
    (2026, 20): "São Paulo Grand Prix",
}
SESSION_FOLDERS = {
    "FP1": "Practice 1",
    "FP2": "Practice 2",
    "FP3": "Practice 3",
    "Q": "Qualifying",
    "R": "Race",
}
_JOLPICA_BASE = "https://api.jolpi.ca/ergast/f1"
# Two cars per team. Used only to label a mirror practice roster as a full grid.
SEASON_GRID_SIZE = {2022: 20, 2023: 20, 2024: 20, 2025: 20, 2026: 22}
# Real timing codes that are not the first three letters of the surname, mapped to
# the only surname each may carry (Mick Schumacher, Arthur Leclerc).
_CODE_SURNAME_EXCEPTIONS = {"MSC": "SCHUMACHER", "LEL": "LECLERC"}
MIRROR_ROSTER_FULL = (
    "TracingInsights same-session drivers.json (FastF1 DriverList unavailable); "
    "full grid, two cars per team"
)
MIRROR_ROSTER_PARTIAL = (
    "TracingInsights same-session drivers.json (FastF1 DriverList unavailable); "
    "lap drivers only, zero-lap entrants absent"
)


def _placeholder_to_none(value: Any) -> Any:
    if value is None or (isinstance(value, str) and value.strip() in {"", "None", "nan"}):
        return None
    return value


def _ascii_letters(text: str) -> str:
    folded = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    return "".join(char for char in folded.upper() if "A" <= char <= "Z")


def reviewed_commits(year: int) -> frozenset[str]:
    """The current pin plus any earlier reviewed revision for a season."""
    if year not in COMMITS:
        return frozenset()
    return frozenset((COMMITS[year], *EARLIER_REVIEWED_COMMITS.get(year, ())))


class MissingBulkSourceError(ValueError):
    """A pinned source file is absent; a direct FastF1 read may replace it."""


class PracticeRosterUnavailableError(ValueError):
    """No verified same-session pre-target roster; full direct read is needed."""


class PracticeRosterProvider(Protocol):
    def fetch_driver_list(
        self, year: int, event: str | int, session_type: str
    ) -> tuple[pd.DataFrame, dict[str, str | int]]: ...

    def fetch_schedule(
        self, year: int, event: int, session_type: str
    ) -> tuple[pd.Timestamp, dict[str, str | int]]: ...


def _canonical_source_record(url: str, payload: Any) -> dict[str, str | int]:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()
    return {
        "url": url,
        "sha256": sha256(encoded).hexdigest(),
        "bytes": len(encoded),
        "digest_basis": "canonical_json_rows",
    }


def _seconds(values: pd.Series) -> pd.Series:
    clean = values.map(
        lambda value: np.nan if isinstance(value, str) and value == "None" else value
    )
    return cast(pd.Series, pd.to_numeric(clean, errors="coerce"))


def _timedelta(values: pd.Series) -> pd.Series:
    return pd.to_timedelta(_seconds(values), unit="s", errors="coerce")


def _q_time(value: Any) -> pd.Timedelta | None:
    if not value or value == "None":
        return None
    parts = str(value).split(":")
    if len(parts) != 2:
        raise ValueError(f"invalid Jolpica qualifying time: {value!r}")
    minutes, seconds = int(parts[0]), float(parts[1])
    if minutes < 0 or not 0 <= seconds < 60:
        raise ValueError(f"invalid Jolpica qualifying time: {value!r}")
    return pd.Timedelta(round((minutes * 60 + seconds) * 1_000_000), unit="us")


class _Limiter:
    """One shared 250 ms request-start interval across all worker threads."""

    def __init__(self, monotonic: Callable[[], float], sleep: Callable[[float], None]):
        self.monotonic = monotonic
        self.sleep = sleep
        self.next_at = 0.0
        self.lock = threading.Lock()

    def acquire(self) -> None:
        with self.lock:
            wait = max(0.0, self.next_at - self.monotonic())
            if wait:
                self.sleep(wait)
            self.next_at = max(self.monotonic(), self.next_at) + 0.25


def resolve_live_commit(year: int, *, timeout: float = 30.0) -> str:
    """The mirror's current default-branch revision, read without the GitHub API quota."""
    try:
        result = subprocess.run(
            ["git", "ls-remote", f"https://github.com/TracingInsights/{year}.git", "HEAD"],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SourceUnavailableError(f"live mirror revision for {year} unavailable: {exc}") from exc
    fields = result.stdout.split()
    commit = fields[0] if result.returncode == 0 and fields else ""
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise SourceUnavailableError(
            f"live mirror revision for {year} unavailable: {result.stderr.strip()[:160]}"
        )
    return commit


class TracingInsightsProvider:
    """Pinned JSON reader with Jolpica schedule and labels; optionally live.

    Pinned mode reads a reviewed revision, only for a weekend whose scheduled GP
    ended at least 24 hours earlier. Live mode (``live_commit``) reads the
    revision resolved for this run, for any session past its scheduled end, so a
    weekend in progress can feed a forecast. A live revision is recorded in every
    source URL but has not been reviewed, and the publisher may revise its files
    later. `completed` never claims observation of FastF1's Finalised event.
    """

    def __init__(
        self,
        jolpica_provider: JolpicaProvider,
        *,
        practice_roster: PracticeRosterProvider,
        client: httpx.Client | None = None,
        now: Callable[[], datetime] | None = None,
        monotonic: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        event_name_overrides: dict[tuple[int, int], str] | None = None,
        live_commit: str | None = None,
    ) -> None:
        if live_commit is not None and not re.fullmatch(r"[0-9a-f]{40}", live_commit):
            raise ValueError("live mirror revision must be a full commit SHA")
        self.live_commit = live_commit
        self.jolpica = jolpica_provider
        self.practice_roster = practice_roster
        self.client = client or httpx.Client(
            timeout=30, headers={"User-Agent": "F1Forecast/0.1 (public-data research)"}
        )
        self.now = now or (lambda: datetime.now(UTC))
        self.sleep = sleep
        self.limiter = _Limiter(monotonic, sleep)
        self.event_name_overrides = {**MIRROR_EVENT_FOLDERS, **(event_name_overrides or {})}

    def _read_json(self, url: str, commit: str) -> tuple[Any, dict[str, str | int]]:
        if not url.startswith("https://raw.githubusercontent.com/TracingInsights/"):
            raise ValueError("bulk source URL is outside the pinned public archive")
        for attempt in range(3):
            self.limiter.acquire()
            try:
                response = self.client.get(url)
            except httpx.TransportError as exc:
                if attempt == 2:
                    raise RuntimeError(f"bulk source transport failed: {url}") from exc
                self.sleep(2**attempt)
                continue
            if response.status_code == 429:
                if attempt == 2:
                    raise RuntimeError(f"bulk source rate-limited: {url}")
                try:
                    retry_after = float(response.headers.get("Retry-After", "1"))
                except ValueError:
                    retry_after = 1.0
                self.sleep(max(0.25, retry_after))
                continue
            if response.status_code >= 500:
                if attempt == 2:
                    raise RuntimeError(f"bulk source HTTP {response.status_code}: {url}")
                self.sleep(2**attempt)
                continue
            if response.status_code == 404:
                raise MissingBulkSourceError(
                    f"required bulk source {url.rsplit('/', 1)[-1]}: HTTP 404"
                )
            if response.status_code != 200:
                raise ValueError(
                    f"required bulk source {url.rsplit('/', 1)[-1]}: HTTP {response.status_code}"
                )
            content = response.content
            try:
                payload = json.loads(content)
            except json.JSONDecodeError as exc:
                raise SourceValidationError(f"invalid bulk source JSON: {url}") from exc
            return payload, {
                "url": url,
                "sha256": sha256(content).hexdigest(),
                "bytes": len(content),
                "digest_basis": "response_bytes",
                "commit": commit,
            }
        raise RuntimeError("bulk source retry exhausted")

    @staticmethod
    def _laps(payload: Any) -> pd.DataFrame:
        if not isinstance(payload, dict):
            raise SourceValidationError("session_laptimes.json must be a columnar object")
        needed = {"drv", "dNum", "team", "lap", "time", "lSD", "lST", "iacc", "del"}
        if missing := needed - set(payload):
            raise SourceValidationError(f"session_laptimes.json missing {sorted(missing)}")
        try:
            source = pd.DataFrame(payload)
        except ValueError as exc:
            raise SourceValidationError("session_laptimes.json columns have unequal lengths") from exc
        if source.empty or source["drv"].nunique() < 2:
            raise SourceValidationError("session_laptimes.json has insufficient driver coverage")
        for identity in ("drv", "dNum"):
            values = source[identity]
            if values.isna().any() or values.astype(str).str.strip().isin({"", "None", "nan"}).any():
                raise SourceValidationError("missing bulk driver identity")
        n = len(source)

        def col(name: str, default: Any = np.nan) -> pd.Series:
            return source[name] if name in source else pd.Series([default] * n)

        laps = pd.DataFrame(
            {
                "Driver": source["drv"].astype(str),
                "DriverNumber": source["dNum"].astype(str),
                "Team": source["team"].astype(str),
                "LapNumber": pd.to_numeric(source["lap"], errors="raise").astype(int),
                "LapTime": _timedelta(source["time"]),
                "LapStartTime": _timedelta(source["lST"]),
                "LapStartDate": pd.to_datetime(
                    source["lSD"].replace("None", pd.NaT), utc=True, errors="coerce"
                ),
                "Compound": col("compound").replace("None", None),
                "TyreLife": _seconds(col("life")),
                "Stint": _seconds(col("stint")),
                "IsAccurate": col("iacc", False).map(lambda value: value is True),
                "Deleted": col("del", True).map(lambda value: value is True),
                "PitInTime": _timedelta(col("pin")),
                "PitOutTime": _timedelta(col("pout")),
                "IsPersonalBest": col("pb", False).map(lambda value: value is True),
            }
        )
        if laps.duplicated(["Driver", "LapNumber"]).any():
            raise SourceValidationError("duplicate bulk lap identity")
        return laps

    @staticmethod
    def _weather(payload: Any) -> pd.DataFrame:
        if not isinstance(payload, dict) or not {"wAT", "wTT"}.issubset(payload):
            raise SourceValidationError("weather.json needs ambient and track temperatures")
        frame = pd.DataFrame(
            {
                "AirTemp": pd.to_numeric(pd.Series(payload["wAT"]), errors="coerce"),
                "TrackTemp": pd.to_numeric(pd.Series(payload["wTT"]), errors="coerce"),
            }
        )
        if frame.empty or frame["AirTemp"].isna().all() or frame["TrackTemp"].isna().all():
            raise SourceValidationError("weather.json contains no usable conditions")
        return frame

    @staticmethod
    def _results(rows: list[dict], target: str) -> pd.DataFrame:
        if not rows or len(rows) < 2:
            raise SourceValidationError(f"Jolpica {target} classifications unavailable")
        records = []
        for row in rows:
            driver = row.get("Driver") or {}
            code = driver.get("code")
            if not code:
                raise SourceValidationError("Jolpica classification missing driver code")
            position = pd.to_numeric(row.get("position"), errors="coerce")
            record = {
                "Abbreviation": code,
                "DriverNumber": str(row.get("number", driver.get("permanentNumber", ""))),
                "TeamName": (row.get("Constructor") or {}).get("name"),
                "Position": int(position) if pd.notna(position) else pd.NA,
                "Status": row.get("status")
                or ("Classified" if target == "Q" and pd.notna(position) else None),
            }
            if target == "Q":
                record.update({phase: _q_time(row.get(phase)) for phase in ("Q1", "Q2", "Q3")})
            records.append(record)
        result = pd.DataFrame(records)
        if result["Abbreviation"].duplicated().any():
            raise SourceValidationError("duplicate Jolpica classification driver")
        return result

    @staticmethod
    def _trace(payload: Any) -> pd.DataFrame:
        source = payload.get("tel") if isinstance(payload, dict) else None
        if not isinstance(source, dict):
            raise SourceValidationError("telemetry JSON missing tel object")
        required = {"distance", "speed", "throttle", "brake"}
        if missing := required - set(source):
            raise SourceValidationError(f"telemetry JSON missing {sorted(missing)}")
        try:
            frame = pd.DataFrame(
                {
                    "Distance": source["distance"],
                    "Speed": source["speed"],
                    "Throttle": source["throttle"],
                    "Brake": source["brake"],
                }
            )
        except ValueError as exc:
            raise SourceValidationError("telemetry JSON channels have unequal lengths") from exc
        if frame.empty:
            raise SourceValidationError("telemetry JSON has no samples")
        for source_name, output_name in (("x", "X"), ("y", "Y")):
            if source_name in source:
                if len(source[source_name]) != len(frame):
                    raise SourceValidationError("telemetry position channel has unequal length")
                frame[output_name] = source[source_name]
        return frame

    @staticmethod
    def _mirror_roster(
        payload: Any, laps: pd.DataFrame, season: int
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Use a verified drivers.json as the practice roster when no DriverList is readable.

        The mirror lists exactly the drivers with lap rows, so zero-lap entrants are
        absent. Codes, car numbers, teams and surnames are cross-checked because this
        replaces the DriverList subset check that rejected mirror sessions with
        another series' timing codes. A full grid with two cars per team is labelled
        as such; any other roster is labelled lap drivers only.
        """
        entries = payload.get("drivers") if isinstance(payload, dict) else None
        if not isinstance(entries, list) or not entries:
            raise SourceValidationError("drivers.json missing driver roster")
        rows = []
        for entry in entries:
            if not isinstance(entry, dict):
                raise SourceValidationError("drivers.json roster entry is not an object")
            code = _placeholder_to_none(entry.get("driver"))
            number = _placeholder_to_none(entry.get("dn"))
            first = _placeholder_to_none(entry.get("fn"))
            last = _placeholder_to_none(entry.get("ln"))
            if not isinstance(code, str) or number is None or not isinstance(last, str):
                raise SourceValidationError(
                    "drivers.json roster needs a code, car number and surname for every driver"
                )
            code = code.strip()
            surname = _ascii_letters(last)
            exception = _CODE_SURNAME_EXCEPTIONS.get(code)
            if (
                not re.fullmatch(r"[A-Z]{3}", code)
                or (exception is not None and surname != exception)
                or (exception is None and not surname.startswith(code))
            ):
                raise SourceValidationError(f"drivers.json code {code} does not match surname {last}")
            rows.append(
                {
                    "Abbreviation": code,
                    "DriverNumber": str(number).strip(),
                    "TeamName": _placeholder_to_none(entry.get("team")),
                    "TeamColor": _placeholder_to_none(entry.get("tc")),
                    "FullName": f"{first} {last}" if isinstance(first, str) else last,
                }
            )
        roster = pd.DataFrame(rows)
        if roster["Abbreviation"].duplicated().any() or roster["DriverNumber"].duplicated().any():
            raise SourceValidationError("drivers.json roster repeats a driver code or car number")
        if set(roster["Abbreviation"]) != set(laps["Driver"].astype(str)):
            raise SourceValidationError("drivers.json roster differs from the session's lap drivers")
        for row in roster.to_dict("records"):
            driver_laps = laps.loc[laps["Driver"].astype(str).eq(row["Abbreviation"])]
            if set(driver_laps["DriverNumber"].astype(str)) != {row["DriverNumber"]}:
                raise SourceValidationError(
                    f"drivers.json car number for {row['Abbreviation']} differs from its laps"
                )
            lap_teams = {canonical_team_id(team, season) for team in driver_laps["Team"]} - {None}
            team = canonical_team_id(row["TeamName"], season)
            if team is not None and lap_teams and lap_teams != {team}:
                raise SourceValidationError(
                    f"drivers.json team for {row['Abbreviation']} differs from its laps"
                )
        teams = roster["TeamName"].map(lambda value: canonical_team_id(value, season))
        counts = teams.value_counts(dropna=False)
        expected = SEASON_GRID_SIZE.get(season)
        complete = (
            expected is not None
            and len(roster) == expected
            and bool(teams.notna().all())
            and bool(counts.eq(2).all())
        )
        coverage = {
            "source": "TracingInsights drivers.json",
            "full_grid": complete,
            "drivers": len(roster),
            "expected_grid": expected,
            # Grid shortfall: zero-lap entrants, a wholly absent team, or a withdrawal.
            "missing_entries": max(expected - len(roster), 0) if expected is not None else None,
            # Listed teams with a single car; a wholly absent team cannot be named.
            "short_teams": sorted(
                team if isinstance(team, str) else "unknown"
                for team, count in counts.items()
                if count < 2 or not isinstance(team, str)
            ),
        }
        return roster, coverage

    def fetch_session(self, year: int, event: str | int, session_type: str) -> RawSession:
        kind = session_type.upper()
        if kind not in SESSION_FOLDERS or year not in COMMITS:
            raise ValueError("bulk adapter supports pinned 2022-2026 FP1/FP2/FP3/Q/R only")
        try:
            round_number = int(event)
        except (TypeError, ValueError) as exc:
            raise ValueError("bulk adapter requires an official numeric round") from exc
        race = next(
            (row for row in self.jolpica.fetch_races(year) if int(row["round"]) == round_number),
            None,
        )
        if race is None:
            raise ValueError("bulk session is absent from Jolpica calendar")
        calendar = event_from_race(race)
        source_session = next((item for item in calendar.sessions if item.kind == kind), None)
        grand_prix = next((item for item in calendar.sessions if item.kind == "R"), None)
        if source_session is None or grand_prix is None:
            raise ValueError("Jolpica calendar lacks target or Grand Prix schedule")
        now = pd.Timestamp(self.now())
        live = self.live_commit is not None
        if now.tzinfo is None:
            raise ValueError("bulk adapter clock must be timezone-aware")
        if live and now < pd.Timestamp(source_session.end):
            raise ValueError("live mirror session has not reached its scheduled end")
        if not live and now < pd.Timestamp(grand_prix.end) + timedelta(hours=24):
            raise ValueError("bulk adapter requires a fully past Grand Prix weekend")
        session_start, schedule_source = self.practice_roster.fetch_schedule(year, round_number, kind)
        if session_start.tzinfo is None or session_start >= now:
            raise SourceValidationError("FastF1 schedule must provide a past UTC session start")
        commit = self.live_commit if self.live_commit is not None else COMMITS[year]
        event_name = self.event_name_overrides.get((year, round_number), race["raceName"])
        if not isinstance(event_name, str) or not event_name:
            raise ValueError("Jolpica calendar lacks a usable event name")
        base = (
            f"https://raw.githubusercontent.com/TracingInsights/{year}/{commit}/"
            f"{quote(event_name, safe='')}/{quote(SESSION_FOLDERS[kind], safe='')}"
        )
        source_files: list[dict[str, str | int]] = [schedule_source]
        payloads = {}
        for name in ("session_laptimes.json", "weather.json", "drivers.json"):
            payloads[name], evidence = self._read_json(f"{base}/{name}", commit)
            source_files.append(evidence)
        drivers = payloads["drivers.json"]
        if not isinstance(drivers, dict) or not isinstance(drivers.get("drivers"), list):
            raise SourceValidationError("drivers.json missing driver roster")
        laps = self._laps(payloads["session_laptimes.json"])
        weather = self._weather(payloads["weather.json"])
        calendar_url = f"{_JOLPICA_BASE}/{year}.json"
        source_files.append(_canonical_source_record(calendar_url, race))
        identities = self.jolpica.fetch_drivers(year)
        source_files.append(
            _canonical_source_record(f"{_JOLPICA_BASE}/{year}/drivers.json", identities)
        )
        by_code = {row.get("code"): row.get("driverId") for row in identities if row.get("code")}
        driver_ids = {
            str(code): str(by_code[code]) for code in laps["Driver"].unique() if by_code.get(code)
        }
        results = pd.DataFrame()
        practice_roster_label = "FastF1 same-session DriverList"
        practice_roster: dict[str, Any] = {}
        if kind.startswith("FP"):
            roster_source: dict[str, str | int] | None
            try:
                results, roster_source = self.practice_roster.fetch_driver_list(
                    year, round_number, kind
                )
            except SourceUnavailableError:
                # F1's DriverList has needed an F1 TV sign-in since October 2026. The
                # mirror's own roster replaces it only after cross-checks, and its label
                # states whether zero-lap entrants could be missing.
                results, practice_roster = self._mirror_roster(drivers, laps, year)
                roster_source = None
                practice_roster_label = (
                    MIRROR_ROSTER_FULL if practice_roster["full_grid"] else MIRROR_ROSTER_PARTIAL
                )
            except (SourceValidationError, httpx.HTTPError, OSError) as exc:
                raise PracticeRosterUnavailableError(
                    f"{year}-{round_number:02d}-{kind} same-session FastF1 DriverList unavailable"
                ) from exc
            if roster_source is not None:
                if (
                    results.empty
                    or "Abbreviation" not in results
                    or results["Abbreviation"].duplicated().any()
                ):
                    raise PracticeRosterUnavailableError("same-session FastF1 DriverList invalid")
                if not set(laps["Driver"]).issubset(set(results["Abbreviation"])):
                    raise PracticeRosterUnavailableError(
                        "same-session FastF1 DriverList omits observed lap driver"
                    )
                source_files.append(roster_source)
            for code in results["Abbreviation"].astype(str):
                if by_code.get(code):
                    driver_ids[code] = str(by_code[code])
        if kind in {"Q", "R"}:
            result_rows = self.jolpica.fetch_results(
                year, round_number, cast(Literal["Q", "R"], kind)
            )
            route = "qualifying" if kind == "Q" else "results"
            source_files.append(
                _canonical_source_record(
                    f"{_JOLPICA_BASE}/{year}/{round_number}/{route}.json", result_rows
                )
            )
            results = self._results(result_rows, kind)
            for row in result_rows:
                driver = row.get("Driver") or {}
                if driver.get("code") and driver.get("driverId"):
                    driver_ids[str(driver["code"])] = str(driver["driverId"])
        telemetry: dict[str, pd.DataFrame] = {}
        if kind.startswith("FP"):
            eligible = laps.loc[laps["IsAccurate"] & laps["LapTime"].notna()]
            choices = []
            for driver, group in eligible.groupby("Driver"):
                lap = group.sort_values(["LapTime", "LapNumber"]).iloc[0]
                choices.append((str(driver), int(lap["LapNumber"])))

            def fetch_trace(choice: tuple[str, int]):
                driver, lap_number = choice
                payload, evidence = self._read_json(
                    f"{base}/{quote(driver, safe='')}/{lap_number}_tel.json", commit
                )
                return driver, self._trace(payload), evidence

            with ThreadPoolExecutor(max_workers=4) as executor:
                futures = [executor.submit(fetch_trace, choice) for choice in choices]
                for future in as_completed(futures):
                    driver, trace, evidence = future.result()
                    telemetry[driver] = trace
                    source_files.append(evidence)
        end = session_start + (source_session.end - source_session.start)
        starts = cast(pd.Series, pd.to_datetime(laps["LapStartDate"], utc=True, errors="coerce"))
        durations = cast(pd.Series, pd.to_timedelta(laps["LapTime"], errors="coerce"))
        if bool(starts.notna().any()):
            # Pair each lap's own start with its own duration so a mid-session red-flag
            # lap cannot shift session_end after the final lap started.
            per_lap_end = (starts + durations).fillna(starts)
            last_end = pd.Timestamp(per_lap_end.max())
            if isinstance(last_end, pd.Timestamp) and not bool(pd.isna(last_end)):
                end = max(end, last_end)
        if end >= now:
            raise ValueError("bulk session has a future observed end")
        source_files.sort(key=lambda item: str(item["url"]))
        source = f"TracingInsights/{year}@{commit}"
        source_labels = {
            "laps": source,
            "weather": source,
            "telemetry": source
            if telemetry
            else "not fetched; target-session telemetry excluded"
            if kind in {"Q", "R"}
            else "not fetched; no accurate timed laps",
            "results": "Jolpica official classification"
            if kind in {"Q", "R"}
            else practice_roster_label,
            "schedule": "FastF1 UTC event schedule; Jolpica event/circuit identity",
            "driver_identity": "Jolpica driverId with source driver code fallback",
            "revision": "live default-branch revision resolved for this run; not reviewed"
            if live
            else "reviewed pinned revision",
        }
        return RawSession(
            season=year,
            event_id=f"{year}-{round_number:02d}",
            circuit_id=race["Circuit"]["circuitId"],
            session_type=kind,
            session_start=session_start,
            session_end=end,
            laps=laps,
            results=results,
            weather=weather,
            telemetry=telemetry,
            source=source,
            driver_ids=driver_ids,
            completed=True,
            source_files=source_files,
            source_labels=source_labels,
            completion_evidence=(
                "Live mirror JSON published after the scheduled session end; the publisher "
                "may revise it later; Jolpica classification present for Q/R; FastF1 "
                "Finalised not asserted"
                if live
                else "Published pinned historical JSON after scheduled Grand Prix end + 24h"
                "; Jolpica classification present for Q/R; FastF1 Finalised not asserted"
            ),
            extraction_version="fastf1-merged-v1",
            telemetry_omission_reason="target-session telemetry excluded" if kind in {"Q", "R"} else None,
            practice_roster=practice_roster,
        )


def restore_source_stints(archived_laps: pd.DataFrame, payload: Any) -> pd.DataFrame | None:
    """Restore only source stint IDs after an exact driver/lap identity check."""
    if not isinstance(payload, dict) or "stint" not in payload:
        return None
    source = TracingInsightsProvider._laps(payload)
    if source["Stint"].isna().all():
        return None
    keys = ["Driver", "LapNumber"]
    archived_index = pd.MultiIndex.from_frame(archived_laps[keys])
    source = source.set_index(keys)
    if (
        archived_index.has_duplicates
        or source.index.has_duplicates
        or len(source) != len(archived_laps)
        or set(source.index) != set(archived_index)
    ):
        raise SourceValidationError("source stint identity mismatch with archived laps")
    output = archived_laps.copy()
    output["Stint"] = source["Stint"].reindex(archived_index).to_numpy()
    return output
