"""Offline boundary tests for provider ingestion and immutable local snapshots."""

import json
import os
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import httpx
import numpy as np
import pandas as pd
import pytest
from f1forecast.archive import load_summaries, write_snapshot
from f1forecast.ingestion import ingest_session, normalize_session
from f1forecast.providers import (
    FastF1Provider,
    JolpicaProvider,
    RawSession,
    SourceUnavailableError,
    _fastest_lap_trace,
    session_is_complete,
)

NOW = datetime(2026, 9, 26, 12, tzinfo=UTC)


@pytest.mark.parametrize("placeholder", [None, "None", " nan ", "NULL", ""])
def test_team_placeholder_laps_use_same_session_result_identity(placeholder):
    raw = raw_session()
    raw.laps["Team"] = placeholder
    raw.results["TeamName"] = "RB F1 Team"
    summary, tables, coverage = normalize_session(raw, NOW)
    assert summary.team_id.tolist() == ["racing_bulls"]
    assert coverage["missing_team_drivers"] == []
    assert tables["results"].TeamName.tolist() == ["RB F1 Team"]
    pd.testing.assert_series_equal(tables["laps"].Team, raw.laps.Team)


def test_missing_team_identity_is_explicit_and_keeps_zero_lap_entrant():
    raw = raw_session()
    raw.laps["Team"] = "None"
    raw.results["TeamName"] = None
    raw.results.loc[1] = {"Abbreviation": "RES", "DriverNumber": "99", "TeamName": None}
    summary, _, coverage = normalize_session(raw, NOW)
    assert set(summary.driver_code) == {"NOR", "RES"}
    assert summary.team_id.isna().all()
    assert coverage["missing_team_drivers"] == ["NOR", "RES"]
    assert coverage["complete"] is False


def test_team_alias_normalization_preserves_2024_rb_identity():
    raw = raw_session()
    raw.season = 2024
    raw.laps["Team"] = "RB"
    summary, _, _ = normalize_session(raw, NOW)
    assert summary.team_id.tolist() == ["rb"]


def test_fastest_lap_trace_preserves_car_channels_and_source_positions():
    class Car(pd.DataFrame):
        @property
        def _constructor(self):
            return Car

        def add_distance(self):
            result = self.copy()
            result["Distance"] = [0.0, 100.0]
            return result

        def add_relative_distance(self):
            return self

        def add_driver_ahead(self):
            raise AssertionError("unused driver-ahead computation must not run")

    class Joined(pd.DataFrame):
        def slice_by_lap(self, _lap, *, interpolate_edges=False):
            assert interpolate_edges
            return self

    class Positions(pd.DataFrame):
        def merge_channels(self, car):
            joined = pd.merge_asof(
                pd.DataFrame(car).sort_values("Date"),
                pd.DataFrame(self).sort_values("Date"),
                on="Date",
                direction="nearest",
            )
            return Joined(joined)

    class Lap:
        def get_car_data(self, *, pad, pad_side):
            assert (pad, pad_side) == (1, "both")
            return Car(
                {
                    "Date": pd.to_datetime(["2025-01-01T00:00:00Z", "2025-01-01T00:00:01Z"]),
                    "Speed": [200, 250],
                    "Throttle": [50, 100],
                    "Brake": [False, True],
                }
            )

        def get_pos_data(self, *, pad, pad_side):
            assert (pad, pad_side) == (1, "both")
            return Positions(
                {
                    "Date": pd.to_datetime(
                        ["2025-01-01T00:00:00.1Z", "2025-01-01T00:00:01.1Z"]
                    ),
                    "X": [10.0, 20.0],
                    "Y": [30.0, 40.0],
                }
            )

        def get_telemetry(self):
            raise AssertionError("expensive merged convenience API must not run")

    trace = _fastest_lap_trace(Lap())
    assert trace["Distance"].tolist() == [0.0, 100.0]
    assert trace["Speed"].tolist() == [200, 250]
    assert trace["Throttle"].tolist() == [50, 100]
    assert trace["Brake"].tolist() == [False, True]
    assert trace[["X", "Y"]].values.tolist() == [[10.0, 30.0], [20.0, 40.0]]


def test_fastf1_provider_paces_fetches_across_process_restarts(tmp_path, monkeypatch):
    budget = tmp_path / ".fastf1-pacing.json"
    budget.write_text(
        json.dumps({"last_fetch_start_utc": datetime.now(UTC).isoformat()}), encoding="utf-8"
    )
    sleeps = []
    monkeypatch.setattr("f1forecast.providers.time.sleep", sleeps.append)
    FastF1Provider(tmp_path)._pace_fetch()
    assert len(sleeps) == 1
    assert 89 <= sleeps[0] <= 90
    assert "last_fetch_start_utc" in json.loads(budget.read_text(encoding="utf-8"))


def test_fastf1_provider_retries_hard_rate_limit_after_window(tmp_path, monkeypatch):
    from fastf1.exceptions import RateLimitExceededError

    attempts = []
    sleeps = []

    class Session:
        def load(self, **_kwargs):
            attempts.append("load")
            if len(attempts) == 1:
                raise RateLimitExceededError("any API: 500 calls/h")

    monkeypatch.setattr("fastf1.get_session", lambda *_args: Session())
    monkeypatch.setattr("f1forecast.providers.time.sleep", sleeps.append)
    FastF1Provider(tmp_path)._load_session(2025, 1, "FP1")
    assert attempts == ["load", "load"]
    assert sleeps == [3601]


def test_fastf1_same_practice_driver_list_keeps_zero_lap_entrant(tmp_path, monkeypatch):
    class Session:
        api_path = "/static/2026/2026-03-06_Australian_Grand_Prix/2026-03-06_Practice_1/"

    source = {
        "14": {
            "RacingNumber": "14",
            "Tla": "ALO",
            "TeamName": "Aston Martin",
            "TeamColour": "229971",
            "FirstName": "Fernando",
            "LastName": "Alonso",
        },
        "18": {
            "RacingNumber": "18",
            "Tla": "STR",
            "TeamName": "Aston Martin",
            "TeamColour": "229971",
            "FirstName": "Lance",
            "LastName": "Stroll",
        },
    }
    calls = []
    monkeypatch.setattr("fastf1.get_session", lambda *_args: Session())
    monkeypatch.setattr(
        "fastf1.get_event_schedule",
        lambda _year, **_kwargs: SimpleNamespace(
            get_event_by_round=lambda _round: SimpleNamespace(get_session=lambda _kind: Session())
        ),
    )
    monkeypatch.setattr("fastf1.Cache.enable_cache", lambda *_args: None)
    monkeypatch.setattr(
        "fastf1._api.driver_info", lambda path: calls.append(path) or source
    )
    rows, provenance = FastF1Provider(tmp_path).fetch_driver_list(2026, 1, "FP1")
    assert calls == [Session.api_path]
    assert rows["Abbreviation"].tolist() == ["ALO", "STR"]
    assert rows["DriverNumber"].tolist() == ["14", "18"]
    assert rows["FullName"].tolist() == ["Fernando Alonso", "Lance Stroll"]
    assert rows["TeamColor"].tolist() == ["229971", "229971"]
    assert "Position" not in rows and "Status" not in rows
    assert provenance["url"].endswith("/DriverList.jsonStream")
    assert len(provenance["sha256"]) == 64
    assert provenance["hash_kind"] == "canonical_driver_info_json"


def test_fastf1_driver_list_reuses_one_schedule_lookup_per_year(tmp_path, monkeypatch):
    class Session:
        api_path = "/static/example/"

    class Event:
        def get_session(self, _kind):
            return Session()

    class Schedule:
        def get_event_by_round(self, _round):
            return Event()

    schedule_calls = []
    monkeypatch.setattr(
        "fastf1.get_event_schedule", lambda year, **_kwargs: schedule_calls.append(year) or Schedule()
    )
    monkeypatch.setattr("fastf1.get_session", lambda *_args: Session())
    monkeypatch.setattr("fastf1.Cache.enable_cache", lambda *_args: None)
    monkeypatch.setattr(
        "fastf1._api.driver_info",
        lambda _path: {"1": {"RacingNumber": "1", "Tla": "AAA"}},
    )
    provider = FastF1Provider(tmp_path)
    provider.fetch_driver_list(2031, 1, "FP1")
    provider.fetch_driver_list(2031, 1, "FP2")
    assert schedule_calls == [2031]


def test_fastf1_session_without_timing_data_fails_closed_as_source_unavailable(
    tmp_path, monkeypatch
):
    """Reproduces the 401 archive: load() only logs, the first data access raises."""
    from fastf1.exceptions import DataNotLoadedError

    class Session:
        def __init__(self):
            self.event = {"RoundNumber": 17, "Location": "Marina Bay"}
            self.date = pd.Timestamp("2026-10-09T09:30:00Z")

        def load(self, **_kwargs):
            return None  # FastF1 logs "Failed to load timing data" and continues.

        @property
        def laps(self):
            raise DataNotLoadedError("The data you are trying to access has not been loaded yet.")

    monkeypatch.setattr("fastf1.Cache.enable_cache", lambda *_args: None)
    monkeypatch.setattr("fastf1.get_session", lambda *_args: Session())
    with pytest.raises(
        SourceUnavailableError, match="could not load timing data for 2026 17 FP1"
    ) as error:
        FastF1Provider(tmp_path, sleep=lambda _s: None).fetch_session(2026, 17, "FP1")
    assert isinstance(error.value, RuntimeError)  # Every caller's per-session handler catches it.
    assert isinstance(error.value.__cause__, DataNotLoadedError)
    assert "F1 TV sign-in" in str(error.value)


def test_fastf1_debug_mode_load_error_is_source_unavailable(tmp_path, monkeypatch):
    """With FASTF1_DEBUG set, load() raises the first loader's error instead of logging it."""
    from fastf1._api import SessionNotAvailableError

    class Session:
        def load(self, **_kwargs):
            raise SessionNotAvailableError("No data for this session!")

    monkeypatch.setattr("fastf1.Cache.enable_cache", lambda *_args: None)
    monkeypatch.setattr("fastf1.get_session", lambda *_args: Session())
    with pytest.raises(SourceUnavailableError, match="could not load timing data") as error:
        FastF1Provider(tmp_path, sleep=lambda _s: None).fetch_session(2026, 18, "FP1")
    assert isinstance(error.value.__cause__, SessionNotAvailableError)


def test_cli_backfill_records_unavailable_sessions_and_continues(tmp_path, monkeypatch):
    from f1forecast import cli
    from test_bulk_provider import _race

    attempts = []

    def unavailable(year, event, kind, *_args, **_kwargs):
        attempts.append(kind)
        raise SourceUnavailableError(f"FastF1 could not load timing data for {year} {event} {kind}.")

    monkeypatch.setattr(
        "f1forecast.providers.JolpicaProvider.fetch_races",
        lambda _self, year: [_race()] if year == 2022 else [],
    )
    monkeypatch.setattr("f1forecast.ingestion.ingest_session", unavailable)
    code = cli.main(
        ["backfill", "--start-year", "2022", "--end-year", "2022", "--archive", str(tmp_path)]
    )
    assert code == 1
    assert attempts == ["FP1", "FP2", "FP3", "Q", "R"]  # One unavailable session never stops it.
    failures = json.loads((tmp_path / "backfill-failures.json").read_text(encoding="utf-8"))
    assert [row["session"] for row in failures] == [f"2022-01-{kind}" for kind in attempts]
    assert all("could not load timing data" in row["error"] for row in failures)


def test_fastf1_requests_get_a_deadline_and_skip_the_dead_mirror(tmp_path, monkeypatch):
    """The FastF1 mirror stalled an import indefinitely on 28 November 2026."""
    import requests
    from f1forecast.providers import (
        FASTF1_REQUEST_TIMEOUT_S,
        _configure_fastf1,
        _DefaultTimeoutAdapter,
    )
    from fastf1 import _api

    monkeypatch.setattr(_api, "base_url_mirror", _api.base_url_mirror)  # Restored afterwards.
    monkeypatch.setattr("fastf1.Cache.enable_cache", lambda *_args: None)
    session = requests.Session()
    monkeypatch.setattr("fastf1.Cache._requests_session", session)
    monkeypatch.setattr("fastf1.Cache._requests_session_cached", None)
    _configure_fastf1(tmp_path)
    _configure_fastf1(tmp_path)  # Idempotent.
    assert _api.base_url_mirror == _api.base_url
    adapter = session.get_adapter("https://livetiming.formula1.com/static/x")
    assert isinstance(adapter, _DefaultTimeoutAdapter)

    sent = []
    monkeypatch.setattr(
        "requests.adapters.HTTPAdapter.send",
        lambda self, request, **kwargs: sent.append(kwargs["timeout"]),
    )
    adapter.send(requests.Request("GET", "https://example.invalid/").prepare())
    adapter.send(requests.Request("GET", "https://example.invalid/").prepare(), timeout=3)
    assert sent == [FASTF1_REQUEST_TIMEOUT_S, 3]


def test_fastf1_cached_session_keeps_deadline_and_serves_cache_offline(tmp_path, monkeypatch):
    """The production path: FastF1's requests-cache session with the mounted adapter."""
    import io

    import fastf1
    import requests
    from f1forecast.providers import FASTF1_REQUEST_TIMEOUT_S, _configure_fastf1
    from fastf1 import _api
    from requests.adapters import HTTPAdapter
    from urllib3.response import HTTPResponse

    for name in ("_CACHE_DIR", "_requests_session_cached", "_tmp_disabled", "_ci_mode"):
        monkeypatch.setattr(fastf1.Cache, name, getattr(fastf1.Cache, name))  # Restored later.
    monkeypatch.setattr(_api, "base_url_mirror", _api.base_url_mirror)
    sent = []
    offline = {"on": False}

    def fake_send(self, request, stream=False, timeout=None, verify=True, cert=None, proxies=None):
        sent.append(timeout)
        if offline["on"]:
            raise requests.exceptions.ConnectionError("network unavailable")
        body = b'{"ok": true}'
        raw = HTTPResponse(
            body=io.BytesIO(body),
            headers={"Content-Type": "application/json", "Content-Length": str(len(body))},
            status=200,
            preload_content=False,
            decode_content=False,
            request_method=request.method,
            request_url=request.url,
        )
        return self.build_response(request, raw)

    monkeypatch.setattr(HTTPAdapter, "send", fake_send)
    cache = tmp_path / "cache"
    cache.mkdir()  # FastF1Provider creates it before configuring FastF1.
    _configure_fastf1(cache)
    url = "https://livetiming.formula1.com/static/2026/example/SessionInfo.json"
    first = fastf1.Cache.requests_get(url)
    assert first.status_code == 200 and sent == [FASTF1_REQUEST_TIMEOUT_S]
    _configure_fastf1(cache)  # A later configure builds a fresh cached session.
    offline["on"] = True
    cached = fastf1.Cache.requests_get(url)
    assert cached.status_code == 200 and getattr(cached, "from_cache", False)
    assert sent == [FASTF1_REQUEST_TIMEOUT_S]  # Served offline with no network call.


def test_fastf1_programming_error_during_load_is_not_translated(tmp_path, monkeypatch):
    class Session:
        def load(self, **_kwargs):
            raise TypeError("unexpected programming error")

    monkeypatch.setattr("fastf1.Cache.enable_cache", lambda *_args: None)
    monkeypatch.setattr("fastf1.get_session", lambda *_args: Session())
    with pytest.raises(TypeError, match="unexpected programming error"):
        FastF1Provider(tmp_path, sleep=lambda _s: None).fetch_session(2026, 18, "FP1")


def test_fastf1_driver_list_without_archive_access_is_source_unavailable(tmp_path, monkeypatch):
    from fastf1._api import SessionNotAvailableError

    class Session:
        api_path = "/static/2026/2026-10-11_Singapore_Grand_Prix/2026-10-09_Practice_1/"

    def unavailable(_path):
        raise SessionNotAvailableError("No data for this session!")

    monkeypatch.setattr(
        "fastf1.get_event_schedule",
        lambda _year, **_kwargs: SimpleNamespace(
            get_event_by_round=lambda _round: SimpleNamespace(get_session=lambda _kind: Session())
        ),
    )
    monkeypatch.setattr("fastf1.Cache.enable_cache", lambda *_args: None)
    monkeypatch.setattr("fastf1._api.driver_info", unavailable)
    with pytest.raises(SourceUnavailableError, match="DriverList unavailable") as error:
        FastF1Provider(tmp_path).fetch_driver_list(2026, 17, "FP1")
    assert isinstance(error.value.__cause__, SessionNotAvailableError)


def test_fastf1_schedule_uses_utc_session_date_and_records_source_hash(tmp_path, monkeypatch):
    class Event:
        def get_session_date(self, kind, *, utc):
            assert (kind, utc) == ("R", True)
            return pd.Timestamp("2024-11-24T06:00:00")

        def to_dict(self):
            return {"RoundNumber": 22, "Session5DateUtc": pd.Timestamp("2024-11-24T06:00:00")}

    class Schedule:
        def get_event_by_round(self, round_number):
            assert round_number == 22
            return Event()

    def schedule(year, *, backend=None):
        assert backend == "fastf1"  # Provenance names this backend's JSON URL.
        return Schedule()

    monkeypatch.setattr("fastf1.get_event_schedule", schedule)
    monkeypatch.setattr("fastf1.Cache.enable_cache", lambda *_args: None)
    start, source = FastF1Provider(tmp_path).fetch_schedule(2024, 22, "R")
    assert start == pd.Timestamp("2024-11-24T06:00:00Z")
    assert source["url"].endswith("/schedule_2024.json")
    assert len(source["sha256"]) == 64
    assert source["digest_basis"] == "canonical_event_schedule_row"


def test_alternate_source_file_hashes_and_completion_evidence_are_archived(tmp_path):
    class Provider:
        def fetch_session(self, *_args):
            raw = raw_session()
            raw.source = "Pinned public timing JSON"
            raw.source_files = [
                {
                    "url": "https://example.test/data.json",
                    "sha256": "a" * 64,
                    "bytes": 1234,
                    "commit": "b" * 40,
                }
            ]
            raw.completion_evidence = "Jolpica final classification"
            raw.driver_ids = {"NOR": "norris"}
            return raw

    snapshot = ingest_session(
        2025, 1, "FP1", tmp_path, fastf1_provider=Provider(), retrieved_at=NOW
    )
    assert snapshot.manifest["source_files"][0]["sha256"] == "a" * 64
    assert snapshot.manifest["coverage"]["completion_evidence"] == "Jolpica final classification"
    assert snapshot.summary.iloc[0]["driver_id"] == "norris"
    assert snapshot.sources["schedule"] == "Pinned public timing JSON event metadata"
    assert snapshot.manifest["extraction_version"] is None


def raw_session(*, duplicate=False, missing_channels=False):
    laps = pd.DataFrame(
        [
            {
                "Driver": "NOR",
                "DriverNumber": "4",
                "Team": "McLaren",
                "LapNumber": 1,
                "LapTime": np.timedelta64(90, "s"),
                "LapStartTime": np.timedelta64(5, "m"),
                "Compound": "MEDIUM",
                "TyreLife": 2,
                "IsAccurate": True,
                "Deleted": False,
                "PitInTime": pd.NaT,
                "PitOutTime": pd.NaT,
            },
            {
                "Driver": "NOR",
                "DriverNumber": "4",
                "Team": "McLaren",
                "LapNumber": 2,
                "LapTime": np.timedelta64(91, "s"),
                "LapStartTime": np.timedelta64(7, "m"),
                "Compound": "MEDIUM",
                "TyreLife": 3,
                "IsAccurate": True,
                "Deleted": False,
                "PitInTime": pd.NaT,
                "PitOutTime": pd.NaT,
            },
        ]
    )
    if duplicate:
        laps.loc[len(laps)] = laps.iloc[0]
    results = pd.DataFrame(
        [
            {
                "Abbreviation": "NOR",
                "DriverNumber": "4",
                "TeamName": "McLaren",
                "Position": 1,
                "Status": "Finished",
            }
        ]
    )
    telemetry = (
        {}
        if missing_channels
        else {
            "NOR": pd.DataFrame(
                {
                    "Distance": [0.0, 100.0],
                    "Speed": [200.0, 250.0],
                    "Throttle": [50.0, 100.0],
                    "Brake": [False, True],
                    "X": [1.0, 2.0],
                    "Y": [3.0, 4.0],
                }
            )
        }
    )
    return RawSession(
        season=2025,
        event_id="2025-01",
        circuit_id="albert_park",
        session_type="FP1",
        session_start=pd.Timestamp("2025-03-14T01:30:00Z"),
        session_end=pd.Timestamp("2025-03-14T02:30:00Z"),
        laps=laps,
        results=results,
        weather=pd.DataFrame([{"AirTemp": 22.0, "TrackTemp": 34.0}]),
        telemetry=telemetry,
        source="FastF1",
        completed=True,
    )


def test_jolpica_paginates_with_identifying_agent_and_caches(tmp_path):
    requested = []

    def respond(request):
        requested.append(request)
        offset = int(request.url.params["offset"])
        races = [{"round": str(i + 1)} for i in range(offset, min(offset + 100, 101))]
        return httpx.Response(
            200,
            json={
                "MRData": {
                    "total": "101",
                    "limit": "100",
                    "offset": str(offset),
                    "RaceTable": {"Races": races},
                }
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(respond))
    provider = JolpicaProvider(tmp_path, client=client, min_interval_s=0)
    assert len(provider.fetch_races(2025)) == 101
    assert len(provider.fetch_races(2025)) == 101
    assert [int(r.url.params["offset"]) for r in requested] == [0, 100]
    assert all(int(r.url.params["limit"]) <= 100 for r in requested)
    assert all("F1Forecast/" in r.headers["user-agent"] for r in requested)


def test_fastf1_finalised_status_proves_completion():
    assert session_is_complete(
        pd.DataFrame({"Status": ["Started", "Finished", "Finalised", "Ends"]})
    )
    assert not session_is_complete(pd.DataFrame({"Status": ["Started", "Finished"]}))


def test_jolpica_429_respects_retry_after_and_budget(tmp_path):
    attempts = 0
    waits = []

    def respond(_request):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "2"})
        return httpx.Response(
            200,
            json={
                "MRData": {"total": "0", "limit": "100", "offset": "0", "RaceTable": {"Races": []}}
            },
        )

    provider = JolpicaProvider(
        tmp_path,
        client=httpx.Client(transport=httpx.MockTransport(respond)),
        min_interval_s=0,
        sleep=waits.append,
        max_requests=2,
    )
    assert provider.fetch_races(2025) == []
    assert waits == [2.0]
    assert attempts == 2
    with pytest.raises(RuntimeError, match="budget"):
        provider.fetch_races(2026)


def test_jolpica_stale_cache_revalidates_but_fresh_cache_does_not(tmp_path):
    attempts = 0

    def respond(_request):
        nonlocal attempts
        attempts += 1
        return httpx.Response(
            200,
            json={
                "MRData": {
                    "total": "1",
                    "limit": "100",
                    "offset": "0",
                    "RaceTable": {"Races": [{"round": str(attempts)}]},
                }
            },
        )

    provider = JolpicaProvider(
        tmp_path,
        client=httpx.Client(transport=httpx.MockTransport(respond)),
        min_interval_s=0,
        cache_ttl_s=3600,
    )
    assert provider.fetch_races(2025)[0]["round"] == "1"
    assert provider.fetch_races(2025)[0]["round"] == "1"
    cached = next(tmp_path.glob("2025_*.json"))
    os.utime(cached, (1, 1))
    assert provider.fetch_races(2025)[0]["round"] == "2"
    assert attempts == 2


@pytest.mark.parametrize(
    "target,route,key", [("Q", "qualifying", "QualifyingResults"), ("R", "results", "Results")]
)
def test_jolpica_classification_endpoint_paginates_nested_race_rows(tmp_path, target, route, key):
    requests = []

    def respond(request):
        requests.append(request)
        offset = int(request.url.params["offset"])
        items = [{"position": str(index + 1)} for index in range(offset, min(offset + 100, 101))]
        return httpx.Response(
            200,
            json={
                "MRData": {
                    "total": "101",
                    "limit": "100",
                    "offset": str(offset),
                    "RaceTable": {"Races": [{key: items}]},
                }
            },
        )

    provider = JolpicaProvider(
        tmp_path, client=httpx.Client(transport=httpx.MockTransport(respond)), min_interval_s=0
    )
    rows = provider.fetch_results(2025, 4, target)
    assert len(rows) == 101
    assert [int(request.url.params["offset"]) for request in requests] == [0, 100]
    assert all(request.url.path.endswith(f"/2025/4/{route}.json") for request in requests)


def test_normalization_preserves_missing_channels_and_availability():
    summary, tables, coverage = normalize_session(raw_session(missing_channels=True), NOW)
    row = summary.iloc[0]
    assert row["event_id"] == "2025-01"
    assert row["session_id"] == "2025-01-FP1"
    assert row["driver_id"] == "nor"
    assert row["pace_s"] == 90.5
    assert row["usable_laps"] == 2
    assert pd.isna(row["mean_speed"])
    assert row["available_at"] == pd.Timestamp(NOW)
    assert row["provenance"] == "retrospective"
    assert coverage["missing_telemetry_drivers"] == ["NOR"]
    assert tables["telemetry"].empty


def test_normalization_rejects_duplicate_lap_identity():
    with pytest.raises(ValueError, match="duplicate"):
        normalize_session(raw_session(duplicate=True), NOW)


@pytest.mark.parametrize("accurate", [False, True])
def test_interrupted_race_lap_is_preserved_but_excluded_from_pace(accurate):
    # Pinned 2022 Monaco race: ALB lap 29 lasted 1297.333 s (IsAccurate=False).
    raw = raw_session()
    raw.session_type = "R"
    raw.laps["LapTime"] = pd.to_timedelta([90.0, 1297.333], unit="s")
    raw.laps.loc[1, "IsAccurate"] = accurate
    summary, tables, coverage = normalize_session(raw, NOW)
    assert tables["laps"]["lap_seconds"].tolist() == [90.0, 1297.333]
    assert tables["laps"]["usable"].tolist() == [True, False]
    assert summary.iloc[0]["pace_s"] == 90.0
    assert summary.iloc[0]["usable_laps"] == 1
    assert coverage["out_of_pace_range_laps"] == 1


@pytest.mark.parametrize("seconds", [-1, 86400])
def test_invalid_lap_duration_still_rejects_source_units(seconds):
    raw = raw_session()
    raw.laps["LapTime"] = pd.to_timedelta([90, seconds], unit="s")
    with pytest.raises(ValueError, match="lap time seconds") as error:
        normalize_session(raw, NOW)
    assert type(error.value).__name__ == "SourceValidationError"


def test_duplicate_lap_timestamp_is_an_expected_source_failure():
    raw = raw_session()
    raw.laps.loc[1, "LapStartTime"] = raw.laps.loc[0, "LapStartTime"]
    with pytest.raises(ValueError, match="duplicate lap timestamp") as error:
        normalize_session(raw, NOW)
    assert type(error.value).__name__ == "SourceValidationError"


def test_inaccurate_zero_timestamp_placeholders_are_retained_and_excluded():
    # Pinned Spain 2025 FP3 repeats zero LapStartTime only on inaccurate source rows.
    raw = raw_session()
    extra = raw.laps.iloc[[1]].copy()
    extra["LapNumber"] = 3
    raw.laps = pd.DataFrame([*raw.laps.to_dict("records"), *extra.to_dict("records")])
    raw.laps["LapStartTime"] = pd.to_timedelta([300, 0, 0], unit="s")
    raw.laps["IsAccurate"] = [True, False, False]
    summary, tables, coverage = normalize_session(raw, NOW)
    assert summary.iloc[0]["pace_s"] == 90.0
    assert tables["laps"]["LapStartTime"].dt.total_seconds().tolist() == [300, 0, 0]
    assert tables["laps"]["usable"].tolist() == [True, False, False]
    assert coverage["invalid_lap_timestamp_rows"] == 2


def test_corrupt_driver_trace_is_preserved_separately_without_losing_valid_session(tmp_path):
    raw = raw_session()
    raw.laps = pd.DataFrame([
        *raw.laps.to_dict("records"),
        *raw.laps.assign(Driver="PIA", DriverNumber="81").to_dict("records"),
    ])
    raw.telemetry["PIA"] = raw.telemetry["NOR"].copy()
    # Pinned Belgium 2026 FP2 GAS lap 12 has distances down to -4209.187 m.
    raw.telemetry["NOR"].loc[0, "Distance"] = -4209.187175981231
    summary, tables, coverage = normalize_session(raw, NOW)
    summary = summary.set_index("driver_code")
    assert pd.isna(summary.loc["NOR", "mean_speed"])
    assert summary.loc["PIA", "mean_speed"] == 225.0
    assert set(tables["telemetry"]["driver_id"]) == {"pia"}
    assert tables["rejected_telemetry"]["Distance"].tolist() == [-4209.187175981231, 100.0]
    assert set(tables["rejected_telemetry"]["driver_code"]) == {"NOR"}
    assert coverage["missing_telemetry_drivers"] == ["NOR"]
    assert "distance metres" in coverage["rejected_telemetry_drivers"]["NOR"]
    assert coverage["session_complete"]
    assert not coverage["complete"]
    manifest = write_snapshot(
        tmp_path, {"session_id": "2025-01-FP1", "source": "FastF1",
                   "retrieved_at": NOW.isoformat(), "coverage": coverage},
        summary.reset_index(), tables,
    )
    preserved = pd.read_parquet(
        tmp_path / "snapshots" / manifest["snapshot_id"] / "rejected_telemetry.parquet"
    )
    assert preserved["Distance"].tolist() == [-4209.187175981231, 100.0]


def test_fastf1_pacing_uses_injected_deadline_sleep(tmp_path):
    budget = tmp_path / ".fastf1-pacing.json"
    budget.write_text(
        json.dumps({"last_fetch_start_utc": datetime.now(UTC).isoformat()}), encoding="utf-8"
    )
    sleeps = []
    provider = FastF1Provider(tmp_path, sleep=sleeps.append)
    provider._pace_fetch()
    assert len(sleeps) == 1
    assert 89 <= sleeps[0] <= 90


def test_normalization_uses_telemetry_units_and_real_geometry():
    summary, tables, coverage = normalize_session(raw_session(), NOW)
    row = summary.iloc[0]
    assert row["mean_speed"] == 225.0
    assert row["mean_throttle"] == 0.75
    assert row["brake_fraction"] == 0.5
    assert tables["telemetry"]["speed_kph"].tolist() == [200.0, 250.0]
    assert tables["circuit"]["x"].tolist() == [1.0, 2.0]
    assert coverage["missing_telemetry_drivers"] == []


def test_unresolved_identity_preserves_trace_without_attaching_it_to_a_driver(tmp_path):
    raw = raw_session()
    raw.driver_ids = {"NOR": None, "PIA": "piastri"}
    raw.laps = pd.DataFrame([
        *raw.laps.to_dict("records"),
        *raw.laps.assign(Driver="PIA", DriverNumber="81").to_dict("records"),
    ])
    raw.telemetry["PIA"] = raw.telemetry["NOR"].copy()

    summary, tables, coverage = normalize_session(raw, NOW)
    by_code = summary.set_index("driver_code")
    assert pd.isna(by_code.loc["NOR", "driver_id"])
    assert pd.isna(by_code.loc["NOR", "mean_speed"])
    assert by_code.loc["NOR", "pace_s"] == 90.5
    assert by_code.loc["PIA", "driver_id"] == "piastri"
    assert by_code.loc["PIA", "mean_speed"] == 225.0
    assert set(tables["telemetry"]["driver_id"]) == {"piastri"}
    assert set(tables["rejected_telemetry"]["driver_code"]) == {"NOR"}
    assert tables["rejected_telemetry"]["Speed"].tolist() == [200.0, 250.0]
    assert coverage["missing_telemetry_drivers"] == ["NOR"]
    assert "identity" in coverage["rejected_telemetry_drivers"]["NOR"]
    assert not coverage["complete"]

    manifest = write_snapshot(
        tmp_path,
        {"session_id": "2025-01-FP1", "source": "FastF1",
         "retrieved_at": NOW.isoformat(), "coverage": coverage},
        summary,
        tables,
    )
    preserved = pd.read_parquet(
        tmp_path / "snapshots" / manifest["snapshot_id"] / "rejected_telemetry.parquet"
    )
    assert preserved["Speed"].tolist() == [200.0, 250.0]
    assert preserved["driver_code"].tolist() == ["NOR", "NOR"]


def test_normalization_clamps_submetre_fastf1_distance_interpolation():
    raw = raw_session()
    raw.telemetry["NOR"].loc[0, "Distance"] = -0.02
    _, tables, _ = normalize_session(raw, NOW)
    assert tables["telemetry"]["distance_m"].tolist() == [0.0, 100.0]


def test_result_only_nonstarter_retains_status_without_inventing_laps():
    raw = raw_session()
    raw.results = pd.concat(
        [
            raw.results,
            pd.DataFrame(
                [
                    {
                        "Abbreviation": "PIA",
                        "DriverNumber": "81",
                        "TeamName": "McLaren",
                        "Position": pd.NA,
                        "Status": "Did not start",
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    summary, _, coverage = normalize_session(raw, NOW)
    nonstarter = summary.set_index("driver_code").loc["PIA"]
    assert nonstarter["status"] == "Did not start"
    assert pd.isna(nonstarter["position"])
    assert nonstarter["usable_laps"] == 0
    assert coverage["missing_lap_drivers"] == ["PIA"]


def test_stationary_telemetry_may_repeat_distance_with_distinct_timestamps():
    raw = raw_session()
    raw.telemetry["NOR"] = pd.DataFrame(
        {
            "Date": pd.to_datetime(["2025-03-14T01:32:00Z", "2025-03-14T01:32:01Z"]),
            "Distance": [0.0, 0.0],
            "Speed": [0.0, 0.0],
            "Throttle": [0.0, 0.0],
            "Brake": [True, True],
        }
    )
    _, tables, _ = normalize_session(raw, NOW)
    assert tables["telemetry"]["distance_m"].tolist() == [0.0, 0.0]


def test_small_throttle_overshoot_is_capped_to_fraction():
    raw = raw_session()
    raw.telemetry["NOR"].loc[1, "Throttle"] = 104.0
    summary, tables, _ = normalize_session(raw, NOW)
    assert tables["telemetry"]["throttle_fraction"].tolist() == [0.5, 1.0]
    assert summary.iloc[0]["mean_throttle"] == 0.75


def test_qualifying_gap_compares_same_qualifying_phase():
    raw = raw_session()
    raw.session_type = "Q"
    raw.laps = pd.DataFrame(
        [
            *raw.laps.to_dict("records"),
            *raw.laps.assign(
                Driver="PIA", DriverNumber="81", LapTime=np.timedelta64(87, "s")
            ).to_dict("records"),
        ]
    )
    raw.results = pd.DataFrame(
        [
            {
                "Abbreviation": "NOR",
                "DriverNumber": "4",
                "TeamName": "McLaren",
                "Position": 1,
                "Status": "Finished",
                "Q1": np.timedelta64(90, "s"),
                "Q2": np.timedelta64(88, "s"),
                "Q3": pd.NaT,
            },
            {
                "Abbreviation": "PIA",
                "DriverNumber": "81",
                "TeamName": "McLaren",
                "Position": 18,
                "Status": "Finished",
                "Q1": np.timedelta64(91, "s"),
                "Q2": pd.NaT,
                "Q3": pd.NaT,
            },
        ]
    )
    summary, _, _ = normalize_session(raw, NOW)
    assert summary.set_index("driver_code").loc["NOR", "qualifying_gap"] == 0.0
    assert summary.set_index("driver_code").loc["PIA", "qualifying_gap"] == 1.0


@pytest.mark.parametrize("status", ["Did not start", "Disqualified", "DNS", "DSQ"])
def test_nonclassification_status_clears_numeric_provider_position(status):
    raw = raw_session()
    raw.session_type = "R"
    raw.results.loc[0, "Status"] = status
    summary, _, _ = normalize_session(raw, NOW)
    assert pd.isna(summary.iloc[0]["position"])
    assert summary.iloc[0]["status"] == status


def test_archive_is_resumable_and_keeps_original_snapshot(tmp_path):
    summary, tables, coverage = normalize_session(raw_session(), NOW)
    manifest = {
        "event_id": "2025-01",
        "session_id": "2025-01-FP1",
        "retrieved_at": NOW.isoformat(),
        "source": "FastF1",
        "coverage": coverage,
    }
    first = write_snapshot(tmp_path, manifest, summary, tables)
    second = write_snapshot(tmp_path, manifest, summary, tables)
    assert second == first
    loaded = load_summaries(tmp_path)
    assert len(loaded) == 1
    assert loaded.iloc[0]["source_snapshot_id"] == first["snapshot_id"]
    assert bool(loaded.iloc[0]["session_complete"])
    assert list(tmp_path.glob("snapshots/*/summary.parquet"))


def test_ingest_session_returns_archive_snapshot_without_refetch(tmp_path):
    class Provider:
        calls = 0

        def fetch_session(self, year, event, session):
            self.calls += 1
            assert (year, event, session) == (2025, 1, "FP1")
            return raw_session()

    provider = Provider()
    first = ingest_session(2025, 1, "FP1", tmp_path, fastf1_provider=provider, retrieved_at=NOW)
    second = ingest_session(2025, 1, "FP1", tmp_path, fastf1_provider=provider, retrieved_at=NOW)
    assert provider.calls == 1
    assert first.manifest["snapshot_id"] == second.manifest["snapshot_id"]
    assert len(second.summary) == 1


def test_refresh_preserves_old_snapshot_and_selects_newest(tmp_path):
    class Provider:
        calls = 0

        def fetch_session(self, *_args):
            self.calls += 1
            raw = raw_session()
            raw.laps.loc[0, "LapTime"] = np.timedelta64(89 if self.calls == 2 else 90, "s")
            return raw

    provider = Provider()
    first = ingest_session(2025, 1, "FP1", tmp_path, fastf1_provider=provider, retrieved_at=NOW)
    second = ingest_session(
        2025,
        1,
        "FP1",
        tmp_path,
        fastf1_provider=provider,
        retrieved_at=NOW + timedelta(hours=1),
        refresh=True,
    )
    assert provider.calls == 2
    assert first.manifest["snapshot_id"] != second.manifest["snapshot_id"]
    assert len(list((tmp_path / "snapshots").iterdir())) == 2
    loaded = load_summaries(tmp_path)
    assert loaded.iloc[0]["pace_s"] == 90.0
    assert loaded.iloc[0]["source_snapshot_id"] == second.manifest["snapshot_id"]


def test_incomplete_snapshot_is_refetched_on_next_ingest(tmp_path):
    class Provider:
        calls = 0

        def fetch_session(self, *_args):
            self.calls += 1
            return raw_session(missing_channels=self.calls == 1)

    provider = Provider()
    first = ingest_session(2025, 1, "FP1", tmp_path, fastf1_provider=provider, retrieved_at=NOW)
    second = ingest_session(
        2025, 1, "FP1", tmp_path, fastf1_provider=provider, retrieved_at=NOW + timedelta(hours=1)
    )
    assert first.manifest["coverage"]["complete"] is False
    assert second.manifest["coverage"]["complete"] is True
    assert provider.calls == 2


def test_explicit_prospective_capture_retains_actual_fetch_time():
    raw = raw_session()
    summary, _, _ = normalize_session(raw, NOW, provenance="prospective")
    assert summary.iloc[0]["provenance"] == "prospective"
    assert summary.iloc[0]["available_at"] == pd.Timestamp(NOW)


def test_sprint_qualifying_session_is_archived_without_race_label():
    raw = raw_session()
    raw.session_type = "SQ"
    summary, _, _ = normalize_session(raw, NOW)
    assert summary.iloc[0]["session_type"] == "SQ"
    assert summary.iloc[0]["session_id"] == "2025-01-SQ"


def test_jolpica_identity_join_uses_stable_driver_id(tmp_path):
    class FastProvider:
        def fetch_session(self, *_args):
            return raw_session()

    class Jolpica:
        def fetch_races(self, _year):
            return [{"round": "1", "Circuit": {"circuitId": "albert_park"}}]

        def fetch_drivers(self, _year):
            return [{"driverId": "norris", "code": "NOR", "permanentNumber": "4"}]

    snapshot = ingest_session(
        2025,
        1,
        "FP1",
        tmp_path,
        fastf1_provider=FastProvider(),
        jolpica_provider=Jolpica(),
        retrieved_at=NOW,
    )
    assert snapshot.summary.iloc[0]["driver_id"] == "norris"
    assert snapshot.manifest["coverage"]["unmatched_identity_drivers"] == []


def test_self_resolved_identities_flag_codes_without_a_stable_id(tmp_path):
    """The mirror path resolves ids itself; an unknown code must not pass silently."""
    raw = raw_session()
    extra = raw.laps.iloc[[0]].assign(Driver="HIR", DriverNumber="50", LapNumber=1)
    raw.laps = pd.concat([raw.laps, extra], ignore_index=True)
    raw.driver_ids = {"NOR": "norris"}  # Jolpica's season list lacked HIR.
    raw.source_labels = {"driver_identity": "Jolpica driverId with source driver code fallback"}

    class MirrorLike:
        def fetch_session(self, *_args):
            return raw

    snapshot = ingest_session(
        2025, 1, "FP1", tmp_path, fastf1_provider=MirrorLike(), retrieved_at=NOW
    )
    coverage = snapshot.manifest["coverage"]
    assert coverage["unmatched_identity_drivers"] == ["HIR"]
    assert snapshot.sources["driver_identity"].startswith("Jolpica driverId")


def test_in_progress_race_snapshot_is_marked_incomplete_and_refetched(tmp_path):
    class Provider:
        calls = 0

        def fetch_session(self, *_args):
            self.calls += 1
            raw = raw_session()
            raw.session_type = "R"
            raw.completed = self.calls > 1
            return raw

    provider = Provider()
    first = ingest_session(2025, 1, "R", tmp_path, fastf1_provider=provider, retrieved_at=NOW)
    assert not bool(load_summaries(tmp_path).iloc[0]["session_complete"])
    second = ingest_session(
        2025, 1, "R", tmp_path, fastf1_provider=provider, retrieved_at=NOW + timedelta(hours=1)
    )
    assert first.manifest["coverage"]["session_complete"] is False
    assert second.manifest["coverage"]["session_complete"] is True
    assert provider.calls == 2


def test_fastf1_maps_2023_sprint_qualifying_to_sprint_shootout(tmp_path, monkeypatch):
    requested = []

    class Session:
        def load(self, **_kwargs):
            return None

    def get_session(year, event, kind):
        requested.append((year, event, kind))
        return Session()

    monkeypatch.setattr("fastf1.get_session", get_session)
    provider = FastF1Provider(tmp_path)
    provider._load_session(2023, 4, "SQ")
    provider._load_session(2024, 5, "SQ")
    assert requested == [(2023, 4, "SS"), (2024, 5, "SQ")]

    schedule_kinds = []

    class Event:
        def get_session_date(self, kind, *, utc):
            assert utc is True
            schedule_kinds.append(kind)
            return pd.Timestamp("2023-04-29T08:30:00Z")

        def to_dict(self):
            return {"RoundNumber": 4}

    class Schedule:
        def get_event_by_round(self, _round):
            return Event()

    monkeypatch.setattr("fastf1.get_event_schedule", lambda *_args, **_kwargs: Schedule())
    monkeypatch.setattr("fastf1.Cache.enable_cache", lambda *_args: None)
    provider.fetch_schedule(2023, 4, "SQ")
    assert schedule_kinds == ["SS"]


def test_fastf1_session_end_pairs_each_lap_start_with_its_own_duration(tmp_path, monkeypatch):
    class Laps(pd.DataFrame):
        @property
        def _constructor(self):
            return Laps

        def pick_drivers(self, _driver):
            return self

        def pick_accurate(self):
            return self

        def pick_fastest(self):
            return None

    laps = Laps(
        [
            {
                "Driver": "NOR",
                "LapStartDate": pd.Timestamp("2025-03-14T09:10:00Z"),
                "LapTime": np.timedelta64(45, "m"),  # Mid-session red flag
            },
            {
                "Driver": "NOR",
                "LapStartDate": pd.Timestamp("2025-03-14T09:58:00Z"),
                "LapTime": np.timedelta64(90, "s"),
            },
            {
                "Driver": "PIA",
                "LapStartDate": pd.Timestamp("2025-03-14T09:59:10Z"),
                "LapTime": pd.NaT,
            },
        ]
    )

    class Session:
        def __init__(self):
            self.event = {"RoundNumber": 1, "Location": "Melbourne"}
            self.date = pd.Timestamp("2025-03-14T09:00:00Z")
            self.results = pd.DataFrame(
                [{"Abbreviation": "NOR", "DriverNumber": "4", "TeamName": "McLaren"}]
            )
            self.weather_data = pd.DataFrame([{"AirTemp": 22.0, "TrackTemp": 34.0}])
            self.session_status = pd.DataFrame({"Status": ["Started", "Finalised"]})
            self.laps = laps

        def load(self, **_kwargs):
            return None

    monkeypatch.setattr("fastf1.Cache.enable_cache", lambda *_args: None)
    monkeypatch.setattr("fastf1.get_session", lambda *_args: Session())
    provider = FastF1Provider(tmp_path, sleep=lambda _s: None)
    raw = provider.fetch_session(2025, 1, "Q")
    # Must be 09:58:00 + 90s = 09:59:30Z, NOT 09:59:10 + 45m = 10:44:10Z.
    assert raw.session_end == pd.Timestamp("2025-03-14T09:59:30Z")


def test_load_event_snapshots_selects_latest_version_per_session(tmp_path):
    from f1forecast.archive import load_event_snapshots

    raw_fp1_old = raw_session()
    s1, t1, c1 = normalize_session(raw_fp1_old, NOW)
    m1 = write_snapshot(
        tmp_path,
        {
            "event_id": "2025-01",
            "session_id": "2025-01-FP1",
            "retrieved_at": NOW.isoformat(),
            "source": "FastF1",
            "coverage": c1,
        },
        s1,
        t1,
    )
    raw_fp1_new = raw_session()
    raw_fp1_new.laps.loc[0, "LapTime"] = np.timedelta64(88, "s")
    s2, t2, c2 = normalize_session(raw_fp1_new, NOW + timedelta(hours=1))
    m2 = write_snapshot(
        tmp_path,
        {
            "event_id": "2025-01",
            "session_id": "2025-01-FP1",
            "retrieved_at": (NOW + timedelta(hours=1)).isoformat(),
            "source": "FastF1",
            "coverage": c2,
        },
        s2,
        t2,
    )
    raw_fp2 = raw_session()
    raw_fp2.session_type = "FP2"
    s3, t3, c3 = normalize_session(raw_fp2, NOW)
    m3 = write_snapshot(
        tmp_path,
        {
            "event_id": "2025-01",
            "session_id": "2025-01-FP2",
            "retrieved_at": NOW.isoformat(),
            "source": "FastF1",
            "coverage": c3,
        },
        s3,
        t3,
    )
    raw_other = raw_session()
    raw_other.event_id = "2025-02"
    s4, t4, c4 = normalize_session(raw_other, NOW)
    write_snapshot(
        tmp_path,
        {
            "event_id": "2025-02",
            "session_id": "2025-02-FP1",
            "retrieved_at": NOW.isoformat(),
            "source": "FastF1",
            "coverage": c4,
        },
        s4,
        t4,
    )

    loaded = load_event_snapshots(tmp_path, "2025-01", use_catalog=True)
    assert [manifest["snapshot_id"] for manifest, _, _ in loaded] == [
        m2["snapshot_id"],
        m3["snapshot_id"],
    ]
    assert m1["snapshot_id"] != m2["snapshot_id"]


def test_load_summaries_handles_mixed_v1_v2_schemas_and_preserves_dtypes(tmp_path):
    raw_v1 = raw_session()
    raw_v1.completed = False
    raw_v1.results["Status"] = None
    s1_old, t1_old, c1_old = normalize_session(raw_v1, NOW)
    s1_old = s1_old.drop(columns=["best_pace_s", "qualifying_phase", "qualifying_best_gap_s"], errors="ignore")
    write_snapshot(
        tmp_path,
        {
            "event_id": "2025-01",
            "session_id": "2025-01-FP1",
            "retrieved_at": NOW.isoformat(),
            "source": "FastF1",
            "coverage": c1_old,
        },
        s1_old,
        t1_old,
    )
    # Newer v1 snapshot for FP1 (still lacks v2 columns, all-None status)
    s1_new = s1_old.assign(pace_s=89.5)
    m1_new = write_snapshot(
        tmp_path,
        {
            "event_id": "2025-01",
            "session_id": "2025-01-FP1",
            "retrieved_at": (NOW + timedelta(minutes=30)).isoformat(),
            "source": "FastF1",
            "coverage": c1_old,
        },
        s1_new,
        t1_old,
    )
    # v2 Q snapshot with qualifying_phase and qualifying_best_gap_s
    raw_q = raw_session()
    raw_q.session_type = "Q"
    raw_q.results["Q1"] = np.timedelta64(89, "s")
    raw_q.results["Q2"] = np.timedelta64(88, "s")
    raw_q.results["Q3"] = np.timedelta64(87, "s")
    s2, t2, c2 = normalize_session(raw_q, NOW + timedelta(hours=1))
    m2 = write_snapshot(
        tmp_path,
        {
            "event_id": "2025-01",
            "session_id": "2025-01-Q",
            "retrieved_at": (NOW + timedelta(hours=1)).isoformat(),
            "source": "FastF1",
            "coverage": c2,
        },
        s2,
        t2,
    )

    from_catalog = load_summaries(tmp_path, use_catalog=True)
    from_files = load_summaries(tmp_path, use_catalog=False)
    pd.testing.assert_frame_equal(from_catalog, from_files)
    assert from_catalog["source_snapshot_id"].tolist() == [m1_new["snapshot_id"], m2["snapshot_id"]]
    assert from_catalog["session_complete"].tolist() == [False, True]
    assert from_catalog["session_complete"].dtype == np.dtype("bool")
    for ts_col in ("session_start", "session_end", "observed_at", "available_at"):
        assert str(from_catalog[ts_col].dtype) == "datetime64[ns, UTC]"
    by_session = from_catalog.set_index("session_id")
    assert by_session.loc["2025-01-FP1", "pace_s"] == 89.5
    assert pd.isna(by_session.loc["2025-01-FP1", "best_pace_s"])
    assert pd.isna(by_session.loc["2025-01-FP1", "qualifying_phase"])
    assert by_session.loc["2025-01-Q", "best_pace_s"] == 90.0
    assert by_session.loc["2025-01-Q", "qualifying_phase"] == 3.0
    assert by_session.loc["2025-01-Q", "qualifying_best_gap_s"] == 0.0

    # Archive where every snapshot has an all-None object column preserves object dtype
    all_null_root = tmp_path / "all_null"
    for suffix, session_id in [("a", "2025-01-FP1"), ("b", "2025-01-FP2")]:
        raw_fp = raw_session()
        raw_fp.session_type = session_id.rsplit("-", 1)[-1]
        raw_fp.results["Status"] = None
        summary_fp, tables_fp, cov_fp = normalize_session(raw_fp, NOW)
        write_snapshot(
            all_null_root,
            {
                "event_id": "2025-01",
                "session_id": session_id,
                "retrieved_at": NOW.isoformat(),
                "source": f"FastF1-{suffix}",
                "coverage": cov_fp,
            },
            summary_fp,
            tables_fp,
        )
    null_loaded = load_summaries(all_null_root, use_catalog=True)
    assert null_loaded["status"].dtype == np.dtype("object")
    assert null_loaded["status"].isna().all()


def test_load_summaries_handles_empty_and_missing_catalogs(tmp_path):
    from f1forecast.archive import _connect

    missing = tmp_path / "does-not-exist"
    assert load_summaries(missing, use_catalog=True).empty
    assert load_summaries(missing, use_catalog=False).empty

    empty = tmp_path / "empty-catalog"
    with _connect(empty):
        pass
    assert load_summaries(empty, use_catalog=True).empty
    assert load_summaries(empty, use_catalog=False).empty


@pytest.mark.parametrize(
    "raw_name,season,expected",
    [
        ("Red Bull", 2026, "red_bull_racing"),
        ("Red Bull Racing", 2026, "red_bull_racing"),
        ("Alpine F1 Team", 2026, "alpine"),
        ("Alpine", 2026, "alpine"),
        ("Cadillac F1 Team", 2026, "cadillac"),
        ("Cadillac", 2026, "cadillac"),
        ("RB F1 Team", 2026, "racing_bulls"),
        ("Racing Bulls", 2026, "racing_bulls"),
        ("RB F1 Team", 2024, "rb"),
        ("RB", 2024, "rb"),
        ("Sauber", 2024, "kick_sauber"),
        ("Sauber", 2025, "kick_sauber"),
        ("Kick Sauber", 2025, "kick_sauber"),
        ("Sauber", 2018, "sauber"),
    ],
)
def test_canonical_team_id_unifies_jolpica_and_fastf1_aliases(raw_name, season, expected):
    from f1forecast.identity import canonical_team_id

    assert canonical_team_id(raw_name, season) == expected
