"""Offline contract tests for pinned, historical public JSON ingestion."""

from __future__ import annotations

from datetime import UTC, datetime
from hashlib import sha256

import httpx
import pandas as pd
import pytest
from f1forecast.bulk_provider import COMMITS, TracingInsightsProvider
from f1forecast.ingestion import normalize_session


def _race() -> dict:
    return {
        "season": "2022",
        "round": "1",
        "raceName": "Bahrain Grand Prix",
        "Circuit": {"circuitId": "bahrain", "Location": {"country": "Bahrain"}},
        "FirstPractice": {"date": "2022-03-18", "time": "12:00:00Z"},
        "SecondPractice": {"date": "2022-03-18", "time": "15:00:00Z"},
        "ThirdPractice": {"date": "2022-03-19", "time": "12:00:00Z"},
        "Qualifying": {"date": "2022-03-19", "time": "15:00:00Z"},
        "date": "2022-03-20",
        "time": "15:00:00Z",
    }


def _laps() -> dict:
    return {
        "drv": ["LEC", "LEC", "VER", "VER"],
        "dNum": ["16", "16", "1", "1"],
        "team": ["Ferrari", "Ferrari", "Red Bull Racing", "Red Bull Racing"],
        "lap": [1, 2, 1, 2],
        "time": [92.0, 91.0, 94.0, 93.0],
        "iacc": [True, True, True, True],
        "del": [False, False, False, False],
        "pin": ["None"] * 4,
        "pout": ["None"] * 4,
        "life": [1, 2, 1, 2],
        "compound": ["SOFT"] * 4,
        "stint": [1, 1, 1, 1],
        "pb": [False, True, False, True],
        "lSD": [
            "2022-03-18T12:05:00",
            "2022-03-18T12:07:00",
            "2022-03-18T12:06:00",
            "2022-03-18T12:08:00",
        ],
        "lST": [300.0, 420.0, 360.0, 480.0],
        "sesT": [392.0, 511.0, 454.0, 573.0],
    }


class _Jolpica:
    def fetch_races(self, year):
        assert year == 2022
        return [_race()]

    def fetch_drivers(self, year):
        assert year == 2022
        return [
            {"code": "LEC", "driverId": "leclerc"},
            {"code": "VER", "driverId": "max_verstappen"},
        ]

    def fetch_results(self, year, round_number, target):
        assert (year, round_number) == (2022, 1)
        if target == "Q":
            return [
                {
                    "position": "1",
                    "number": "16",
                    "Driver": {"code": "LEC", "driverId": "leclerc"},
                    "Constructor": {"name": "Ferrari"},
                    "Q1": "1:31.000",
                    "Q2": "1:30.000",
                    "Q3": "1:29.000",
                },
                {
                    "position": "2",
                    "number": "1",
                    "Driver": {"code": "VER", "driverId": "max_verstappen"},
                    "Constructor": {"name": "Red Bull Racing"},
                    "Q1": "1:32.000",
                    "Q2": "1:31.000",
                    "Q3": "1:29.500",
                },
            ]
        return [
            {
                "position": "1",
                "number": "16",
                "status": "Finished",
                "Driver": {"code": "LEC", "driverId": "leclerc"},
                "Constructor": {"name": "Ferrari"},
            },
            {
                "position": "2",
                "number": "1",
                "status": "Finished",
                "Driver": {"code": "VER", "driverId": "max_verstappen"},
                "Constructor": {"name": "Red Bull Racing"},
            },
        ]


def _fixture_transport(
    *,
    rate_limit_first: bool = False,
    missing_weather: bool = False,
    laps_payload: dict | None = None,
    drivers_payload: dict | None = None,
):
    requested = []
    first = True

    def respond(request):
        nonlocal first
        requested.append(str(request.url))
        if rate_limit_first and first:
            first = False
            return httpx.Response(429, headers={"Retry-After": "2"})
        name = request.url.path.rsplit("/", 1)[-1]
        if name == "session_laptimes.json":
            payload = laps_payload if laps_payload is not None else _laps()
        elif name == "weather.json" and not missing_weather:
            payload = {"wAT": [22.0, 24.0], "wTT": [31.0, 33.0]}
        elif name == "drivers.json":
            payload = drivers_payload or {"drivers": [{"driver": "LEC"}, {"driver": "VER"}]}
        elif name in {"2_tel.json"}:
            payload = {
                "tel": {
                    "time": [0.0, 0.5],
                    "distance": [0.0, 100.0],
                    "speed": [200.0, 250.0],
                    "throttle": [50.0, 100.0],
                    "brake": [0, 1],
                    "x": [1.0, 2.0],
                    "y": [3.0, 4.0],
                }
            }
        else:
            return httpx.Response(404)
        return httpx.Response(200, json=payload)

    return httpx.MockTransport(respond), requested


def _provider(transport, *, clock=None, sleep=None):
    clock = clock or [0.0]

    class PracticeRoster:
        def fetch_schedule(self, year, event, session_type):
            starts = {
                "FP1": "2022-03-18T12:00:00Z",
                "Q": "2022-03-19T15:00:00Z",
                "R": "2022-03-20T15:00:00Z",
            }
            return pd.Timestamp(starts[session_type]), {
                "url": "https://raw.githubusercontent.com/theOehrly/f1schedule/master/schedule_2022.json",
                "sha256": "2" * 64, "bytes": 10,
                "source": "FastF1 UTC event schedule",
            }

        def fetch_driver_list(self, year, event, session_type):
            return pd.DataFrame(
                [
                    {"Abbreviation": "LEC", "DriverNumber": "16", "TeamName": "Ferrari"},
                    {"Abbreviation": "VER", "DriverNumber": "1", "TeamName": "Red Bull Racing"},
                ]
            ), {
                "url": "https://livetiming.formula1.com/static/2022/DriverList.jsonStream",
                "sha256": "0" * 64,
                "bytes": 2,
                "source": "FastF1 DriverList",
            }

    return TracingInsightsProvider(
        _Jolpica(),
        practice_roster=PracticeRoster(),
        client=httpx.Client(transport=transport),
        now=lambda: datetime(2026, 9, 26, tzinfo=UTC),
        monotonic=lambda: clock[0],
        sleep=sleep or (lambda seconds: clock.__setitem__(0, clock[0] + seconds)),
    )


def test_practice_adapter_maps_pinned_laps_weather_and_only_fastest_telemetry():
    transport, requested = _fixture_transport()
    raw = _provider(transport).fetch_session(2022, 1, "FP1")
    assert raw.completed
    assert raw.source == f"TracingInsights/2022@{COMMITS[2022]}"
    assert raw.driver_ids == {"LEC": "leclerc", "VER": "max_verstappen"}
    assert len(raw.laps) == 4
    assert raw.laps["LapTime"].dt.total_seconds().tolist() == [92.0, 91.0, 94.0, 93.0]
    assert len(raw.telemetry) == 2
    assert raw.telemetry["LEC"]["Speed"].tolist() == [200.0, 250.0]
    assert len([url for url in requested if url.endswith("_tel.json")]) == 2
    assert all(f"/{COMMITS[2022]}/" in url for url in requested)
    assert len(raw.source_files) == 9  # JSON, traces, calendars, identities, DriverList.
    assert all(
        len(item["sha256"]) == 64 and item["url"].startswith("https://")
        for item in raw.source_files
    )
    summary, _, coverage = normalize_session(raw, datetime(2026, 9, 26, tzinfo=UTC))
    assert coverage["session_complete"]
    assert summary.set_index("driver_code").loc["LEC", "pace_s"] == 91.5
    assert summary.set_index("driver_code").loc["LEC", "mean_throttle"] == 0.75
    assert summary.set_index("driver_code").loc["LEC", "air_temp"] == 23.0


def test_qualifying_uses_jolpica_classification_without_telemetry_requests():
    transport, requested = _fixture_transport()
    raw = _provider(transport).fetch_session(2022, 1, "Q")
    assert raw.completed
    assert raw.telemetry == {}
    assert not any(url.endswith("_tel.json") for url in requested)
    assert raw.results["Position"].tolist() == [1, 2]
    assert raw.results["Q3"].dt.total_seconds().tolist() == [89.0, 89.5]
    summary, _, coverage = normalize_session(raw, datetime(2026, 9, 26, tzinfo=UTC))
    assert summary.set_index("driver_code").loc["LEC", "qualifying_gap"] == 0.0
    assert summary.set_index("driver_code").loc["VER", "qualifying_gap"] == 0.5
    assert coverage["complete"]
    assert coverage["telemetry_omission_reason"] == "target-session telemetry excluded"
    assert coverage["missing_telemetry_drivers"] == ["LEC", "VER"]


def test_bulk_adapter_fails_closed_on_missing_required_json():
    transport, _ = _fixture_transport(missing_weather=True)
    with pytest.raises(ValueError, match="weather.json"):
        _provider(transport).fetch_session(2022, 1, "FP1")


def test_bulk_adapter_honors_retry_after_and_records_content_hash():
    transport, requested = _fixture_transport(rate_limit_first=True)
    clock = [0.0]
    waits = []

    def sleep(seconds):
        waits.append(seconds)
        clock[0] += seconds

    raw = _provider(transport, clock=clock, sleep=sleep).fetch_session(2022, 1, "Q")
    assert len(requested) == 4  # One 429, then three required archive JSON files.
    assert any(wait >= 2.0 for wait in waits)
    assert any(wait == pytest.approx(0.25) for wait in waits)
    assert all(item["commit"] == COMMITS[2022] for item in raw.source_files if "commit" in item)
    assert all(len(item["sha256"]) == len(sha256().hexdigest()) for item in raw.source_files)


def test_practice_driver_list_keeps_zero_lap_entrant_without_target_results():
    transport, _ = _fixture_transport()
    provider = _provider(transport)

    class ThreeEntrants(type(provider.practice_roster)):
        def fetch_driver_list(self, year, event, session_type):
            return pd.DataFrame(
                [
                    {"Abbreviation": "LEC", "DriverNumber": "16", "TeamName": "Ferrari"},
                    {"Abbreviation": "VER", "DriverNumber": "1", "TeamName": "Red Bull Racing"},
                    {"Abbreviation": "ALO", "DriverNumber": "14", "TeamName": "Aston Martin"},
                ]
            ), {
                "url": "https://livetiming.formula1.com/DriverList.jsonStream",
                "sha256": "1" * 64,
                "bytes": 3,
                "source": "FastF1 DriverList",
            }

    provider.practice_roster = ThreeEntrants()
    raw = provider.fetch_session(2022, 1, "FP1")
    summary, _, coverage = normalize_session(raw, datetime(2026, 9, 26, tzinfo=UTC))
    absent = summary.set_index("driver_code").loc["ALO"]
    assert absent["usable_laps"] == 0
    assert pd.isna(absent["pace_s"])
    assert pd.isna(absent["position"])
    assert raw.source_labels["results"] == "FastF1 same-session DriverList"
    assert coverage["session_complete"]


def test_live_mirror_reads_a_session_of_a_weekend_still_in_progress():
    from f1forecast.bulk_provider import TracingInsightsProvider as Provider

    live = "d" * 40
    transport, requested = _fixture_transport()
    provider = _provider(transport)
    provider = Provider(
        provider.jolpica, practice_roster=provider.practice_roster,
        client=provider.client, now=lambda: datetime(2022, 3, 19, 9, tzinfo=UTC),  # Saturday.
        sleep=lambda _s: None, live_commit=live,
    )
    raw = provider.fetch_session(2022, 1, "FP1")
    assert raw.source == f"TracingInsights/2022@{live}"
    assert requested and all(f"/{live}/" in url for url in requested)
    assert raw.source_labels["revision"].startswith("live")
    assert "may revise" in raw.completion_evidence
    with pytest.raises(ValueError, match="has not reached its scheduled end"):
        provider.fetch_session(2022, 1, "Q")  # Saturday 09:00, qualifying starts at 15:00.
    pinned = _provider(_fixture_transport()[0])
    pinned.now = lambda: datetime(2022, 3, 19, 9, tzinfo=UTC)
    with pytest.raises(ValueError, match="fully past Grand Prix weekend"):
        pinned.fetch_session(2022, 1, "FP1")  # Pinned mode stays historical-only.


def test_live_mirror_revision_is_resolved_with_git_and_validated(monkeypatch):
    import subprocess

    from f1forecast.bulk_provider import resolve_live_commit
    from f1forecast.providers import SourceUnavailableError

    calls = []

    def ls_remote(args, **kwargs):
        calls.append(args)
        return subprocess.CompletedProcess(args, 0, stdout=f"{'e' * 40}\tHEAD\n", stderr="")

    monkeypatch.setattr("subprocess.run", ls_remote)
    assert resolve_live_commit(2026) == "e" * 40
    assert calls[0][:2] == ["git", "ls-remote"] and "TracingInsights/2026.git" in calls[0][2]
    monkeypatch.setattr(
        "subprocess.run",
        lambda args, **_k: subprocess.CompletedProcess(args, 128, stdout="", stderr="fatal: x"),
    )
    with pytest.raises(SourceUnavailableError, match="fatal: x"):
        resolve_live_commit(2026)
    with pytest.raises(ValueError, match="full commit SHA"):
        TracingInsightsProvider(_Jolpica(), practice_roster=object(), live_commit="main")


def test_reviewed_revisions_are_full_shas_and_keep_superseded_2026_pin():
    from f1forecast.bulk_provider import EARLIER_REVIEWED_COMMITS, reviewed_commits

    def full_sha(value):
        return len(value) == 40 and set(value) <= set("0123456789abcdef")

    assert all(full_sha(commit) for commit in COMMITS.values())
    for year, earlier in EARLIER_REVIEWED_COMMITS.items():
        assert year in COMMITS
        assert all(full_sha(commit) and commit != COMMITS[year] for commit in earlier)
    # Rounds 2-15 of the archive cite the superseded 2026 revision.
    assert "47909a8691e6af8131594f8ebf34cd0737a1e614" in reviewed_commits(2026)
    assert COMMITS[2026] in reviewed_commits(2026)
    assert reviewed_commits(2021) == frozenset()


def test_default_mirror_folder_override_is_nfc_and_url_quoted(monkeypatch):
    import unicodedata

    from f1forecast.bulk_provider import MIRROR_EVENT_FOLDERS

    assert all(unicodedata.is_normalized("NFC", name) for name in MIRROR_EVENT_FOLDERS.values())
    assert MIRROR_EVENT_FOLDERS[(2026, 20)] == "São Paulo Grand Prix"
    monkeypatch.setattr(
        "f1forecast.bulk_provider.MIRROR_EVENT_FOLDERS", {(2022, 1): "São Paulo Grand Prix"}
    )
    transport, requested = _fixture_transport()
    _provider(transport).fetch_session(2022, 1, "Q")
    assert requested and all("/S%C3%A3o%20Paulo%20Grand%20Prix/" in url for url in requested)


_MIRROR_ENTRIES = {
    "LEC": {"team": "Ferrari", "dn": "16", "fn": "Charles", "ln": "Leclerc", "tc": "E8002D"},
    "SAI": {"team": "Ferrari", "dn": "55", "fn": "Carlos", "ln": "Sainz", "tc": "E8002D"},
    "VER": {"team": "Red Bull Racing", "dn": "1", "fn": "Max", "ln": "Verstappen", "tc": "3671C6"},
    "PER": {"team": "Red Bull Racing", "dn": "11", "fn": "Sergio", "ln": "Pérez", "tc": "None"},
}


def _mirror_laps(codes):
    rows = [(code, lap) for code in codes for lap in (1, 2)]
    return {
        "drv": [code for code, _ in rows],
        "dNum": [_MIRROR_ENTRIES[code]["dn"] for code, _ in rows],
        "team": [_MIRROR_ENTRIES[code]["team"] for code, _ in rows],
        "lap": [lap for _, lap in rows],
        "time": [93.0 if lap == 1 else 92.0 for _, lap in rows],
        "iacc": [True] * len(rows),
        "del": [False] * len(rows),
        "lSD": [f"2022-03-18T12:{5 + index:02d}:00" for index in range(len(rows))],
        "lST": [300.0 + 60 * index for index in range(len(rows))],
    }


def _mirror_drivers(codes, **changes):
    return {
        "drivers": [
            {"driver": code, **_MIRROR_ENTRIES[code], **changes.get(code, {})} for code in codes
        ]
    }


def _without_driver_list(provider):
    from f1forecast.providers import SourceUnavailableError

    class NoDriverList(type(provider.practice_roster)):
        def fetch_driver_list(self, year, event, session_type):
            raise SourceUnavailableError("FastF1 DriverList unavailable (HTTP 401)")

    provider.practice_roster = NoDriverList()
    return provider


def test_practice_roster_uses_verified_mirror_full_grid_when_driver_list_is_unavailable(
    monkeypatch,
):
    from f1forecast.bulk_provider import MIRROR_ROSTER_FULL

    codes = ["LEC", "SAI", "VER", "PER"]
    monkeypatch.setattr("f1forecast.bulk_provider.SEASON_GRID_SIZE", {2022: 4})
    transport, requested = _fixture_transport(
        laps_payload=_mirror_laps(codes), drivers_payload=_mirror_drivers(codes)
    )
    raw = _without_driver_list(_provider(transport)).fetch_session(2022, 1, "FP1")
    assert raw.results["Abbreviation"].tolist() == codes
    assert raw.results.set_index("Abbreviation").loc["PER", "FullName"] == "Sergio Pérez"
    assert pd.isna(raw.results.set_index("Abbreviation").loc["PER", "TeamColor"])
    assert raw.source_labels["results"] == MIRROR_ROSTER_FULL
    assert raw.practice_roster["full_grid"] is True
    assert not any("DriverList" in str(item["url"]) for item in raw.source_files)
    assert any(url.endswith("/drivers.json") for url in requested)
    _, _, coverage = normalize_session(raw, datetime(2026, 9, 26, tzinfo=UTC))
    assert coverage["practice_roster"]["drivers"] == 4
    assert coverage["session_complete"]


def test_partial_mirror_practice_roster_is_labelled_lap_drivers_only():
    from f1forecast.bulk_provider import MIRROR_ROSTER_PARTIAL

    codes = ["LEC", "VER"]
    transport, _ = _fixture_transport(
        laps_payload=_mirror_laps(codes), drivers_payload=_mirror_drivers(codes)
    )
    raw = _without_driver_list(_provider(transport)).fetch_session(2022, 1, "FP1")
    assert raw.source_labels["results"] == MIRROR_ROSTER_PARTIAL
    assert raw.practice_roster["full_grid"] is False
    assert raw.practice_roster["expected_grid"] == 20
    assert raw.practice_roster["missing_entries"] == 18
    assert raw.practice_roster["short_teams"] == ["ferrari", "red_bull_racing"]


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        # Another series' timing code over the F1 driver's identity (2025-16-FP1 style).
        ({"VER": {"driver": "BAD"}}, "does not match surname"),
        ({"VER": {"dn": "33"}}, "car number for VER differs"),
        ({"VER": {"team": "Ferrari"}}, "team for VER differs"),
        ({"VER": {"dn": "None"}}, "needs a code, car number and surname"),
    ],
)
def test_mirror_practice_roster_rejects_identities_it_cannot_verify(changes, message):
    codes = ["LEC", "VER"]
    laps = _mirror_laps(codes)
    if changes.get("VER", {}).get("driver") == "BAD":
        laps["drv"] = ["BAD" if code == "VER" else code for code in laps["drv"]]
    drivers = _mirror_drivers(codes, **changes)
    transport, _ = _fixture_transport(laps_payload=laps, drivers_payload=drivers)
    with pytest.raises(ValueError, match=message) as error:
        _without_driver_list(_provider(transport)).fetch_session(2022, 1, "FP1")
    assert type(error.value).__name__ == "SourceValidationError"


_GRID_2026 = [
    ("NOR", "1", "McLaren", "Lando", "Norris"), ("PIA", "81", "McLaren", "Oscar", "Piastri"),
    ("VER", "3", "Red Bull Racing", "Max", "Verstappen"),
    ("HAD", "6", "Red Bull Racing", "Isack", "Hadjar"),
    ("LEC", "16", "Ferrari", "Charles", "Leclerc"), ("HAM", "44", "Ferrari", "Lewis", "Hamilton"),
    ("RUS", "63", "Mercedes", "George", "Russell"),
    ("ANT", "12", "Mercedes", "Andrea Kimi", "Antonelli"),
    ("ALO", "14", "Aston Martin", "Fernando", "Alonso"),
    ("STR", "18", "Aston Martin", "Lance", "Stroll"),
    ("GAS", "10", "Alpine", "Pierre", "Gasly"), ("COL", "43", "Alpine", "Franco", "Colapinto"),
    ("ALB", "23", "Williams", "Alexander", "Albon"), ("SAI", "55", "Williams", "Carlos", "Sainz"),
    ("LAW", "30", "Racing Bulls", "Liam", "Lawson"),
    ("LIN", "41", "Racing Bulls", "Arvid", "Lindblad"),
    ("OCO", "31", "Haas F1 Team", "Esteban", "Ocon"),
    ("BEA", "87", "Haas F1 Team", "Oliver", "Bearman"),
    ("HUL", "27", "Audi", "Nico", "Hülkenberg"), ("BOR", "5", "Audi", "Gabriel", "Bortoleto"),
    ("PER", "11", "Cadillac", "Sergio", "Pérez"), ("BOT", "77", "Cadillac", "Valtteri", "Bottas"),
]


def _roster_inputs(grid, *, entries=None):
    laps = pd.DataFrame(
        {"Driver": code, "DriverNumber": number, "Team": team} for code, number, team, *_ in grid
    )
    drivers = {
        "drivers": entries
        if entries is not None
        else [
            {"driver": code, "dn": number, "team": team, "fn": first, "ln": last, "tc": "None"}
            for code, number, team, first, last in grid
        ]
    }
    return drivers, laps


def test_real_2026_full_grid_and_mexico_style_partial_grid_without_patching():
    drivers, laps = _roster_inputs(_GRID_2026)
    roster, coverage = TracingInsightsProvider._mirror_roster(drivers, laps, 2026)
    assert len(roster) == 22 and coverage["full_grid"] is True
    assert coverage["missing_entries"] == 0 and coverage["short_teams"] == []
    partial = [row for row in _GRID_2026 if row[0] not in {"BOR", "PER"}]  # Zero-lap entrants.
    drivers, laps = _roster_inputs(partial)
    _, coverage = TracingInsightsProvider._mirror_roster(drivers, laps, 2026)
    assert coverage["full_grid"] is False and coverage["drivers"] == 20
    assert coverage["missing_entries"] == 2 and coverage["short_teams"] == ["audi", "cadillac"]


def _with(grid, target, **changes):
    order = ("code", "number", "team", "first", "last")
    return [
        tuple(changes.get(key, value) for key, value in zip(order, row, strict=True))
        if row[0] == target
        else row
        for row in grid
    ]


@pytest.mark.parametrize(
    ("grid", "extra_entries", "message"),
    [
        (_GRID_2026, [{"driver": "NOR", "dn": "4", "ln": "Norris"}], "repeats a driver code"),
        (_GRID_2026, [{"driver": "DOO", "dn": "7", "ln": "Doohan"}], "differs from the session"),
        (_with(_GRID_2026, "VER", code="VERS"), [], "does not match surname"),
        (_with(_GRID_2026, "VER", code="V"), [], "does not match surname"),
        (_with(_GRID_2026, "VER", code="MSC"), [], "does not match surname"),
        (_with(_GRID_2026, "NOR", last="None"), [], "needs a code, car number and surname"),
    ],
)
def test_mirror_roster_rejects_unverifiable_identities(grid, extra_entries, message):
    drivers, laps = _roster_inputs(grid)
    drivers["drivers"] += [{"team": "Alpine", "fn": "X", **entry} for entry in extra_entries]
    with pytest.raises(ValueError, match=message):
        TracingInsightsProvider._mirror_roster(drivers, laps, 2026)


def test_mirror_roster_rejects_a_lap_driver_missing_from_drivers_json():
    drivers, laps = _roster_inputs(_GRID_2026)
    drivers["drivers"] = drivers["drivers"][1:]
    with pytest.raises(ValueError, match="differs from the session's lap drivers"):
        TracingInsightsProvider._mirror_roster(drivers, laps, 2026)


def test_mirror_roster_accepts_real_code_exceptions_accents_and_team_aliases():
    grid = [
        ("MSC", "47", "Haas F1 Team", "Mick", "Schumacher"),
        ("LEL", "39", "Ferrari", "Arthur", "Leclerc"),
        ("DEV", "21", "Williams", "Nyck", "de Vries"),
        ("CAM", "51", "Haas F1 Team", "Rafael", "Câmara"),
    ]
    drivers, laps = _roster_inputs(grid)
    roster, _ = TracingInsightsProvider._mirror_roster(drivers, laps, 2026)
    assert roster["FullName"].tolist() == [
        "Mick Schumacher", "Arthur Leclerc", "Nyck de Vries", "Rafael Câmara",
    ]
    # Jolpica-style and timing-style names of one 2025 team are the same canonical team.
    drivers, laps = _roster_inputs([("LAW", "30", "Racing Bulls", "Liam", "Lawson")])
    drivers["drivers"][0]["team"] = "RB F1 Team"
    TracingInsightsProvider._mirror_roster(drivers, laps, 2025)


def test_minimal_mirror_roster_without_numbers_cannot_replace_driver_list():
    transport, _ = _fixture_transport()  # {"driver"} only, like 2023/2024 minimal files.
    with pytest.raises(ValueError, match="needs a code, car number and surname"):
        _without_driver_list(_provider(transport)).fetch_session(2022, 1, "FP1")


def test_duplicate_bulk_lap_identity_is_an_expected_source_failure():
    payload = _laps()
    payload["lap"][1] = 1
    with pytest.raises(ValueError, match="duplicate bulk lap identity") as error:
        TracingInsightsProvider._laps(payload)
    assert type(error.value).__name__ == "SourceValidationError"


def test_null_string_bulk_identity_cannot_become_a_driver():
    payload = _laps()
    payload["drv"][0] = "None"
    with pytest.raises(ValueError, match="missing bulk driver identity"):
        TracingInsightsProvider._laps(payload)


def test_unexpected_practice_roster_code_error_remains_visible():
    transport, _ = _fixture_transport()
    provider = _provider(transport)

    class BrokenRoster(type(provider.practice_roster)):
        def fetch_driver_list(self, *_args):
            raise TypeError("unexpected programming error")

    provider.practice_roster = BrokenRoster()
    with pytest.raises(TypeError, match="unexpected programming error"):
        provider.fetch_session(2022, 1, "FP1")


def test_bulk_session_uses_verified_fastf1_utc_start_instead_of_wrong_calendar_day():
    transport, _ = _fixture_transport()
    provider = _provider(transport)

    class CorrectedSchedule(type(provider.practice_roster)):
        def fetch_schedule(self, year, event, session_type):
            _, record = super().fetch_schedule(year, event, session_type)
            # Mirrors the verified Vegas UTC-date discrepancy without guessing from laps.
            return pd.Timestamp("2022-03-21T15:00:00Z"), record

    provider.practice_roster = CorrectedSchedule()
    raw = provider.fetch_session(2022, 1, "R")
    assert raw.session_start == pd.Timestamp("2022-03-21T15:00:00Z")
    assert raw.session_end >= pd.Timestamp("2022-03-21T17:00:00Z")
    assert "FastF1 UTC" in raw.source_labels["schedule"]
    assert any(record.get("source") == "FastF1 UTC event schedule" for record in raw.source_files)


def test_bulk_laps_retain_source_stint_numbers():
    payload = _laps()
    payload["stint"] = [1, 2, 1, 3]
    laps = TracingInsightsProvider._laps(payload)
    assert laps["Stint"].tolist() == [1, 2, 1, 3]


def test_source_stint_restoration_joins_exact_driver_lap_identity_without_reordering():
    from f1forecast.bulk_provider import restore_source_stints

    payload = _laps()
    payload["stint"] = [1, 2, 1, 3]
    archived = TracingInsightsProvider._laps(payload).drop(columns=["Stint"], errors="ignore")
    archived = archived.iloc[[3, 0, 2, 1]].reset_index(drop=True)
    observed = restore_source_stints(archived, payload)
    assert observed is not None
    assert observed["Stint"].tolist() == [3, 1, 1, 2]
    pd.testing.assert_frame_equal(observed.drop(columns="Stint"), archived)
    assert "Stint" not in archived


def test_source_stint_restoration_refuses_missing_identities():
    from f1forecast.bulk_provider import restore_source_stints

    payload = _laps()
    archived = TracingInsightsProvider._laps(payload).iloc[:-1]
    with pytest.raises(ValueError, match="identity mismatch"):
        restore_source_stints(archived, payload)


def test_source_stint_restoration_reports_absent_source_field():
    from f1forecast.bulk_provider import restore_source_stints

    payload = _laps()
    archived = TracingInsightsProvider._laps(payload)
    del payload["stint"]
    assert restore_source_stints(archived, payload) is None


def test_bulk_session_end_pairs_each_lap_start_with_its_own_duration():
    payload = _laps()
    payload["lSD"] = [
        "2022-03-19T15:10:00",  # Mid-session red flag
        "2022-03-19T16:05:00",  # Late lap extending past scheduled 16:00Z end
        "2022-03-19T15:11:00",
        "2022-03-19T16:06:10",  # Missing LapTime falls back to its own start
    ]
    payload["time"] = [2700.0, 90.0, 92.0, "None"]
    transport, _ = _fixture_transport(laps_payload=payload)
    raw = _provider(transport).fetch_session(2022, 1, "Q")
    # Must be 16:05:00 + 90s = 16:06:30Z, NOT 16:06:10 + 45m = 16:51:10Z.
    assert raw.session_end == pd.Timestamp("2022-03-19T16:06:30Z")

    # When the latest lap has no duration and starts after all completed laps,
    # its own LapStartDate still sets session_end (without adding the 45m lap).
    payload_nat_latest = {**payload, "lSD": [*payload["lSD"][:-1], "2022-03-19T16:06:45"]}
    transport_nat, _ = _fixture_transport(laps_payload=payload_nat_latest)
    raw_nat = _provider(transport_nat).fetch_session(2022, 1, "Q")
    assert raw_nat.session_end == pd.Timestamp("2022-03-19T16:06:45Z")
