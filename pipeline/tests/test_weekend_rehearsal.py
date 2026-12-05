"""Synthetic, offline rehearsals of weekend publication and approval gates."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from hashlib import sha256

import pandas as pd
import pytest
from f1forecast.calendar import event_from_race, set_entrants, sync_calendar
from f1forecast.contracts import Event, EventTelemetry, SiteData
from f1forecast.ingestion import ingest_session
from f1forecast.operations import has_weekend_work, run_tick, target_rows
from f1forecast.publication import publish_site, verify_telemetry
from f1forecast.registry import approve_model, validated_patterns
from test_analysis_export import source_session

Q_START = datetime(2026, 10, 3, 12, tzinfo=UTC)
R_START = datetime(2026, 10, 4, 12, tzinfo=UTC)


def _driver(identifier: str) -> dict:
    return {
        "id": identifier,
        "code": identifier.upper() * 3,
        "name": identifier.upper(),
        "team": "Test Team",
        "color": "#abcdef",
    }


def _event(*, q_issued: bool = False) -> dict:
    event = {
        "id": "2026-01",
        "season": 2026,
        "round": 1,
        "name": "Synthetic Grand Prix",
        "circuit": "test_circuit",
        "country": "Testland",
        "timezone": "UTC",
        "sessions": [
            {
                "id": "2026-01-FP1",
                "kind": "FP1",
                "start": Q_START - timedelta(days=1),
                "end": Q_START - timedelta(days=1, hours=-1),
            },
            {"id": "2026-01-Q", "kind": "Q", "start": Q_START, "end": Q_START + timedelta(hours=1)},
            {"id": "2026-01-R", "kind": "R", "start": R_START, "end": R_START + timedelta(hours=2)},
        ],
        "entrants": [_driver("a"), _driver("b")],
        "targets": [
            {
                "target": "qualifying",
                "session_id": "2026-01-Q",
                "cutoff_at": Q_START - timedelta(minutes=30),
                "state": "issued" if q_issued else "scheduled",
                "forecast_id": "2026-01-qualifying-issued" if q_issued else None,
                "entrant_ids": ["a", "b"],
                "roster_source": "Operator verified entry list",
                "roster_observed_at": Q_START - timedelta(hours=2),
            },
            {
                "target": "race",
                "session_id": "2026-01-R",
                "cutoff_at": R_START - timedelta(minutes=30),
                "state": "scheduled",
                "entrant_ids": ["a", "b"],
                "roster_source": "Operator verified entry list",
                "roster_observed_at": Q_START - timedelta(hours=2),
            },
        ],
    }
    return event


def _issued_q_forecast() -> dict:
    drivers = []
    for rank, (identifier, probabilities) in enumerate((("a", [0.7, 0.3]), ("b", [0.3, 0.7])), 1):
        drivers.append(
            {
                "driver_id": identifier,
                "rank": rank,
                "expected_position": probabilities[0] + 2 * probabilities[1],
                "p10": 1,
                "p90": 2,
                "win_probability": probabilities[0],
                "podium_probability": 1.0,
                "top10_probability": 1.0,
                "position_probabilities": probabilities,
                "explanations": [],
            }
        )
    return {
        "id": "2026-01-qualifying-issued",
        "event_id": "2026-01",
        "target": "qualifying",
        "kind": "issued",
        "generated_at": Q_START - timedelta(minutes=40),
        "cutoff_at": Q_START - timedelta(minutes=30),
        "training_cutoff": datetime(2026, 9, 1, tzinfo=UTC),
        "model_version": "synthetic-test-model",
        "model_kind": "baseline",
        "seed": 42,
        "sample_count": 20_000,
        "coverage": {
            "available_sessions": ["2026-01-FP1"],
            "missing_sessions": [],
            "summary": "Synthetic FP1 only.",
            "flags": [],
        },
        "input_snapshot_ids": ["synthetic-test-snapshot"],
        "drivers": drivers,
    }


def _site(*, q_issued: bool = False) -> SiteData:
    return SiteData.model_validate(
        {
            "generated_at": Q_START - timedelta(days=2),
            "demo_notice": None,
            "events": [_event(q_issued=q_issued)],
            "forecasts": [_issued_q_forecast()] if q_issued else [],
            "analyses": [],
            "evaluation": {
                "status": "pending",
                "summary": "Awaiting evaluation.",
                "seasons": [],
                "comparison": [],
                "limitations": [],
            },
        }
    )


def test_missed_cutoff_tick_publishes_unavailable_without_a_forecast_and_repeat_is_stable(
    tmp_path, monkeypatch
):
    site_dir = tmp_path / "site-data"
    archive_dir = tmp_path / "archive"
    registry = tmp_path / "registry.json"
    publish_site(_site(), site_dir)
    registry.write_text('{"schema_version":"1.0","models":[]}')
    monkeypatch.setattr(
        "f1forecast.providers.JolpicaProvider",
        lambda *_args, **_kwargs: pytest.fail("network provider was called"),
    )

    first = run_tick(
        site_dir, archive_dir, registry, now=Q_START - timedelta(minutes=29), ingest=False
    )
    persisted = SiteData.model_validate_json((site_dir / "site.json").read_text())
    q = next(t for t in persisted.events[0].targets if t.target == "qualifying")
    race = next(t for t in persisted.events[0].targets if t.target == "race")
    assert first["unavailable"] == ["2026-01/qualifying"]
    assert q.state == "unavailable" and "cutoff" in q.reason.lower()
    assert race.state == "scheduled"
    assert persisted.forecasts == []
    assert not list((site_dir / "forecasts").rglob("*.json"))

    saved_bytes = (site_dir / "site.json").read_bytes()
    saved_mtime = (site_dir / "site.json").stat().st_mtime_ns
    again = run_tick(
        site_dir, archive_dir, registry, now=Q_START - timedelta(minutes=20), ingest=False
    )
    assert again["issued"] == again["unavailable"] == []
    assert (site_dir / "site.json").read_bytes() == saved_bytes
    assert (site_dir / "site.json").stat().st_mtime_ns == saved_mtime


def test_race_roster_substitution_preserves_frozen_qualifying_roster_and_rows(tmp_path):
    site_dir = tmp_path / "site-data"
    publish_site(_site(q_issued=True), site_dir)
    before = SiteData.model_validate_json((site_dir / "site.json").read_text())
    frozen_forecast = before.forecasts[0].model_dump(mode="json")
    assert target_rows(before.events[0], "qualifying").driver_id.tolist() == ["a", "b"]

    set_entrants(
        site_dir,
        "2026-01",
        [_driver("b"), _driver("c")],
        target="race",
        observed_at=R_START - timedelta(hours=3),
        source="Verified substitution",
    )
    after = SiteData.model_validate_json((site_dir / "site.json").read_text())
    assert after.forecasts[0].model_dump(mode="json") == frozen_forecast
    assert target_rows(after.events[0], "qualifying").driver_id.tolist() == ["a", "b"]
    assert target_rows(after.events[0], "race").driver_id.tolist() == ["b", "c"]
    assert after.events[0].targets[0].entrant_ids == ["a", "b"]
    with pytest.raises(ValueError, match="frozen"):
        set_entrants(
            site_dir,
            "2026-01",
            [_driver("a"), _driver("c")],
            target="qualifying",
            observed_at=Q_START - timedelta(hours=3),
        )


def test_result_reconciliation_publishes_analysis_and_its_telemetry_beside_the_site(tmp_path):
    site_dir, archive_dir = tmp_path / "site-data", tmp_path / "archive"
    registry = tmp_path / "registry.json"
    registry.write_text('{"schema_version":"1.0","models":[]}')
    publish_site(_site(q_issued=True), site_dir)

    class Provider:
        def fetch_session(self, _year, _round, kind):
            start = Q_START - timedelta(days=1) if kind == "FP1" else Q_START
            return replace(
                source_session(kind),
                season=2026,
                event_id="2026-01",
                circuit_id="test_circuit",
                session_start=pd.Timestamp(start),
                session_end=pd.Timestamp(start + timedelta(hours=1)),
            )

    for kind in ("FP1", "Q"):
        ingest_session(
            2026, 1, kind, archive_dir, fastf1_provider=Provider(),
            retrieved_at=Q_START + timedelta(hours=2),
        )
    report = run_tick(
        site_dir, archive_dir, registry, now=Q_START + timedelta(hours=3), ingest=False
    )
    assert report["errors"] == []
    site = SiteData.model_validate_json((site_dir / "site.json").read_text())
    analysis = next(a for a in site.analyses if a.event_id == "2026-01")
    assert {a.target for a in analysis.actuals} == {"qualifying"}
    telemetry = EventTelemetry.model_validate_json(
        (site_dir / "telemetry" / "2026-01.json").read_text()
    )
    assert [(t.driver_id, t.session_id) for t in telemetry.traces] == [("nor", "2026-01-FP1")]
    assert verify_telemetry(site.analyses, site_dir) == 1


def _calendar_race(round_number: int, q_start: datetime, r_start: datetime) -> dict:
    def slot(start: datetime) -> dict:
        return {"date": start.date().isoformat(), "time": start.strftime("%H:%M:%SZ")}

    return {
        "season": "2026",
        "round": str(round_number),
        "raceName": f"Synthetic Grand Prix {round_number}",
        "Circuit": {"circuitId": "test_circuit", "Location": {"country": "Testland"}},
        "FirstPractice": slot(q_start - timedelta(days=1)),
        "Qualifying": slot(q_start),
        **slot(r_start),
    }


def test_calendar_refresh_keeps_decided_targets_on_their_observed_sessions(tmp_path, monkeypatch):
    site = _site(q_issued=True)
    race = next(t for t in site.events[0].targets if t.target == "race")
    race.state, race.reason = "unavailable", "required qualifying positions are unavailable"
    upcoming = _event()
    upcoming["id"], upcoming["round"] = "2026-02", 2
    later = timedelta(days=14)
    for session in upcoming["sessions"]:
        session["id"] = session["id"].replace("2026-01", "2026-02")
        session["start"], session["end"] = session["start"] + later, session["end"] + later
    for target in upcoming["targets"]:
        target["session_id"] = target["session_id"].replace("2026-01", "2026-02")
        target["cutoff_at"] += later
    site.events.append(Event.model_validate(upcoming))
    site_dir = tmp_path / "site-data"
    publish_site(site, site_dir)
    # The provider calendar disagrees with the observed archive by an hour for round 1,
    # and round 2's timetable genuinely moved.
    monkeypatch.setattr(
        "f1forecast.providers.JolpicaProvider.fetch_races",
        lambda *_: [
            _calendar_race(1, Q_START - timedelta(hours=1), R_START - timedelta(hours=1)),
            _calendar_race(2, Q_START + later + timedelta(hours=2), R_START + later),
        ],
    )

    refreshed = sync_calendar(2026, site_dir, tmp_path / "cache")
    observed = next(e for e in refreshed.events if e.id == "2026-01")
    qualifying = next(t for t in observed.targets if t.target == "qualifying")
    race = next(t for t in observed.targets if t.target == "race")
    assert (qualifying.state, qualifying.forecast_id) == ("issued", "2026-01-qualifying-issued")
    assert qualifying.cutoff_at == Q_START - timedelta(minutes=30)
    assert next(s for s in observed.sessions if s.id == "2026-01-Q").start == Q_START
    assert (race.state, race.reason) == ("unavailable", "required qualifying positions are unavailable")
    assert next(s for s in observed.sessions if s.id == "2026-01-R").start == R_START
    # A fully decided weekend is history: practice keeps its observed time as well.
    assert next(s for s in observed.sessions if s.id == "2026-01-FP1").start == (
        Q_START - timedelta(days=1)
    )
    moved = next(e for e in refreshed.events if e.id == "2026-02")
    moved_q = next(t for t in moved.targets if t.target == "qualifying")
    assert moved_q.state == "scheduled"
    assert moved_q.cutoff_at == Q_START + later + timedelta(hours=2, minutes=-30)
    assert [f.id for f in refreshed.forecasts] == ["2026-01-qualifying-issued"]


def test_out_of_weekend_schedule_has_no_work():
    site = _site()
    assert not has_weekend_work(site, datetime(2026, 9, 1, tzinfo=UTC))
    assert not has_weekend_work(site, datetime(2026, 10, 12, tzinfo=UTC))
    assert has_weekend_work(site, Q_START - timedelta(minutes=45))


def test_result_reconciliation_remains_due_after_a_multi_day_feed_delay():
    site = _site(q_issued=True)
    assert has_weekend_work(site, Q_START + timedelta(days=3))
    assert not has_weekend_work(site, Q_START + timedelta(days=9))


def test_sprint_calendar_maps_actual_chronology_and_target_cutoffs():
    race = {
        "season": "2026",
        "round": "2",
        "raceName": "Synthetic Sprint Grand Prix",
        "Circuit": {"circuitId": "interlagos", "Location": {"country": "Brazil"}},
        "FirstPractice": {"date": "2026-11-06", "time": "10:00:00Z"},
        "SprintQualifying": {"date": "2026-11-06", "time": "14:00:00Z"},
        "Sprint": {"date": "2026-11-07", "time": "10:00:00Z"},
        "Qualifying": {"date": "2026-11-07", "time": "14:00:00Z"},
        "date": "2026-11-08",
        "time": "12:00:00Z",
    }
    event = event_from_race(race)
    assert [session.kind for session in event.sessions] == ["FP1", "SQ", "S", "Q", "R"]
    q = next(t for t in event.targets if t.target == "qualifying")
    r = next(t for t in event.targets if t.target == "race")
    assert event.sessions[2].end < q.cutoff_at < event.sessions[3].start
    assert event.sessions[3].end < r.cutoff_at < event.sessions[4].start
    assert q.cutoff_at == datetime(2026, 11, 7, 13, 30, tzinfo=UTC)


def _summary(loss: float, mae: float, events: int = 1) -> dict:
    return {
        "probability_loss": loss,
        "position_mae": mae,
        "win_brier": 0.1,
        "podium_brier": 0.1,
        "top_ten_brier": 0.1,
        "evaluated_events": events,
    }


def test_registry_pattern_gate_needs_scored_report_evidence_not_metadata_claims(tmp_path):
    model_path = tmp_path / "qualifying.cbm"
    model_path.write_bytes(b"synthetic model bytes for registry gate")
    metadata = {
        "target": "qualifying",
        "version": "synthetic-case-gate",
        "training_cutoff": "2025-12-01T00:00:00Z",
        "training_config": {"iterations": 10, "random_seed": 42},
        "input_dataset_sha256": "a" * 64,
        "baseline_name": "practice_pace",
        "baseline_temperature": 1.2,
        "temperature": 1.3,
        "calibration_oof_events": 2,
        "sha256": sha256(model_path.read_bytes()).hexdigest(),
        "validated_missing_patterns": [["missing-tyre-context"]],
    }
    report = {
        "evaluation_schema_version": "2",
        "events": [{"required_inputs_available": True, "unexpected_actual_entrants": []}],
        "target": "qualifying",
        "training_config": metadata["training_config"],
        "input_dataset_sha256": metadata["input_dataset_sha256"],
        "baseline_name": "practice_pace",
        "baseline_temperature": 1.2,
        "periods": {"locked_2025": {"baseline": _summary(0.8, 1.0)}},
        "missing_case_evidence": [
            {"pattern": ["missing-observed-conditions"], "baseline": _summary(0.9, 1.1)},
            {"pattern": ["missing-long-run-pace"], "baseline": _summary(0.0, 0.0, events=0)},
        ],
    }
    metadata_path = tmp_path / "qualifying.metadata.json"
    report_path = tmp_path / "qualifying.evaluation.json"
    history_path = tmp_path / "history.parquet"
    registry_path = tmp_path / "registry.json"
    metadata_path.write_text(json.dumps(metadata))
    report_path.write_text(json.dumps(report))
    history_path.write_bytes(b"synthetic history bytes for registry gate")
    record = approve_model(metadata_path, report_path, history_path, registry_path, kind="baseline")
    assert record.validated_missing_patterns == [["missing-observed-conditions"]]
    assert ["missing-tyre-context"] not in record.validated_missing_patterns


def test_catboost_missing_pattern_needs_its_own_paired_2025_promotion():
    report = {
        "missing_case_evidence": [
            {
                "pattern": ["missing-telemetry"],
                "learned": _summary(0.2, 0.9),
                "paired_locked_2025": {
                    "learned": _summary(0.2, 0.9),
                    "baseline": _summary(0.3, 1.0),
                },
            },
            {
                "pattern": ["missing-tyre-context"],
                "learned": _summary(0.2, 1.1),
                "paired_locked_2025": {
                    "learned": _summary(0.2, 1.1),
                    "baseline": _summary(0.3, 1.0),
                },
            },
            {
                "pattern": ["missing-long-run-pace"],
                "learned": _summary(0.1, 0.7),
                "paired_locked_2025": {
                    "learned": _summary(0.1, 0.7, events=0),
                    "baseline": _summary(0.3, 1.0, events=0),
                },
            },
            {
                "pattern": ["missing-feature-schema"],
                "learned": _summary(0.1, 0.7),
                "paired_locked_2025": {
                    "learned": _summary(0.1, 0.7),
                    "baseline": _summary(0.3, 1.0),
                },
            },
        ]
    }
    assert validated_patterns(report, "catboost") == [["missing-telemetry"]]


def test_tick_refreshes_stale_calendar_daily_outside_weekend_windows(tmp_path, monkeypatch, capsys):
    from f1forecast import cli

    now = datetime.now(UTC)
    future_q = now + timedelta(days=20)
    future_r = now + timedelta(days=21)
    season = now.year
    event = _event()
    event["id"] = f"{season}-01"
    event["season"] = season
    event["sessions"] = [
        {
            "id": f"{season}-01-FP1",
            "kind": "FP1",
            "start": future_q - timedelta(days=1),
            "end": future_q - timedelta(days=1, hours=-1),
        },
        {"id": f"{season}-01-Q", "kind": "Q", "start": future_q, "end": future_q + timedelta(hours=1)},
        {"id": f"{season}-01-R", "kind": "R", "start": future_r, "end": future_r + timedelta(hours=2)},
    ]
    event["targets"][0]["session_id"] = f"{season}-01-Q"
    event["targets"][0]["cutoff_at"] = future_q - timedelta(minutes=30)
    event["targets"][1]["session_id"] = f"{season}-01-R"
    event["targets"][1]["cutoff_at"] = future_r - timedelta(minutes=30)

    site_dir = tmp_path / "site-data"
    archive_dir = tmp_path / "archive"
    registry = tmp_path / "registry.json"
    registry.write_text('{"schema_version":"1.0","models":[]}', encoding="utf-8")

    fresh_site = _site()
    fresh_site.generated_at = now - timedelta(hours=2)
    fresh_site.events = [Event.model_validate(event)]
    publish_site(fresh_site, site_dir)

    sync_calls = []

    from pathlib import Path

    def fake_sync(year, root, cache, *, refresh=False):
        sync_calls.append((year, refresh))
        cache_dir = Path(cache)
        cache_dir.mkdir(parents=True, exist_ok=True)
        (cache_dir / f"{year}_0.json").write_text("{}", encoding="utf-8")
        return SiteData.model_validate_json((Path(root) / "site.json").read_text(encoding="utf-8"))

    monkeypatch.setattr("f1forecast.calendar.sync_calendar", fake_sync)
    monkeypatch.setattr(
        "f1forecast.operations.run_tick",
        lambda *_args, **_kwargs: pytest.fail("run_tick should not run outside weekend windows"),
    )

    argv = [
        "tick",
        "--site-data",
        str(site_dir),
        "--archive",
        str(archive_dir),
        "--registry",
        str(registry),
        "--refresh-calendar",
    ]
    assert cli.main(argv) == 0
    assert sync_calls == []
    assert json.loads(capsys.readouterr().out)["status"] == "idle"

    stale_site = fresh_site.model_copy(update={"generated_at": now - timedelta(hours=25)})
    (site_dir / "site.json").write_text(stale_site.model_dump_json(), encoding="utf-8")
    assert cli.main(argv) == 0
    assert sync_calls == [(season, True)]
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "idle"
    assert payload["calendar_refreshed"] is True

    # Immediate repeat tick stays idle because the refreshed calendar cache is now <24h old.
    assert cli.main(argv) == 0
    assert sync_calls == [(season, True)]
    assert json.loads(capsys.readouterr().out)["status"] == "idle"


def test_missed_cutoff_preserves_prior_in_window_failure_reason(tmp_path, monkeypatch):
    site = _site()
    q_target = next(t for t in site.events[0].targets if t.target == "qualifying")
    q_target.reason = "unvalidated missing-data case: missing-team-form"
    site_dir = tmp_path / "site-data"
    archive_dir = tmp_path / "archive"
    registry = tmp_path / "registry.json"
    publish_site(site, site_dir)
    registry.write_text('{"schema_version":"1.0","models":[]}', encoding="utf-8")
    monkeypatch.setattr(
        "f1forecast.providers.JolpicaProvider",
        lambda *_args, **_kwargs: pytest.fail("network provider was called"),
    )

    report = run_tick(
        site_dir, archive_dir, registry, now=Q_START - timedelta(minutes=29), ingest=False
    )
    assert report["unavailable"] == ["2026-01/qualifying"]
    persisted = SiteData.model_validate_json((site_dir / "site.json").read_text(encoding="utf-8"))
    q_after = next(t for t in persisted.events[0].targets if t.target == "qualifying")
    assert q_after.state == "unavailable"
    assert q_after.reason is not None
    assert "cutoff" in q_after.reason.lower()
    assert "missing-team-form" in q_after.reason
