"""A real CatBoost fit through registry, forecast schema and immutable publication.

The tiny synthetic dataset proves integration, not F1 accuracy.
"""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from f1forecast.features import NUMERIC_FEATURES
from f1forecast.operations import forecast_for_case, make_forecast
from f1forecast.publication import publish_forecast, verify_archive
from f1forecast.registry import (
    ModelRecord,
    ModelRegistry,
    approve_model,
    fallback_model,
    verified_path,
)
from f1forecast.training import fit_final_model, walk_forward_backtest
from test_operations import example_event


def small_training_set():
    rows = []
    for i, season in enumerate([2022, 2022, 2023, 2024, 2025], 1):
        for j, driver in enumerate(["a", "b"], 1):
            row = {feature: float(j) for feature in NUMERIC_FEATURES}
            row.update({"event_id": f"{season}-{i:02d}", "driver_id": driver,
                "season": season, "target": "race", "position": j, "status": "Finished",
                "cutoff": f"{season}-0{i}-02T10:30:00Z",
                "source_latest_at": f"{season}-0{i}-01T12:00:00Z",
                "target_session_end": f"{season}-0{i}-02T13:00:00Z",
                "weekend_complete_at": f"{season}-0{i}-02T13:00:00Z",
                "feature_provenance": "reconstructed", "qualifying_position": j,
                "recent_race_rank": (j - 1), "recent_qualifying_rank": (j - 1),
                "baseline_score": 1 - j / 2, "used_session_ids": ("2026-01-Q",)})
            rows.append(row)
    return pd.DataFrame(rows)


def test_training_registry_to_issued_forecast_and_hashes(tmp_path):
    rows = small_training_set()
    report = walk_forward_backtest(rows, "race", iterations=5, min_train_events=2)
    artifact = fit_final_model(rows, "race", training_cutoff="2026-01-01T00:00:00Z",
                               output_dir=tmp_path / "training", iterations=5, min_train_events=2)
    report_path = tmp_path / "evaluation.json"
    report_path.write_text(json.dumps(report))
    history_path = tmp_path / "history.parquet"
    rows.to_parquet(history_path)
    registry = tmp_path / "models" / "registry.json"
    record = approve_model(artifact.metadata_path, report_path, history_path, registry)
    event = example_event()
    now = datetime(2026, 10, 4, 11, 15, tzinfo=UTC)
    prediction = make_forecast(event, event.targets[0], rows.iloc[-2:], record, registry.parent, now=now)
    assert prediction.kind == "issued"
    assert prediction.model_kind == "baseline"
    assert np.isclose(sum(d.win_probability for d in prediction.drivers), 1)
    publish_forecast(prediction, tmp_path / "forecasts", now=now)
    assert verify_archive(tmp_path / "forecasts") == 1
    # A different dataset must not borrow the same recipe's evaluation evidence.
    metadata = json.loads(artifact.metadata_path.read_text())
    original = metadata["input_dataset_sha256"]
    metadata["input_dataset_sha256"] = "f" * 64
    artifact.metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="dataset"):
        approve_model(artifact.metadata_path, report_path, history_path, tmp_path / "different-data" / "registry.json")
    metadata["input_dataset_sha256"] = original
    metadata["baseline_temperature"] *= 2
    artifact.metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="baseline"):
        approve_model(artifact.metadata_path, report_path, history_path, tmp_path / "different-baseline" / "registry.json")
    metadata["baseline_temperature"] /= 2
    artifact.metadata_path.write_text(json.dumps(metadata))
    # A different recipe must not borrow the first recipe's evaluation.
    metadata = json.loads(artifact.metadata_path.read_text())
    metadata["training_config"]["iterations"] += 1
    artifact.metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="recipe"):
        approve_model(artifact.metadata_path, report_path, history_path, tmp_path / "other" / "registry.json")


def test_approve_model_omits_baseline_cbm_deduplicates_shared_artifacts_and_preserves_fallback(
    tmp_path,
):
    rows = small_training_set()
    report = walk_forward_backtest(rows, "race", iterations=5, min_train_events=2)
    # Mark paired locked-2025 promotion passing so both baseline and catboost can be approved
    # from the same evaluation report and history file.
    learned_metrics = {
        "probability_loss": 0.25,
        "position_mae": 0.8,
        "win_brier": 0.05,
        "podium_brier": 0.05,
        "top_ten_brier": 0.05,
        "evaluated_events": 1,
    }
    baseline_metrics = {
        "probability_loss": 0.35,
        "position_mae": 0.9,
        "win_brier": 0.08,
        "podium_brier": 0.08,
        "top_ten_brier": 0.08,
        "evaluated_events": 1,
    }
    report["promotion_passed"] = True
    report["promotion_paired_2025"] = {"learned": learned_metrics, "baseline": baseline_metrics}
    report["missing_case_evidence"] = [
        {
            "pattern": ["missing-long-run-pace"],
            "baseline": baseline_metrics,
            "learned": learned_metrics,
            "paired_locked_2025": {
                "baseline": baseline_metrics,
                "learned": {**learned_metrics, "position_mae": 1.1},
            },
        }
    ]
    artifact = fit_final_model(
        rows,
        "race",
        training_cutoff="2026-01-01T00:00:00Z",
        output_dir=tmp_path / "training",
        iterations=5,
        min_train_events=2,
    )
    report_path = tmp_path / "evaluation.json"
    report_path.write_text(json.dumps(report), encoding="utf-8")
    history_path = tmp_path / "history.parquet"
    rows.to_parquet(history_path, index=False)
    registry_path = tmp_path / "models" / "registry.json"

    baseline_record = approve_model(
        artifact.metadata_path, report_path, history_path, registry_path, kind="baseline"
    )
    catboost_record = approve_model(
        artifact.metadata_path, report_path, history_path, registry_path, kind="catboost"
    )

    root = registry_path.parent
    # Baseline omits model.cbm; CatBoost retains and verifies it.
    assert baseline_record.model_path is None
    assert not (root / "approved" / baseline_record.version / "model.cbm").exists()
    assert all(not key.endswith(".cbm") for key in baseline_record.hashes)
    assert catboost_record.model_path == f"approved/{catboost_record.version}/model.cbm"
    assert verified_path(root, catboost_record.model_path, catboost_record.hashes).is_file()

    # History and evaluation artifacts are content-addressed and stored once in approved/_shared.
    assert baseline_record.history_path == catboost_record.history_path
    assert baseline_record.history_path.startswith("approved/_shared/history-")
    assert baseline_record.history_path.endswith(".parquet")
    assert baseline_record.report_path == catboost_record.report_path
    assert baseline_record.report_path.startswith("approved/_shared/evaluation-race-")
    assert baseline_record.report_path.endswith(".json")
    shared_files = sorted(p.name for p in (root / "approved" / "_shared").iterdir())
    assert len(shared_files) == 2
    assert verified_path(root, baseline_record.history_path, baseline_record.hashes).is_file()
    assert verified_path(root, catboost_record.report_path, catboost_record.hashes).is_file()

    # Reload from disk and verify fallback pairing + live inference for both models.
    registry = ModelRegistry.model_validate_json(registry_path.read_text(encoding="utf-8"))
    now = datetime.now(UTC) + timedelta(minutes=1)
    assert fallback_model(registry, catboost_record, now) == baseline_record

    event = example_event()
    future_start = now + timedelta(hours=1)
    event.sessions[0] = event.sessions[0].model_copy(
        update={"start": future_start, "end": future_start + timedelta(hours=2)}
    )
    event.targets[0] = event.targets[0].model_copy(
        update={"cutoff_at": future_start - timedelta(minutes=30)}
    )
    # Complete inputs -> CatBoost serves directly.
    live_cb = forecast_for_case(
        event, event.targets[0], rows.iloc[-2:], registry, catboost_record, root, now=now
    )
    assert (live_cb.model_kind, live_cb.model_version) == ("catboost", catboost_record.version)
    # Baseline-only missing case -> falls back to baseline with model_path=None.
    missing_long_run = rows.iloc[-2:].copy()
    missing_long_run.loc[missing_long_run.index[0], "long_run_pace_gap_s"] = np.nan
    live_bl = forecast_for_case(
        event, event.targets[0], missing_long_run, registry, catboost_record, root, now=now
    )
    assert (live_bl.model_kind, live_bl.model_version) == ("baseline", baseline_record.version)

    # CatBoost records must still require model_path.
    with pytest.raises(ValueError, match="model_path"):
        ModelRecord.model_validate(
            {**catboost_record.model_dump(mode="python"), "model_path": None}
        )

    # Corrupted shared file fails closed before creating a new release directory.
    shared_history = root / baseline_record.history_path
    shared_history.write_bytes(b"corrupted shared bytes")
    other_meta = json.loads(artifact.metadata_path.read_text(encoding="utf-8"))
    other_meta["version"] = "race-second-release"
    other_meta_path = tmp_path / "training" / "other.metadata.json"
    other_meta_path.write_text(json.dumps(other_meta), encoding="utf-8")
    with pytest.raises(ValueError, match="shared artifact hash mismatch"):
        approve_model(other_meta_path, report_path, history_path, registry_path, kind="baseline")
    assert not (root / "approved" / "race-second-release-baseline").exists()

    # Legacy repository registry records (with per-release model_path) still validate cleanly.
    repo_registry = Path(__file__).resolve().parents[2] / "models" / "registry.json"
    if repo_registry.exists():
        loaded = ModelRegistry.model_validate_json(repo_registry.read_text(encoding="utf-8"))
        assert loaded.models
