"""Chronological ranking fits, calibration, backtests, and model artifacts."""

# Pyright's current pandas unions make ordinary DataFrame/Series operations
# ambiguous here; runtime schema checks and walk-forward tests cover these paths.
# pyright: reportArgumentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from catboost import CatBoostRanker

from f1forecast.evaluation import (
    EventEvaluation,
    aggregate_evaluations,
    calibration_bins,
    evaluate_event,
    promotion_decision,
)
from f1forecast.features import (
    NUMERIC_FEATURES,
    _baseline_score,
    completed_session_rows,
    missing_feature_groups,
)
from f1forecast.modeling import (
    TARGET_HYPERPARAMETERS,
    feature_columns_for_target,
    fit_ranker,
    predict_scores,
    score_explanations,
)
from f1forecast.probabilities import (
    CalibrationParams,
    OrderSamples,
    fit_calibration,
    sample_orders,
)

INVALID_STATUS_PATTERN = r"DNS|DID NOT START|DNQ|DID NOT QUALIFY|DSQ|DISQUAL|WITHDREW"


@dataclass(frozen=True)
class TrainedArtifact:
    model_path: Path
    metadata_path: Path
    temperature: float
    version: str
    model: CatBoostRanker
    chaos_temperature: float | None = None
    chaos_weight: float = 0.0


def _resolve_recipe(
    target: str,
    *,
    iterations: int | None = None,
    depth: int | None = None,
    learning_rate: float | None = None,
    l2_leaf_reg: float | None = None,
    feature_columns: Sequence[str] | None = None,
    min_train_events: int = 3,
    seed: int = 42,
    allow_partial_training: bool = True,
) -> dict[str, Any]:
    if target not in TARGET_HYPERPARAMETERS:
        raise ValueError("target must be qualifying or race")
    defaults = TARGET_HYPERPARAMETERS[target]
    features = (
        list(feature_columns)
        if feature_columns is not None
        else list(feature_columns_for_target(target))
    )
    return {
        "iterations": int(iterations if iterations is not None else defaults["iterations"]),
        "depth": int(depth if depth is not None else defaults["depth"]),
        "learning_rate": float(
            learning_rate if learning_rate is not None else defaults["learning_rate"]
        ),
        "l2_leaf_reg": float(l2_leaf_reg if l2_leaf_reg is not None else defaults["l2_leaf_reg"]),
        "random_seed": int(seed),
        "ranking_objective": "PairLogit",
        "calibration_family": "mixture_pl",
        "allow_partial_training": bool(allow_partial_training),
        "feature_columns": features,
        "min_train_events": int(min_train_events),
    }


def _canonical_value(value: Any) -> Any:
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, (pd.Timestamp, datetime)):
        stamp = pd.Timestamp(value)
        if stamp.tzinfo is not None:
            stamp = stamp.tz_convert(UTC)
        return stamp.isoformat()
    if isinstance(value, (pd.Timedelta, np.timedelta64)):
        if pd.isna(value):
            return None
        return pd.Timedelta(value).isoformat()
    if isinstance(value, (date,)):
        return value.isoformat()
    if isinstance(value, (np.datetime64,)):
        if np.isnat(value):
            return None
        return _canonical_value(pd.Timestamp(value))
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return None if math.isnan(number) else number if math.isfinite(number) else str(number)
    if isinstance(value, str):
        return value
    if isinstance(value, bytes):
        return {"bytes_hex": value.hex()}
    if isinstance(value, (tuple, list, np.ndarray)):
        return [_canonical_value(item) for item in value]
    if isinstance(value, dict):
        return {
            str(key): _canonical_value(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    raise TypeError(f"unsupported dataset value type: {type(value).__name__}")


def input_dataset_sha256(rows: pd.DataFrame) -> str:
    """Hash every supplied cell, independent of DataFrame row and column order."""
    identity = ("event_id", "target", "driver_id")
    if missing := set(identity) - set(rows.columns):
        raise ValueError(f"dataset identity columns missing: {sorted(missing)}")
    if not rows.columns.is_unique or not all(isinstance(name, str) for name in rows.columns):
        raise ValueError("dataset columns must be unique strings")
    columns = sorted(rows.columns)
    records = []
    for values in rows[columns].itertuples(index=False, name=None):
        record = {
            name: _canonical_value(value) for name, value in zip(columns, values, strict=True)
        }
        serialized = json.dumps(
            record, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        )
        records.append((*(str(record[name]) for name in identity), serialized))
    records.sort()
    payload = json.dumps(
        {"columns": columns, "rows": [record[-1] for record in records]},
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return sha256(payload.encode("utf-8")).hexdigest()


def _time(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, utc=True, errors="coerce")


def validate_feature_cutoffs(rows: pd.DataFrame) -> None:
    """Reject any feature snapshot whose source or provenance crosses its cutoff."""
    needed = {"cutoff", "source_latest_at", "feature_provenance"}
    if missing := needed - set(rows.columns):
        raise ValueError(f"feature rows missing {sorted(missing)}")
    freeze = _time(rows["cutoff"])
    source = _time(rows["source_latest_at"])
    if freeze.isna().any():
        raise ValueError("invalid feature cutoff")
    if (source.notna() & source.gt(freeze)).any():
        raise ValueError("feature source occurs after its forecast cutoff")
    if not rows["feature_provenance"].isin(("prospective", "reconstructed")).all():
        raise ValueError("unknown feature provenance")


def validate_training_rows(rows: pd.DataFrame, training_cutoff: str | pd.Timestamp) -> None:
    """Reject feature, label, and provenance leaks before any model fit."""
    needed = {
        "event_id",
        "cutoff",
        "source_latest_at",
        "target_session_end",
        "weekend_complete_at",
        "feature_provenance",
    }
    if missing := needed - set(rows.columns):
        raise ValueError(f"training rows missing {sorted(missing)}")
    end = pd.Timestamp(training_cutoff)
    if end.tzinfo is None:
        raise ValueError("training cutoff must be timezone aware")
    validate_feature_cutoffs(rows)
    freeze = _time(rows["cutoff"])
    target_end = _time(rows["target_session_end"])
    weekend_end = _time(rows["weekend_complete_at"])
    if freeze.isna().any() or target_end.isna().any():
        raise ValueError("training requires valid target cutoff and end timestamps")
    if target_end.ge(end).any() or freeze.ge(end).any():
        raise ValueError("training requires complete target sessions before training cutoff")
    if weekend_end.isna().any() or weekend_end.ge(end).any() or weekend_end.lt(target_end).any():
        raise ValueError("training requires recorded completed weekend before training cutoff")
    if "position" in rows and rows["position"].isna().any():
        raise ValueError("training labels contain missing classifications")


def attach_results(feature_rows: pd.DataFrame, summaries: pd.DataFrame) -> pd.DataFrame:
    """Attach finalized labels separately; never use them to form feature entrants."""
    needed = {
        "event_id",
        "session_id",
        "session_type",
        "driver_id",
        "session_end",
        "position",
        "status",
    }
    if missing := needed - set(summaries.columns):
        raise ValueError(f"result summaries missing {sorted(missing)}")
    summaries = completed_session_rows(summaries)
    session_times = summaries[["session_id", "session_end"]]
    if (
        session_times.assign(session_end=_time(session_times["session_end"]))
        .groupby("session_id")["session_end"]
        .nunique(dropna=False)
        .gt(1)
        .any()
    ):
        raise ValueError("finalized session rows must share session end")
    session_end = session_times.drop_duplicates("session_id").set_index("session_id")["session_end"]
    race_rows = summaries.loc[
        summaries["session_type"].eq("R")
        & pd.to_numeric(summaries["position"], errors="coerce").notna()
    ]
    weekend_end = race_rows.groupby("event_id")["session_end"].max().rename("weekend_complete_at")
    labels = summaries[["session_id", "driver_id", "position", "status"]].rename(
        columns={"session_id": "target_session_id"}
    )
    if labels.duplicated(["target_session_id", "driver_id"]).any():
        raise ValueError("duplicate target classifications")
    actual_rosters = labels.groupby("target_session_id")["driver_id"].agg(
        lambda values: set(values.astype(str))
    )
    predicted_rosters = feature_rows.groupby("target_session_id")["driver_id"].agg(
        lambda values: set(values.astype(str))
    )
    unexpected_entrants = {
        session: tuple(sorted(actual_rosters.get(session, set()) - predicted))
        for session, predicted in predicted_rosters.items()
    }
    result = feature_rows.drop(
        columns=[
            "position",
            "status",
            "target_session_end",
            "weekend_complete_at",
            "unexpected_actual_entrants",
            "actual_field_count",
        ],
        errors="ignore",
    ).merge(labels, on=["target_session_id", "driver_id"], how="left", validate="one_to_one")
    # Completion belongs to the session even when an eligible entrant has no
    # classification. Keep that entrant's label missing for honest exclusions.
    result["target_session_end"] = result["target_session_id"].map(session_end)
    # This label-side coverage is never used to add entrants or build features.
    result["unexpected_actual_entrants"] = result["target_session_id"].map(unexpected_entrants)
    result["actual_field_count"] = result["target_session_id"].map(actual_rosters.map(len))
    return result.join(weekend_end, on="event_id")


def _complete_events(rows: pd.DataFrame) -> pd.DataFrame:
    keep = []
    for event, group in rows.groupby("event_id", sort=False):
        positions = pd.to_numeric(group["position"], errors="coerce")
        weekend_known = (
            "weekend_complete_at" in group and _time(group["weekend_complete_at"]).notna().all()
        )
        statuses = (
            group["status"].astype(str).str.upper()
            if "status" in group
            else pd.Series("", index=group.index)
        )
        invalid = statuses.str.contains(INVALID_STATUS_PATTERN)
        if (
            weekend_known
            and len(group) >= 2
            and not _used_ids(group, "unexpected_actual_entrants")
            and not invalid.any()
            and positions.notna().all()
            and set(positions) == set(range(1, len(group) + 1))
        ):
            keep.append(event)
    return rows.loc[rows["event_id"].isin(keep)].copy()


def _trainable_events(
    rows: pd.DataFrame, *, allow_partial: bool = True, min_partial_classified: int = 10
) -> pd.DataFrame:
    """Return events eligible for PairLogit fitting without fabricating DNS/DSQ places.

    Complete events are kept verbatim. When ``allow_partial`` is enabled, events
    with verified pre-session rosters that lost a few starters to DNS/DSQ keep
    their classified finishers (requiring at least ``min_partial_classified``
    uniquely ranked drivers) and preserve exact relative ordering via dense ranks.
    """
    if not allow_partial:
        return _complete_events(rows)
    frames: list[pd.DataFrame] = []
    for _, group in rows.groupby("event_id", sort=False):
        weekend_known = (
            "weekend_complete_at" in group and _time(group["weekend_complete_at"]).notna().all()
        )
        if not weekend_known or len(group) < 2 or _used_ids(group, "unexpected_actual_entrants"):
            continue
        positions = pd.to_numeric(group["position"], errors="coerce")
        statuses = (
            group["status"].astype(str).str.upper()
            if "status" in group
            else pd.Series("", index=group.index)
        )
        invalid = statuses.str.contains(INVALID_STATUS_PATTERN)
        if (
            not invalid.any()
            and positions.notna().all()
            and set(positions) == set(range(1, len(group) + 1))
        ):
            frames.append(group.copy())
            continue
        valid = group.loc[~invalid & positions.notna() & positions.ge(1)].copy()
        if len(valid) < min_partial_classified:
            continue
        valid_positions = pd.to_numeric(valid["position"], errors="coerce")
        if valid_positions.duplicated().any():
            continue
        valid["position"] = valid_positions.rank(method="first").astype(int)
        frames.append(valid)
    return pd.concat(frames, ignore_index=True) if frames else rows.iloc[0:0].copy()


def baseline_scores(rows: pd.DataFrame, target: str, name: str) -> pd.Series:
    """Field-relative simple baseline scores; larger values imply better rank."""
    column = {
        "recent_qualifying": "recent_qualifying_rank",
        "practice_pace": "practice_pace_gap_s",
        "best_practice_pace": "best_practice_pace_gap_s",
        "qualifying_result": "qualifying_position",
    }
    if name == "blended":
        if "baseline_score" in rows:
            return cast(pd.Series, rows["baseline_score"].astype(float).fillna(0.5))
        return _baseline_score(rows, target)
    if name == "blended_best":
        if target != "qualifying":
            raise ValueError(f"unknown baseline {name!r} for {target}")
        if "baseline_best_score" in rows:
            return cast(pd.Series, rows["baseline_best_score"].astype(float).fillna(0.5))
        return _baseline_score(rows, target, practice_column="best_practice_pace_gap_s")
    allowed = (
        ("recent_qualifying", "practice_pace", "best_practice_pace")
        if target == "qualifying"
        else ("qualifying_result",)
    )
    if name not in allowed:
        raise ValueError(f"unknown baseline {name!r} for {target}")
    if column[name] not in rows:
        return pd.Series(0.5, index=rows.index, dtype=float)
    values = pd.to_numeric(rows[column[name]], errors="coerce")
    return (1 - values.rank(pct=True, ascending=True)).fillna(0.5)


def _baseline_names(target: str) -> tuple[str, ...]:
    return (
        ("recent_qualifying", "practice_pace", "best_practice_pace", "blended", "blended_best")
        if target == "qualifying"
        else ("qualifying_result", "blended")
    )


def _baseline_oof(
    rows: pd.DataFrame,
    target: str,
    name: str,
    *,
    feature_columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    checked = feature_columns if feature_columns is not None else feature_columns_for_target(target)
    records = []
    for _, group in _event_groups(rows.loc[rows["season"].between(2022, 2024)], target):
        if _complete_events(group).empty or _required_input_error(
            group,
            target,
            missing_feature_groups(group, target, feature_columns=checked),
            feature_columns=checked,
        ):
            continue
        frame = group[["event_id", "driver_id", "position"]].copy()
        frame["event_end"] = group["weekend_complete_at"].iloc[0]
        frame["score"] = baseline_scores(group, target, name).to_numpy()
        frame["prediction_provenance"] = "chronological_oof"
        frame["feature_provenance"] = group["feature_provenance"].to_numpy()
        records.append(frame)
    if not records:
        return pd.DataFrame(
            columns=[
                "event_id",
                "driver_id",
                "position",
                "event_end",
                "score",
                "prediction_provenance",
                "feature_provenance",
            ]
        )
    return pd.concat(records, ignore_index=True)


def _calibration_from_prior_oof(
    oof: pd.DataFrame, cutoff: pd.Timestamp
) -> tuple[CalibrationParams, int]:
    eligible = oof.loc[_time(oof["event_end"]).lt(cutoff)]
    if eligible.empty:
        return CalibrationParams(temperature=1.0), 0
    return (
        fit_calibration(eligible, training_cutoff=cutoff),
        int(eligible["event_id"].nunique()),
    )


def _select_baseline(
    rows: pd.DataFrame,
    target: str,
    *,
    n_samples: int,
    seed: int,
    feature_columns: Sequence[str] | None = None,
) -> tuple[str, CalibrationParams, dict[str, dict[str, float | None]]]:
    """Choose on development only, with each development event calibrated on prior ones."""
    checked = feature_columns if feature_columns is not None else feature_columns_for_target(target)
    candidates: dict[str, dict[str, float | None]] = {}
    cutoff = pd.Timestamp("2025-01-01T00:00:00Z")
    for name in _baseline_names(target):
        oof = _baseline_oof(rows, target, name, feature_columns=checked)
        results = []
        for _, group in _event_groups(rows.loc[rows["season"].between(2022, 2024)], target):
            cal, _ = _calibration_from_prior_oof(oof, group["cutoff"].iloc[0])
            sample = sample_orders(
                group["driver_id"].tolist(),
                baseline_scores(group, target, name).to_numpy(),
                temperature=cal.temperature,
                chaos_temperature=cal.chaos_temperature,
                chaos_weight=cal.chaos_weight,
                seed=seed,
                n_samples=n_samples,
            )
            actual = {
                str(row["driver_id"]): None if pd.isna(row["position"]) else int(row["position"])
                for _, row in group.iterrows()
            }
            statuses = {
                str(row["driver_id"]): str(row.get("status", "")) for _, row in group.iterrows()
            }
            results.append(
                _evaluate_completed_weekend(
                    sample, actual, statuses, group, feature_columns=checked
                )
            )
        summary = aggregate_evaluations(results, seed=seed, bootstrap_samples=0)
        candidates[name] = {
            "probability_loss": summary.get("probability_loss"),
            "position_mae": summary.get("position_mae"),
        }
    valid = [
        (name, metrics)
        for name, metrics in candidates.items()
        if metrics["probability_loss"] is not None
    ]
    if valid:
        winner = min(
            valid,
            key=lambda item: (float(item[1]["probability_loss"]), float(item[1]["position_mae"])),
        )[0]
    else:
        winner = "recent_qualifying" if target == "qualifying" else "qualifying_result"
    all_oof = _baseline_oof(rows, target, winner, feature_columns=checked)
    cal, _ = _calibration_from_prior_oof(all_oof, cutoff)
    return winner, cal, candidates


def _event_groups(rows: pd.DataFrame, target: str) -> list[tuple[str, pd.DataFrame]]:
    if target not in {"qualifying", "race"}:
        raise ValueError("target must be qualifying or race")
    selected = rows.loc[rows["target"].eq(target)].copy()
    selected["cutoff"] = _time(selected["cutoff"])
    selected["target_session_end"] = _time(selected["target_session_end"])
    selected["weekend_complete_at"] = _time(selected["weekend_complete_at"])
    selected["source_latest_at"] = _time(selected["source_latest_at"])
    if selected.empty:
        raise ValueError(f"no rows for {target}")
    groups = list(selected.groupby("event_id", sort=False))
    groups.sort(key=lambda item: item[1]["cutoff"].min())
    for _, group in groups:
        if (
            group["cutoff"].nunique() != 1
            or group["target_session_end"].nunique(dropna=False) != 1
            or group["weekend_complete_at"].nunique(dropna=False) != 1
        ):
            raise ValueError("event target rows must share cutoff and session end")
    return groups


def _oof_for_calibration(
    rows: pd.DataFrame, target: str, *, recipe: dict[str, Any]
) -> pd.DataFrame:
    groups = _event_groups(rows.loc[rows["season"].between(2022, 2024)], target)
    features = recipe["feature_columns"]
    oof = []
    for event, held in groups:
        earlier = rows.loc[
            (rows["target"].eq(target))
            & (_time(rows["weekend_complete_at"]).lt(held["cutoff"].min()))
            & rows["event_id"].ne(event)
            & rows["season"].between(2022, 2024)
        ]
        earlier = _trainable_events(earlier, allow_partial=recipe["allow_partial_training"])
        if (
            earlier["event_id"].nunique() < recipe["min_train_events"]
            or not _complete_events(held).shape[0]
            or _required_input_error(
                held,
                target,
                missing_feature_groups(held, target, feature_columns=features),
                feature_columns=features,
            )
        ):
            continue
        validate_training_rows(earlier, held["cutoff"].min())
        model = fit_ranker(
            earlier,
            feature_columns=features,
            iterations=recipe["iterations"],
            depth=recipe["depth"],
            learning_rate=recipe["learning_rate"],
            l2_leaf_reg=recipe["l2_leaf_reg"],
            random_seed=recipe["random_seed"],
        )
        prediction = held[["event_id", "driver_id", "position"]].copy()
        prediction["event_end"] = held["weekend_complete_at"].iloc[0]
        prediction["score"] = predict_scores(model, held, feature_columns=features)
        prediction["prediction_provenance"] = "chronological_oof"
        prediction["feature_provenance"] = held["feature_provenance"].to_numpy()
        oof.append(prediction)
    if not oof:
        return pd.DataFrame(
            columns=[
                "event_id",
                "driver_id",
                "position",
                "event_end",
                "score",
                "prediction_provenance",
                "feature_provenance",
            ]
        )
    return pd.concat(oof, ignore_index=True)


def _forecast_distribution(samples: OrderSamples) -> dict[str, Any]:
    """Keep the sampled position histogram, without the large raw-order array."""
    return {
        "driver_ids": list(samples.driver_ids),
        "scores": samples.scores.tolist(),
        "temperature": samples.temperature,
        "chaos_temperature": samples.chaos_temperature,
        "chaos_weight": samples.chaos_weight,
        "position_probabilities": samples.position_probabilities.tolist(),
        "expected_positions": samples.expected_positions.tolist(),
        "win_probabilities": samples.win_probabilities.tolist(),
        "podium_probabilities": samples.podium_probabilities.tolist(),
        "top_ten_probabilities": samples.top_ten_probabilities.tolist(),
        "sample_count": len(samples.orders),
        "sample_seed": samples.seed,
    }


def _fold_version(
    training_hash: str,
    target: str,
    cutoff: pd.Timestamp,
    training_events: list[str],
    recipe: dict[str, Any],
) -> str:
    payload = {
        "training_dataset_sha256": training_hash,
        "target": target,
        "cutoff": cutoff.isoformat(),
        "training_events": training_events,
        "training_config": recipe,
    }
    digest = sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    return f"{target}-fold-{digest[:12]}"


def _used_ids(held: pd.DataFrame, column: str) -> list[str]:
    if column not in held:
        return []
    return sorted(
        {
            str(item)
            for used in held[column]
            if isinstance(used, (tuple, list, np.ndarray))
            for item in used
            if item is not None and not pd.isna(item)
        }
    )


def _evaluate_completed_weekend(
    samples: OrderSamples,
    actual: dict[str, int | None],
    statuses: dict[str, str],
    held: pd.DataFrame,
    *,
    feature_columns: Sequence[str] | None = None,
) -> EventEvaluation:
    weekend = _time(held["weekend_complete_at"])
    target_end = _time(held["target_session_end"])
    if weekend.isna().any() or target_end.isna().any() or not weekend.ge(target_end).all():
        return EventEvaluation(
            False,
            {driver: "Grand Prix weekend incomplete" for driver in samples.driver_ids},
            None,
            None,
            None,
            None,
            None,
            [],
        )
    evaluation = evaluate_event(samples, actual, statuses=statuses)
    unexpected = _used_ids(held, "unexpected_actual_entrants")
    target = str(held["target"].iloc[0])
    checked = feature_columns if feature_columns is not None else feature_columns_for_target(target)
    input_error = _required_input_error(
        held,
        target,
        missing_feature_groups(held, target, feature_columns=checked),
        feature_columns=checked,
    )
    if unexpected or input_error:
        return EventEvaluation(
            False,
            {
                **evaluation.excluded_drivers,
                **{
                    driver: "actual entrant absent from pre-session roster" for driver in unexpected
                },
                **({driver: input_error for driver in samples.driver_ids} if input_error else {}),
            },
            None,
            None,
            None,
            None,
            None,
            [],
        )
    return evaluation


def _required_input_error(
    held: pd.DataFrame,
    target: str,
    missing_pattern: list[str],
    *,
    feature_columns: Sequence[str] | None = None,
) -> str | None:
    """Apply live required-input rules; optional-case approval is a later gate."""
    from f1forecast.operations import validate_inputs

    try:
        validate_inputs(held, target, [missing_pattern], feature_columns=feature_columns)
    except ValueError as error:
        return str(error)
    return None


def walk_forward_backtest(
    rows: pd.DataFrame,
    target: str,
    *,
    min_train_events: int = 3,
    iterations: int | None = None,
    depth: int | None = None,
    learning_rate: float | None = None,
    l2_leaf_reg: float | None = None,
    feature_columns: Sequence[str] | None = None,
    allow_partial_training: bool = True,
    seed: int = 42,
    n_samples: int = 20_000,
) -> dict[str, Any]:
    """Retrain after prior completed events and evaluate by whole weekend.

    2022-24 are development, 2025 is locked test, and 2026 is separate.
    Calibration for 2025/26 is learned only from earlier development OOF
    predictions; held-out results never choose model settings or calibration.
    """
    recipe = _resolve_recipe(
        target,
        iterations=iterations,
        depth=depth,
        learning_rate=learning_rate,
        l2_leaf_reg=l2_leaf_reg,
        feature_columns=feature_columns,
        min_train_events=min_train_events,
        seed=seed,
        allow_partial_training=allow_partial_training,
    )
    features = recipe["feature_columns"]
    dataset_hash = input_dataset_sha256(rows)
    validate_feature_cutoffs(rows)
    groups = _event_groups(rows, target)
    # Build development OOF as the chronological walk proceeds. A fold is fit
    # once, then its scores calibrate only later folds.
    oof = pd.DataFrame(
        columns=[
            "event_id",
            "driver_id",
            "position",
            "event_end",
            "score",
            "prediction_provenance",
            "feature_provenance",
        ]
    )
    baseline_name, fixed_baseline_cal, baseline_candidates = _select_baseline(
        rows, target, n_samples=n_samples, seed=seed, feature_columns=features
    )
    baseline_oof = _baseline_oof(rows, target, baseline_name, feature_columns=features)
    records: list[dict[str, Any]] = []
    by_period: dict[str, dict[str, list[EventEvaluation]]] = {
        name: {"learned": [], "baseline": []}
        for name in ("development_2022_2024", "locked_2025", "separate_2026")
    }
    paired_locked: dict[str, list[EventEvaluation]] = {"learned": [], "baseline": []}
    case_results: dict[tuple[str, ...], dict[str, Any]] = {}
    for event, held in groups:
        season = int(held["season"].iloc[0])
        period = (
            "development_2022_2024"
            if season <= 2024
            else "locked_2025"
            if season == 2025
            else "separate_2026"
        )
        if season < 2022 or season > 2026:
            continue
        cutoff = held["cutoff"].iloc[0]
        earlier = rows.loc[
            rows["target"].eq(target)
            & _time(rows["weekend_complete_at"]).lt(cutoff)
            & rows["event_id"].ne(event)
        ]
        earlier = _trainable_events(earlier, allow_partial=recipe["allow_partial_training"])
        actual = {
            str(row["driver_id"]): None if pd.isna(row["position"]) else int(row["position"])
            for _, row in held.iterrows()
        }
        status = {str(row["driver_id"]): str(row.get("status", "")) for _, row in held.iterrows()}
        missing_pattern = missing_feature_groups(held, target, feature_columns=features)
        required_input_error = _required_input_error(
            held, target, missing_pattern, feature_columns=features
        )
        training_events = sorted(str(value) for value in earlier["event_id"].unique())
        latest_complete = _time(earlier["weekend_complete_at"]).max()
        learned_forecast = None
        model_version = None
        training_hash = None
        if earlier["event_id"].nunique() >= recipe["min_train_events"]:
            validate_training_rows(earlier, cutoff)
            model = fit_ranker(
                earlier,
                feature_columns=features,
                iterations=recipe["iterations"],
                depth=recipe["depth"],
                learning_rate=recipe["learning_rate"],
                l2_leaf_reg=recipe["l2_leaf_reg"],
                random_seed=recipe["random_seed"],
            )
            scores = predict_scores(model, held, feature_columns=features)
            cal, calibration_events = _calibration_from_prior_oof(oof, cutoff)
            learned_samples = sample_orders(
                held["driver_id"].tolist(),
                scores,
                temperature=cal.temperature,
                chaos_temperature=cal.chaos_temperature,
                chaos_weight=cal.chaos_weight,
                seed=seed,
                n_samples=n_samples,
            )
            learned_eval = _evaluate_completed_weekend(
                learned_samples, actual, status, held, feature_columns=features
            )
            learned_forecast = _forecast_distribution(learned_samples)
            method, contributions = score_explanations(model, held, feature_columns=features)
            learned_forecast["explanation_method"] = method
            learned_forecast["explanations"] = {
                str(driver): [
                    {"group": group["group"], "contribution": group["score_contribution"]}
                    for group in groups
                ]
                for driver, groups in zip(held["driver_id"], contributions, strict=True)
            }
            training_hash = input_dataset_sha256(earlier)
            model_version = _fold_version(training_hash, target, cutoff, training_events, recipe)
            if period == "development_2022_2024" and learned_eval.full_order:
                prediction = held[["event_id", "driver_id", "position"]].copy()
                prediction["event_end"] = held["weekend_complete_at"].iloc[0]
                prediction["score"] = scores
                prediction["prediction_provenance"] = "chronological_oof"
                prediction["feature_provenance"] = held["feature_provenance"].to_numpy()
                oof = prediction if oof.empty else pd.concat([oof, prediction], ignore_index=True)
        else:
            learned_eval = None
            calibration_events = 0
        baseline_cal = (
            _calibration_from_prior_oof(baseline_oof, cutoff)[0]
            if period == "development_2022_2024"
            else fixed_baseline_cal
        )
        baseline_samples = sample_orders(
            held["driver_id"].tolist(),
            baseline_scores(held, target, baseline_name).to_numpy(),
            temperature=baseline_cal.temperature,
            chaos_temperature=baseline_cal.chaos_temperature,
            chaos_weight=baseline_cal.chaos_weight,
            seed=seed,
            n_samples=n_samples,
        )
        baseline_eval = _evaluate_completed_weekend(
            baseline_samples, actual, status, held, feature_columns=features
        )
        baseline_forecast = _forecast_distribution(baseline_samples)
        baseline_forecast["explanation_method"] = "baseline ranking score"
        baseline_forecast["explanations"] = {
            str(driver): [
                {
                    "group": f"{baseline_name.replace('_', ' ')} baseline score",
                    "contribution": float(score),
                }
            ]
            for driver, score in zip(
                baseline_samples.driver_ids, baseline_samples.scores, strict=True
            )
        }
        by_period[period]["baseline"].append(baseline_eval)
        case = case_results.setdefault(
            tuple(missing_pattern),
            {
                "baseline": [],
                "learned": [],
                "paired_baseline": [],
                "paired_learned": [],
                "baseline_event_ids": [],
                "learned_event_ids": [],
                "paired_event_ids": [],
            },
        )
        case["baseline"].append(baseline_eval)
        if baseline_eval.full_order:
            case["baseline_event_ids"].append(event)
        if learned_eval is not None:
            by_period[period]["learned"].append(learned_eval)
            case["learned"].append(learned_eval)
            if learned_eval.full_order:
                case["learned_event_ids"].append(event)
            if period == "locked_2025" and learned_eval.full_order and baseline_eval.full_order:
                paired_locked["learned"].append(learned_eval)
                paired_locked["baseline"].append(baseline_eval)
                case["paired_learned"].append(learned_eval)
                case["paired_baseline"].append(baseline_eval)
                case["paired_event_ids"].append(event)
        records.append(
            {
                "event_id": event,
                "season": season,
                "period": period,
                "target": target,
                "cutoff": cutoff.isoformat(),
                "target_session_end": held["target_session_end"].iloc[0].isoformat()
                if pd.notna(held["target_session_end"].iloc[0])
                else None,
                "training_cutoff": (
                    latest_complete.isoformat() if pd.notna(latest_complete) else None
                ),
                "training_latest_completed_at": (
                    latest_complete.isoformat() if pd.notna(latest_complete) else None
                ),
                "training_events": int(earlier["event_id"].nunique()),
                "training_event_ids": training_events,
                "model_version": model_version,
                "training_dataset_sha256": training_hash,
                "source_snapshot_ids": _used_ids(held, "used_snapshot_ids"),
                "used_session_ids": _used_ids(held, "used_session_ids"),
                "calibration_oof_events": calibration_events,
                "baseline_name": baseline_name,
                "baseline_temperature": baseline_cal.temperature,
                "baseline_chaos_temperature": baseline_cal.chaos_temperature,
                "baseline_chaos_weight": baseline_cal.chaos_weight,
                "baseline_forecast": baseline_forecast,
                "learned_forecast": learned_forecast,
                "missing_pattern": missing_pattern,
                "required_inputs_available": required_input_error is None,
                "required_input_unavailability_reason": required_input_error,
                "unexpected_actual_entrants": _used_ids(held, "unexpected_actual_entrants"),
                "predicted_field_count": len(held),
                "actual_field_count": int(held["actual_field_count"].iloc[0])
                if "actual_field_count" in held and pd.notna(held["actual_field_count"].iloc[0])
                else None,
                "full_order": baseline_eval.full_order,
                "evaluation_exclusion_reason": None
                if baseline_eval.full_order
                else required_input_error
                or (
                    "actual entrants absent from pre-session roster"
                    if _used_ids(held, "unexpected_actual_entrants")
                    else "incomplete classification or Grand Prix weekend"
                ),
                "excluded_drivers": baseline_eval.excluded_drivers,
                "baseline": _event_metrics(baseline_eval),
                "learned": _event_metrics(learned_eval) if learned_eval is not None else None,
            }
        )
    summaries = {}
    for period, models in by_period.items():
        summaries[period] = {}
        for name, event_results in models.items():
            summary = aggregate_evaluations(event_results, seed=seed)
            summary["calibration_bins"] = calibration_bins(event_results)
            summaries[period][name] = summary
    learned = aggregate_evaluations(paired_locked["learned"], seed=seed)
    baseline = aggregate_evaluations(paired_locked["baseline"], seed=seed)
    promotion = (
        cast(int, learned["evaluated_events"]) > 0
        and cast(int, baseline["evaluated_events"]) > 0
        and promotion_decision(learned, baseline)
    )
    missing_case_evidence = []
    for pattern, case in sorted(case_results.items()):
        case_baseline = aggregate_evaluations(case["baseline"], seed=seed)
        case_learned = aggregate_evaluations(case["learned"], seed=seed)
        case_paired_baseline = aggregate_evaluations(case["paired_baseline"], seed=seed)
        case_paired_learned = aggregate_evaluations(case["paired_learned"], seed=seed)
        case_gate = (
            cast(int, case_paired_learned["evaluated_events"]) > 0
            and cast(int, case_paired_baseline["evaluated_events"]) > 0
            and promotion_decision(case_paired_learned, case_paired_baseline)
        )
        missing_case_evidence.append(
            {
                "pattern": list(pattern),
                "baseline": case_baseline,
                "learned": case_learned,
                "baseline_evaluated_event_count": cast(int, case_baseline["evaluated_events"]),
                "learned_evaluated_event_count": cast(int, case_learned["evaluated_events"]),
                "baseline_event_ids": case["baseline_event_ids"],
                "learned_event_ids": case["learned_event_ids"],
                "paired_locked_2025": {
                    "baseline": case_paired_baseline,
                    "learned": case_paired_learned,
                    "event_ids": case["paired_event_ids"],
                    "promotion_passed": case_gate,
                },
                "paired_2025_promotion_passed": case_gate,
            }
        )
    return {
        "evaluation_schema_version": "2",
        "target": target,
        "input_dataset_sha256": dataset_hash,
        "events": records,
        "periods": summaries,
        "promotion_passed": promotion,
        "calibration_source": "2022-2024 chronological OOF",
        "calibration_family": "mixture_pl",
        "training_config": recipe,
        "baseline_name": baseline_name,
        "baseline_temperature": fixed_baseline_cal.temperature,
        "baseline_chaos_temperature": fixed_baseline_cal.chaos_temperature,
        "baseline_chaos_weight": fixed_baseline_cal.chaos_weight,
        "baseline_development_candidates": baseline_candidates,
        "baseline_selection_provenance": "posthoc development 2022-2024",
        "promotion_paired_2025": {"learned": learned, "baseline": baseline},
        "missing_case_evidence": missing_case_evidence,
        "prediction_provenance": "historical reconstruction",
    }


def _event_metrics(event: EventEvaluation) -> dict[str, float | None]:
    return {
        name: getattr(event, name)
        for name in ("normalized_nll", "position_mae", "win_brier", "podium_brier", "top_ten_brier")
    }


def fit_final_model(
    rows: pd.DataFrame,
    target: str,
    *,
    training_cutoff: str | pd.Timestamp,
    output_dir: str | Path,
    iterations: int | None = None,
    depth: int | None = None,
    learning_rate: float | None = None,
    l2_leaf_reg: float | None = None,
    feature_columns: Sequence[str] | None = None,
    allow_partial_training: bool = True,
    min_train_events: int = 3,
    seed: int = 42,
) -> TrainedArtifact:
    """Save a target ranker plus auditable training and calibration metadata."""
    recipe = _resolve_recipe(
        target,
        iterations=iterations,
        depth=depth,
        learning_rate=learning_rate,
        l2_leaf_reg=l2_leaf_reg,
        feature_columns=feature_columns,
        min_train_events=min_train_events,
        seed=seed,
        allow_partial_training=allow_partial_training,
    )
    features = recipe["feature_columns"]
    dataset_hash = input_dataset_sha256(rows)
    validate_feature_cutoffs(rows)
    cutoff = pd.Timestamp(training_cutoff)
    if cutoff.tzinfo is None:
        raise ValueError("training cutoff must be timezone aware")
    eligible_raw = rows.loc[
        rows["target"].eq(target) & _time(rows["weekend_complete_at"]).lt(cutoff)
    ].copy()
    chosen = _trainable_events(eligible_raw, allow_partial=recipe["allow_partial_training"])
    if chosen["event_id"].nunique() < recipe["min_train_events"]:
        raise ValueError("insufficient complete prior events")
    validate_training_rows(chosen, cutoff)
    # Build OOF calibration from the unfiltered eligible history so complete
    # development events are scored on their original full pre-session rosters.
    oof = _oof_for_calibration(eligible_raw, target, recipe=recipe)
    cal, oof_events = _calibration_from_prior_oof(oof, cutoff)
    baseline_name, baseline_cal, baseline_candidates = _select_baseline(
        eligible_raw, target, n_samples=20_000, seed=seed, feature_columns=features
    )
    model = fit_ranker(
        chosen,
        feature_columns=features,
        iterations=recipe["iterations"],
        depth=recipe["depth"],
        learning_rate=recipe["learning_rate"],
        l2_leaf_reg=recipe["l2_leaf_reg"],
        random_seed=recipe["random_seed"],
    )
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    model_path = directory / f"{target}.cbm"
    model.save_model(str(model_path))
    digest = sha256(model_path.read_bytes()).hexdigest()
    version = f"{target}-{digest[:12]}"
    medians = {
        name: float(value) if pd.notna(value) else None
        for name, value in chosen[list(NUMERIC_FEATURES)].median(numeric_only=True).items()
    }
    metadata = {
        "version": version,
        "target": target,
        "training_cutoff": cutoff.isoformat(),
        "input_dataset_sha256": dataset_hash,
        "training_event_ids": sorted(chosen["event_id"].unique().tolist()),
        "training_row_count": len(chosen),
        "feature_provenance": sorted(chosen["feature_provenance"].unique().tolist()),
        "feature_columns": list(features),
        "reference_medians": medians,
        "ranking_objective": recipe["ranking_objective"],
        "iterations": recipe["iterations"],
        "depth": recipe["depth"],
        "learning_rate": recipe["learning_rate"],
        "l2_leaf_reg": recipe["l2_leaf_reg"],
        "random_seed": recipe["random_seed"],
        "training_config": recipe,
        "temperature": cal.temperature,
        "chaos_temperature": cal.chaos_temperature,
        "chaos_weight": cal.chaos_weight,
        "calibration_family": "mixture_pl",
        "temperature_bounds": [0.05, 6.0],
        "calibration_source": "2022-2024 chronological OOF"
        if oof_events
        else "uncalibrated default",
        "calibration_oof_events": oof_events,
        "baseline_name": baseline_name,
        "baseline_temperature": baseline_cal.temperature,
        "baseline_chaos_temperature": baseline_cal.chaos_temperature,
        "baseline_chaos_weight": baseline_cal.chaos_weight,
        "baseline_development_candidates": baseline_candidates,
        "sha256": digest,
    }
    metadata_path = directory / f"{target}.metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return TrainedArtifact(
        model_path,
        metadata_path,
        cal.temperature,
        version,
        model,
        chaos_temperature=cal.chaos_temperature,
        chaos_weight=cal.chaos_weight,
    )
