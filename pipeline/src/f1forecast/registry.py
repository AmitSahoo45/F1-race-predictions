"""Approved, integrity-checked model releases used by scheduled inference."""

import hashlib
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from .contracts import Contract, Identifier, Metrics, Target, UTCDate
from .publication import atomic_write, canonical_json
from .report_contract import validate_report_format


def validated_patterns(report: dict, kind: str) -> list[list[str]]:
    """Approve only patterns with scored evidence; learned cases must pass paired promotion."""
    from .evaluation import promotion_decision

    patterns = []
    for case in report.get("missing_case_evidence", []):
        pattern = sorted(set(case["pattern"]))
        if not pattern or "missing-feature-schema" in pattern:
            continue
        if case.get(kind if kind == "baseline" else "learned", {}).get("evaluated_events", 0) < 1:
            continue
        if kind == "catboost":
            paired = case.get("paired_locked_2025", {})
            learned, baseline = paired.get("learned", {}), paired.get("baseline", {})
            if not learned.get("evaluated_events") or not baseline.get("evaluated_events"):
                continue
            if not promotion_decision(learned, baseline):
                continue
        if pattern not in patterns:
            patterns.append(pattern)
    return sorted(patterns)


def covers_case(patterns: list[list[str]], flags: list[str]) -> bool:
    """Complete inputs need no case evidence; missing ones need a validated covering pattern."""
    if not flags:
        return True
    requested = set(flags)
    if "missing-feature-schema" in requested:
        return False
    return any(
        "missing-feature-schema" not in pattern and requested.issubset(pattern)
        for pattern in patterns
    )


class ModelRecord(Contract):
    version: Identifier
    target: Target
    kind: Literal["baseline", "catboost"]
    approved: bool
    approved_at: UTCDate
    training_cutoff: UTCDate
    metadata_path: str
    model_path: str | None = None
    history_path: str
    report_path: str
    hashes: dict[str, str]
    temperature: float = Field(gt=0, allow_inf_nan=False)
    chaos_temperature: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    chaos_weight: float = Field(default=0.0, ge=0, le=1, allow_inf_nan=False)
    baseline_name: str
    validation_events: int = Field(ge=1)
    evaluation: Metrics
    validated_missing_patterns: list[list[str]] = Field(default_factory=list)

    @model_validator(mode="after")
    def _require_catboost_model_path(self) -> "ModelRecord":
        if self.kind == "catboost" and not self.model_path:
            raise ValueError("catboost model release requires model_path")
        return self


class ModelRegistry(Contract):
    schema_version: Literal["1.0"] = "1.0"
    models: list[ModelRecord]


def _eligible(registry: ModelRegistry, target: str, now: datetime) -> list[ModelRecord]:
    return [
        m
        for m in registry.models
        if m.target == target and m.approved and m.training_cutoff < now and m.approved_at <= now
    ]


def _latest(candidates: list[ModelRecord]) -> ModelRecord | None:
    return max(candidates, key=lambda m: (m.training_cutoff, m.approved_at)) if candidates else None


def select_model(registry: ModelRegistry, target: str, now: datetime) -> ModelRecord | None:
    return _latest(_eligible(registry, target, now))


def fallback_model(
    registry: ModelRegistry, record: ModelRecord, now: datetime
) -> ModelRecord | None:
    """The baseline evaluated alongside a learned release, for cases only it validated.

    Sharing the release's evaluation report and history keeps the paired evidence and the
    feature rows identical. A baseline release has no further fallback.
    """
    paired = (record.hashes.get(record.report_path), record.hashes.get(record.history_path))
    if record.kind == "baseline" or None in paired:
        return None
    return _latest(
        [
            m
            for m in _eligible(registry, record.target, now)
            if m.kind == "baseline"
            and (m.hashes.get(m.report_path), m.hashes.get(m.history_path)) == paired
        ]
    )


def verified_path(root: Path, relative: str, hashes: dict[str, str]) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError("model file is missing or outside registry directory")
    if hashlib.sha256(path.read_bytes()).hexdigest() != hashes.get(relative):
        raise ValueError("model artifact hash mismatch")
    return path


def metric_contract(summary: dict) -> Metrics:
    return Metrics.model_validate(
        {
            "probability_loss": summary.get("probability_loss", summary.get("normalized_nll")),
            "position_mae": summary["position_mae"],
            "win_brier": summary["win_brier"],
            "podium_brier": summary["podium_brier"],
            "top10_brier": summary.get("top10_brier", summary.get("top_ten_brier")),
        }
    )


def approve_model(
    metadata_path: str | Path,
    report_path: str | Path,
    history_path: str | Path,
    registry_path: str | Path,
    *,
    kind: Literal["baseline", "catboost"] = "baseline",
) -> ModelRecord:
    """Release only evaluated artifacts, preserving report and training provenance."""
    metadata_path, report_path, history_path = map(Path, (metadata_path, report_path, history_path))
    metadata, report = (
        json.loads(metadata_path.read_text(encoding="utf-8")),
        json.loads(report_path.read_text(encoding="utf-8")),
    )
    target = metadata["target"]
    validate_report_format(report)
    if report["target"] != target:
        raise ValueError("report target does not match model")
    if not metadata.get("training_config") or metadata["training_config"] != report.get(
        "training_config"
    ):
        raise ValueError("training recipe does not match the evaluated recipe")
    digest = metadata.get("input_dataset_sha256", "")
    if (
        len(digest) != 64
        or any(c not in "0123456789abcdef" for c in digest)
        or digest != report.get("input_dataset_sha256")
    ):
        raise ValueError("training dataset does not match the evaluated dataset")
    if (
        metadata.get("baseline_name"),
        metadata.get("baseline_temperature"),
        metadata.get("baseline_chaos_temperature"),
        metadata.get("baseline_chaos_weight", 0.0),
    ) != (
        report.get("baseline_name"),
        report.get("baseline_temperature"),
        report.get("baseline_chaos_temperature"),
        report.get("baseline_chaos_weight", 0.0),
    ):
        raise ValueError("baseline selection or calibration differs from evaluation")
    summary = report["periods"]["locked_2025"]["learned" if kind == "catboost" else "baseline"]
    if summary.get("evaluated_events", 0) < 1:
        raise ValueError("approval requires completed locked historical evaluation")
    if kind == "catboost":
        from .evaluation import promotion_decision

        paired = report.get("promotion_paired_2025", {})
        learned, baseline = paired.get("learned", {}), paired.get("baseline", {})
        if (
            not report.get("promotion_passed", False)
            or not learned
            or not baseline
            or not promotion_decision(learned, baseline)
        ):
            raise ValueError("learned model has not passed the baseline promotion gate")
    if metadata.get("calibration_oof_events", 0) < 1:
        raise ValueError("approval requires chronological calibration evidence")
    registry_path = Path(registry_path)
    root = registry_path.parent
    registry = (
        ModelRegistry.model_validate_json(registry_path.read_text(encoding="utf-8"))
        if registry_path.exists()
        else ModelRegistry(models=[])
    )
    version = metadata["version"] + ("-baseline" if kind == "baseline" else "")
    if any(m.version == version for m in registry.models):
        raise ValueError("model version already registered; releases are immutable")
    # Restrict the directory component before performing any file operation.
    from pydantic import TypeAdapter

    TypeAdapter(Identifier).validate_python(version)
    model_path = metadata_path.parent / f"{target}.cbm"
    if kind == "catboost":
        if not model_path.is_file() or (
            hashlib.sha256(model_path.read_bytes()).hexdigest() != metadata["sha256"]
        ):
            raise ValueError("model file differs from training metadata")
    elif model_path.is_file() and (
        hashlib.sha256(model_path.read_bytes()).hexdigest() != metadata.get("sha256")
    ):
        raise ValueError("model file differs from training metadata")
    report_bytes = report_path.read_bytes()
    history_bytes = history_path.read_bytes()
    report_sha = hashlib.sha256(report_bytes).hexdigest()
    history_sha = hashlib.sha256(history_bytes).hexdigest()
    shared_dir = root / "approved" / "_shared"
    shared_specs = (
        ("report_path", f"evaluation-{target}-{report_sha[:12]}.json", report_bytes, report_sha),
        ("history_path", f"history-{history_sha[:12]}.parquet", history_bytes, history_sha),
    )
    resolved_root = root.resolve()
    resolved_shared = shared_dir.resolve()
    for _, filename, _, expected_sha in shared_specs:
        candidate = (shared_dir / filename).resolve()
        if not candidate.is_relative_to(resolved_shared):
            raise ValueError("shared artifact path escapes registry directory")
        if candidate.exists() and hashlib.sha256(candidate.read_bytes()).hexdigest() != expected_sha:
            raise ValueError(f"shared artifact hash mismatch for {filename}")
    release = root / "approved" / version
    release.mkdir(parents=True, exist_ok=False)
    paths: dict[str, str | None] = {"model_path": None}
    hashes: dict[str, str] = {}
    release_files: list[tuple[str, Path, str]] = [("metadata_path", metadata_path, "metadata.json")]
    if kind == "catboost":
        release_files.insert(0, ("model_path", model_path, "model.cbm"))
    for key, source, name in release_files:
        destination = release / name
        shutil.copyfile(source, destination)
        relative = destination.resolve().relative_to(resolved_root).as_posix()
        paths[key] = relative
        hashes[relative] = hashlib.sha256(destination.read_bytes()).hexdigest()
    shared_dir.mkdir(parents=True, exist_ok=True)
    for key, filename, content, expected_sha in shared_specs:
        destination = (shared_dir / filename).resolve()
        if not destination.exists():
            atomic_write(destination, content)
        relative = destination.relative_to(resolved_root).as_posix()
        paths[key] = relative
        hashes[relative] = expected_sha
    record = ModelRecord(
        version=version,
        target=target,
        kind=kind,
        approved=True,
        approved_at=datetime.now(UTC),
        training_cutoff=metadata["training_cutoff"],
        temperature=metadata["temperature"]
        if kind == "catboost"
        else metadata.get("baseline_temperature", 1.0),
        chaos_temperature=metadata.get("chaos_temperature")
        if kind == "catboost"
        else metadata.get("baseline_chaos_temperature"),
        chaos_weight=metadata.get("chaos_weight", 0.0)
        if kind == "catboost"
        else metadata.get("baseline_chaos_weight", 0.0),
        baseline_name=metadata.get("baseline_name", "blend"),
        hashes=hashes,
        metadata_path=str(paths["metadata_path"]),
        model_path=paths["model_path"],
        history_path=str(paths["history_path"]),
        report_path=str(paths["report_path"]),
        validation_events=summary["evaluated_events"],
        evaluation=metric_contract(summary),
        validated_missing_patterns=validated_patterns(report, kind),
    )
    registry.models.append(record)
    atomic_write(registry_path, canonical_json(registry.model_dump(mode="json")))
    return record
