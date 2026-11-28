"""Immutable Parquet session snapshots indexed by a local DuckDB catalog."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


def _connect(archive_dir: Path | str) -> duckdb.DuckDBPyConnection:
    root = Path(archive_dir)
    root.mkdir(parents=True, exist_ok=True)
    connection = duckdb.connect(str(root / "catalog.duckdb"))
    connection.execute("""CREATE TABLE IF NOT EXISTS snapshots (
        snapshot_id VARCHAR PRIMARY KEY, session_id VARCHAR NOT NULL,
        retrieved_at TIMESTAMPTZ NOT NULL, relative_path VARCHAR NOT NULL,
        source VARCHAR NOT NULL, coverage_json VARCHAR NOT NULL
    )""")
    return connection


def _read_snapshot(path: Path) -> tuple[dict, pd.DataFrame, dict[str, pd.DataFrame]]:
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    summary = pd.read_parquet(path / "summary.parquet")
    tables = {
        file.stem: pd.read_parquet(file)
        for file in path.glob("*.parquet")
        if file.stem != "summary"
    }
    return manifest, summary, tables


def latest_snapshot(
    archive_dir: Path | str, session_id: str
) -> tuple[dict, pd.DataFrame, dict[str, pd.DataFrame]] | None:
    root = Path(archive_dir)
    if not (root / "catalog.duckdb").exists():
        return None
    with _connect(root) as conn:
        row = conn.execute(
            "SELECT relative_path FROM snapshots WHERE session_id = ? ORDER BY retrieved_at DESC LIMIT 1",
            [session_id],
        ).fetchone()
    return _read_snapshot(root / row[0]) if row is not None else None


def index_published_snapshot(archive_dir: Path | str, snapshot_id: str) -> None:
    """Idempotently register immutable files after an interrupted catalog write."""
    root = Path(archive_dir)
    if Path(snapshot_id).name != snapshot_id:
        raise ValueError("invalid snapshot directory name")
    directory = root / "snapshots" / snapshot_id
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("snapshot_id") != snapshot_id or not (directory / "summary.parquet").is_file():
        raise ValueError("snapshot is not completely published")
    with _connect(root) as conn:
        conn.execute(
            "INSERT INTO snapshots VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT DO NOTHING",
            [snapshot_id, manifest["session_id"], manifest["retrieved_at"],
             str(directory.relative_to(root)), manifest["source"],
             json.dumps(manifest["coverage"], sort_keys=True)],
        )


def write_snapshot(
    archive_dir: Path | str,
    manifest: dict,
    summary: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
) -> dict:
    root = Path(archive_dir)
    root.mkdir(parents=True, exist_ok=True)
    identity = f"{manifest['session_id']}|{manifest['retrieved_at']}|{manifest['source']}"
    digest = hashlib.sha256(identity.encode()).hexdigest()[:16]
    snapshot_id = f"{manifest['session_id']}_{digest}"
    final = root / "snapshots" / snapshot_id
    result = {**manifest, "snapshot_id": snapshot_id, "schema_version": "1"}
    if final.exists():
        stored = json.loads((final / "manifest.json").read_text(encoding="utf-8"))
        if stored != result:
            raise ValueError("snapshot identity already exists with different metadata")
        index_published_snapshot(root, snapshot_id)
        return stored
    staging = root / "snapshots" / f".{snapshot_id}.staging"
    staging.parent.mkdir(parents=True, exist_ok=True)
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir()
    try:
        summary.to_parquet(staging / "summary.parquet", index=False)
        for name, table in tables.items():
            if not name.isidentifier() or name == "summary":
                raise ValueError(f"invalid table name: {name}")
            table.to_parquet(staging / f"{name}.parquet", index=False)
        (staging / "manifest.json").write_text(
            json.dumps(result, indent=2, sort_keys=True, default=str), encoding="utf-8"
        )
        staging.replace(final)
        index_published_snapshot(root, snapshot_id)
        return result
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def _read_summary_files(entries: list[tuple[Path, str, bool]]) -> pd.DataFrame:
    """Read latest summary Parquet files via DuckDB while preserving pandas dtypes."""
    if not entries:
        return pd.DataFrame()
    if len(entries) == 1:
        summary_path, snapshot_id, session_complete = entries[0]
        return pd.read_parquet(summary_path).assign(
            source_snapshot_id=snapshot_id,
            session_complete=session_complete,
        )
    paths = [summary_path.resolve().as_posix() for summary_path, _, _ in entries]
    metadata = pd.DataFrame(
        [
            (path, order, snapshot_id, session_complete)
            for order, (path, (_, snapshot_id, session_complete)) in enumerate(
                zip(paths, entries, strict=True)
            )
        ],
        columns=pd.Index(["_file", "_order", "source_snapshot_id", "session_complete"]),
    )
    with duckdb.connect(":memory:") as conn:
        conn.execute("SET TimeZone = 'UTC'")
        conn.register("_snap_meta", metadata)
        result = (
            conn.execute(
                """SELECT p.* EXCLUDE (__archive_file__, file_row_number),
                          m.source_snapshot_id,
                          m.session_complete
                   FROM read_parquet(
                       ?, union_by_name=true, filename='__archive_file__', file_row_number=true
                   ) AS p
                   JOIN _snap_meta AS m ON p.__archive_file__ = m._file
                   ORDER BY m._order, p.file_row_number""",
                [paths],
            )
            .to_arrow_table()
            .to_pandas()
        )
    for col in result.columns:
        dtype = result[col].dtype
        if isinstance(dtype, pd.DatetimeTZDtype):
            if dtype.unit != "ns":
                result[col] = result[col].dt.as_unit("ns")
        elif isinstance(dtype, np.dtype) and dtype.kind == "M" and dtype != np.dtype("datetime64[ns]"):
            result[col] = result[col].dt.as_unit("ns")
    result["session_complete"] = result["session_complete"].astype(bool)
    # DuckDB infers INTEGER for Parquet columns backed solely by Arrow null type
    # (pandas all-None object columns); restore object dtype when all sources store null.
    null_candidates = [
        col
        for col in result.columns
        if col not in {"source_snapshot_id", "session_complete"}
        and bool(result[col].isna().all())
        and result[col].dtype in (np.dtype("float64"), np.dtype("int32"))
    ]
    if null_candidates:
        schemas = [pq.read_schema(summary_path) for summary_path, _, _ in entries]
        for col in null_candidates:
            field_types = [schema.field(col).type for schema in schemas if col in schema.names]
            if field_types and all(pa.types.is_null(field_type) for field_type in field_types):
                result[col] = pd.Series([None] * len(result), index=result.index, dtype="object")
    return result


def load_summaries(archive_dir: Path | str, *, use_catalog: bool = True) -> pd.DataFrame:
    """Load the latest immutable snapshot per session, with timestamps intact."""
    root = Path(archive_dir)
    entries: list[tuple[Path, str, bool]] = []
    if use_catalog:
        if not (root / "catalog.duckdb").exists():
            return pd.DataFrame()
        with _connect(root) as conn:
            rows = conn.execute(
                """SELECT snapshot_id, relative_path, coverage_json FROM (
                    SELECT session_id, snapshot_id, relative_path, coverage_json,
                           ROW_NUMBER() OVER (
                               PARTITION BY session_id ORDER BY retrieved_at DESC, snapshot_id DESC
                           ) AS rn
                    FROM snapshots
                ) WHERE rn = 1 ORDER BY session_id"""
            ).fetchall()
        for snapshot_id, relative_path, coverage_json in rows:
            coverage = json.loads(coverage_json) if coverage_json else {}
            rel = Path(str(relative_path).replace("\\", "/"))
            entries.append(
                (
                    root / rel / "summary.parquet",
                    str(snapshot_id),
                    bool(coverage.get("session_complete", False)),
                )
            )
    else:
        latest: dict[str, tuple[pd.Timestamp, Path, str, bool]] = {}
        for file in (root / "snapshots").glob("*/manifest.json"):
            if file.parent.name.startswith("."):
                continue
            manifest = json.loads(file.read_text(encoding="utf-8"))
            if manifest.get("snapshot_id") != file.parent.name:
                continue
            key = str(manifest["session_id"])
            stamp = pd.Timestamp(manifest["retrieved_at"])
            if not isinstance(stamp, pd.Timestamp):
                continue
            previous = latest.get(key)
            if previous is None or (stamp, file.parent.name) > (previous[0], previous[1].name):
                latest[key] = (
                    stamp,
                    file.parent,
                    str(manifest["snapshot_id"]),
                    bool(manifest.get("coverage", {}).get("session_complete", False)),
                )
        entries = [
            (latest[key][1] / "summary.parquet", latest[key][2], latest[key][3])
            for key in sorted(latest)
        ]
    return _read_summary_files(entries)


def load_event_snapshots(
    archive_dir: Path | str, event_id: str, *, use_catalog: bool = True,
    completed_only: bool = False,
) -> list[tuple[dict, pd.DataFrame, dict[str, pd.DataFrame]]]:
    """Return latest snapshots, optionally selecting only finalized session versions.

    Completion is filtered before selecting a version, so a later partial fetch
    cannot hide finalized observations. Filesystem mode is safe during catalog writes.
    """
    root = Path(archive_dir)
    if not use_catalog:
        latest: dict[str, tuple[pd.Timestamp, Path]] = {}
        for manifest_file in (root / "snapshots").glob(f"{event_id}-*/manifest.json"):
            path = manifest_file.parent
            if path.name.startswith("."):
                continue
            manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
            session_id = str(manifest.get("session_id", ""))
            if (
                not session_id.startswith(f"{event_id}-")
                or manifest.get("snapshot_id") != path.name
            ):
                continue
            if completed_only and manifest.get("coverage", {}).get("session_complete") is not True:
                continue
            retrieved = pd.Timestamp(manifest["retrieved_at"])
            if not isinstance(retrieved, pd.Timestamp):
                continue
            previous = latest.get(session_id)
            if previous is None or (retrieved, path.name) > (previous[0], previous[1].name):
                latest[session_id] = (retrieved, path)
        return [
            _read_snapshot(path)
            for _, path in (latest[session_id] for session_id in sorted(latest))
        ]
    if not (root / "catalog.duckdb").exists():
        return []
    if completed_only:
        with _connect(root) as conn:
            versions = conn.execute(
                "SELECT session_id, relative_path, coverage_json FROM snapshots "
                "WHERE session_id LIKE ? "
                "ORDER BY session_id, retrieved_at DESC, snapshot_id DESC",
                [f"{event_id}-%"],
            ).fetchall()
        finalized: dict[str, Path] = {}
        for session_id, relative_path, coverage in versions:
            if (
                session_id not in finalized
                and json.loads(coverage).get("session_complete") is True
            ):
                finalized[session_id] = root / relative_path
        return [_read_snapshot(path) for path in finalized.values()]
    with _connect(root) as conn:
        rows = conn.execute(
            """SELECT relative_path FROM (
                SELECT session_id, relative_path,
                       ROW_NUMBER() OVER (
                           PARTITION BY session_id ORDER BY retrieved_at DESC, snapshot_id DESC
                       ) AS rn
                FROM snapshots
                WHERE session_id LIKE ?
            ) WHERE rn = 1 ORDER BY session_id""",
            [f"{event_id}-%"],
        ).fetchall()
    return [_read_snapshot(root / row[0]) for row in rows]
