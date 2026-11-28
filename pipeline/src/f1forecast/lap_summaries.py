"""Observable tyre context, peak pace, and clean stint statistics from source tables."""

from __future__ import annotations

import math
from typing import cast

import numpy as np
import pandas as pd

LAP_SUMMARY_SEMANTICS = "source-stints-clean-pace-v2"
COMPOUNDS = ("soft", "medium", "hard", "intermediate", "wet")
COMPOUND_FEATURES = tuple(f"compound_{name}_fraction" for name in COMPOUNDS)
LAP_SUMMARY_FIELDS = ("best_pace_s", "long_run_pace_s", "consistency_s", *COMPOUND_FEATURES)
QUALIFYING_SUMMARY_FIELDS = ("qualifying_phase", "qualifying_best_gap_s")
# Within a single stint, laps more than 7% slower than the stint's quickest lap
# are cooldown/traffic laps that inflate within-stint variance and long-run medians.
STINT_COOLDOWN_RATIO = 1.07


def _series(frame: pd.DataFrame, name: str) -> pd.Series:
    column = frame[name]
    if not isinstance(column, pd.Series):
        raise TypeError(f"duplicate lap column: {name}")
    return column


def summarize_laps(laps: pd.DataFrame) -> dict[str, float]:
    """Summarize one driver's normalized laps without inventing stint boundaries.

    ``best_pace_s`` is the fastest usable lap time in the session. Long-run pace
    pools laps from consecutive clean usable runs of at least three inside a source
    stint (dropping within-stint cooldown/traffic laps slower than 107% of that
    stint's fastest usable lap). Consistency is the pooled within-stint sample
    standard deviation over clean stint laps. Unknown stint IDs on usable laps
    leave both stint metrics missing. Compound fractions describe relative compound
    labels across all usable laps, not absolute tyre specifications across weekends.
    """
    result = {name: float("nan") for name in LAP_SUMMARY_FIELDS}
    if laps.empty or not {"usable", "lap_seconds"}.issubset(laps.columns):
        return result
    usable = laps.loc[_series(laps, "usable").eq(True)].copy()
    if usable.empty:
        return result
    seconds = cast(pd.Series, pd.to_numeric(_series(usable, "lap_seconds"), errors="coerce"))
    if not np.isfinite(seconds.to_numpy(dtype="float64")).all():
        return result
    usable["lap_seconds"] = seconds
    result["best_pace_s"] = float(seconds.min())
    if "Compound" in usable:
        compounds = _series(usable, "Compound").astype("string").str.strip().str.lower()
        if bool(compounds.isin(COMPOUNDS).all()):
            for compound, feature in zip(COMPOUNDS, COMPOUND_FEATURES, strict=True):
                result[feature] = float(compounds.eq(compound).mean())
    if not {"Stint", "LapNumber"}.issubset(usable.columns):
        return result
    stints = cast(pd.Series, pd.to_numeric(_series(usable, "Stint"), errors="coerce"))
    numbers = cast(pd.Series, pd.to_numeric(_series(usable, "LapNumber"), errors="coerce"))
    for values in (stints, numbers):
        if not bool((values.notna() & values.gt(0) & values.mod(1).eq(0)).all()):
            return result
    if bool(numbers.duplicated().any()):
        return result
    usable["Stint"], usable["LapNumber"] = stints, numbers
    squared_deviations, degrees_of_freedom = 0.0, 0
    long_run_laps: list[float] = []
    for _, stint in usable.groupby("Stint", sort=False):
        stint = cast(pd.DataFrame, stint).sort_values("LapNumber")
        stint_min = float(_series(stint, "lap_seconds").min())
        clean = stint.loc[_series(stint, "lap_seconds").le(stint_min * STINT_COOLDOWN_RATIO)]
        times = _series(clean, "lap_seconds")
        if len(times) >= 2:
            squared_deviations += float(((times - times.mean()) ** 2).sum())
            degrees_of_freedom += len(times) - 1
        runs = _series(clean, "LapNumber").diff().ne(1).cumsum()
        for _, run in clean.groupby(runs, sort=False):
            run = cast(pd.DataFrame, run)
            if len(run) >= 3:
                long_run_laps.extend(_series(run, "lap_seconds").astype(float).tolist())
    if degrees_of_freedom:
        result["consistency_s"] = math.sqrt(squared_deviations / degrees_of_freedom)
    if long_run_laps:
        result["long_run_pace_s"] = float(np.median(long_run_laps))
    return result


def _qualifying_time_seconds(series: pd.Series) -> pd.Series:
    if series.isna().all() or pd.api.types.is_datetime64_any_dtype(series):
        return pd.Series(float("nan"), index=series.index, dtype="float64")
    if pd.api.types.is_timedelta64_dtype(series):
        return cast(pd.Series, series.dt.total_seconds()).astype("float64")
    return cast(pd.Series, pd.to_timedelta(series, errors="coerce").dt.total_seconds()).astype(
        "float64"
    )


def summarize_qualifying_results(results: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Extract monotonic qualifying phase (1-3) and gap to overall session best."""
    if results.empty or "Abbreviation" not in results:
        return {}
    phase_seconds = [
        (phase_idx, _qualifying_time_seconds(_series(results, col)).to_numpy(dtype=float))
        for phase_idx, col in ((1, "Q1"), (2, "Q2"), (3, "Q3"))
        if col in results
    ]
    best_by_driver: dict[str, float] = {}
    phase_by_driver: dict[str, float] = {}
    for pos, code_val in enumerate(_series(results, "Abbreviation")):
        if code_val is None or bool(pd.isna(code_val)):
            continue
        code = str(code_val)
        times: list[float] = []
        phase = 0
        for phase_idx, col_seconds in phase_seconds:
            seconds = float(col_seconds[pos])
            if math.isfinite(seconds) and seconds > 0.0:
                times.append(seconds)
                phase = phase_idx
        if times:
            best_by_driver[code] = min(times)
        if phase > 0:
            phase_by_driver[code] = float(phase)
    overall_best = min(best_by_driver.values()) if best_by_driver else float("nan")
    output: dict[str, dict[str, float]] = {}
    for code in set(best_by_driver) | set(phase_by_driver):
        best_time = best_by_driver.get(code)
        output[code] = {
            "qualifying_phase": phase_by_driver.get(code, float("nan")),
            "qualifying_best_gap_s": (
                best_time - overall_best
                if best_time is not None and math.isfinite(overall_best)
                else float("nan")
            ),
        }
    return output
