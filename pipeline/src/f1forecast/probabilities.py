"""Plackett-Luce and 2-temperature mixture PL probabilities from one fixed-seed order draw."""

from __future__ import annotations

from dataclasses import dataclass
from math import exp, lgamma, log
from typing import Any, cast

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar


@dataclass(frozen=True)
class CalibrationParams:
    """Calibrated Plackett-Luce parameters; chaos_weight == 0 reduces to standard PL(T)."""

    temperature: float
    chaos_temperature: float | None = None
    chaos_weight: float = 0.0


@dataclass(frozen=True)
class OrderSamples:
    driver_ids: tuple[str, ...]
    scores: np.ndarray
    position_probabilities: np.ndarray
    expected_positions: np.ndarray
    win_probabilities: np.ndarray
    podium_probabilities: np.ndarray
    top_ten_probabilities: np.ndarray
    orders: np.ndarray
    seed: int
    temperature: float
    chaos_temperature: float | None = None
    chaos_weight: float = 0.0


def _gumbel_orders(
    logits: np.ndarray, temperature: float, rng: np.random.Generator, count: int
) -> np.ndarray:
    utility = logits / temperature
    utility -= utility.max()
    gumbels = rng.gumbel(size=(count, len(logits)))
    return np.argsort(-(utility + gumbels), axis=1)


def sample_orders(
    driver_ids: list[str] | tuple[str, ...],
    scores: list[float] | np.ndarray,
    *,
    temperature: float = 1.0,
    chaos_temperature: float | None = None,
    chaos_weight: float = 0.0,
    seed: int = 42,
    n_samples: int = 20_000,
) -> OrderSamples:
    """Sample complete PL (or 2-temperature mixture PL) orders via Gumbel random utilities.

    All position, win, podium, and top-ten marginals come from the exact same
    ``n_samples`` sampled complete orders. When ``chaos_weight == 0``, this is
    bit-identical to single-temperature Plackett-Luce sampling.
    """
    ids = tuple(str(value) for value in driver_ids)
    logits = np.asarray(scores, dtype=float)
    if not ids or len(ids) != len(set(ids)) or len(ids) != len(logits):
        raise ValueError("driver IDs and scores must be nonempty, unique, and aligned")
    if not np.isfinite(logits).all() or not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("scores must be finite and temperature positive")
    if not np.isfinite(chaos_weight) or not 0.0 <= chaos_weight <= 1.0:
        raise ValueError("chaos_weight must be between 0 and 1")
    if chaos_weight > 0.0 and (
        chaos_temperature is None
        or not np.isfinite(chaos_temperature)
        or chaos_temperature <= 0
    ):
        raise ValueError("chaos_temperature must be finite and positive when chaos_weight > 0")
    if n_samples <= 0:
        raise ValueError("n_samples must be positive")
    rng = np.random.default_rng(seed)
    if chaos_weight == 0.0:
        orders = _gumbel_orders(logits, float(temperature), rng, n_samples)
    else:
        assert chaos_temperature is not None
        n_chaos = int(rng.binomial(n_samples, float(chaos_weight)))
        n_clean = n_samples - n_chaos
        parts: list[np.ndarray] = []
        if n_clean > 0:
            parts.append(_gumbel_orders(logits, float(temperature), rng, n_clean))
        if n_chaos > 0:
            parts.append(_gumbel_orders(logits, float(chaos_temperature), rng, n_chaos))
        orders = parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)
    positions = np.empty_like(orders)
    positions[np.arange(n_samples)[:, None], orders] = np.arange(1, len(ids) + 1)
    counts = np.stack(
        [np.bincount(positions[:, index], minlength=len(ids) + 1)[1:] for index in range(len(ids))]
    )
    probabilities = counts / n_samples
    return OrderSamples(
        driver_ids=ids,
        scores=logits.copy(),
        position_probabilities=probabilities,
        expected_positions=probabilities @ np.arange(1, len(ids) + 1),
        win_probabilities=probabilities[:, 0],
        podium_probabilities=probabilities[:, : min(3, len(ids))].sum(axis=1),
        top_ten_probabilities=probabilities[:, : min(10, len(ids))].sum(axis=1),
        orders=orders,
        seed=seed,
        temperature=float(temperature),
        chaos_temperature=float(chaos_temperature) if chaos_temperature is not None else None,
        chaos_weight=float(chaos_weight),
    )


def _pl_log_likelihood_ordered(ordered_scores: np.ndarray, temperature: float) -> float:
    scaled = ordered_scores / temperature
    suffix_logsumexp = np.logaddexp.accumulate(scaled[::-1])[::-1]
    return -float(np.sum(suffix_logsumexp[:-1] - scaled[:-1]))


def normalized_order_nll(
    scores: list[float] | np.ndarray,
    positions: list[int] | np.ndarray,
    temperature: float,
    *,
    chaos_temperature: float | None = None,
    chaos_weight: float = 0.0,
) -> float:
    """Exact full-order PL (or 2-temp mixture PL) NLL divided by uniform-order loss log(n!)."""
    values = np.asarray(scores, dtype=float)
    places = np.asarray(positions, dtype=float)
    n = len(values)
    if n < 2 or len(places) != n or not np.isfinite(values).all() or not np.isfinite(places).all():
        raise ValueError("complete scores and positions required")
    if set(places) != set(range(1, n + 1)):
        raise ValueError("positions must form a complete order")
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be positive")
    if not np.isfinite(chaos_weight) or not 0.0 <= chaos_weight <= 1.0:
        raise ValueError("chaos_weight must be between 0 and 1")
    if chaos_weight > 0.0 and (
        chaos_temperature is None
        or not np.isfinite(chaos_temperature)
        or chaos_temperature <= 0
    ):
        raise ValueError("chaos_temperature must be finite and positive when chaos_weight > 0")
    ordered = values[np.argsort(places)]
    ll_clean = _pl_log_likelihood_ordered(ordered, float(temperature))
    if chaos_weight == 0.0:
        log_likelihood = ll_clean
    elif chaos_weight == 1.0:
        assert chaos_temperature is not None
        log_likelihood = _pl_log_likelihood_ordered(ordered, float(chaos_temperature))
    else:
        assert chaos_temperature is not None
        ll_chaos = _pl_log_likelihood_ordered(ordered, float(chaos_temperature))
        log_likelihood = float(
            np.logaddexp(log(1.0 - chaos_weight) + ll_clean, log(chaos_weight) + ll_chaos)
        )
    return float(-log_likelihood / lgamma(n + 1))


def _validated_oof_groups(
    oof_predictions: pd.DataFrame, *, training_cutoff: str | pd.Timestamp
) -> list[tuple[np.ndarray, np.ndarray]]:
    required = {
        "event_id",
        "event_end",
        "score",
        "position",
        "prediction_provenance",
        "feature_provenance",
    }
    if missing := required - set(oof_predictions.columns):
        raise ValueError(f"OOF predictions missing {sorted(missing)}")
    if oof_predictions.empty:
        raise ValueError("OOF predictions required")
    if (
        not np.asarray(
            oof_predictions["prediction_provenance"].eq("chronological_oof"), dtype=bool
        ).all()
        or not np.asarray(
            oof_predictions["feature_provenance"].isin(("prospective", "reconstructed")), dtype=bool
        ).all()
    ):
        raise ValueError("calibration provenance must be chronological OOF with known features")
    cutoff = pd.Timestamp(training_cutoff)
    if cutoff.tzinfo is None:
        raise ValueError("training cutoff must be timezone aware")
    ends = pd.to_datetime(oof_predictions["event_end"], utc=True, errors="coerce")
    if ends.isna().any() or ends.ge(cutoff).any():
        raise ValueError("calibration events must finish before training cutoff")
    groups: list[tuple[np.ndarray, np.ndarray]] = []
    for _, group in oof_predictions.groupby("event_id"):
        scores = group["score"].to_numpy(dtype=float)
        positions = group["position"].to_numpy(dtype=float)
        if len(scores) >= 2 and set(positions) == set(range(1, len(scores) + 1)):
            groups.append((scores, positions))
    if not groups:
        raise ValueError("no complete OOF events for temperature calibration")
    return groups


def fit_temperature(
    oof_predictions: pd.DataFrame,
    *,
    training_cutoff: str | pd.Timestamp,
    bounds: tuple[float, float] = (0.25, 4.0),
) -> float:
    """Fit bounded single temperature only on complete earlier out-of-fold events."""
    groups = _validated_oof_groups(oof_predictions, training_cutoff=training_cutoff)
    result = minimize_scalar(
        lambda value: float(
            np.mean([normalized_order_nll(scores, places, value) for scores, places in groups])
        ),
        bounds=bounds,
        method="bounded",
        options={"xatol": 1e-4},
    )
    if not result.success:
        raise RuntimeError("temperature fitting failed")
    return float(result.x)


def fit_calibration(
    oof_predictions: pd.DataFrame,
    *,
    training_cutoff: str | pd.Timestamp,
    bounds: tuple[float, float] = (0.05, 6.0),
    min_mixture_events: int = 8,
    max_chaos_weight: float = 0.85,
) -> CalibrationParams:
    """Fit 2-temperature mixture PL on earlier chronological OOF events.

    Falls back to a single temperature when fewer than ``min_mixture_events``
    complete OOF events are available or when adding the second regime does not
    strictly improve OOF full-order NLL.
    """
    groups = _validated_oof_groups(oof_predictions, training_cutoff=training_cutoff)
    ordered_groups = [
        (scores[np.argsort(places)], lgamma(len(scores) + 1)) for scores, places in groups
    ]

    def mean_single_nll(temp: float) -> float:
        return float(
            np.mean(
                [
                    -_pl_log_likelihood_ordered(ordered, temp) / log_fact
                    for ordered, log_fact in ordered_groups
                ]
            )
        )

    single = cast(
        Any,
        minimize_scalar(
            mean_single_nll, bounds=bounds, method="bounded", options={"xatol": 1e-4}
        ),
    )
    if not single.success:
        raise RuntimeError("temperature fitting failed")
    t_single = float(single.x)
    single_loss = float(single.fun)
    if len(ordered_groups) < min_mixture_events or max_chaos_weight <= 0.0:
        return CalibrationParams(temperature=t_single)

    def mean_mixture_nll(params: np.ndarray) -> float:
        t_clean = exp(float(params[0]))
        t_chaos = t_clean * exp(float(params[1]))
        weight = float(params[2])
        if weight <= 0.0:
            return mean_single_nll(t_clean)
        log_w0 = log(1.0 - weight)
        log_w1 = log(weight)
        total = 0.0
        for ordered, log_fact in ordered_groups:
            ll_clean = _pl_log_likelihood_ordered(ordered, t_clean)
            ll_chaos = _pl_log_likelihood_ordered(ordered, t_chaos)
            total += -float(np.logaddexp(log_w0 + ll_clean, log_w1 + ll_chaos)) / log_fact
        return total / len(ordered_groups)

    low_log_t = log(max(bounds[0], 0.02))
    high_log_t = log(bounds[1])
    x0 = np.array(
        [
            float(np.clip(log(max(bounds[0], t_single * 0.5)), low_log_t, high_log_t)),
            log(3.5),
            min(0.35, max_chaos_weight),
        ],
        dtype=float,
    )
    mixture = minimize(
        mean_mixture_nll,
        x0=x0,
        bounds=[(low_log_t, high_log_t), (0.15, 3.0), (0.0, max_chaos_weight)],
        method="Powell",
        options={"xtol": 1e-3, "ftol": 1e-5},
    )
    if not mixture.success or float(mixture.fun) >= single_loss - 1e-5 or float(mixture.x[2]) < 1e-3:
        return CalibrationParams(temperature=t_single)
    t_clean = exp(float(mixture.x[0]))
    t_chaos = t_clean * exp(float(mixture.x[1]))
    weight = float(mixture.x[2])
    return CalibrationParams(
        temperature=t_clean,
        chaos_temperature=t_chaos,
        chaos_weight=weight,
    )
