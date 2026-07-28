"""Numerically explicit metrics used by the Stage-2 sanity experiments."""

from __future__ import annotations

import numpy as np


def squared_error_energy(estimate: np.ndarray, truth: np.ndarray) -> tuple[float, float]:
    """Return ``(||estimate-truth||^2, ||truth||^2)`` as finite scalars."""
    estimate_array = np.asarray(estimate)
    truth_array = np.asarray(truth)
    if estimate_array.shape != truth_array.shape:
        raise ValueError("estimate and truth must have identical shapes")
    if not np.all(np.isfinite(estimate_array)) or not np.all(np.isfinite(truth_array)):
        raise ValueError("estimate and truth must contain only finite values")
    error_energy = float(np.vdot(estimate_array - truth_array, estimate_array - truth_array).real)
    truth_energy = float(np.vdot(truth_array, truth_array).real)
    return error_energy, truth_energy


def nmse_linear(estimate: np.ndarray, truth: np.ndarray) -> float:
    """Return linear NMSE, rejecting the undefined zero-truth case."""
    error_energy, truth_energy = squared_error_energy(estimate, truth)
    if truth_energy == 0.0:
        raise ValueError("NMSE is undefined for an all-zero truth")
    return error_energy / truth_energy


def linear_to_db(value: float, floor: float = 1.0e-300) -> float:
    """Convert a non-negative linear power ratio to decibels."""
    value = float(value)
    floor = float(floor)
    if not np.isfinite(value) or value < 0.0:
        raise ValueError("value must be finite and non-negative")
    if not np.isfinite(floor) or floor <= 0.0:
        raise ValueError("floor must be finite and positive")
    return 10.0 * float(np.log10(max(value, floor)))


def nmse_db(estimate: np.ndarray, truth: np.ndarray) -> float:
    """Return per-frame NMSE in dB.

    Aggregate experiments must retain the linear numerator and denominator as
    well.  Averaging this dB value is not equivalent to global linear NMSE.
    """
    return linear_to_db(nmse_linear(estimate, truth))


def match_delays_one_to_one(
    estimated_delays: np.ndarray,
    true_delays: np.ndarray,
    tolerance_samples: float,
) -> dict:
    """One-to-one minimum-distance matching of physical delays (samples).

    Implements the frozen Stage-3 support metric (03 §20.2): estimated and
    true delays are paired by a one-to-one minimum-total-distance assignment
    (so one estimated atom can never claim two true paths), then pairs whose
    distance exceeds ``tolerance_samples`` are discarded.  Hard off-grid
    tolerance is ``1/(2q)`` samples; ``1/q`` is the looser diagnostic.
    """
    from scipy.optimize import linear_sum_assignment

    estimated = np.atleast_1d(np.asarray(estimated_delays, dtype=float))
    truth = np.atleast_1d(np.asarray(true_delays, dtype=float))
    tolerance = float(tolerance_samples)
    if truth.size == 0:
        raise ValueError("true_delays must not be empty")
    if tolerance <= 0.0 or not np.isfinite(tolerance):
        raise ValueError("tolerance_samples must be finite and positive")

    if estimated.size == 0:
        return {
            "matched": 0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "matched_distances": np.empty(0, dtype=float),
        }

    cost = np.abs(estimated.reshape(-1, 1) - truth.reshape(1, -1))
    row_indices, column_indices = linear_sum_assignment(cost)
    distances = cost[row_indices, column_indices]
    matched_mask = distances <= tolerance
    matched = int(np.sum(matched_mask))
    precision = matched / estimated.size
    recall = matched / truth.size
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0.0
        else 0.0
    )
    return {
        "matched": matched,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "matched_distances": distances[matched_mask].copy(),
    }


def fractional_grid_audit(
    true_delays: np.ndarray,
    oversampling: int,
) -> dict:
    """Audit continuous delays against the fine grid (Stage-3 requirement).

    Returns the ``mod q`` class of every delay's nearest fine-grid index
    (round-half-down, consistent with the nearest-grid oracle) and the signed
    fractional residual ``tau*q - g`` in ``[-0.5, 0.5]`` fine cells.  The
    caller decides how to test uniformity; this function only measures.
    """
    oversampling = int(oversampling)
    if oversampling < 1:
        raise ValueError("oversampling must be positive")
    delays = np.asarray(true_delays, dtype=float)
    if delays.ndim != 1 or delays.size == 0:
        raise ValueError("true_delays must be a non-empty one-dimensional array")
    if not np.all(np.isfinite(delays)) or np.any(delays < 0.0):
        raise ValueError("true_delays must be finite and non-negative")

    scaled = delays * oversampling
    nearest = np.ceil(scaled - 0.5).astype(int)
    residuals = scaled - nearest
    classes = np.mod(nearest, oversampling)
    counts = np.bincount(classes, minlength=oversampling).astype(int)
    return {
        "mod_q_counts": counts,
        "fractional_residuals": residuals,
        "nearest_fine_indices": nearest,
    }


def support_recall(
    estimated_support: np.ndarray,
    true_support: np.ndarray,
    tolerance: int = 0,
) -> float:
    """Return true-support recall with an optional integer-grid tolerance."""
    estimated = np.unique(np.asarray(estimated_support, dtype=int))
    truth = np.unique(np.asarray(true_support, dtype=int))
    tolerance = int(tolerance)
    if tolerance < 0:
        raise ValueError("tolerance must be non-negative")
    if truth.size == 0:
        raise ValueError("true_support must not be empty")
    if estimated.size == 0:
        return 0.0
    recovered = [np.any(np.abs(estimated - index) <= tolerance) for index in truth]
    return float(np.mean(recovered))
