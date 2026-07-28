"""RG-LG-SOMP router: local+scout candidates, monitor gate, one directed
expansion, periodic/full reset, and the final all-pilot refit (03 §8.5).

Frozen information boundaries:

* candidate support estimation uses FIT pilot rows only;
* the monitor residual uses MONITOR rows never seen by the fit;
* the returned physical CIR always comes from an ALL-pilot refit on the final
  support;
* ``A_all`` is normalized once and ``A_fit``/``A_mon`` are row slices of it -
  the shared ``column_scales`` restore physical gains.

The scout score is defined (and recorded before any calibration) as::

    score = max_{g in scout, outside local} ||A_fit[:, g]^H R_fit||_2
            / max_{k in selected support}   ||A_fit[:, k]^H Y_fit||_2

i.e. the strongest out-of-local scout correlation on the fit residual,
relative to the strongest selected-atom correlation on the raw fit
observation.  Under a healthy local fit at working SNR the ratio sits near
the noise floor; a comparably strong new path pushes it toward its relative
amplitude.  ``tau_scout`` is selected only by the calibration script from the
pre-registered grid.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from rglg.estimators.greedy import (
    GreedyResult,
    PrecomputedDictionary,
    somp,
    somp_precomputed,
)
from rglg.estimators.ls import least_squares, scatter_to_full
from rglg.estimators.reduced_dictionary import local_neighborhood
from rglg.signal.dictionary import restore_physical_coefficients
from rglg.signal.monitor import normalized_monitor_residual


def scout_grid(grid_size: int, stride: int, offset: int = 0) -> np.ndarray:
    """Return the frozen coarse global scout columns (03 §8.3)."""
    grid_size = int(grid_size)
    stride = int(stride)
    offset = int(offset)
    if grid_size < 1 or stride < 1:
        raise ValueError("grid_size and stride must be positive")
    if not (0 <= offset < grid_size):
        raise ValueError("offset must lie inside the grid")
    return np.arange(offset, grid_size, stride, dtype=int)


def local_boundary_atoms(local_columns: np.ndarray, grid_size: int) -> np.ndarray:
    """Edges of the connected runs of the local set, excluding grid clips.

    A selected atom sitting on such an edge suggests the true path drifted to
    the border of the searchable window (02 §2.4 trigger).  Edges created by
    clipping at ``0`` or ``grid_size-1`` cannot indicate outward drift and are
    excluded.
    """
    local = np.unique(np.asarray(local_columns, dtype=int))
    if local.ndim != 1 or local.size == 0:
        raise ValueError("local_columns must be a non-empty one-dimensional array")
    gap = np.diff(local) > 1
    starts = local[np.concatenate(([True], gap))]
    ends = local[np.concatenate((gap, [True]))]
    return np.unique(np.concatenate(
        (starts[starts > 0], ends[ends < grid_size - 1])
    )).astype(int)


@dataclass
class RouterConfig:
    """Frozen Stage-3 router parameters (mvp.yaml `proposed` + `somp`)."""

    radius: int
    expanded_radius: int
    scout_stride: int
    scout_offset: int
    force_full_period: int
    tau_monitor: float
    tau_scout: float
    somp_controls: dict[str, Any]
    max_expansions: int = 1
    monitor_epsilon: float = 0.0
    # v8 escalation-semantics switches (protocol_v8_escalation.md).  The
    # defaults reproduce the frozen v6 behaviour bit-for-bit (unit-tested).
    boundary_escalates: bool = True
    state_noise_multiplier: float | None = None

    def __post_init__(self) -> None:
        if self.max_expansions != 1:
            raise ValueError("the frozen protocol allows exactly one expansion")
        for name in ("radius", "expanded_radius", "scout_stride",
                     "force_full_period"):
            if int(getattr(self, name)) < 1:
                raise ValueError(f"{name} must be positive")
        for name in ("tau_monitor", "tau_scout"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(
                    f"{name} must be a positive calibrated number; the "
                    "calibration script is the only writer (03 §11)"
                )
        if self.state_noise_multiplier is not None:
            value = float(self.state_noise_multiplier)
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(
                    "state_noise_multiplier must be a positive calibrated "
                    "number; the v8 calibration script is the only writer"
                )


@dataclass
class RouterState:
    """Per-track state (03 §8.1); reset between splits."""

    support_prev: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=int)
    )
    frames_since_full: int = 0
    last_mode: str = "none"
    last_monitor_residual: float = float("nan")
    last_condition_number: float = float("nan")
    valid_state: bool = False


def _fit_correlations(
    A_fit: np.ndarray, matrix_or_residual: np.ndarray, columns: np.ndarray
) -> np.ndarray:
    """Row-norm MMV correlations ``||A[:,g]^H X||_2`` for the given columns."""
    sub = A_fit[:, columns]
    return np.linalg.norm(sub.conj().T @ matrix_or_residual, axis=1)


def rg_lg_somp(
    Y_fit: np.ndarray,
    Y_mon: np.ndarray,
    Y_all: np.ndarray,
    A_fit: np.ndarray,
    A_mon: np.ndarray,
    A_all: np.ndarray,
    column_scales: np.ndarray,
    state: RouterState,
    config: RouterConfig,
    noise_variance: float,
    precomputed_fit: PrecomputedDictionary | None = None,
) -> tuple[np.ndarray, RouterState, dict[str, Any]]:
    """One frame of RG-LG-SOMP.  Returns ``(h_physical, new_state, audit)``.

    ``precomputed_fit`` is the fit-row Gram cache (the H2 "fit-Gram" route).
    All SOMP variants share the same core; the cache changes wall-clock only
    (precomputed==reference is pinned by unit tests).
    """
    grid_size = A_fit.shape[1]
    controls = {**config.somp_controls, "noise_variance": float(noise_variance)}

    def run_somp(Y, candidate):
        if precomputed_fit is not None:
            return somp_precomputed(
                Y, precomputed_fit, candidate=candidate, **controls
            )
        return somp(Y, A_fit, candidate=candidate, **controls)
    scout = scout_grid(grid_size, config.scout_stride, config.scout_offset)

    # H2's frozen reading of R_force: one full search every R_force frames,
    # so at most R_force-1 consecutive non-full frames (route.md §6).
    force_full = (
        not state.valid_state
        or state.frames_since_full >= config.force_full_period - 1
        or state.support_prev.size == 0
    )

    monitor_residual = float("nan")
    scout_score = float("nan")
    boundary_hit = False
    scout_hit = False
    expanded = False
    mode = "full"

    def monitor_of(result: GreedyResult) -> float:
        prediction = A_mon[:, result.support] @ result.coefficient
        return normalized_monitor_residual(
            Y_mon, prediction, noise_variance, config.monitor_epsilon
        )

    if force_full:
        fit = run_somp(Y_fit, np.arange(grid_size))
        monitor_residual = monitor_of(fit)
    else:
        local = local_neighborhood(state.support_prev, config.radius, grid_size)
        candidate = np.union1d(local, scout)
        fit = run_somp(Y_fit, candidate)
        mode = "local"

        monitor_residual = monitor_of(fit)
        boundary = local_boundary_atoms(local, grid_size)
        boundary_hit = bool(np.isin(fit.support, boundary).any())
        scout_outside = np.setdiff1d(scout, local)
        if scout_outside.size and fit.support.size:
            residual_peaks = _fit_correlations(A_fit, fit.residual, scout_outside)
            observation_peak = float(
                np.max(_fit_correlations(A_fit, Y_fit, fit.support))
            )
            scout_score = (
                float(np.max(residual_peaks)) / observation_peak
                if observation_peak > 0.0
                else float("inf")
            )
            scout_hit = scout_score > config.tau_scout
        unsafe = (
            not np.isfinite(monitor_residual)
            or monitor_residual > config.tau_monitor
            or (config.boundary_escalates and boundary_hit)
            or scout_hit
            or fit.condition > float(config.somp_controls["max_condition_number"])
        )

        if unsafe:
            expanded = True
            hit_columns = (
                scout_outside[residual_peaks > config.tau_scout * observation_peak]
                if scout_outside.size and fit.support.size
                else np.empty(0, dtype=int)
            )
            boundary_centers = (
                boundary[np.isin(boundary, fit.support)]
                if config.boundary_escalates and boundary.size
                else np.empty(0, dtype=int)
            )
            centers = np.union1d(
                np.union1d(state.support_prev, boundary_centers),
                hit_columns,
            ).astype(int)
            expanded_candidate = np.union1d(
                local_neighborhood(centers, config.expanded_radius, grid_size),
                scout,
            )
            fit2 = run_somp(Y_fit, expanded_candidate)
            monitor_2 = monitor_of(fit2)
            safe_2 = (
                np.isfinite(monitor_2)
                and monitor_2 <= config.tau_monitor
                and fit2.condition
                <= float(config.somp_controls["max_condition_number"])
            )
            if safe_2:
                fit = fit2
                monitor_residual = monitor_2
                mode = "expanded"
                candidate = expanded_candidate
            else:
                fit = run_somp(Y_fit, np.arange(grid_size))
                monitor_residual = monitor_of(fit)
                mode = "full"
                candidate = np.arange(grid_size)

    # Final all-pilot refit on the selected support (03 §8.5 step 3).
    final_normalized, final_condition = least_squares(
        A_all[:, fit.support], Y_all, return_condition=True
    )
    # 03 §8.6 level 3: non-finite or severely ill-conditioned final LS falls
    # back to a FIXED-regularisation ridge on the same support; the frame is
    # kept and flagged, never dropped.  lambda=1e-3 on unit-norm columns.
    hard_fallback = False
    max_condition = float(config.somp_controls["max_condition_number"])
    if (not np.all(np.isfinite(final_normalized))
            or final_condition > max_condition):
        hard_fallback = True
        A_sub = A_all[:, fit.support]
        gram = A_sub.conj().T @ A_sub
        ridge = gram + 1.0e-3 * np.eye(gram.shape[0], dtype=gram.dtype)
        final_normalized = np.linalg.solve(ridge, A_sub.conj().T @ Y_all)
        if not np.all(np.isfinite(final_normalized)):
            final_normalized = np.zeros_like(final_normalized)
    final_physical = restore_physical_coefficients(
        final_normalized, column_scales[fit.support]
    )
    h_physical = scatter_to_full(final_physical, fit.support, grid_size)
    final_residual = Y_all - A_all[:, fit.support] @ final_normalized
    final_residual_energy = float(
        np.vdot(final_residual, final_residual).real
    )
    noise_multiplier = float(config.somp_controls["noise_residual_multiplier"])
    final_noise_consistent = final_residual_energy <= (
        noise_multiplier * Y_all.size * float(noise_variance)
    )
    # v8: state inheritance may use a separately calibrated multiplier for
    # the all-pilot refit floor (off-grid leakage sits above the SOMP stop
    # multiplier's pure-noise level).  None reproduces v6 exactly.
    state_multiplier = (
        float(config.state_noise_multiplier)
        if config.state_noise_multiplier is not None
        else noise_multiplier
    )
    state_inherit_ok = final_residual_energy <= (
        state_multiplier * Y_all.size * float(noise_variance)
    )
    finite_output = bool(np.all(np.isfinite(h_physical)))

    new_state = RouterState(
        support_prev=(
            fit.support.copy()
            if finite_output and state_inherit_ok
            else np.empty(0, dtype=int)
        ),
        frames_since_full=0 if mode == "full" else state.frames_since_full + 1,
        last_mode=mode,
        last_monitor_residual=monitor_residual,
        last_condition_number=float(fit.condition),
        valid_state=bool(finite_output and state_inherit_ok),
    )
    audit = {
        "mode": mode,
        "candidate_size": int(
            grid_size if mode == "full" else np.asarray(candidate).size
        ),
        "monitor_residual": monitor_residual,
        "scout_score": scout_score,
        "boundary_hit": bool(boundary_hit),
        "scout_hit": bool(scout_hit),
        "expanded": bool(expanded),
        "full_reset": mode == "full",
        "support": fit.support.copy(),
        "stop_reason": fit.stop_reason,
        "iterations": int(fit.iterations),
        "fit_condition": float(fit.condition),
        "final_refit_condition": float(final_condition),
        "final_noise_consistent": bool(final_noise_consistent),
        "state_inherit_ok": bool(state_inherit_ok),
        "final_residual_energy": final_residual_energy,
        "finite_output": finite_output,
        "hard_fallback": bool(hard_fallback),
    }
    return h_physical, new_state, audit
