"""Complex-valued OMP and SOMP estimators used by the Step-2 baselines.

The public wrappers share one implementation so that SMV OMP is exactly the
single-column special case of MMV SOMP.  Candidate indices are global column
indices into ``A``; ``None`` means the complete dictionary.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from rglg.estimators.ls import least_squares, scatter_to_full


@dataclass(frozen=True)
class GreedyResult:
    """Auditable output of OMP/SOMP.

    ``coefficient`` contains coefficients only on ``support`` while
    ``coefficients`` is scattered over all ``G`` dictionary atoms.
    """

    support: np.ndarray
    coefficient: np.ndarray
    coefficients: np.ndarray
    residual: np.ndarray
    iterations: int
    condition: float
    stop_reason: str
    residual_ratios: tuple[float, ...]
    relative_improvements: tuple[float, ...]

    @property
    def coef(self) -> np.ndarray:
        """Alias used by the algorithm pseudocode in the experiment plan."""
        return self.coefficient

    @property
    def condition_number(self) -> float:
        """Alias for the final/triggering LS condition number."""
        return self.condition

    @property
    def residual_ratio(self) -> float:
        """Final residual-energy ratio (zero for an all-zero observation)."""
        return self.residual_ratios[-1]


@dataclass(frozen=True)
class PrecomputedDictionary:
    """Reusable ``A``/``A^H A`` cache for repeated observations.

    The Gram matrix costs ``O(G^2)`` memory, so this cache is optional rather
    than silently constructed by :func:`somp`.  ``matched_filter`` computes
    the observation-dependent ``A^H Y`` term once per call.
    """

    matrix: np.ndarray
    gram: np.ndarray

    @classmethod
    def from_matrix(cls, A: np.ndarray) -> "PrecomputedDictionary":
        matrix = np.asarray(A)
        if matrix.ndim != 2 or matrix.shape[0] < 1 or matrix.shape[1] < 1:
            raise ValueError("A must be a non-empty two-dimensional matrix")
        if not np.issubdtype(matrix.dtype, np.number):
            raise TypeError("A must be numeric")
        matrix = np.array(matrix, dtype=np.complex128, copy=True)
        if not np.all(np.isfinite(matrix)):
            raise ValueError("A must contain only finite values")
        gram = matrix.conj().T @ matrix
        if not np.all(np.isfinite(gram)):
            raise ValueError("A^H A contains non-finite values")
        matrix.setflags(write=False)
        gram.setflags(write=False)
        return cls(matrix=matrix, gram=gram)

    def matched_filter(self, Y: np.ndarray) -> np.ndarray:
        observations, was_vector = _as_mmv(Y, self.matrix.shape[0])
        filtered = self.matrix.conj().T @ observations
        return filtered[:, 0] if was_vector else filtered


def _as_mmv(Y: np.ndarray, rows: int) -> tuple[np.ndarray, bool]:
    values = np.asarray(Y)
    was_vector = values.ndim == 1
    if was_vector:
        values = values[:, None]
    if values.ndim != 2 or values.shape[0] != rows or values.shape[1] < 1:
        raise ValueError("Y must have shape (n_observations,) or (n_observations, T)")
    if not np.issubdtype(values.dtype, np.number):
        raise TypeError("Y must be numeric")
    values = values.astype(np.complex128, copy=False)
    if not np.all(np.isfinite(values)):
        raise ValueError("Y must contain only finite values")
    return values, was_vector


def _candidate_array(
    candidate: Iterable[int] | np.ndarray | None,
    candidate_indices: Iterable[int] | np.ndarray | None,
    candidates: Iterable[int] | np.ndarray | None,
    width: int,
) -> np.ndarray:
    provided = sum(
        item is not None for item in (candidate, candidate_indices, candidates)
    )
    if provided > 1:
        raise ValueError(
            "pass only one of candidate, candidates, and candidate_indices"
        )
    selected = (
        candidate
        if candidate is not None
        else candidates if candidates is not None else candidate_indices
    )
    if selected is None:
        return np.arange(width, dtype=np.intp)
    if isinstance(selected, np.ndarray):
        raw = selected
    else:
        try:
            raw = np.asarray(list(selected))
        except TypeError as exc:
            raise TypeError("candidate indices must be an iterable of integers") from exc
    if raw.ndim != 1 or raw.size == 0:
        raise ValueError("candidate indices must be a non-empty one-dimensional sequence")
    if raw.dtype.kind not in "iu":
        raise TypeError("candidate indices must be integers")
    indices = np.unique(raw.astype(np.intp, copy=False))
    if indices[0] < 0 or indices[-1] >= width:
        raise IndexError("candidate index is outside the dictionary")
    return indices


def _validate_controls(
    kmax: int,
    residual_stop: float | None,
    min_relative_improvement: float | None,
    max_condition_number: float,
    noise_variance: float | None,
    noise_residual_multiplier: float,
) -> tuple[int, float | None, float | None, float, float | None, float]:
    if isinstance(kmax, (bool, np.bool_)) or int(kmax) != kmax or int(kmax) < 1:
        raise ValueError("kmax must be a positive integer")
    kmax = int(kmax)
    if residual_stop is not None:
        residual_stop = float(residual_stop)
        if not np.isfinite(residual_stop) or residual_stop < 0.0:
            raise ValueError("residual_stop must be finite and non-negative")
    if min_relative_improvement is not None:
        min_relative_improvement = float(min_relative_improvement)
        if not np.isfinite(min_relative_improvement) or min_relative_improvement < 0.0:
            raise ValueError(
                "min_relative_improvement must be finite and non-negative"
            )
    max_condition_number = float(max_condition_number)
    if np.isnan(max_condition_number) or max_condition_number <= 0.0:
        raise ValueError("max_condition_number must be positive")
    if noise_variance is not None:
        noise_variance = float(noise_variance)
        if not np.isfinite(noise_variance) or noise_variance < 0.0:
            raise ValueError("noise_variance must be finite and non-negative")
    noise_residual_multiplier = float(noise_residual_multiplier)
    if (
        not np.isfinite(noise_residual_multiplier)
        or noise_residual_multiplier <= 0.0
    ):
        raise ValueError("noise_residual_multiplier must be finite and positive")
    return (
        kmax,
        residual_stop,
        min_relative_improvement,
        max_condition_number,
        noise_variance,
        noise_residual_multiplier,
    )


def _energy(values: np.ndarray) -> float:
    return max(0.0, float(np.vdot(values, values).real))


def _stable_argmax(values: np.ndarray, global_indices: np.ndarray) -> int:
    maximum = float(np.max(values))
    tied = values >= maximum * (1.0 - 64.0 * np.finfo(float).eps)
    tied_positions = np.flatnonzero(tied)
    return int(tied_positions[np.argmin(global_indices[tied_positions])])


def _format_result(
    *,
    support: list[int],
    coefficient: np.ndarray,
    residual: np.ndarray,
    width: int,
    was_vector: bool,
    condition: float,
    stop_reason: str,
    residual_ratios: list[float],
    relative_improvements: list[float],
) -> GreedyResult:
    support_array = np.asarray(support, dtype=np.intp)
    full = scatter_to_full(coefficient, support_array, width)
    if was_vector:
        coefficient = coefficient[:, 0]
        full = full[:, 0]
        residual = residual[:, 0]
    return GreedyResult(
        support=support_array,
        coefficient=coefficient,
        coefficients=full,
        residual=residual,
        iterations=len(support),
        condition=float(condition),
        stop_reason=stop_reason,
        residual_ratios=tuple(residual_ratios),
        relative_improvements=tuple(relative_improvements),
    )


def _somp_impl(
    Y: np.ndarray,
    A: np.ndarray,
    candidate: Iterable[int] | np.ndarray | None = None,
    kmax: int = 8,
    residual_stop: float | None = 1.0e-3,
    min_relative_improvement: float | None = 1.0e-4,
    max_condition_number: float = 1.0e8,
    *,
    noise_variance: float | None = None,
    noise_residual_multiplier: float = 1.0,
    candidate_indices: Iterable[int] | np.ndarray | None = None,
    candidates: Iterable[int] | np.ndarray | None = None,
    strategy: str = "reference",
    workspace: PrecomputedDictionary | None = None,
) -> GreedyResult:
    """Shared implementation for every public OMP/SOMP variant.

    The joint score is ``||A[:, g].conj().T @ residual||_2``.  A trial atom
    whose least-squares matrix exceeds ``max_condition_number`` is rejected;
    the last finite accepted estimate is returned with an explicit stop reason.
    Relative-improvement stopping requires two consecutive sub-threshold steps.
    When ``noise_variance`` is supplied, the residual is also stopped at
    ``noise_residual_multiplier * Y.size * noise_variance``.  The variance is
    the expected power of one complex noise sample, ``E[|n|^2]``.
    """
    if strategy not in {"reference", "precomputed", "incremental_qr"}:
        raise ValueError("unknown greedy implementation strategy")
    matrix = np.asarray(A)
    if matrix.ndim != 2 or matrix.shape[0] < 1 or matrix.shape[1] < 1:
        raise ValueError("A must be a non-empty two-dimensional matrix")
    trusted_matrix = workspace is not None and matrix is workspace.matrix
    if not trusted_matrix:
        # The workspace matrix was already validated and frozen read-only at
        # construction time; re-scanning it every call would dominate
        # small-candidate frames.
        if not np.issubdtype(matrix.dtype, np.number):
            raise TypeError("A must be numeric")
        matrix = matrix.astype(np.complex128, copy=False)
        if not np.all(np.isfinite(matrix)):
            raise ValueError("A must contain only finite values")
    observations, was_vector = _as_mmv(Y, matrix.shape[0])
    candidate_array = _candidate_array(
        candidate, candidate_indices, candidates, matrix.shape[1]
    )
    if strategy == "precomputed":
        if workspace is None:
            workspace = PrecomputedDictionary.from_matrix(matrix)
        elif not trusted_matrix and (
            workspace.matrix.shape != matrix.shape
            or not np.array_equal(workspace.matrix, matrix)
        ):
            raise ValueError("workspace was built from a different dictionary")
        if candidate_array.size < matrix.shape[1]:
            # Only candidate columns are ever scored, so the matched filter
            # A^H Y is needed on those rows alone.  Scattering into a
            # full-width buffer keeps the update formula below index-exact.
            matched = np.zeros(
                (matrix.shape[1], observations.shape[1]), dtype=np.complex128
            )
            matched[candidate_array] = (
                workspace.matrix[:, candidate_array].conj().T @ observations
            )
        else:
            matched = workspace.matrix.conj().T @ observations
    else:
        matched = None
    (
        kmax,
        residual_stop,
        min_relative_improvement,
        max_condition_number,
        noise_variance,
        noise_residual_multiplier,
    ) = _validate_controls(
        kmax,
        residual_stop,
        min_relative_improvement,
        max_condition_number,
        noise_variance,
        noise_residual_multiplier,
    )

    initial_energy = _energy(observations)
    noise_energy_threshold = (
        None
        if noise_variance is None
        else noise_residual_multiplier * observations.size * noise_variance
    )
    empty_coefficient = np.zeros((0, observations.shape[1]), dtype=np.complex128)
    if initial_energy == 0.0:
        return _format_result(
            support=[],
            coefficient=empty_coefficient,
            residual=observations.copy(),
            width=matrix.shape[1],
            was_vector=was_vector,
            condition=1.0,
            stop_reason="zero_observation",
            residual_ratios=[0.0],
            relative_improvements=[],
        )
    if (
        noise_energy_threshold is not None
        and initial_energy <= noise_energy_threshold
    ):
        return _format_result(
            support=[],
            coefficient=empty_coefficient,
            residual=observations.copy(),
            width=matrix.shape[1],
            was_vector=was_vector,
            condition=1.0,
            stop_reason="noise_floor",
            residual_ratios=[1.0],
            relative_improvements=[],
        )

    support: list[int] = []
    coefficient = empty_coefficient
    residual = observations.copy()
    previous_energy = initial_energy
    residual_ratios = [1.0]
    relative_improvements: list[float] = []
    low_improvement_count = 0
    condition = 1.0
    stop_reason = "kmax"
    q_basis = np.zeros((matrix.shape[0], 0), dtype=np.complex128)
    r_factor = np.zeros((0, 0), dtype=np.complex128)

    for _ in range(min(kmax, candidate_array.size)):
        remaining = candidate_array[
            ~np.isin(candidate_array, support, assume_unique=True)
        ]
        if remaining.size == 0:
            stop_reason = "candidates_exhausted"
            break
        if strategy == "precomputed":
            assert workspace is not None and matched is not None
            correlations = matched[remaining]
            if support:
                correlations = correlations - workspace.gram[
                    np.ix_(remaining, np.asarray(support, dtype=np.intp))
                ] @ coefficient
        else:
            correlations = matrix[:, remaining].conj().T @ residual
        scores = np.linalg.norm(correlations, axis=1)
        if not np.all(np.isfinite(scores)):
            stop_reason = "nonfinite_correlation"
            break
        if float(np.max(scores)) == 0.0:
            stop_reason = "zero_correlation"
            break
        chosen = int(remaining[_stable_argmax(scores, remaining)])
        trial_support = support + [chosen]
        if strategy == "incremental_qr":
            atom = matrix[:, chosen]
            projection = q_basis.conj().T @ atom
            orthogonal = atom - q_basis @ projection
            # A second MGS pass keeps the projection stable for coherent atoms.
            correction = q_basis.conj().T @ orthogonal
            projection = projection + correction
            orthogonal = orthogonal - q_basis @ correction
            orthogonal_norm = float(np.linalg.norm(orthogonal))
            dependency_limit = (
                np.finfo(float).eps
                * max(matrix.shape)
                * max(float(np.linalg.norm(atom)), np.finfo(float).tiny)
            )
            if orthogonal_norm <= dependency_limit:
                condition = np.inf
                stop_reason = "condition_number"
                break
            trial_r = np.zeros(
                (r_factor.shape[0] + 1, r_factor.shape[1] + 1),
                dtype=np.complex128,
            )
            trial_r[:-1, :-1] = r_factor
            trial_r[:-1, -1] = projection
            trial_r[-1, -1] = orthogonal_norm
            condition = float(np.linalg.cond(trial_r))
            if not np.isfinite(condition) or condition > max_condition_number:
                stop_reason = "condition_number"
                break
            trial_q = np.column_stack((q_basis, orthogonal / orthogonal_norm))
            projected = trial_q.conj().T @ observations
            trial_residual = observations - trial_q @ projected
            # Coefficients are deliberately deferred until the support is final.
            trial_coefficient = np.zeros(
                (len(trial_support), observations.shape[1]), dtype=np.complex128
            )
        else:
            try:
                trial_coefficient, trial_condition = least_squares(
                    matrix[:, trial_support], observations, return_condition=True
                )
            except np.linalg.LinAlgError:
                condition = np.inf
                stop_reason = "least_squares_failure"
                break
            condition = float(trial_condition)
            if (
                not np.isfinite(condition)
                or condition > max_condition_number
                or not np.all(np.isfinite(trial_coefficient))
            ):
                stop_reason = "condition_number"
                break
            trial_residual = observations - matrix[:, trial_support] @ trial_coefficient
        trial_energy = _energy(trial_residual)
        if not np.isfinite(trial_energy) or not np.all(np.isfinite(trial_residual)):
            stop_reason = "nonfinite_residual"
            break

        support = trial_support
        coefficient = trial_coefficient
        residual = trial_residual
        if strategy == "incremental_qr":
            q_basis = trial_q
            r_factor = trial_r
        ratio = trial_energy / initial_energy
        improvement = (previous_energy - trial_energy) / max(
            previous_energy, np.finfo(float).tiny
        )
        residual_ratios.append(float(ratio))
        relative_improvements.append(float(improvement))
        previous_energy = trial_energy

        if (
            noise_energy_threshold is not None
            and trial_energy <= noise_energy_threshold
        ):
            stop_reason = "noise_floor"
            break
        if residual_stop is not None and ratio < residual_stop:
            stop_reason = "residual_ratio"
            break
        if (
            min_relative_improvement is not None
            and improvement < min_relative_improvement
        ):
            low_improvement_count += 1
        else:
            low_improvement_count = 0
        if low_improvement_count >= 2:
            stop_reason = "min_relative_improvement"
            break
    else:
        if len(support) == candidate_array.size and len(support) < kmax:
            stop_reason = "candidates_exhausted"

    if strategy == "incremental_qr" and support:
        try:
            coefficient, final_condition = least_squares(
                matrix[:, support], observations, return_condition=True
            )
        except np.linalg.LinAlgError:
            coefficient = empty_coefficient
            support = []
            residual = observations.copy()
            condition = np.inf
            stop_reason = "least_squares_failure"
        else:
            residual = observations - matrix[:, support] @ coefficient
            if stop_reason != "condition_number":
                condition = float(final_condition)
            residual_ratios[-1] = _energy(residual) / initial_energy

    return _format_result(
        support=support,
        coefficient=coefficient,
        residual=residual,
        width=matrix.shape[1],
        was_vector=was_vector,
        condition=condition,
        stop_reason=stop_reason,
        residual_ratios=residual_ratios,
        relative_improvements=relative_improvements,
    )


def somp(
    Y: np.ndarray,
    A: np.ndarray,
    candidate: Iterable[int] | np.ndarray | None = None,
    kmax: int = 8,
    residual_stop: float | None = 1.0e-3,
    min_relative_improvement: float | None = 1.0e-4,
    max_condition_number: float = 1.0e8,
    *,
    noise_variance: float | None = None,
    noise_residual_multiplier: float = 1.0,
    candidate_indices: Iterable[int] | np.ndarray | None = None,
    candidates: Iterable[int] | np.ndarray | None = None,
) -> GreedyResult:
    """Recover a common row support with reference complex SOMP."""
    return _somp_impl(
        Y,
        A,
        candidate=candidate,
        kmax=kmax,
        residual_stop=residual_stop,
        min_relative_improvement=min_relative_improvement,
        max_condition_number=max_condition_number,
        noise_variance=noise_variance,
        noise_residual_multiplier=noise_residual_multiplier,
        candidate_indices=candidate_indices,
        candidates=candidates,
        strategy="reference",
    )


def somp_precomputed(
    Y: np.ndarray,
    dictionary: np.ndarray | PrecomputedDictionary,
    candidate: Iterable[int] | np.ndarray | None = None,
    kmax: int = 8,
    residual_stop: float | None = 1.0e-3,
    min_relative_improvement: float | None = 1.0e-4,
    max_condition_number: float = 1.0e8,
    *,
    noise_variance: float | None = None,
    noise_residual_multiplier: float = 1.0,
    candidate_indices: Iterable[int] | np.ndarray | None = None,
    candidates: Iterable[int] | np.ndarray | None = None,
) -> GreedyResult:
    """Exact OMP/SOMP search using reusable ``A^H A`` products.

    Pass :class:`PrecomputedDictionary` when the same dictionary is used for
    many frames.  Passing an array is convenient but builds the Gram cache for
    that call and therefore provides no across-frame saving.
    """
    workspace = (
        dictionary
        if isinstance(dictionary, PrecomputedDictionary)
        else PrecomputedDictionary.from_matrix(dictionary)
    )
    return _somp_impl(
        Y,
        workspace.matrix,
        candidate=candidate,
        kmax=kmax,
        residual_stop=residual_stop,
        min_relative_improvement=min_relative_improvement,
        max_condition_number=max_condition_number,
        noise_variance=noise_variance,
        noise_residual_multiplier=noise_residual_multiplier,
        candidate_indices=candidate_indices,
        candidates=candidates,
        strategy="precomputed",
        workspace=workspace,
    )


def somp_incremental_qr(
    Y: np.ndarray,
    A: np.ndarray,
    candidate: Iterable[int] | np.ndarray | None = None,
    kmax: int = 8,
    residual_stop: float | None = 1.0e-3,
    min_relative_improvement: float | None = 1.0e-4,
    max_condition_number: float = 1.0e8,
    *,
    noise_variance: float | None = None,
    noise_residual_multiplier: float = 1.0,
    candidate_indices: Iterable[int] | np.ndarray | None = None,
    candidates: Iterable[int] | np.ndarray | None = None,
) -> GreedyResult:
    """SOMP with incremental QR projections and one final explicit LS.

    This is an exact engineering analogue inspired by delayed-LS low-
    complexity OMP, not a claim of reproducing Qiao et al.'s approximate
    per-path update.  In exact arithmetic it follows standard OMP's orthogonal
    residual; finite-precision outputs are required to agree within tolerance.
    """
    return _somp_impl(
        Y,
        A,
        candidate=candidate,
        kmax=kmax,
        residual_stop=residual_stop,
        min_relative_improvement=min_relative_improvement,
        max_condition_number=max_condition_number,
        noise_variance=noise_variance,
        noise_residual_multiplier=noise_residual_multiplier,
        candidate_indices=candidate_indices,
        candidates=candidates,
        strategy="incremental_qr",
    )


def omp(
    y: np.ndarray,
    A: np.ndarray,
    candidate: Iterable[int] | np.ndarray | None = None,
    kmax: int = 8,
    residual_stop: float | None = 1.0e-3,
    min_relative_improvement: float | None = 1.0e-4,
    max_condition_number: float = 1.0e8,
    *,
    noise_variance: float | None = None,
    noise_residual_multiplier: float = 1.0,
    candidate_indices: Iterable[int] | np.ndarray | None = None,
    candidates: Iterable[int] | np.ndarray | None = None,
) -> GreedyResult:
    """Single-measurement-vector wrapper around :func:`somp`."""
    values = np.asarray(y)
    if values.ndim == 2 and values.shape[1] == 1:
        values = values[:, 0]
    if values.ndim != 1:
        raise ValueError("OMP requires y with shape (n_observations,)")
    return somp(
        values,
        A,
        candidate=candidate,
        kmax=kmax,
        residual_stop=residual_stop,
        min_relative_improvement=min_relative_improvement,
        max_condition_number=max_condition_number,
        noise_variance=noise_variance,
        noise_residual_multiplier=noise_residual_multiplier,
        candidate_indices=candidate_indices,
        candidates=candidates,
    )


def omp_precomputed(
    y: np.ndarray,
    dictionary: np.ndarray | PrecomputedDictionary,
    candidate: Iterable[int] | np.ndarray | None = None,
    kmax: int = 8,
    residual_stop: float | None = 1.0e-3,
    min_relative_improvement: float | None = 1.0e-4,
    max_condition_number: float = 1.0e8,
    *,
    noise_variance: float | None = None,
    noise_residual_multiplier: float = 1.0,
    candidate_indices: Iterable[int] | np.ndarray | None = None,
    candidates: Iterable[int] | np.ndarray | None = None,
) -> GreedyResult:
    """SMV wrapper for :func:`somp_precomputed`."""
    values = np.asarray(y)
    if values.ndim == 2 and values.shape[1] == 1:
        values = values[:, 0]
    if values.ndim != 1:
        raise ValueError("OMP requires y with shape (n_observations,)")
    return somp_precomputed(
        values,
        dictionary,
        candidate=candidate,
        kmax=kmax,
        residual_stop=residual_stop,
        min_relative_improvement=min_relative_improvement,
        max_condition_number=max_condition_number,
        noise_variance=noise_variance,
        noise_residual_multiplier=noise_residual_multiplier,
        candidate_indices=candidate_indices,
        candidates=candidates,
    )


def omp_incremental_qr(
    y: np.ndarray,
    A: np.ndarray,
    candidate: Iterable[int] | np.ndarray | None = None,
    kmax: int = 8,
    residual_stop: float | None = 1.0e-3,
    min_relative_improvement: float | None = 1.0e-4,
    max_condition_number: float = 1.0e8,
    *,
    noise_variance: float | None = None,
    noise_residual_multiplier: float = 1.0,
    candidate_indices: Iterable[int] | np.ndarray | None = None,
    candidates: Iterable[int] | np.ndarray | None = None,
) -> GreedyResult:
    """SMV incremental-QR OMP with its explicit LS deferred to the end."""
    values = np.asarray(y)
    if values.ndim == 2 and values.shape[1] == 1:
        values = values[:, 0]
    if values.ndim != 1:
        raise ValueError("OMP requires y with shape (n_observations,)")
    return somp_incremental_qr(
        values,
        A,
        candidate=candidate,
        kmax=kmax,
        residual_stop=residual_stop,
        min_relative_improvement=min_relative_improvement,
        max_condition_number=max_condition_number,
        noise_variance=noise_variance,
        noise_residual_multiplier=noise_residual_multiplier,
        candidate_indices=candidate_indices,
        candidates=candidates,
    )


# Descriptive alias retained for experiment scripts discussing delayed LS.
omp_delayed_ls = omp_incremental_qr


def full_somp(Y: np.ndarray, A: np.ndarray, **kwargs) -> GreedyResult:
    """Explicit full-dictionary SOMP convenience wrapper."""
    if any(
        name in kwargs for name in ("candidate", "candidates", "candidate_indices")
    ):
        raise TypeError("full_somp always searches the complete dictionary")
    return somp(Y, A, candidate=None, **kwargs)
