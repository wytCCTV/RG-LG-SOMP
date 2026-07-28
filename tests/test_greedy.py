"""Correctness and failure-safety tests for Step-2 OMP/SOMP."""

from __future__ import annotations

import numpy as np
import pytest

from rglg.estimators.greedy import (
    PrecomputedDictionary,
    full_somp,
    omp,
    omp_incremental_qr,
    omp_precomputed,
    somp,
    somp_incremental_qr,
    somp_precomputed,
)


def _complex_dictionary(rng, rows=24, columns=40):
    A = rng.standard_normal((rows, columns)) + 1j * rng.standard_normal(
        (rows, columns)
    )
    return A / np.linalg.norm(A, axis=0, keepdims=True)


def test_noiseless_omp_recovers_complex_support(rng):
    A = _complex_dictionary(rng)
    support = np.array([2, 17, 31])
    coefficient = np.array([1.0 + 0.5j, -0.8j, 0.4 - 0.3j])
    y = A[:, support] @ coefficient

    result = omp(y, A, kmax=3, residual_stop=1.0e-12)

    assert set(result.support) == set(support)
    np.testing.assert_allclose(result.coefficients, np.bincount(
        support, weights=coefficient.real, minlength=A.shape[1]
    ) + 1j * np.bincount(
        support, weights=coefficient.imag, minlength=A.shape[1]
    ), atol=1e-11)
    assert np.linalg.norm(result.residual) < 1e-11
    assert result.iterations == 3


def test_somp_common_support_and_smv_wrapper_agree(rng):
    A = _complex_dictionary(rng)
    support = np.array([1, 9, 28])
    X = rng.standard_normal((3, 4)) + 1j * rng.standard_normal((3, 4))
    Y = A[:, support] @ X

    joint = somp(Y, A, kmax=3, residual_stop=1.0e-12)
    single = omp(Y[:, 0], A, kmax=3, residual_stop=1.0e-12)

    assert set(joint.support) == set(support)
    assert set(single.support) == set(support)
    np.testing.assert_allclose(A @ joint.coefficients, Y, atol=1e-11)


def test_full_candidate_forms_are_exactly_consistent(rng):
    A = _complex_dictionary(rng)
    Y = A[:, [4, 21]] @ np.array([[1.0, 0.5j], [-0.4j, 0.7]])
    kwargs = dict(kmax=2, residual_stop=1.0e-12)

    implicit = full_somp(Y, A, **kwargs)
    explicit = somp(Y, A, candidate=range(A.shape[1]), **kwargs)
    named = somp(Y, A, candidate_indices=np.arange(A.shape[1]), **kwargs)

    np.testing.assert_array_equal(implicit.support, explicit.support)
    np.testing.assert_array_equal(implicit.support, named.support)
    np.testing.assert_array_equal(implicit.coefficients, explicit.coefficients)
    np.testing.assert_array_equal(implicit.coefficients, named.coefficients)


def test_reference_precomputed_and_incremental_qr_are_numerically_consistent(rng):
    A = _complex_dictionary(rng, rows=28, columns=48)
    support = np.array([3, 14, 37, 42])
    X = rng.standard_normal((4, 3)) + 1j * rng.standard_normal((4, 3))
    Y = A[:, support] @ X
    kwargs = dict(kmax=4, residual_stop=1.0e-12)
    cache = PrecomputedDictionary.from_matrix(A)

    reference = somp(Y, A, **kwargs)
    precomputed = somp_precomputed(Y, cache, **kwargs)
    incremental = somp_incremental_qr(Y, A, **kwargs)

    np.testing.assert_array_equal(reference.support, precomputed.support)
    np.testing.assert_array_equal(reference.support, incremental.support)
    np.testing.assert_allclose(
        reference.coefficients, precomputed.coefficients, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        reference.coefficients, incremental.coefficients, rtol=1e-12, atol=1e-12
    )
    assert cache.matched_filter(Y).shape == (A.shape[1], Y.shape[1])


def test_candidate_restricted_precomputed_matches_reference(rng):
    """The candidate-limited matched filter must not change the search.

    ``somp_precomputed`` with a strict candidate subset only computes
    ``A[:, C]^H Y``; support and coefficients must still agree with the
    reference implementation on the same candidate set, and with the same
    precomputed call restricted by a full-width candidate list.
    """
    A = _complex_dictionary(rng, rows=28, columns=48)
    support = np.array([3, 14, 37, 42])
    X = rng.standard_normal((4, 3)) + 1j * rng.standard_normal((4, 3))
    noise = 0.01 * (
        rng.standard_normal((28, 3)) + 1j * rng.standard_normal((28, 3))
    )
    Y = A[:, support] @ X + noise
    cache = PrecomputedDictionary.from_matrix(A)
    kwargs = dict(kmax=4, residual_stop=1.0e-12)
    candidate = np.unique(np.concatenate((support, np.arange(0, 48, 5))))

    reference = somp(Y, A, candidate=candidate, **kwargs)
    restricted = somp_precomputed(Y, cache, candidate=candidate, **kwargs)
    full_list = somp_precomputed(
        Y, cache, candidate=np.arange(A.shape[1]), **kwargs
    )

    np.testing.assert_array_equal(reference.support, restricted.support)
    np.testing.assert_allclose(
        reference.coefficients, restricted.coefficients,
        rtol=1e-12, atol=1e-12,
    )
    # The full-width candidate list still uses the unrestricted matched
    # filter; both precomputed paths must locate the same planted support.
    np.testing.assert_array_equal(full_list.support, restricted.support)


def test_smv_optimized_wrappers_preserve_vector_shapes(rng):
    A = _complex_dictionary(rng)
    y = A[:, [5, 27]] @ np.array([1.0 + 0.2j, -0.3j])
    cache = PrecomputedDictionary.from_matrix(A)
    reference = omp(y, A, kmax=2, residual_stop=1.0e-12)
    precomputed = omp_precomputed(
        y, cache, kmax=2, residual_stop=1.0e-12
    )
    incremental = omp_incremental_qr(
        y, A, kmax=2, residual_stop=1.0e-12
    )
    for result in (precomputed, incremental):
        np.testing.assert_array_equal(result.support, reference.support)
        np.testing.assert_allclose(result.coefficients, reference.coefficients)
        assert result.coefficient.ndim == 1
        assert result.coefficients.ndim == 1
        assert result.residual.ndim == 1


def test_candidate_subset_is_global_and_duplicate_indices_are_deduplicated(rng):
    A = _complex_dictionary(rng)
    y = A[:, 7] * (1.0 - 2.0j)
    result = omp(y, A, candidate=[19, 7, 7], kmax=2, residual_stop=1.0e-12)
    np.testing.assert_array_equal(result.support, [7])
    plural = omp(y, A, candidates=[19, 7, 7], kmax=2, residual_stop=1.0e-12)
    np.testing.assert_array_equal(plural.support, result.support)

    with pytest.raises(ValueError, match="only one"):
        omp(y, A, candidate=[7], candidates=[7])


def test_zero_observation_returns_finite_empty_estimate(rng):
    A = _complex_dictionary(rng)
    result = somp(np.zeros((A.shape[0], 4), dtype=complex), A)
    assert result.stop_reason == "zero_observation"
    assert result.iterations == 0
    assert result.support.size == 0
    assert not np.isnan(result.coefficients).any()
    assert not np.isnan(result.residual).any()
    assert result.residual_ratios == (0.0,)


def test_duplicate_atom_is_rejected_by_condition_limit_without_nan():
    a0 = np.array([1.0, 0.0, 1.0j, 0.0]) / np.sqrt(2.0)
    a2 = np.array([0.0, 1.0, 0.0, 1.0j]) / np.sqrt(2.0)
    A = np.column_stack([a0, a0, a2])
    # Force a second step after the exact first component while disabling the
    # residual and improvement stops; the duplicate trial must be rejected.
    y = a0
    result = omp(
        y,
        A,
        candidate=[0, 1],
        kmax=2,
        residual_stop=0.0,
        min_relative_improvement=None,
        max_condition_number=1.0e8,
    )
    assert result.stop_reason in {"condition_number", "zero_correlation"}
    assert not np.isnan(result.coefficients).any()
    assert not np.isnan(result.residual).any()


def test_nearly_dependent_trial_reports_condition_stop():
    a0 = np.array([1.0, 0.0, 0.0], dtype=complex)
    orthogonal = np.array([0.0, 1.0, 0.0], dtype=complex)
    near_duplicate = a0 + 1.0e-10 * orthogonal
    near_duplicate /= np.linalg.norm(near_duplicate)
    A = np.column_stack((a0, near_duplicate))
    y = a0 - 0.5 * orthogonal

    result = omp(
        y,
        A,
        kmax=2,
        residual_stop=None,
        min_relative_improvement=None,
        max_condition_number=1.0e8,
    )

    assert result.stop_reason == "condition_number"
    np.testing.assert_array_equal(result.support, [0])
    assert np.isinf(result.condition) or result.condition > 1.0e8
    assert np.isfinite(result.coefficients).all()
    assert np.isfinite(result.residual).all()


def test_relative_improvement_requires_two_consecutive_steps(rng):
    A = _complex_dictionary(rng, rows=12, columns=12)
    y = rng.standard_normal(12) + 1j * rng.standard_normal(12)
    result = omp(
        y,
        A,
        kmax=8,
        residual_stop=None,
        min_relative_improvement=1.0,
    )
    assert result.stop_reason == "min_relative_improvement"
    assert result.iterations == 2


def test_noise_aware_stop_uses_complex_noise_energy():
    A = np.eye(8, dtype=np.complex128)
    signal = np.zeros(8, dtype=np.complex128)
    signal[0] = 2.0
    noise = np.array(
        [0.0, 0.10, -0.10j, 0.08, -0.08j, 0.06, -0.06j, 0.04],
        dtype=np.complex128,
    )
    result = omp(
        signal + noise,
        A,
        kmax=5,
        residual_stop=None,
        min_relative_improvement=None,
        noise_variance=0.01,
        noise_residual_multiplier=1.1,
    )

    np.testing.assert_array_equal(result.support, [0])
    assert result.stop_reason == "noise_floor"
    assert result.iterations == 1
    assert np.vdot(result.residual, result.residual).real <= 1.1 * 8 * 0.01


def test_noise_aware_stop_can_return_empty_support_for_noise_only_observation():
    A = np.eye(4, dtype=np.complex128)
    y = np.full(4, 0.05 + 0.05j)
    result = omp(
        y,
        A,
        kmax=4,
        residual_stop=None,
        noise_variance=0.01,
        noise_residual_multiplier=1.1,
    )

    assert result.stop_reason == "noise_floor"
    assert result.iterations == 0
    assert result.support.size == 0
    np.testing.assert_array_equal(result.residual, y)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"noise_variance": -1.0}, "noise_variance"),
        ({"noise_variance": np.inf}, "noise_variance"),
        ({"noise_residual_multiplier": 0.0}, "noise_residual_multiplier"),
        ({"noise_residual_multiplier": np.nan}, "noise_residual_multiplier"),
    ],
)
def test_noise_stop_rejects_invalid_controls(rng, kwargs, match):
    A = _complex_dictionary(rng)
    y = np.ones(A.shape[0], dtype=complex)
    with pytest.raises(ValueError, match=match):
        omp(y, A, **kwargs)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_nonfinite_inputs_raise_instead_of_returning_silent_nan(rng, bad):
    A = _complex_dictionary(rng)
    y = np.ones(A.shape[0], dtype=complex)
    y[0] = bad
    with pytest.raises(ValueError, match="finite"):
        omp(y, A)
