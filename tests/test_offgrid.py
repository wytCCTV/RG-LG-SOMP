"""Off-grid track primitives: generation, mapping, matching, audits."""

import numpy as np
import pytest

from rglg.estimators import least_squares, local_neighborhood, oracle_support_ls
from rglg.metrics import fractional_grid_audit, match_delays_one_to_one
from rglg.signal.dictionary import (
    build_delay_dictionary,
    delay_grid,
    map_delays_to_nearest_grid,
)
from rglg.signal.synthetic import (
    ar1_gains,
    jitter_delays,
    sample_offgrid_delays,
    shared_support_channel,
)


def test_ar1_gains_matches_shared_support_channel():
    support = np.array([0, 8, 20, 33])
    rng_a = np.random.default_rng(1234)
    rng_b = np.random.default_rng(1234)
    channel = shared_support_channel(rng_a, 40, 4, support, 0.95)
    gains = ar1_gains(rng_b, support.size, 4, 0.95)
    np.testing.assert_allclose(channel[support, :], gains, rtol=0, atol=0)


def test_ar1_gains_rejects_bad_rho():
    with pytest.raises(ValueError):
        ar1_gains(np.random.default_rng(0), 4, 4, 1.0)


def test_sample_offgrid_delays_range_separation_determinism():
    rng = np.random.default_rng(77)
    delays = sample_offgrid_delays(rng, 204.0, 4, 4.0)
    assert delays.shape == (4,)
    assert np.all(delays >= 0.0) and np.all(delays < 204.0)
    assert np.min(np.diff(delays)) >= 4.0
    assert not np.allclose(delays, np.round(delays))  # genuinely off-grid
    repeat = sample_offgrid_delays(np.random.default_rng(77), 204.0, 4, 4.0)
    np.testing.assert_array_equal(delays, repeat)


def test_sample_offgrid_delays_rejects_impossible_separation():
    with pytest.raises(ValueError):
        sample_offgrid_delays(np.random.default_rng(0), 10.0, 4, 4.0)


def test_jitter_delays_bounded_and_reflected():
    rng = np.random.default_rng(5)
    delays = np.array([0.05, 100.0, 203.9])
    for _ in range(200):
        moved = jitter_delays(rng, delays, 4, 204.0)
        assert np.all(moved >= 0.0) and np.all(moved < 204.0)
        assert np.all(np.abs(moved - delays) <= 0.5 + 1e-12)  # reflection can double
        delays = moved
    # interior paths move by at most 1/q per frame
    inner = np.array([100.0])
    moved = jitter_delays(np.random.default_rng(9), inner, 4, 204.0)
    assert abs(float(moved[0]) - 100.0) <= 0.25


def test_map_delays_round_half_down_and_collisions():
    per_delay, unique, collisions = map_delays_to_nearest_grid(
        np.array([1.0, 1.06, 0.125, 0.30]), 4, 816
    )
    # 1.0 -> 4;  1.06 -> ceil(4.24-0.5)=4 (collision);  0.125*4=0.5 exact half -> 0
    np.testing.assert_array_equal(per_delay, np.array([4, 4, 0, 1]))
    np.testing.assert_array_equal(unique, np.array([0, 1, 4]))
    assert collisions == 1
    # clipping at the top edge
    top, _, _ = map_delays_to_nearest_grid(np.array([203.999]), 4, 816)
    assert top[0] == 815


def test_match_delays_one_to_one_uniqueness_and_tolerance():
    truth = np.array([10.0, 10.4])
    estimated = np.array([10.1])
    outcome = match_delays_one_to_one(estimated, truth, 0.5)
    assert outcome["matched"] == 1  # one atom cannot claim both truths
    assert outcome["recall"] == pytest.approx(0.5)
    assert outcome["precision"] == pytest.approx(1.0)

    strict = match_delays_one_to_one(np.array([10.2]), np.array([10.0]), 0.125)
    assert strict["matched"] == 0 and strict["recall"] == 0.0

    empty = match_delays_one_to_one(np.empty(0), truth, 0.25)
    assert empty["matched"] == 0 and empty["precision"] == 0.0


def test_match_delays_prefers_minimum_total_distance():
    truth = np.array([0.0, 1.0])
    estimated = np.array([0.9, 0.1])
    outcome = match_delays_one_to_one(estimated, truth, 0.25)
    assert outcome["matched"] == 2  # crossed pairing (0.1<->0.0, 0.9<->1.0)


def test_fractional_grid_audit_consistency():
    delays = np.array([0.0, 0.30, 1.0, 2.6])
    audit = fractional_grid_audit(delays, 4)
    np.testing.assert_array_equal(audit["nearest_fine_indices"], [0, 1, 4, 10])
    assert int(np.sum(audit["mod_q_counts"])) == delays.size
    assert np.all(np.abs(audit["fractional_residuals"]) <= 0.5)


def test_local_neighborhood_bounds_dedup_sorted():
    grid = local_neighborhood([0, 3, 815], radius=4, grid_size=816)
    assert grid[0] == 0 and grid[-1] == 815
    assert np.all(np.diff(grid) > 0)
    # overlapping intervals 0±4 and 3±4 merge into 0..7 without duplicates
    np.testing.assert_array_equal(grid[:8], np.arange(8))
    np.testing.assert_array_equal(grid[8:], np.arange(811, 816))
    with pytest.raises(ValueError):
        local_neighborhood([816], radius=2, grid_size=816)
    with pytest.raises(ValueError):
        local_neighborhood([], radius=2, grid_size=816)


def test_continuous_and_grid_oracles_coincide_on_grid():
    """On on-grid truth the two Stage-3 oracles must be the same estimator."""
    nfft = 64
    length, q = 12, 4
    bins = np.arange(0, 32, 2)
    rng = np.random.default_rng(3)
    symbols = np.exp(1j * rng.uniform(-np.pi, np.pi, size=bins.size))
    fine = delay_grid(length, q)
    A_phys, _, _ = build_delay_dictionary(
        bins, nfft, fine, pilot_symbols=symbols, normalize_columns=False
    )
    true_delays = np.array([1.25, 4.0, 7.75])  # exactly on the q=4 fine grid
    gains = (rng.standard_normal((3, 2)) + 1j * rng.standard_normal((3, 2))) / np.sqrt(6)
    A_cont, _, _ = build_delay_dictionary(
        bins, nfft, true_delays, pilot_symbols=symbols, normalize_columns=False
    )
    observation = A_cont @ gains  # noiseless

    continuous_gains = least_squares(A_cont, observation)
    per_delay, unique, collisions = map_delays_to_nearest_grid(
        true_delays, q, fine.size
    )
    assert collisions == 0
    np.testing.assert_array_equal(per_delay, (true_delays * q).astype(int))
    grid_cir = oracle_support_ls(observation, A_phys, unique)

    prediction_continuous = A_cont @ continuous_gains
    prediction_grid = A_phys @ grid_cir
    np.testing.assert_allclose(prediction_continuous, prediction_grid, atol=1e-10)
    np.testing.assert_allclose(prediction_continuous, observation, atol=1e-10)
