"""Fractional-delay dictionary scale, indexing, and identifiability tests."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from rglg.signal.dictionary import (
    assert_delay_grid_identifiable,
    build_delay_dictionary,
    delay_grid,
    delay_grid_alias_period,
    restore_physical_coefficients,
)
from rglg.signal.pilots import (
    make_active_indices,
    make_pilot_indices,
    split_fit_monitor_positions,
)


def test_frozen_mvp_config_is_delay_identifiable():
    config_path = Path(__file__).resolve().parents[1] / "configs" / "mvp.yaml"
    config = yaml.safe_load(config_path.read_text("utf-8"))
    ofdm = config["ofdm"]
    dictionary = config["dictionary"]
    assert config["protocol_version"] == "rg_lg_somp_mvp_v2"
    assert ofdm["pilot_pattern"] == "dealiased_quasi_comb"

    active = make_active_indices(ofdm["nfft"], ofdm["active_subcarriers"])
    for ratio in ofdm["pilot_ratios"]:
        pilots = make_pilot_indices(active, ratio, kind=ofdm["pilot_pattern"])
        fit_positions, monitor_positions = split_fit_monitor_positions(
            len(pilots), ofdm["monitor_fraction_of_pilots"]
        )
        for subset in (pilots, pilots[fit_positions], pilots[monitor_positions]):
            assert_delay_grid_identifiable(
                subset,
                ofdm["nfft"],
                dictionary["fractional_oversampling"],
                dictionary["effective_cir_length"],
            )


def test_delay_grid(tau, cfg):
    grid_size = cfg["oversampling"] * cfg["effective_cir_length"]
    assert len(tau) == grid_size
    assert tau[0] == 0.0
    assert np.allclose(np.diff(tau), 1.0 / cfg["oversampling"])


def test_shape_delays_and_scales(sensing_matrix, pilot_setup, tau, cfg):
    matrix, column_delays, column_scales = sensing_matrix
    n_pilots = len(pilot_setup["pilots"])
    grid_size = cfg["oversampling"] * cfg["effective_cir_length"]
    assert matrix.shape == (n_pilots, grid_size)
    assert column_scales.shape == (grid_size,)
    assert np.iscomplexobj(matrix)
    assert np.allclose(column_delays, tau)
    assert np.all(np.isfinite(matrix))
    assert np.all(column_scales > 0.0)


def test_columns_unit_norm(sensing_matrix):
    matrix, _delays, _scales = sensing_matrix
    assert np.allclose(np.linalg.norm(matrix, axis=0), 1.0, atol=1e-10)


def test_self_correlation_peak(sensing_matrix):
    """A column's largest correlation is with itself (no duplicate alias)."""
    matrix, _delays, _scales = sensing_matrix
    column = matrix.shape[1] // 3
    correlations = np.abs(matrix.conj().T @ matrix[:, column])
    assert np.argmax(correlations) == column
    assert correlations[column] == pytest.approx(1.0, abs=1e-12)


def test_column_scales_restore_physical_coefficients(
    cfg, pilot_setup, tau, qpsk_symbols, rng
):
    normalized, _delays, scales = build_delay_dictionary(
        pilot_setup["pilots"],
        cfg["nfft"],
        tau,
        qpsk_symbols,
        normalize_columns=True,
    )
    physical, _delays, no_scales = build_delay_dictionary(
        pilot_setup["pilots"],
        cfg["nfft"],
        tau,
        qpsk_symbols,
        normalize_columns=False,
    )
    assert np.all(no_scales == 1.0)

    physical_coefficients = rng.standard_normal((tau.size, 4)) + 1j * rng.standard_normal(
        (tau.size, 4)
    )
    normalized_coefficients = scales[:, None] * physical_coefficients
    restored = restore_physical_coefficients(normalized_coefficients, scales)
    assert np.allclose(restored, physical_coefficients, rtol=1e-12, atol=1e-12)
    assert np.allclose(
        normalized @ normalized_coefficients,
        physical @ physical_coefficients,
        rtol=1e-12,
        atol=1e-12,
    )


def test_fit_monitor_are_row_slices_of_one_normalized_dictionary(
    cfg, pilot_setup, tau, qpsk_symbols, rng
):
    """One coefficient scale predicts both held-in and held-out pilot rows."""
    normalized, _delays, scales = build_delay_dictionary(
        pilot_setup["pilots"],
        cfg["nfft"],
        tau,
        qpsk_symbols,
        normalize_columns=True,
    )
    physical, _delays, _raw_scales = build_delay_dictionary(
        pilot_setup["pilots"],
        cfg["nfft"],
        tau,
        qpsk_symbols,
        normalize_columns=False,
    )
    physical_coefficients = rng.standard_normal((tau.size, 4)) + 1j * rng.standard_normal(
        (tau.size, 4)
    )
    normalized_coefficients = scales[:, None] * physical_coefficients

    for positions in (pilot_setup["fit_pos"], pilot_setup["monitor_pos"]):
        assert np.allclose(
            normalized[positions] @ normalized_coefficients,
            physical[positions] @ physical_coefficients,
            rtol=1e-12,
            atol=1e-12,
        )


def test_fractional_delays_use_signed_harmonics():
    """Raw bin N-1 is the physical harmonic -1 for fractional delay."""
    nfft = 64
    bins = np.array([nfft - 1, 0, 1])
    delay = np.array([0.5])
    matrix, _delays, _scales = build_delay_dictionary(
        bins, nfft, delay, normalize_columns=False
    )
    expected = np.exp(-2j * np.pi * np.array([-1, 0, 1]) * 0.5 / nfft)
    assert np.allclose(matrix[:, 0], expected, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize(
    ("pilot_ratio", "old_grid_period", "old_delay_period", "old_alias_shift"),
    [
        (0.125, 512, 128.0, 512),
        (0.25, 1024, 256.0, 1024),
    ],
)
def test_mvp_quasi_comb_removes_strict_comb_aliases(
    pilot_ratio, old_grid_period, old_delay_period, old_alias_shift
):
    """Regression test on the actual N=1024, L=512, q=4 MVP grid."""
    nfft, n_active, length, oversampling = 1024, 512, 512, 4
    active = make_active_indices(nfft, n_active)

    strict_comb = make_pilot_indices(active, pilot_ratio, kind="comb")
    strict_period = delay_grid_alias_period(strict_comb, nfft, oversampling)
    assert strict_period == (old_grid_period, old_delay_period)
    with pytest.raises(ValueError, match="delay-aliased"):
        assert_delay_grid_identifiable(
            strict_comb, nfft, oversampling, length
        )

    pilots = make_pilot_indices(
        active, pilot_ratio, kind="dealiased_quasi_comb"
    )
    fit_positions, monitor_positions = split_fit_monitor_positions(
        len(pilots), 0.20
    )
    for subset in (pilots, pilots[fit_positions], pilots[monitor_positions]):
        grid_period, delay_period = assert_delay_grid_identifiable(
            subset, nfft, oversampling, length
        )
        assert grid_period == nfft * oversampling
        assert delay_period == float(nfft)

    # Numerically verify that the two columns duplicated by the old pattern
    # are no longer proportional.  Adjacent q=4 columns remain intentionally
    # coherent; this check targets exact long-range aliases only.
    tau = delay_grid(length, oversampling)
    matrix, _delays, _scales = build_delay_dictionary(
        pilots, nfft, tau, normalize_columns=True
    )
    old_alias_correlation = abs(np.vdot(matrix[:, 0], matrix[:, old_alias_shift]))
    assert old_alias_correlation < 0.99
