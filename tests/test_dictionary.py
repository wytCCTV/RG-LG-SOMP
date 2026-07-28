"""Fractional-delay dictionary scale, indexing, and identifiability tests."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from rglg.signal.dictionary import (
    assert_delay_grid_identifiable,
    build_delay_dictionary,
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
    assert config["protocol_version"] == "rg_lg_somp_mvp_v6"
    assert ofdm["pilot_pattern"] == "comb"
    assert ofdm["pilot_ratios"] == [0.25]
    assert dictionary["effective_cir_length"] == 204
    assert (
        dictionary["effective_cir_length_status"]
        == "blue1_single_file_preliminary_pending_blue1_to10"
    )
    assert config["synthetic"]["snr_db"] == [0, 5, 10, 15]
    assert (
        config["synthetic"]["path_count_min"],
        config["synthetic"]["path_count_max"],
    ) == (4, 8)
    assert config["baseline_health"]["stage3_admissibility_core"] == {
        "pilot_ratio": 0.25,
        "minimum_snr_db": 15,
        "maximum_path_count": 4,
        "rho_scope": "all_configured",
    }

    active = make_active_indices(ofdm["nfft"], ofdm["active_subcarriers"])
    for ratio in ofdm["pilot_ratios"]:
        pilots = make_pilot_indices(
            active,
            ratio,
            kind=ofdm["pilot_pattern"],
            seed=ofdm.get("pilot_pattern_seed"),
        )
        assert len(pilots) == 128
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


def test_v6_quarter_comb_alias_period_is_outside_l204_window():
    nfft, n_active, length, oversampling = 1024, 512, 204, 4
    active = make_active_indices(nfft, n_active)
    pilots = make_pilot_indices(active, 0.25, kind="comb")

    assert delay_grid_alias_period(pilots, nfft, oversampling) == (1024, 256.0)
    assert length * oversampling == 816
    fit_positions, monitor_positions = split_fit_monitor_positions(
        len(pilots), 0.20
    )
    for subset in (pilots, pilots[fit_positions], pilots[monitor_positions]):
        assert_delay_grid_identifiable(
            subset, nfft, oversampling, effective_cir_length=length
        )


def test_identifiability_guard_rejects_comb_when_window_crosses_alias():
    """Keep the generic guard regression without restoring the old MVP grid."""
    nfft, n_active, oversampling = 1024, 512, 4
    active = make_active_indices(nfft, n_active)
    comb = make_pilot_indices(active, 0.25, kind="comb")

    with pytest.raises(ValueError, match="delay-aliased"):
        assert_delay_grid_identifiable(
            comb, nfft, oversampling, effective_cir_length=512
        )

    dealiased = make_pilot_indices(
        active, 0.25, kind="dealiased_quasi_comb"
    )
    grid_period, delay_period = assert_delay_grid_identifiable(
        dealiased, nfft, oversampling, effective_cir_length=512
    )
    assert grid_period == nfft * oversampling
    assert delay_period == float(nfft)
