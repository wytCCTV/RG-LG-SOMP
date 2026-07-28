"""DC-centred pilots and frequency-stratified fit/monitor tests."""

import numpy as np
import pytest

from rglg.signal.dictionary import (
    assert_delay_grid_identifiable,
    build_delay_dictionary,
    delay_grid,
    delay_grid_alias_period,
)
from rglg.signal.pilots import (
    fft_bins_to_signed,
    make_active_indices,
    make_pilot_indices,
    split_fit_monitor,
    split_fit_monitor_positions,
)


def test_active_bins_are_dc_centered(cfg, pilot_setup):
    active = pilot_setup["active"]
    signed = fft_bins_to_signed(active, cfg["nfft"])
    expected = np.arange(
        -(cfg["n_active"] // 2),
        cfg["n_active"] - cfg["n_active"] // 2,
    )
    assert np.array_equal(signed, expected)
    assert len(np.unique(active)) == cfg["n_active"]
    assert np.all((0 <= active) & (active < cfg["nfft"]))


def test_mvp_active_band_wraps_around_raw_dc():
    active = make_active_indices(1024, 512)
    assert np.array_equal(active[:3], np.array([768, 769, 770]))
    assert np.array_equal(active[-3:], np.array([253, 254, 255]))
    assert np.array_equal(fft_bins_to_signed(active, 1024), np.arange(-256, 256))


def test_pilots_within_active_unique_and_in_frequency_order(cfg, pilot_setup):
    pilots, active = pilot_setup["pilots"], pilot_setup["active"]
    assert len(np.unique(pilots)) == len(pilots)
    assert set(pilots.tolist()).issubset(set(active.tolist()))
    signed = fft_bins_to_signed(pilots, cfg["nfft"])
    assert np.all(np.diff(signed) > 0)


def test_fit_monitor_partition_preserves_row_alignment(pilot_setup):
    pilots = pilot_setup["pilots"]
    fit_pos = pilot_setup["fit_pos"]
    monitor_pos = pilot_setup["monitor_pos"]
    fit, monitor = split_fit_monitor(pilots, 0.25)

    assert np.array_equal(fit, pilots[fit_pos])
    assert np.array_equal(monitor, pilots[monitor_pos])
    assert set(fit_pos.tolist()).isdisjoint(set(monitor_pos.tolist()))
    assert np.array_equal(
        np.sort(np.concatenate((fit_pos, monitor_pos))), np.arange(len(pilots))
    )


def test_monitor_takes_one_pilot_from_each_frequency_stratum(pilot_setup):
    n_pilots = len(pilot_setup["pilots"])
    monitor_positions = pilot_setup["monitor_pos"]
    n_monitor = len(monitor_positions)
    for stratum, position in enumerate(monitor_positions):
        lower = int(np.floor(stratum * n_pilots / n_monitor))
        upper = int(np.floor((stratum + 1) * n_pilots / n_monitor))
        assert lower <= position < upper
    assert monitor_positions[0] < np.ceil(n_pilots / n_monitor)
    assert monitor_positions[-1] >= n_pilots - np.ceil(n_pilots / n_monitor)


def test_generic_stratified_jittered_pattern_is_seeded_and_covers_endpoints():
    active = make_active_indices(64, 32)
    first = make_pilot_indices(
        active, 0.25, kind="stratified_jittered", seed=13
    )
    repeated = make_pilot_indices(
        active, 0.25, kind="stratified_jittered", seed=13
    )
    changed = make_pilot_indices(
        active, 0.25, kind="stratified_jittered", seed=29
    )

    np.testing.assert_array_equal(first, repeated)
    assert not np.array_equal(first, changed)
    assert first[0] == active[0]
    assert first[-1] == active[-1]
    assert np.all(np.diff(fft_bins_to_signed(first, 64)) > 0)

    with pytest.raises(ValueError, match="explicit seed"):
        make_pilot_indices(active, 0.25, kind="stratified_jittered")


def test_v6_quarter_comb_spacing_alias_and_far_delay_sidelobes():
    nfft, n_active, length, oversampling = 1024, 512, 204, 4
    active = make_active_indices(nfft, n_active)
    pilots = make_pilot_indices(active, 0.25, kind="comb")
    np.testing.assert_array_equal(
        make_pilot_indices(active, 0.25),
        pilots,
    )
    signed = fft_bins_to_signed(pilots, nfft)

    assert pilots.size == 128
    assert np.all(np.diff(signed) == 4)
    assert delay_grid_alias_period(pilots, nfft, oversampling) == (1024, 256.0)
    assert_delay_grid_identifiable(
        pilots, nfft, oversampling, effective_cir_length=length
    )

    matrix, _delays, _scales = build_delay_dictionary(
        pilots,
        nfft,
        delay_grid(length, oversampling),
        normalize_columns=True,
    )
    minimum_far_lag = 4 * oversampling

    fit_positions, _monitor_positions = split_fit_monitor_positions(
        pilots.size, 0.20
    )
    for subset in (matrix, matrix[fit_positions]):
        normalized = subset / np.linalg.norm(subset, axis=0, keepdims=True)
        lag_profile = np.abs(normalized[:, 0].conj() @ normalized)
        assert float(np.max(lag_profile[minimum_far_lag:])) < 0.40
