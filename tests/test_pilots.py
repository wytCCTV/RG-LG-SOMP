"""DC-centred pilots and frequency-stratified fit/monitor tests."""

import numpy as np

from rglg.signal.pilots import (
    fft_bins_to_signed,
    make_active_indices,
    split_fit_monitor,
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
