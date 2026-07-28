"""Tests for non-sparse least-squares channel-estimation baselines."""

from __future__ import annotations

import numpy as np
import pytest

from rglg.estimators import pilot_ls_interpolate
from rglg.signal.pilots import fft_bins_to_signed, make_active_indices


def _affine_cfr(signed_bins: np.ndarray) -> np.ndarray:
    return (1.25 - 0.5j) + (0.125 + 0.2j) * signed_bins


def test_pilot_ls_interpolate_recovers_linear_complex_cfr_exactly():
    nfft = 16
    active = make_active_indices(nfft, 8)
    pilot_positions = np.array([0, 2, 5, 7])
    pilots = active[pilot_positions]
    symbols = np.array([1.0, 1j, -1.0, -1j])
    pilot_cfr = _affine_cfr(fft_bins_to_signed(pilots, nfft))

    estimate = pilot_ls_interpolate(
        pilot_cfr * symbols, pilots, symbols, active, nfft
    )

    expected = _affine_cfr(fft_bins_to_signed(active, nfft))
    assert estimate.shape == active.shape
    assert np.allclose(estimate, expected, rtol=0.0, atol=1e-14)


def test_pilot_ls_interpolate_linearly_extrapolates_comb_edge():
    nfft = 16
    active = make_active_indices(nfft, 8)
    pilots = active[[0, 2, 4, 6]]
    symbols = np.array([1.0, 1j, -1.0, -1j])
    pilot_cfr = _affine_cfr(fft_bins_to_signed(pilots, nfft))

    estimate = pilot_ls_interpolate(
        pilot_cfr * symbols, pilots, symbols, active, nfft
    )

    expected = _affine_cfr(fft_bins_to_signed(active, nfft))
    assert np.allclose(estimate, expected, rtol=0.0, atol=1e-14)


def test_pilot_ls_interpolate_supports_mmv():
    nfft = 32
    active = make_active_indices(nfft, 12)
    pilots = active[[0, 3, 7, 11]]
    symbols = np.exp(1j * np.arange(pilots.size) * np.pi / 2)
    pilot_signed = fft_bins_to_signed(pilots, nfft)
    active_signed = fft_bins_to_signed(active, nfft)
    pilot_cfr = np.column_stack(
        (
            _affine_cfr(pilot_signed),
            (-0.75 + 0.1j) + (-0.08 + 0.03j) * pilot_signed,
            np.full(pilots.size, 2.0 + 3.0j),
        )
    )

    estimate = pilot_ls_interpolate(
        symbols[:, None] * pilot_cfr,
        pilots,
        symbols,
        active,
        nfft,
    )

    expected = np.column_stack(
        (
            _affine_cfr(active_signed),
            (-0.75 + 0.1j) + (-0.08 + 0.03j) * active_signed,
            np.full(active.size, 2.0 + 3.0j),
        )
    )
    assert estimate.shape == (active.size, 3)
    assert np.allclose(estimate, expected, rtol=0.0, atol=2e-14)


def test_pilot_ls_interpolate_sorts_raw_bins_on_signed_frequency_axis():
    nfft = 16
    active = make_active_indices(nfft, 8)
    # Deliberately scramble bins across the raw-index wrap at DC.  Y remains
    # row-aligned with this order; interpolation must sort all three together.
    pilots = np.array([3, 12, 0, 15])
    symbols = np.array([-1j, 1.0, -1.0, 1j])
    pilot_cfr = _affine_cfr(fft_bins_to_signed(pilots, nfft))

    estimate = pilot_ls_interpolate(
        symbols * pilot_cfr, pilots, symbols, active, nfft
    )

    expected = _affine_cfr(fft_bins_to_signed(active, nfft))
    assert np.allclose(estimate, expected, rtol=0.0, atol=1e-14)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ("zero_symbol", "must be nonzero"),
        ("duplicate_pilot", "must not contain duplicates"),
        ("pilot_outside_active", "must be a subset"),
        ("row_mismatch", "leading dimension"),
        ("nonfinite_y", "only finite"),
    ],
)
def test_pilot_ls_interpolate_rejects_invalid_inputs(change: str, match: str):
    nfft = 16
    active = make_active_indices(nfft, 8)
    pilots = active[[0, 3, 7]]
    symbols = np.ones(3, dtype=complex)
    observations = np.ones(3, dtype=complex)

    if change == "zero_symbol":
        symbols[1] = 0.0
    elif change == "duplicate_pilot":
        pilots[1] = pilots[0]
    elif change == "pilot_outside_active":
        pilots[1] = 7
    elif change == "row_mismatch":
        observations = observations[:-1]
    elif change == "nonfinite_y":
        observations[0] = np.nan

    with pytest.raises(ValueError, match=match):
        pilot_ls_interpolate(observations, pilots, symbols, active, nfft)


@pytest.mark.parametrize("nfft", [0, -1, 16.5, True])
def test_pilot_ls_interpolate_rejects_invalid_nfft(nfft):
    with pytest.raises(ValueError, match="positive integer"):
        pilot_ls_interpolate(
            np.ones(2),
            np.array([0, 1]),
            np.ones(2),
            np.array([0, 1]),
            nfft,
        )
