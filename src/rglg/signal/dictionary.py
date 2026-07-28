"""Fractional-delay dictionaries and exact-alias diagnostics."""

from __future__ import annotations

import numpy as np

from rglg.signal.pilots import fft_bins_to_signed


def delay_grid(effective_cir_length: int, oversampling: int) -> np.ndarray:
    """Return ``tau_g = g / q`` samples for ``g=0, ..., q*L-1``."""
    length = int(effective_cir_length)
    oversampling = int(oversampling)
    if length < 1 or oversampling < 1:
        raise ValueError("effective_cir_length and oversampling must be >= 1")
    return np.arange(oversampling * length, dtype=float) / oversampling


def delay_grid_alias_period(
    pilot_subcarriers: np.ndarray,
    nfft: int,
    oversampling: int,
) -> tuple[int, float]:
    """Return the first exactly collinear delay-grid shift.

    Let ``M = nfft * oversampling`` and let ``d_i`` be differences between
    signed pilot harmonics.  Fourier dictionary columns repeat up to an
    arbitrary complex scalar after

    ``grid_period = M / gcd(M, d_1, d_2, ...)``.

    The corresponding delay is ``grid_period / oversampling`` samples.  A
    full grid with ``G <= grid_period`` has no exact proportional columns.
    This diagnostic rules out exact aliases; it does not claim low mutual
    coherence or guarantee sparse recovery in noise.
    """
    nfft = int(nfft)
    oversampling = int(oversampling)
    if nfft < 1 or oversampling < 1:
        raise ValueError("nfft and oversampling must be >= 1")
    harmonics = fft_bins_to_signed(pilot_subcarriers, nfft)
    if harmonics.size == 0:
        raise ValueError("at least one pilot subcarrier is required")
    if len(np.unique(harmonics)) != harmonics.size:
        raise ValueError("pilot_subcarriers must not contain duplicates")

    modulus = nfft * oversampling
    differences = np.abs(harmonics - harmonics[0]).astype(np.int64)
    divisor = int(
        np.gcd.reduce(np.concatenate(([modulus], differences)), dtype=np.int64)
    )
    grid_period = modulus // divisor
    return grid_period, grid_period / oversampling


def assert_delay_grid_identifiable(
    pilot_subcarriers: np.ndarray,
    nfft: int,
    oversampling: int,
    effective_cir_length: int,
) -> tuple[int, float]:
    """Raise when the configured full delay grid contains exact aliases."""
    oversampling = int(oversampling)
    effective_cir_length = int(effective_cir_length)
    if effective_cir_length < 1:
        raise ValueError("effective_cir_length must be >= 1")
    grid_period, delay_period = delay_grid_alias_period(
        pilot_subcarriers, nfft, oversampling
    )
    grid_size = oversampling * effective_cir_length
    if grid_period < grid_size:
        raise ValueError(
            "pilot pattern is delay-aliased: first proportional-column shift "
            f"is {grid_period} grid points ({delay_period:g} samples), but "
            f"the configured grid has {grid_size} points "
            f"({effective_cir_length:g} samples)"
        )
    return grid_period, delay_period


def map_delays_to_nearest_grid(
    true_delays: np.ndarray,
    oversampling: int,
    grid_size: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Map continuous delays (samples) to nearest fine-grid indices.

    Implements the frozen `Oracle-nearest-grid-LS` mapping rule: each delay
    maps to the nearest ``tau_g = g / q`` point; an exact half-cell tie takes
    the SMALLER index (round-half-down, ``g = ceil(tau*q - 1/2)``); indices
    are clipped to ``[0, grid_size-1]``.  When several paths map to the same
    index the duplicate columns are merged and the collision is reported, per
    the experiment plan (03 §20.1).

    Returns
    -------
    per_delay_indices:
        Fine-grid index for every input delay, order preserved.
    unique_indices:
        Sorted unique indices for the merged LS problem.
    collision_count:
        ``len(true_delays) - len(unique_indices)``.
    """
    oversampling = int(oversampling)
    grid_size = int(grid_size)
    if oversampling < 1 or grid_size < 1:
        raise ValueError("oversampling and grid_size must be positive")
    delays = np.asarray(true_delays, dtype=float)
    if delays.ndim != 1 or delays.size == 0:
        raise ValueError("true_delays must be a non-empty one-dimensional array")
    if not np.all(np.isfinite(delays)) or np.any(delays < 0.0):
        raise ValueError("true_delays must be finite and non-negative")

    scaled = delays * oversampling
    per_delay = np.ceil(scaled - 0.5).astype(int)
    per_delay = np.clip(per_delay, 0, grid_size - 1)
    unique_indices = np.unique(per_delay)
    return per_delay, unique_indices, int(delays.size - unique_indices.size)


def restore_physical_coefficients(
    normalized_coefficients: np.ndarray, column_scales: np.ndarray
) -> np.ndarray:
    """Map coefficients of a unit-column dictionary back to physical CIR taps.

    If ``A_normalized = A_physical / column_scales``, an LS/SOMP estimate
    ``z`` satisfies ``z = column_scales * h_physical``.  This function returns
    ``h_physical = z / column_scales`` for both SMV and MMV coefficient arrays.
    Pass only the scales on the selected support when restoring a subproblem.
    """
    coefficients = np.asarray(normalized_coefficients)
    scales = np.asarray(column_scales, dtype=float)
    if coefficients.ndim not in (1, 2):
        raise ValueError("normalized_coefficients must be one- or two-dimensional")
    if scales.ndim != 1 or scales.size != coefficients.shape[0]:
        raise ValueError("column_scales must match the coefficient row count")
    if not np.all(np.isfinite(scales)) or np.any(scales <= 0.0):
        raise ValueError("column_scales must be finite and strictly positive")
    reshape = (scales.size,) + (1,) * (coefficients.ndim - 1)
    return coefficients / scales.reshape(reshape)


def build_delay_dictionary(
    pilot_subcarriers: np.ndarray,
    nfft: int,
    tau_grid: np.ndarray,
    pilot_symbols: np.ndarray | None = None,
    normalize_columns: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build the physical pilot sensing matrix ``y = A h + n``.

    Raw FFT bins are converted to signed baseband harmonics before evaluating
    fractional delays.  For physical CIR gains, the unnormalised matrix is

    ``A[m,g] = x_p[m] * exp(-j*2*pi*k_signed[m]*tau[g]/nfft)``.

    There is deliberately no ``1/sqrt(nfft)`` factor.  With an orthonormal
    FFT, the convolution theorem contributes ``sqrt(nfft)``, so the physical
    channel response is ``sqrt(nfft) * fft_norm(h)``.

    Returns
    -------
    matrix:
        The physical matrix, or its unit-column version when
        ``normalize_columns=True``.
    column_delays:
        Copy of ``tau_grid`` in samples.
    column_scales:
        The positive divisors applied to physical columns.  They are all ones
        when normalisation is disabled.  For a normalized estimate ``z``, use
        :func:`restore_physical_coefficients` to recover physical gains.

    Notes
    -----
    Build the all-pilot matrix once and slice its rows by fit/monitor positions.
    Building and normalizing those matrices independently changes coefficient
    scales and invalidates out-of-sample monitor predictions.
    """
    nfft = int(nfft)
    if nfft < 1:
        raise ValueError("nfft must be >= 1")
    raw_bins = np.asarray(pilot_subcarriers)
    signed_bins = fft_bins_to_signed(raw_bins, nfft).astype(float)
    if signed_bins.size == 0:
        raise ValueError("at least one pilot subcarrier is required")
    if len(np.unique(signed_bins)) != signed_bins.size:
        raise ValueError("pilot_subcarriers must not contain duplicates")

    delays = np.asarray(tau_grid, dtype=float)
    if delays.ndim != 1 or delays.size == 0:
        raise ValueError("tau_grid must be a non-empty one-dimensional array")
    if not np.all(np.isfinite(delays)):
        raise ValueError("tau_grid must contain only finite values")

    if pilot_symbols is None:
        symbols = np.ones(signed_bins.size, dtype=complex)
    else:
        symbols = np.asarray(pilot_symbols)
        if symbols.ndim != 1 or symbols.size != signed_bins.size:
            raise ValueError("pilot_symbols must match pilot_subcarriers")
        if not np.all(np.isfinite(symbols)):
            raise ValueError("pilot_symbols must contain only finite values")

    phase = np.exp(
        -2j
        * np.pi
        * signed_bins.reshape(-1, 1)
        * delays.reshape(1, -1)
        / nfft
    )
    physical_matrix = symbols.reshape(-1, 1) * phase

    if normalize_columns:
        column_scales = np.linalg.norm(physical_matrix, axis=0)
        if np.any(column_scales == 0.0):
            raise ValueError("cannot normalize a zero dictionary column")
        matrix = physical_matrix / column_scales.reshape(1, -1)
    else:
        column_scales = np.ones(physical_matrix.shape[1], dtype=float)
        matrix = physical_matrix

    return (
        matrix.astype(np.complex128),
        delays.copy(),
        column_scales.astype(float),
    )
