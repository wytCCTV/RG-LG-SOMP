"""Deterministic synthetic channels for the Stage-2 E0 sanity gate."""

from __future__ import annotations

import numpy as np


def complex_normal(
    rng: np.random.Generator,
    shape: int | tuple[int, ...],
) -> np.ndarray:
    """Draw proper complex normal samples with unit expected power."""
    return (
        rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    ) / np.sqrt(2.0)


def qpsk_symbols(
    rng: np.random.Generator,
    shape: int | tuple[int, ...],
) -> np.ndarray:
    """Draw unit-power Gray-constellation QPSK symbols."""
    real = 2 * rng.integers(0, 2, size=shape) - 1
    imag = 2 * rng.integers(0, 2, size=shape) - 1
    return (real + 1j * imag) / np.sqrt(2.0)


def select_separated_integer_support(
    rng: np.random.Generator,
    effective_cir_length: int,
    path_count: int,
    oversampling: int,
    minimum_separation_samples: int = 4,
) -> np.ndarray:
    """Select well-separated on-grid delays and return fine-grid indices.

    E0 deliberately uses integer-delay atoms: it is an on-grid correctness
    gate, not an off-grid robustness claim.  The full fractional dictionary is
    still searched, so adjacent fine-grid atoms remain valid competitors.
    """
    length = int(effective_cir_length)
    path_count = int(path_count)
    oversampling = int(oversampling)
    minimum_separation = int(minimum_separation_samples)
    if length < 1 or path_count < 1 or oversampling < 1 or minimum_separation < 1:
        raise ValueError("channel dimensions and separation must be positive")

    candidates = np.arange(length, dtype=int)
    for _attempt in range(1000):
        selected = np.sort(rng.choice(candidates, size=path_count, replace=False))
        if selected.size < 2 or np.min(np.diff(selected)) >= minimum_separation:
            return selected * oversampling
    raise RuntimeError("could not draw a separated support after 1000 attempts")


def shared_support_channel(
    rng: np.random.Generator,
    grid_size: int,
    temporal_blocks: int,
    support: np.ndarray,
    rho_gain: float,
) -> np.ndarray:
    """Generate an MMV channel with common support and AR(1) path gains."""
    grid_size = int(grid_size)
    temporal_blocks = int(temporal_blocks)
    support_array = np.asarray(support, dtype=int)
    rho = float(rho_gain)
    if grid_size < 1 or temporal_blocks < 1:
        raise ValueError("grid_size and temporal_blocks must be positive")
    if support_array.ndim != 1 or support_array.size == 0:
        raise ValueError("support must be a non-empty one-dimensional array")
    if len(np.unique(support_array)) != support_array.size:
        raise ValueError("support must not contain duplicates")
    if np.any((support_array < 0) | (support_array >= grid_size)):
        raise ValueError("support lies outside the dictionary grid")
    if not (0.0 <= rho < 1.0):
        raise ValueError("rho_gain must lie in [0, 1)")

    path_count = support_array.size
    gains = np.empty((path_count, temporal_blocks), dtype=np.complex128)
    gains[:, 0] = complex_normal(rng, path_count) / np.sqrt(path_count)
    innovation_scale = np.sqrt(1.0 - rho**2) / np.sqrt(path_count)
    for block in range(1, temporal_blocks):
        gains[:, block] = (
            rho * gains[:, block - 1]
            + innovation_scale * complex_normal(rng, path_count)
        )

    channel = np.zeros((grid_size, temporal_blocks), dtype=np.complex128)
    channel[support_array, :] = gains
    return channel


def ar1_gains(
    rng: np.random.Generator,
    path_count: int,
    temporal_blocks: int,
    rho_gain: float,
) -> np.ndarray:
    """Draw the AR(1) path-gain matrix used by :func:`shared_support_channel`.

    Sampling order and scaling are kept identical to
    :func:`shared_support_channel` so that on-grid and off-grid tracks share
    one frozen gain model: ``gains[:, 0] ~ CN(0, 1/K)`` and
    ``gains[:, t] = rho * gains[:, t-1] + sqrt(1-rho^2)/sqrt(K) * e_t``.
    A unit test pins this equivalence.
    """
    path_count = int(path_count)
    temporal_blocks = int(temporal_blocks)
    rho = float(rho_gain)
    if path_count < 1 or temporal_blocks < 1:
        raise ValueError("path_count and temporal_blocks must be positive")
    if not (0.0 <= rho < 1.0):
        raise ValueError("rho_gain must lie in [0, 1)")

    gains = np.empty((path_count, temporal_blocks), dtype=np.complex128)
    gains[:, 0] = complex_normal(rng, path_count) / np.sqrt(path_count)
    innovation_scale = np.sqrt(1.0 - rho**2) / np.sqrt(path_count)
    for block in range(1, temporal_blocks):
        gains[:, block] = (
            rho * gains[:, block - 1]
            + innovation_scale * complex_normal(rng, path_count)
        )
    return gains


def sample_offgrid_delays(
    rng: np.random.Generator,
    effective_cir_length: float,
    path_count: int,
    minimum_separation_samples: float = 4.0,
) -> np.ndarray:
    """Sample sorted continuous delays in ``[0, L)`` samples.

    This is the off-grid analogue of :func:`select_separated_integer_support`:
    delays are drawn from the continuous uniform distribution on the effective
    CIR window and rejected until every pair is separated by at least
    ``minimum_separation_samples`` (the same 4-sample default the on-grid gate
    froze).  Delays are returned in samples, NOT fine-grid indices, and are
    deliberately never quantized here.
    """
    length = float(effective_cir_length)
    path_count = int(path_count)
    separation = float(minimum_separation_samples)
    if length <= 0.0 or path_count < 1 or separation <= 0.0:
        raise ValueError("channel dimensions and separation must be positive")
    if (path_count - 1) * separation >= length:
        raise ValueError("separation constraint cannot fit in the CIR window")

    for _attempt in range(1000):
        delays = np.sort(rng.uniform(0.0, length, size=path_count))
        if delays.size < 2 or float(np.min(np.diff(delays))) >= separation:
            return delays
    raise RuntimeError("could not draw separated delays after 1000 attempts")


def jitter_delays(
    rng: np.random.Generator,
    delays: np.ndarray,
    oversampling: int,
    effective_cir_length: float,
) -> np.ndarray:
    """Apply one frame of continuous drift ``Uniform[-1/q, +1/q]`` samples.

    Each path moves independently; the boundaries of the ``[0, L)`` window
    reflect (a single reflection suffices because ``1/q`` is far smaller than
    the window).  Ordering is NOT re-imposed and separation is NOT re-checked:
    a drift of at most ``1/q = 0.25`` samples cannot break the 4-sample
    generation separation.
    """
    oversampling = int(oversampling)
    length = float(effective_cir_length)
    if oversampling < 1 or length <= 0.0:
        raise ValueError("oversampling and effective_cir_length must be positive")
    values = np.asarray(delays, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("delays must be a non-empty one-dimensional array")
    if np.any((values < 0.0) | (values >= length)):
        raise ValueError("delays must lie inside [0, effective_cir_length)")

    step = 1.0 / oversampling
    moved = values + rng.uniform(-step, step, size=values.size)
    moved = np.where(moved < 0.0, -moved, moved)
    moved = np.where(moved >= length, 2.0 * length - moved, moved)
    return np.minimum(moved, np.nextafter(length, 0.0))


def add_scaled_noise(
    noiseless_observation: np.ndarray,
    standard_noise: np.ndarray,
    snr_db: float,
) -> tuple[np.ndarray, float]:
    """Add noise using measured noiseless receive power as the SNR reference."""
    signal = np.asarray(noiseless_observation)
    noise = np.asarray(standard_noise)
    if signal.shape != noise.shape:
        raise ValueError("signal and standard_noise must have identical shapes")
    if not np.all(np.isfinite(signal)) or not np.all(np.isfinite(noise)):
        raise ValueError("signal and standard_noise must contain only finite values")
    signal_power = float(np.mean(np.abs(signal) ** 2))
    noise_power = float(np.mean(np.abs(noise) ** 2))
    if signal_power <= 0.0 or noise_power <= 0.0:
        raise ValueError("signal and standard-noise powers must be positive")
    target_noise_power = signal_power / (10.0 ** (float(snr_db) / 10.0))
    scale = float(np.sqrt(target_noise_power / noise_power))
    return signal + scale * noise, scale
