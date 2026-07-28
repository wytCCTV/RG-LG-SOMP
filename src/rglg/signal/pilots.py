"""Pilot placement and deterministic fit/monitor partitioning.

Conventions
-----------
* Public bin indices are NumPy raw FFT indices in ``[0, nfft)``.
* Arrays are ordered by signed baseband frequency, not by raw integer value.
  A DC-centred band therefore wraps at raw bin zero.
* The v6 protocol uses a deterministic quarter-rate ``comb`` matching the
  principal UWA-OFDM literature setup.  Its exact delay-alias period must be
  checked against the configured CIR window before use.
* ``stratified_jittered`` remains available for controlled alternative-pattern
  studies.  It keeps full-band coverage while breaking periodic aliases.
* ``dealiased_quasi_comb`` is retained as a deterministic regression pattern.
  Its small spacing dither removes exact aliases, but not strong near-aliases.
* Fit and monitor are positions in one frozen pilot sequence.  Construct the
  all-pilot dictionary once, then slice its rows with the returned positions.
*建立整个信号处理系统的频域坐标系，并完成从"全部子载波"到"可用于估计的导频子集"的三步筛选
"""

from __future__ import annotations

import numpy as np

"将频率围绕零频映射"
def fft_bins_to_signed(bins: np.ndarray, nfft: int) -> np.ndarray:
    """Convert NumPy raw FFT bins to integer signed-frequency harmonics.

    For example, with ``nfft=8``, raw bins ``[4, 5, 6, 7, 0, 1, 2, 3]``
    map to signed harmonics ``[-4, -3, -2, -1, 0, 1, 2, 3]``.
    """
    nfft = int(nfft)
    if nfft < 1:
        raise ValueError("nfft must be >= 1")
    raw = np.asarray(bins)
    if raw.ndim != 1:
        raise ValueError("bins must be a one-dimensional array")
    if not np.issubdtype(raw.dtype, np.integer):
        if not np.all(np.isfinite(raw)) or not np.all(raw == np.rint(raw)):
            raise ValueError("FFT bins must be finite integers")
    raw = raw.astype(int, copy=False)
    if np.any((raw < 0) | (raw >= nfft)):
        raise ValueError(f"FFT bins must lie in [0, {nfft})")
    half = nfft // 2
    return ((raw + half) % nfft - half).astype(int)

"从全频带中取DC居中的活跃频带"
def make_active_indices(nfft: int, n_active: int) -> np.ndarray:
    """Return a DC-centred active band as raw bins in frequency order.

    With the MVP values ``nfft=1024`` and ``n_active=512``, the signed
    harmonics are exactly ``-256, ..., 255`` and the returned raw bins are
    ``768, ..., 1023, 0, ..., 255``.
    """
    nfft = int(nfft)
    n_active = int(n_active)
    if not (0 < n_active <= nfft):
        raise ValueError(f"n_active={n_active} must lie in (0, nfft={nfft}]")
    signed = np.arange(
        -(n_active // 2), n_active - (n_active // 2), dtype=int
    )
    return np.mod(signed, nfft).astype(int)

""
def make_pilot_indices(
    active_indices: np.ndarray,
    pilot_ratio: float,
    kind: str = "comb",
    *,
    seed: int | None = None,
) -> np.ndarray:
    """Select a deterministic pilot pattern while preserving input order.

    ``dealiased_quasi_comb`` uses rounded equally spaced positions including
    both ends of the active band.  With 512 active subcarriers at ratio 1/4,
    this gives spacings 4/5.  It breaks exact strict-comb aliases, but is
    retained only for regression because it can have large far-delay
    point-spread sidelobes.

    ``stratified_jittered`` draws one seeded position from each equal-frequency
    stratum and fixes both band endpoints when at least two pilots are present.
    The seed is mixed with ``(n_active, n_pilot)`` so each density has a stable,
    reproducible pattern without reusing an accidentally periodic prefix.

    ``comb`` selects a regular pilot lattice.  It is the explicit v6 mainline
    pattern at pilot ratio 1/4; callers must still reject any configuration
    whose alias period falls inside the configured delay window.
    """
    active = np.asarray(active_indices)
    if active.ndim != 1 or active.size == 0:
        raise ValueError("active_indices must be a non-empty one-dimensional array")
    if len(np.unique(active)) != active.size:
        raise ValueError("active_indices must not contain duplicates")
    if not np.isfinite(pilot_ratio) or not (0.0 < pilot_ratio <= 1.0):
        raise ValueError("pilot_ratio must lie in (0, 1]")

    n_active = active.size
    n_pilot = int(round(n_active * float(pilot_ratio)))
    if not (1 <= n_pilot <= n_active):
        raise ValueError(
            f"pilot_ratio={pilot_ratio} produces invalid pilot count {n_pilot}"
        )

    if kind == "dealiased_quasi_comb":
        positions = np.rint(np.linspace(0, n_active - 1, n_pilot)).astype(int)
    elif kind == "stratified_jittered":
        if seed is None:
            raise ValueError("stratified_jittered requires an explicit seed")
        if isinstance(seed, (bool, np.bool_)) or not isinstance(
            seed, (int, np.integer)
        ):
            raise ValueError("seed must be an integer")
        seed_value = int(seed)
        pattern_rng = np.random.default_rng(
            np.random.SeedSequence([seed_value, n_active, n_pilot])
        )
        edges = np.linspace(0.0, float(n_active), n_pilot + 1)
        lower = np.ceil(edges[:-1]).astype(int)
        upper = np.ceil(edges[1:]).astype(int)
        positions = np.asarray(
            [
                pattern_rng.integers(int(start), int(stop))
                for start, stop in zip(lower, upper)
            ],
            dtype=int,
        )
        if n_pilot >= 2:
            positions[0] = 0
            positions[-1] = n_active - 1
    elif kind == "comb":
        stride = max(1, n_active // n_pilot)
        positions = np.arange(0, n_active, stride, dtype=int)[:n_pilot]
    else:
        raise ValueError(
            "kind must be 'stratified_jittered', 'dealiased_quasi_comb', "
            "or 'comb'"
        )

    if len(np.unique(positions)) != n_pilot:
        raise RuntimeError("pilot placement produced duplicate positions")
    return active[positions].astype(int, copy=False)


def split_fit_monitor_positions(
    n_pilots: int, monitor_fraction: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return frequency-stratified ``(fit_positions, monitor_positions)``.

    One monitor is taken from the midpoint of each equal-width stratum.  This
    covers the whole band without the low-frequency bias of a truncated fixed
    stride.  Positions index the original pilot sequence and are the preferred
    interface for slicing symbols, observations, and dictionary rows together.
    """
    n_pilots = int(n_pilots)
    if n_pilots < 2:
        raise ValueError("at least two pilots are required for a fit/monitor split")
    if not np.isfinite(monitor_fraction) or not (0.0 < monitor_fraction < 1.0):
        raise ValueError("monitor_fraction must lie in (0, 1)")
    n_monitor = int(round(n_pilots * float(monitor_fraction)))
    if not (1 <= n_monitor < n_pilots):
        raise ValueError(
            f"monitor_fraction={monitor_fraction} produces invalid count {n_monitor}"
        )

    monitor_positions = np.floor(
        (np.arange(n_monitor, dtype=float) + 0.5) * n_pilots / n_monitor
    ).astype(int)
    is_monitor = np.zeros(n_pilots, dtype=bool)
    is_monitor[monitor_positions] = True
    fit_positions = np.flatnonzero(~is_monitor)
    return fit_positions, monitor_positions


def split_fit_monitor(
    pilot_indices: np.ndarray, monitor_fraction: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(fit_bins, monitor_bins)`` in signed-frequency order.

    Use :func:`split_fit_monitor_positions` directly when other row-aligned
    arrays (pilot symbols, observations, dictionaries) must be partitioned.
    """
    pilots = np.asarray(pilot_indices)
    if pilots.ndim != 1:
        raise ValueError("pilot_indices must be a one-dimensional array")
    if len(np.unique(pilots)) != pilots.size:
        raise ValueError("pilot_indices must not contain duplicates")
    fit_positions, monitor_positions = split_fit_monitor_positions(
        pilots.size, monitor_fraction
    )
    return pilots[fit_positions].astype(int), pilots[monitor_positions].astype(int)
