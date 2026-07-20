"""Forward and adjoint operators for the pilot observation model."""

from __future__ import annotations

import numpy as np


def forward(h: np.ndarray, A: np.ndarray) -> np.ndarray:
    """Noiseless matrix forward operator ``y = A @ h`` (SMV or MMV)."""
    return np.asarray(A) @ np.asarray(h)


def adjoint(y: np.ndarray, A: np.ndarray) -> np.ndarray:
    """Hermitian adjoint ``A.conj().T @ y``."""
    return np.asarray(A).conj().T @ np.asarray(y)


def forward_ofdm(
    h_taps: np.ndarray,
    nfft: int,
    pilot_subcarriers: np.ndarray,
    pilot_symbols: np.ndarray | None = None,
) -> np.ndarray:
    """Return physical pilot observations for an integer-tap CIR.

    The project uses an orthonormal FFT as a numerical transform.  For normal
    circular convolution its convolution theorem is

    ``fft_norm(x circular-convolve h) = sqrt(N) * fft_norm(x) * fft_norm(h)``.

    Consequently the physical channel frequency response is

    ``H[k] = sqrt(N) * fft_norm(h)[k] = sum_l h[l] exp(-j*2*pi*k*l/N)``.

    This function intentionally remains a lightweight frequency-domain
    operator.  Its correctness is checked independently in the test suite by
    an IFFT -> cyclic prefix -> linear convolution -> remove CP -> FFT chain.
    """
    from rglg.utils.fft import fft_norm

    nfft = int(nfft)
    if nfft < 1:
        raise ValueError("nfft must be >= 1")
    taps = np.asarray(h_taps)
    if taps.ndim != 1 or taps.size == 0:
        raise ValueError("h_taps must be a non-empty one-dimensional array")
    if taps.size > nfft:
        raise ValueError("the CIR length cannot exceed nfft")
    if not np.all(np.isfinite(taps)):
        raise ValueError("h_taps must contain only finite values")

    bins = np.asarray(pilot_subcarriers)
    if bins.ndim != 1:
        raise ValueError("pilot_subcarriers must be one-dimensional")
    if not np.issubdtype(bins.dtype, np.integer):
        if not np.all(np.isfinite(bins)) or not np.all(bins == np.rint(bins)):
            raise ValueError("pilot_subcarriers must contain finite integers")
    bins = bins.astype(int, copy=False)
    if np.any((bins < 0) | (bins >= nfft)):
        raise ValueError(f"pilot_subcarriers must lie in [0, {nfft})")

    padded = np.zeros(nfft, dtype=complex)
    padded[: taps.size] = taps
    physical_response = np.sqrt(nfft) * fft_norm(padded)
    observations = physical_response[bins]

    if pilot_symbols is None:
        return observations
    symbols = np.asarray(pilot_symbols)
    if symbols.ndim != 1 or symbols.size != bins.size:
        raise ValueError("pilot_symbols must match pilot_subcarriers")
    if not np.all(np.isfinite(symbols)):
        raise ValueError("pilot_symbols must contain only finite values")
    return symbols * observations
