"""Forward/adjoint tests, including an independent physical OFDM chain."""

import numpy as np

from rglg.signal.dictionary import build_delay_dictionary, delay_grid
from rglg.signal.operators import adjoint, forward, forward_ofdm


def _time_domain_ofdm_observation(
    frequency_symbols: np.ndarray, h_taps: np.ndarray
) -> np.ndarray:
    """Reference IFFT -> CP -> linear convolution -> remove CP -> FFT chain.

    This deliberately does not call any project dictionary/forward formula.
    """
    nfft = frequency_symbols.size
    cp_length = h_taps.size - 1
    time_symbol = np.fft.ifft(frequency_symbols, norm="ortho")
    if cp_length:
        transmit = np.concatenate((time_symbol[-cp_length:], time_symbol))
    else:
        transmit = time_symbol
    received = np.convolve(transmit, h_taps, mode="full")
    useful = received[cp_length : cp_length + nfft]
    return np.fft.fft(useful, norm="ortho")


def test_adjoint(sensing_matrix, rng):
    """Complex inner products satisfy <A x, y> == <x, A^H y>."""
    A, _delays, _scales = sensing_matrix
    n_columns, n_rows = A.shape[1], A.shape[0]
    x = rng.standard_normal(n_columns) + 1j * rng.standard_normal(n_columns)
    y = rng.standard_normal(n_rows) + 1j * rng.standard_normal(n_rows)
    lhs = np.vdot(forward(x, A), y)
    rhs = np.vdot(x, adjoint(y, A))
    assert abs(lhs - rhs) / (abs(lhs) + 1e-15) < 1e-10


def test_forward_mmv(sensing_matrix, rng):
    """The matrix forward operator supports four MMV right-hand sides."""
    A, _delays, _scales = sensing_matrix
    n_columns, n_rows, n_blocks = A.shape[1], A.shape[0], 4
    coefficients = rng.standard_normal((n_columns, n_blocks)) + 1j * rng.standard_normal(
        (n_columns, n_blocks)
    )
    observations = forward(coefficients, A)
    assert observations.shape == (n_rows, n_blocks)


def test_unit_impulse_has_unit_physical_frequency_response(
    cfg, pilot_setup, qpsk_symbols
):
    """A unit impulse channel must leave every pilot symbol unchanged."""
    observed = forward_ofdm(
        np.array([1.0 + 0.0j]),
        cfg["nfft"],
        pilot_setup["pilots"],
        qpsk_symbols,
    )
    assert np.allclose(observed, qpsk_symbols, rtol=1e-12, atol=1e-12)


def test_dictionary_and_forward_match_independent_time_domain_ofdm(
    cfg, pilot_setup, qpsk_symbols
):
    """Both Step-1 models match a CP-protected time-domain convolution."""
    nfft = cfg["nfft"]
    length = cfg["effective_cir_length"]
    oversampling = cfg["oversampling"]
    pilots = pilot_setup["pilots"]

    # Include both an interior path and the final allowed tap so CP indexing,
    # zero padding, and the full effective delay window are exercised.
    taps = np.zeros(length, dtype=complex)
    taps[0] = 0.8 + 0.1j
    taps[5] = -0.25 + 0.35j
    taps[-1] = 0.12 - 0.08j

    frequency_symbols = np.zeros(nfft, dtype=complex)
    frequency_symbols[pilots] = qpsk_symbols
    expected_full = _time_domain_ofdm_observation(frequency_symbols, taps)
    expected = expected_full[pilots]

    tau = delay_grid(length, oversampling)
    raw_dictionary, _delays, scales = build_delay_dictionary(
        pilot_subcarriers=pilots,
        nfft=nfft,
        tau_grid=tau,
        pilot_symbols=qpsk_symbols,
        normalize_columns=False,
    )
    assert np.all(scales == 1.0)
    dictionary_taps = np.zeros(raw_dictionary.shape[1], dtype=complex)
    dictionary_taps[np.arange(length) * oversampling] = taps

    via_dictionary = forward(dictionary_taps, raw_dictionary)
    via_forward = forward_ofdm(taps, nfft, pilots, qpsk_symbols)
    denominator = np.linalg.norm(expected)
    assert np.linalg.norm(via_dictionary - expected) / denominator < 1e-10
    assert np.linalg.norm(via_forward - expected) / denominator < 1e-10
