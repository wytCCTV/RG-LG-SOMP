import numpy as np
import pytest

from rglg.signal.synthetic import (
    add_scaled_noise,
    qpsk_symbols,
    select_separated_integer_support,
    shared_support_channel,
)


def test_qpsk_has_unit_power_and_is_reproducible():
    first = qpsk_symbols(np.random.default_rng(13), 100)
    second = qpsk_symbols(np.random.default_rng(13), 100)
    np.testing.assert_array_equal(first, second)
    np.testing.assert_allclose(np.abs(first), 1.0)


def test_shared_support_channel_obeys_grid_and_support_contract():
    rng = np.random.default_rng(29)
    support = select_separated_integer_support(rng, 64, 5, 4)
    channel = shared_support_channel(rng, 256, 4, support, 0.8)
    assert channel.shape == (256, 4)
    np.testing.assert_array_equal(np.flatnonzero(np.any(channel != 0.0, axis=1)), support)
    assert np.all(support % 4 == 0)


def test_noise_scaling_uses_measured_receive_power():
    signal = np.ones((32, 4), dtype=complex)
    raw_noise = np.random.default_rng(47).standard_normal(signal.shape).astype(complex)
    noisy, scale = add_scaled_noise(signal, raw_noise, 10.0)
    added = noisy - signal
    assert scale > 0.0
    measured_snr = 10.0 * np.log10(np.mean(abs(signal) ** 2) / np.mean(abs(added) ** 2))
    assert measured_snr == pytest.approx(10.0)
