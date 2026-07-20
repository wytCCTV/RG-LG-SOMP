"""Monitor residual normalization tests."""

import numpy as np
import pytest

from rglg.signal.monitor import normalized_monitor_residual


def test_mmv_monitor_residual_counts_all_blocks():
    """N_monitor*T samples of variance sigma^2 have normalized energy one."""
    n_monitor, n_blocks = 7, 4
    noise_variance = 2.5
    prediction = np.zeros((n_monitor, n_blocks), dtype=complex)
    observation = np.full(
        (n_monitor, n_blocks), np.sqrt(noise_variance), dtype=complex
    )
    statistic = normalized_monitor_residual(
        observation, prediction, noise_variance
    )
    assert statistic == pytest.approx(1.0, abs=1e-14)


def test_smv_and_mmv_normalization_agree():
    residual = np.array([1 + 1j, -1 + 1j, 2 - 2j], dtype=complex)
    variance = float(np.mean(np.abs(residual) ** 2))
    smv = normalized_monitor_residual(residual, np.zeros_like(residual), variance)
    tiled = np.tile(residual[:, None], (1, 4))
    mmv = normalized_monitor_residual(tiled, np.zeros_like(tiled), variance)
    assert smv == pytest.approx(1.0)
    assert mmv == pytest.approx(smv)


def test_monitor_residual_rejects_shape_mismatch():
    with pytest.raises(ValueError, match="same shape"):
        normalized_monitor_residual(np.zeros((3, 4)), np.zeros(3), 1.0)
