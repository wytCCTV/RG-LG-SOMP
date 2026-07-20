"""FFT 归一化约定测试（工具已实现，应全绿）。MD §10.1。"""

import numpy as np

from rglg.utils.fft import fft_norm, ifft_norm


def test_round_trip(rng):
    x = rng.standard_normal(256) + 1j * rng.standard_normal(256)
    x_rec = ifft_norm(fft_norm(x))
    rel = np.linalg.norm(x_rec - x) / np.linalg.norm(x)
    assert rel < 1e-12


def test_parseval(rng):
    x = rng.standard_normal(256) + 1j * rng.standard_normal(256)
    X = fft_norm(x)
    assert abs(np.linalg.norm(X) - np.linalg.norm(x)) / np.linalg.norm(x) < 1e-12
