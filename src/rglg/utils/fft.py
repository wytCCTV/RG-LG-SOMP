"""统一的正交 FFT 数值约定。

全工程统一使用**正交归一化**（norm="ortho"）：
    fft_norm  : X[k] = (1/sqrt(N)) * sum_n x[n] exp(-j2pi kn/N)
    ifft_norm : x[n] = (1/sqrt(N)) * sum_k X[k] exp(+j2pi kn/N)

正交归一化满足 Parseval：||x||_2 == ||fft_norm(x)||_2。

注意：数值变换的正交归一化不等于物理信道频响也带 ``1/sqrt(N)``。
若 ``y = x circular-convolve h``，正交 FFT 的卷积定理是

    fft_norm(y) = sqrt(N) * fft_norm(x) * fft_norm(h)

因此物理频响为 ``H_phys = sqrt(N) * fft_norm(h)``，等价于未归一化
DFT。字典和 OFDM 前向算子必须遵守这一物理尺度。
"""

from __future__ import annotations

import numpy as np


def fft_norm(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """正交归一化 DFT。"""
    return np.fft.fft(x, axis=axis, norm="ortho")


def ifft_norm(X: np.ndarray, axis: int = -1) -> np.ndarray:
    """正交归一化 IDFT。"""
    return np.fft.ifft(X, axis=axis, norm="ortho")
