"""共享 fixtures。测试用小规模参数（快且足以验证正确性）。"""

from __future__ import annotations

import numpy as np
import pytest

from rglg.signal import pilots as P
from rglg.signal.dictionary import build_delay_dictionary, delay_grid


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(12345)


@pytest.fixture
def cfg() -> dict:
    """小规模 OFDM/字典配置。"""
    return dict(
        nfft=64,
        n_active=32,
        pilot_ratio=0.5,          # -> Np = 16
        pilot_kind="dealiased_quasi_comb",
        monitor_fraction=0.25,    # -> n_mon = 4
        effective_cir_length=16,  # L
        oversampling=4,           # q  -> G = 64
    )


@pytest.fixture
def pilot_setup(cfg):
    active = P.make_active_indices(cfg["nfft"], cfg["n_active"])
    pilots = P.make_pilot_indices(
        active, cfg["pilot_ratio"], kind=cfg["pilot_kind"]
    )
    fit_pos, monitor_pos = P.split_fit_monitor_positions(
        len(pilots), cfg["monitor_fraction"]
    )
    fit, monitor = pilots[fit_pos], pilots[monitor_pos]
    return dict(
        active=active,
        pilots=pilots,
        fit=fit,
        monitor=monitor,
        fit_pos=fit_pos,
        monitor_pos=monitor_pos,
    )


@pytest.fixture
def qpsk_symbols(pilot_setup, rng):
    n = len(pilot_setup["pilots"])
    bits = rng.integers(0, 2, size=(n, 2))
    return ((2 * bits[:, 0] - 1) + 1j * (2 * bits[:, 1] - 1)) / np.sqrt(2.0)


@pytest.fixture
def tau(cfg):
    return delay_grid(cfg["effective_cir_length"], cfg["oversampling"])


@pytest.fixture
def sensing_matrix(cfg, pilot_setup, tau, qpsk_symbols):
    """Normalized all-pilot dictionary and its physical column scales."""
    A, col_delays, column_scales = build_delay_dictionary(
        pilot_subcarriers=pilot_setup["pilots"],
        nfft=cfg["nfft"],
        tau_grid=tau,
        pilot_symbols=qpsk_symbols,
        normalize_columns=True,
    )
    return A, col_delays, column_scales


@pytest.fixture
def synthetic_taps(cfg, rng):
    """整数抽头稀疏 CIR：K 条路径落在 [0, L) 的整数延迟上。"""
    L = cfg["effective_cir_length"]
    K = 4
    h = np.zeros(L, dtype=complex)
    delays = rng.choice(L, size=K, replace=False)
    gains = (rng.standard_normal(K) + 1j * rng.standard_normal(K)) / np.sqrt(2.0)
    h[delays] = gains
    return h
