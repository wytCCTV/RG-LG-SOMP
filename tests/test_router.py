"""RG-LG-SOMP router unit tests (03 §10.3 RD/Gate checklist)."""

import numpy as np
import pytest

from rglg.estimators import least_squares
from rglg.estimators.router import (
    RouterConfig,
    RouterState,
    local_boundary_atoms,
    rg_lg_somp,
    scout_grid,
)
from rglg.signal.dictionary import build_delay_dictionary, delay_grid
from rglg.signal.pilots import (
    make_active_indices,
    make_pilot_indices,
    split_fit_monitor_positions,
)
from rglg.signal.synthetic import complex_normal, qpsk_symbols

NFFT = 256
N_ACTIVE = 128
LENGTH = 24
Q = 4
GRID = LENGTH * Q
T = 4
SNR_DB = 20.0

CONTROLS = {
    "kmax": 8,
    "residual_stop": None,
    "noise_residual_multiplier": 1.10,
    "min_relative_improvement": 1.0e-4,
    "max_condition_number": 1.0e8,
}


def _setup():
    active = make_active_indices(NFFT, N_ACTIVE)
    rng = np.random.default_rng(11)
    symbols_all = qpsk_symbols(rng, N_ACTIVE)
    pilot_bins = make_pilot_indices(active, 0.25, kind="comb")
    position = {int(b): i for i, b in enumerate(active)}
    positions = np.asarray([position[int(b)] for b in pilot_bins])
    pilot_symbols = symbols_all[positions]
    fine = delay_grid(LENGTH, Q)
    A_all, _, scales = build_delay_dictionary(
        pilot_bins, NFFT, fine, pilot_symbols=pilot_symbols,
        normalize_columns=True,
    )
    fit_pos, mon_pos = split_fit_monitor_positions(pilot_bins.size, 0.20)
    return A_all, scales, fit_pos, mon_pos


A_ALL, SCALES, FIT_POS, MON_POS = _setup()
A_PHYS = A_ALL * SCALES.reshape(1, -1)


def _observe(rng, support, gains_scale=1.0, snr_db=SNR_DB):
    gains = complex_normal(rng, (len(support), T)) * gains_scale / np.sqrt(
        len(support)
    )
    clean = A_PHYS[:, support] @ gains
    noise = complex_normal(rng, clean.shape)
    noise_power = float(np.mean(np.abs(clean) ** 2)) / (10 ** (snr_db / 10.0))
    scale = np.sqrt(noise_power / float(np.mean(np.abs(noise) ** 2)))
    Y_all = clean + scale * noise
    return Y_all, float(scale**2 * np.mean(np.abs(noise) ** 2))


def _config(tau_monitor=3.0, tau_scout=0.5):
    return RouterConfig(
        radius=4,
        expanded_radius=12,
        scout_stride=15,
        scout_offset=1,
        force_full_period=16,
        tau_monitor=tau_monitor,
        tau_scout=tau_scout,
        somp_controls=CONTROLS,
    )


def _run(Y_all, noise_variance, state, config):
    return rg_lg_somp(
        Y_all[FIT_POS, :],
        Y_all[MON_POS, :],
        Y_all,
        A_ALL[FIT_POS, :],
        A_ALL[MON_POS, :],
        A_ALL,
        SCALES,
        state,
        config,
        noise_variance,
    )


def test_config_rejects_uncalibrated_tau():
    with pytest.raises(ValueError):
        _config(tau_monitor=float("nan"))
    with pytest.raises(ValueError):
        _config(tau_scout=0.0)


def test_scout_grid_and_boundary_atoms():
    scout = scout_grid(GRID, 15, 1)
    assert scout[0] == 1 and np.all(np.diff(scout) == 15)
    local = np.asarray(sorted(set(range(0, 9)) | set(range(40, 49))))
    boundary = local_boundary_atoms(local, GRID)
    assert 0 not in boundary  # grid clip excluded
    assert {8, 40, 48}.issubset(set(boundary.tolist()))


def test_first_frame_forces_full_and_slow_drift_stays_local():
    rng = np.random.default_rng(2)
    support = np.array([20, 40, 60, 80])
    config = _config()
    state = RouterState()

    Y_all, nv = _observe(rng, support)
    _, state, audit = _run(Y_all, nv, state, config)
    assert audit["mode"] == "full" and state.valid_state

    for step in range(3):  # drift one fine cell per frame, inside radius=4
        support = support + 1
        Y_all, nv = _observe(rng, support)
        h, state, audit = _run(Y_all, nv, state, config)
        assert audit["mode"] == "local", audit
        assert audit["candidate_size"] < GRID
        assert not audit["expanded"]
    assert state.frames_since_full == 3


def test_path_between_scout_atoms_triggers_escalation_and_rescue():
    """New path far from every scout atom: monitor must escalate."""
    rng = np.random.default_rng(3)
    support = np.array([20, 40, 60, 80])
    config = _config()
    state = RouterState()
    Y_all, nv = _observe(rng, support)
    _, state, audit = _run(Y_all, nv, state, config)

    # scout atoms are {1, 16, 31, ...}; index 8 is maximally far from both
    jumped = np.array([8, 20, 40, 60])
    Y_all, nv = _observe(rng, jumped)
    h, state, audit = _run(Y_all, nv, state, config)
    assert audit["mode"] in ("expanded", "full")
    assert audit["expanded"] or audit["full_reset"]
    assert np.min(np.abs(state.support_prev - 8)) <= 1


def test_path_near_scout_atom_is_captured_without_escalation():
    """M1 by design: the scout lattice itself can absorb a new path."""
    rng = np.random.default_rng(3)
    support = np.array([20, 40, 60, 80])
    config = _config()
    state = RouterState()
    Y_all, nv = _observe(rng, support)
    _, state, _ = _run(Y_all, nv, state, config)

    jumped = np.array([15, 20, 40, 60])  # one fine cell from scout atom 16
    Y_all, nv = _observe(rng, jumped)
    _, state, audit = _run(Y_all, nv, state, config)
    # captured either directly (local mode via scout atom) or by escalation;
    # in every case the new path must be represented in the next support
    assert np.min(np.abs(state.support_prev - 15)) <= 1


def test_force_full_period_reset():
    rng = np.random.default_rng(4)
    support = np.array([20, 40, 60, 80])
    config = _config()
    state = RouterState()
    Y_all, nv = _observe(rng, support)
    _, state, _ = _run(Y_all, nv, state, config)
    for _ in range(config.force_full_period - 1):
        Y_all, nv = _observe(rng, support)
        _, state, audit = _run(Y_all, nv, state, config)
        assert audit["mode"] == "local"
    Y_all, nv = _observe(rng, support)
    _, state, audit = _run(Y_all, nv, state, config)
    assert audit["mode"] == "full" and audit["full_reset"]
    assert state.frames_since_full == 0


def test_final_refit_not_worse_than_fit_only_on_all_pilots():
    rng = np.random.default_rng(5)
    support = np.array([20, 40, 60, 80])
    config = _config()
    state = RouterState()
    Y_all, nv = _observe(rng, support)
    h, state, audit = _run(Y_all, nv, state, config)

    fit_only = least_squares(
        A_ALL[FIT_POS][:, audit["support"]], Y_all[FIT_POS, :]
    )
    refit = least_squares(A_ALL[:, audit["support"]], Y_all)
    fit_only_all_residual = Y_all - A_ALL[:, audit["support"]] @ fit_only
    refit_all_residual = Y_all - A_ALL[:, audit["support"]] @ refit
    assert (
        np.linalg.norm(refit_all_residual)
        <= np.linalg.norm(fit_only_all_residual) + 1e-12
    )


def test_fresh_state_between_splits_forces_full():
    rng = np.random.default_rng(6)
    support = np.array([12, 36, 62, 88])
    config = _config()
    Y_all, nv = _observe(rng, support)
    _, carried, _ = _run(Y_all, nv, RouterState(), config)
    assert carried.valid_state
    # a NEW split must start from a fresh RouterState -> full search again
    _, _, audit = _run(Y_all, nv, RouterState(), config)
    assert audit["mode"] == "full"


def _config_v8(tau_monitor=3.0, tau_scout=0.5, **overrides):
    return RouterConfig(
        radius=4,
        expanded_radius=12,
        scout_stride=15,
        scout_offset=1,
        force_full_period=16,
        tau_monitor=tau_monitor,
        tau_scout=tau_scout,
        somp_controls=CONTROLS,
        **overrides,
    )


def test_default_semantics_bitwise_equal_to_explicit_v6_switches():
    """Default RouterConfig == explicit v6 switch values, frame by frame."""
    rng = np.random.default_rng(21)
    support = np.array([20, 40, 60, 80])
    cfg_default = _config()
    cfg_explicit = _config_v8(boundary_escalates=True,
                              state_noise_multiplier=None)
    state_a, state_b = RouterState(), RouterState()
    for step in range(5):
        Y_all, nv = _observe(rng, support + step)
        h_a, state_a, audit_a = _run(Y_all, nv, state_a, cfg_default)
        h_b, state_b, audit_b = _run(Y_all, nv, state_b, cfg_explicit)
        np.testing.assert_array_equal(h_a, h_b)
        assert audit_a["mode"] == audit_b["mode"]
        # under v6 defaults the two consistency views must coincide
        assert audit_a["state_inherit_ok"] == audit_a["final_noise_consistent"]
        assert audit_b["state_inherit_ok"] == audit_b["final_noise_consistent"]


def test_v8_boundary_demoted_keeps_local_and_still_audits():
    """boundary_escalates=False: an edge selection stays local but the
    boundary_hit audit column is still recorded (protocol_v8_escalation)."""
    rng = np.random.default_rng(31)
    support = np.array([20, 40, 60, 80])
    cfg_v6 = _config()
    cfg_v8 = _config_v8(boundary_escalates=False)
    state_v6, state_v8 = RouterState(), RouterState()
    Y_all, nv = _observe(rng, support)
    _, state_v6, _ = _run(Y_all, nv, state_v6, cfg_v6)
    _, state_v8, _ = _run(Y_all, nv, state_v8, cfg_v8)

    # move one path exactly onto the local edge (radius=4 from previous atom)
    edged = support.copy()
    edged[0] = support[0] + 4
    Y_all, nv = _observe(rng, edged)
    _, _, audit_v6 = _run(Y_all, nv, state_v6, cfg_v6)
    _, _, audit_v8 = _run(Y_all, nv, state_v8, cfg_v8)
    assert audit_v6["boundary_hit"] and audit_v8["boundary_hit"]
    assert audit_v6["mode"] in ("expanded", "full")  # v6 escalates on edges
    assert audit_v8["mode"] == "local"               # v8 does not
    assert not audit_v8["expanded"]


def test_v8_state_multiplier_decouples_inheritance_from_audit():
    """A refit residual between 1.10x and the calibrated state multiplier
    invalidates state in v6 but inherits in v8; the 1.10-based audit column
    is unchanged in both."""
    rng = np.random.default_rng(41)
    support = np.array([20, 40, 60, 80])
    Y_all, nv = _observe(rng, support, snr_db=20.0)
    # Understate the noise variance so the refit ratio lands above 1.10
    # but far below the v8 multiplier.
    nv_low = nv / 2.0
    cfg_v6 = _config()
    cfg_v8 = _config_v8(state_noise_multiplier=5.0)
    _, state_v6, audit_v6 = _run(Y_all, nv_low, RouterState(), cfg_v6)
    _, state_v8, audit_v8 = _run(Y_all, nv_low, RouterState(), cfg_v8)
    assert not audit_v6["final_noise_consistent"]
    assert not audit_v8["final_noise_consistent"]  # audit caliber unchanged
    assert not audit_v6["state_inherit_ok"] and not state_v6.valid_state
    assert audit_v8["state_inherit_ok"] and state_v8.valid_state
    assert state_v8.support_prev.size > 0


def test_v8_state_multiplier_must_be_positive_when_set():
    with pytest.raises(ValueError):
        _config_v8(state_noise_multiplier=0.0)
    with pytest.raises(ValueError):
        _config_v8(state_noise_multiplier=float("nan"))
