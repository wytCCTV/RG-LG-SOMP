"""G=1632 (q=8) tau recalibration + precision verification precheck.

Purpose (route.md decision point, user-approved 2026-07-26): the corrected
E5 sweep passes the 0.60 latency gate from G>=1632 but reused the G=816
taus and raised a precision alarm (relative disaster 12% at q=8 on 200
frames).  This precheck answers ONE question: is that alarm a tau
mis-calibration (fixable by the registered §11 procedure at the new scale)
or a structural problem?

Pre-registered design — this is a PRECHECK, not a gate run:

* Scale: q=8, G=q*L=1632; physical neighbourhood preserved (radius=q cells
  = 1 sample, expanded=3q, scout stride 31 with gcd(31,8)=1, offset 1,
  offset mod q != 0); R_force and every somp control frozen from mvp.yaml.
* Part A: the §11 calibration procedure is mirrored verbatim from
  calibrate_stage3_router.py at q=8 (same seeds [211,223,227,229,233],
  same 4/2/1/1 track mix, 16 frames, event at 8; same 6x5 grid, same
  FAR<=2% / recall>=80% / median-delta<=0.5 dB constraints, same
  candidate-ratio objective and largest-tau_scout tie-break).  The selected
  pair is written ONLY into this run directory - mvp.yaml (the frozen
  G=816 v6 protocol) is never touched.
* Part B: 500 verification frames = 2 rho x 10 tracks x 25 frames
  (5 drift / 2 jump / 1 birth / 1 death / 1 multi per rho, event at frame
  12).  Verification seed INTEGERS [307,311,313,317,331] are shared with
  the rescue-h1h4 precheck but the SeedSequence suffixes 40/41 used here
  are disjoint from its 0/1 streams, so the random streams are
  independent; the E1 confirmation seeds [17,31,53,73,107] are not used
  as track seeds (the pilot-symbol seed 17 is a frozen protocol constant
  shared by every script, not an experimental random source).  Arms on
  identical observations: Full-SOMP, RG-LG(new tau), RG-LG(old G=816 tau)
  as the attribution control, Fixed-RD, Oracle-RD.
* Pre-registered expectations (diagnostic, no v6 gate implication):
  (1) new-tau arm relative disaster <=2%; (2) new-tau median paired delta
  <=0.5 dB; (3) new-tau event escalation recall >=80%; (4) old-tau arm
  reproduces the alarm (disaster >2% AND above the new-tau arm).
  Attribution rule: "tau_miscalibration_confirmed" needs (1)-(3) AND (4);
  if (1)-(3) hold but (4) fails, attribution is INCONCLUSIVE (the E5
  alarm may be sample-size or 50-frame/event@25 specific - a follow-up
  arm at that exact caliber is then required, NOT a noise conclusion);
  if any of (1)-(3) fails, a structural problem is suspected and is
  investigated (parameters -> papers -> code), not concluded on.

Known registered-generator/caliber notes carried over unchanged for
comparability: per-frame jitter is Uniform[-1/q, 1/q] samples (scales
with q by registration); the birth event appends the new gain row at the
end while delays are re-sorted (mirrors run_e1_mvp.py exactly); the
calibration mix has no birth track (faithful §11 mirror - birth coverage
comes from Part B); q=8 stride=31 (3.875 samples) is the E5-registered
physical scaling, not the deprecated q=4 stride=31 of 03 §11.2.
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import matplotlib as mpl  # noqa: E402

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from rglg.estimators import (  # noqa: E402
    PrecomputedDictionary,
    least_squares,
    scatter_to_full,
    somp,
    somp_precomputed,
)
from rglg.estimators.reduced_dictionary import local_neighborhood  # noqa: E402
from rglg.estimators.router import (  # noqa: E402
    RouterConfig,
    RouterState,
    local_boundary_atoms,
    rg_lg_somp,
    scout_grid,
)
from rglg.metrics import match_delays_one_to_one, nmse_db  # noqa: E402
from rglg.signal.dictionary import (  # noqa: E402
    build_delay_dictionary,
    delay_grid,
    map_delays_to_nearest_grid,
    restore_physical_coefficients,
)
from rglg.signal.monitor import normalized_monitor_residual  # noqa: E402
from rglg.signal.pilots import (  # noqa: E402
    make_active_indices,
    make_pilot_indices,
    split_fit_monitor_positions,
)
from rglg.signal.synthetic import (  # noqa: E402
    add_scaled_noise,
    ar1_gains,
    complex_normal,
    jitter_delays,
    qpsk_symbols,
    sample_offgrid_delays,
)

SCHEMA_VERSION = "stage3_g1632_tau_precision_v1"
Q_NEW = 8
SCOUT_STRIDE_NEW = 31          # gcd(31, 8) = 1, spacing 3.875 samples
SNR_DB = 15.0
K_BASE = 4
MIN_SEP = 4.0
MIN_JUMP = 10.0

CAL_SEEDS = [211, 223, 227, 229, 233]
CAL_FRAMES_PER_TRACK = 16
CAL_EVENT_FRAME = 8
CAL_TRACK_MIX = ["drift"] * 4 + ["jump"] * 2 + ["death"] + ["multi"]
MONITOR_QUANTILES = [0.80, 0.85, 0.90, 0.95, 0.975, 0.99]
SCOUT_GRID_VALUES = [0.25, 0.5, 0.75, 1.0, 1.5]

VER_SEEDS = [307, 311, 313, 317, 331]
VER_FRAMES_PER_TRACK = 25
VER_EVENT_FRAME = 12
VER_TRACK_MIX = (["drift"] * 5 + ["jump"] * 2 + ["birth"] + ["death"]
                 + ["multi"])  # 10 tracks per rho, 2 per seed
WARMUP_FRAMES = 10

EXPECTATIONS = {
    "new_tau_relative_disaster<=2%": 0.02,
    "new_tau_median_delta<=0.5dB": 0.5,
    "new_tau_event_recall>=80%": 0.80,
    "old_tau_reproduces_alarm(>2%_and_>new_arm)": 0.02,
}


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def main() -> int:
    config = yaml.safe_load(
        (REPO_ROOT / "configs" / "mvp.yaml").read_text("utf-8"))
    ofdm, dic, prop, somp_cfg = (config["ofdm"], config["dictionary"],
                                 config["proposed"], config["somp"])
    nfft = int(ofdm["nfft"])
    n_active = int(ofdm["active_subcarriers"])
    T = int(ofdm["temporal_blocks"])
    ratio = float(ofdm["pilot_ratios"][0])
    length = int(dic["effective_cir_length"])
    rhos = [float(x) for x in config["synthetic"]["rho_gain"]]
    q = Q_NEW
    G = q * length
    radius = q                      # 1 sample, physical width preserved
    expanded_radius = 3 * q         # 3 samples
    controls = {
        "kmax": int(somp_cfg["kmax"]),
        "residual_stop": somp_cfg["residual_stop"],
        "noise_residual_multiplier": float(
            somp_cfg["noise_residual_multiplier"]),
        "min_relative_improvement": float(
            somp_cfg["min_relative_improvement"]),
        "max_condition_number": float(somp_cfg["max_condition_number"]),
    }
    old_tau_monitor = float(prop["tau_monitor"])
    old_tau_scout = float(prop["tau_scout"])

    out_root = REPO_ROOT.parent / "Stage_Output" / "Stage_three" / "prechecks"
    run_id = f"stage3_g1632_tau_precision_{utc_stamp()}"
    out = out_root / run_id
    out.mkdir(parents=True, exist_ok=False)

    # --- frozen q=8 dictionary objects (mirrors run_e5_scale_sweep.py) ---
    active = make_active_indices(nfft, n_active)
    symbols_all = qpsk_symbols(np.random.default_rng(config["seed_list"][0]),
                               n_active)
    pilot_bins = make_pilot_indices(active, ratio, kind=ofdm["pilot_pattern"])
    pos_map = {int(b): i for i, b in enumerate(active)}
    positions = np.asarray([pos_map[int(b)] for b in pilot_bins])
    pilot_symbols = symbols_all[positions]
    fine = delay_grid(length, q)
    A_all, _, scales = build_delay_dictionary(
        pilot_bins, nfft, fine, pilot_symbols=pilot_symbols,
        normalize_columns=True)
    precomputed = PrecomputedDictionary.from_matrix(A_all)
    F_act, _, _ = build_delay_dictionary(
        active, nfft, fine, pilot_symbols=np.ones(active.size, dtype=complex),
        normalize_columns=False)
    fit_pos, mon_pos = split_fit_monitor_positions(
        pilot_bins.size, float(ofdm["monitor_fraction_of_pilots"]))
    A_fit, A_mon = A_all[fit_pos, :], A_all[mon_pos, :]
    precomputed_fit = PrecomputedDictionary.from_matrix(A_fit)
    scout = scout_grid(G, SCOUT_STRIDE_NEW, int(prop["scout_offset"]))

    def refit_cfr(support: np.ndarray, Y_all: np.ndarray) -> np.ndarray:
        coef = least_squares(A_all[:, support], Y_all)
        phys = restore_physical_coefficients(coef, scales[support])
        return F_act @ scatter_to_full(phys, support, G)

    def observe(delays, gains, nz):
        Fa, _, _ = build_delay_dictionary(
            active, nfft, delays,
            pilot_symbols=np.ones(active.size, dtype=complex),
            normalize_columns=False)
        truth = Fa @ gains
        std = complex_normal(nz, (active.size, T))
        _, ns = add_scaled_noise(truth, std, SNR_DB)
        nv = float(ns**2 * np.mean(np.abs(std) ** 2))
        Ap, _, _ = build_delay_dictionary(
            pilot_bins, nfft, delays, pilot_symbols=pilot_symbols,
            normalize_columns=False)
        return truth, Ap @ gains + ns * std[positions, :], nv

    def evolve_gains(ch, gains, rho):
        K_now = gains.shape[0]
        innov = np.sqrt(1 - rho**2) / np.sqrt(K_now)
        cur = rho * gains[:, -1] + innov * complex_normal(ch, K_now)
        new = np.empty((K_now, T), dtype=np.complex128)
        new[:, 0] = cur
        for b in range(1, T):
            cur = rho * cur + innov * complex_normal(ch, K_now)
            new[:, b] = cur
        return new

    def apply_event(ch, delays, gains, kind):
        # Mirrors run_e1_mvp.py event semantics exactly (incl. the recorded
        # birth gain-row ordering behaviour).
        if kind in ("jump", "multi"):
            n_jump = 2 if kind == "multi" else 1
            for j in range(n_jump):
                others = np.delete(delays, j)
                old = float(delays[j])
                for _ in range(1000):
                    c = float(ch.uniform(0, length))
                    if (np.all(np.abs(others - c) >= MIN_SEP)
                            and abs(c - old) >= MIN_JUMP):
                        break
                delays = delays.copy()
                delays[j] = c
        elif kind == "birth":
            for _ in range(1000):
                c = float(ch.uniform(0, length))
                if np.all(np.abs(delays - c) >= MIN_SEP):
                    break
            delays = np.sort(np.append(delays, c))
            newg = complex_normal(ch, T) / np.sqrt(delays.size)
            gains = np.vstack([gains, newg[None, :]])
        elif kind == "death":
            delays = np.delete(delays, 0)
            gains = np.delete(gains, 0, axis=0)
        return delays, gains

    # ------------------------------------------------------------------
    # Part A: §11 calibration mirrored at q=8 (no mvp.yaml write).
    # ------------------------------------------------------------------
    cal_rows: list[dict] = []
    for seed in CAL_SEEDS:
        for rho_i, rho in enumerate(rhos):
            for track_i, kind in enumerate(CAL_TRACK_MIX):
                ch = np.random.default_rng(
                    np.random.SeedSequence([seed, rho_i, track_i, 0]))
                nz = np.random.default_rng(
                    np.random.SeedSequence([seed, rho_i, track_i, 1]))
                delays = sample_offgrid_delays(ch, float(length), K_BASE,
                                               MIN_SEP)
                gains = ar1_gains(ch, K_BASE, T, rho)
                prev_full_support: np.ndarray | None = None
                for f in range(CAL_FRAMES_PER_TRACK):
                    if f > 0:
                        delays = jitter_delays(ch, delays, q, float(length))
                        gains = evolve_gains(ch, gains, rho)
                    is_event = f == CAL_EVENT_FRAME and kind != "drift"
                    if is_event:
                        delays, gains = apply_event(ch, delays, gains, kind)
                    truth, Y_all, nv = observe(delays, gains, nz)
                    Y_fit, Y_mon = Y_all[fit_pos, :], Y_all[mon_pos, :]
                    nc = {**controls, "noise_variance": nv}

                    full = somp_precomputed(Y_all, precomputed, **nc)
                    nmse_full = nmse_db(refit_cfr(full.support, Y_all), truth)

                    if prev_full_support is not None:
                        local = local_neighborhood(prev_full_support, radius,
                                                   G)
                        cand = np.union1d(local, scout)
                        loc = somp(Y_fit, A_fit, candidate=cand, **nc)
                        pred_mon = A_mon[:, loc.support] @ loc.coefficient
                        r_mon = normalized_monitor_residual(Y_mon, pred_mon,
                                                            nv)
                        boundary = local_boundary_atoms(local, G)
                        b_hit = bool(np.isin(loc.support, boundary).any())
                        outside = np.setdiff1d(scout, local)
                        if outside.size and loc.support.size:
                            rp = np.linalg.norm(
                                A_fit[:, outside].conj().T @ loc.residual,
                                axis=1)
                            op = float(np.max(np.linalg.norm(
                                A_fit[:, loc.support].conj().T @ Y_fit,
                                axis=1)))
                            s_score = (float(np.max(rp)) / op if op > 0
                                       else np.inf)
                        else:
                            s_score = float("nan")
                        nmse_local = nmse_db(refit_cfr(loc.support, Y_all),
                                             truth)
                        scout_distance = float(np.min(np.abs(
                            delays.reshape(-1, 1)
                            - (scout / q).reshape(1, -1))))
                        cal_rows.append({
                            "seed": seed, "rho": rho, "track": track_i,
                            "kind": kind, "frame": f, "is_event": is_event,
                            "min_scout_distance_samples": scout_distance,
                            "true_delays": ";".join(
                                f"{v:.6f}" for v in delays),
                            "monitor_residual": r_mon,
                            "scout_score": s_score,
                            "boundary_hit": b_hit,
                            "delta_cfr_db": nmse_local - nmse_full,
                            "local_candidate_ratio": cand.size / G,
                            "nmse_local_db": nmse_local,
                            "nmse_full_db": nmse_full,
                            "absolute_failure_local": bool(nmse_local > -5.0),
                            "absolute_failure_full": bool(nmse_full > -5.0),
                        })
                    prev_full_support = full.support
    cal = pd.DataFrame(cal_rows)
    cal.to_csv(out / "calibration_probe_frames.csv", index=False)

    unsafe_label = (cal.delta_cfr_db > 3.0) | cal.absolute_failure_local
    safe = cal[(~cal.is_event) & (cal.delta_cfr_db <= 0.5)
               & (~cal.absolute_failure_local)]
    if safe.empty:
        raise SystemExit("no safe probe frames at G=1632; "
                         "recalibration FAILED per 03 §11.3")
    tau_monitor_candidates = {
        f"q{quant:g}": float(np.quantile(safe.monitor_residual, quant))
        for quant in MONITOR_QUANTILES
    }

    grid_rows = []
    for q_name, tau_m in tau_monitor_candidates.items():
        for tau_s in SCOUT_GRID_VALUES:
            escalate = ((cal.monitor_residual > tau_m)
                        | (cal.scout_score > tau_s)
                        | cal.boundary_hit
                        | ~np.isfinite(cal.monitor_residual))
            accepted = ~escalate
            n_unsafe = int(unsafe_label.sum())
            false_accept = (float((unsafe_label & accepted).sum()) / n_unsafe
                            if n_unsafe else 0.0)
            events = cal.is_event
            recall = (float((events & escalate).sum()) / int(events.sum())
                      if int(events.sum()) else float("nan"))
            med_delta = (float(cal.loc[accepted, "delta_cfr_db"].median())
                         if int(accepted.sum()) else float("nan"))
            atom_ratio = float(
                np.where(accepted, cal.local_candidate_ratio, 1.0).mean())
            grid_rows.append({
                "tau_monitor_quantile": q_name, "tau_monitor": tau_m,
                "tau_scout": tau_s, "false_accept_rate": false_accept,
                "event_recall": recall,
                "accepted_median_delta_db": med_delta,
                "expected_candidate_ratio": atom_ratio,
                "acceptance_rate": float(accepted.mean()),
                "feasible": bool(false_accept <= 0.02 and recall >= 0.80
                                 and med_delta <= 0.5),
            })
    grid = pd.DataFrame(grid_rows)
    grid.to_csv(out / "calibration_grid.csv", index=False)
    feasible = grid[grid.feasible]
    if feasible.empty:
        raise SystemExit("no feasible (tau_monitor, tau_scout) pair at "
                         "G=1632; recalibration FAILED per 03 §11.3")
    best = feasible.sort_values(
        ["expected_candidate_ratio", "tau_scout"], ascending=[True, False]
    ).iloc[0]
    new_tau_monitor = round(float(best.tau_monitor), 6)
    new_tau_scout = float(best.tau_scout)

    # ------------------------------------------------------------------
    # Part B: 500-frame precision verification, new-tau vs old-tau arms.
    # ------------------------------------------------------------------
    def make_router_config(tau_m, tau_s):
        return RouterConfig(
            radius=radius, expanded_radius=expanded_radius,
            scout_stride=SCOUT_STRIDE_NEW,
            scout_offset=int(prop["scout_offset"]),
            force_full_period=int(prop["force_full_period"]),
            tau_monitor=tau_m, tau_scout=tau_s, somp_controls=controls,
        )

    router_cfg_new = make_router_config(new_tau_monitor, new_tau_scout)
    router_cfg_old = make_router_config(old_tau_monitor, old_tau_scout)
    diag_tol = 1.0 / q

    wrng = np.random.default_rng(999)
    for _ in range(WARMUP_FRAMES):
        d = sample_offgrid_delays(wrng, float(length), K_BASE, MIN_SEP)
        g = ar1_gains(wrng, K_BASE, T, rhos[-1])
        _, Yw, nvw = observe(d, g, wrng)
        somp_precomputed(Yw, precomputed,
                         **{**controls, "noise_variance": nvw})

    rows: list[dict] = []
    for rho_i, rho in enumerate(rhos):
        for track_i, kind in enumerate(VER_TRACK_MIX):
            seed = VER_SEEDS[track_i // 2]
            ch = np.random.default_rng(
                np.random.SeedSequence([seed, rho_i, track_i, 40]))
            nz = np.random.default_rng(
                np.random.SeedSequence([seed, rho_i, track_i, 41]))
            delays = sample_offgrid_delays(ch, float(length), K_BASE, MIN_SEP)
            gains = ar1_gains(ch, K_BASE, T, rho)
            rd_support: np.ndarray | None = None
            state_new = RouterState()
            state_old = RouterState()
            for f in range(VER_FRAMES_PER_TRACK):
                if f > 0:
                    delays = jitter_delays(ch, delays, q, float(length))
                    gains = evolve_gains(ch, gains, rho)
                is_event = f == VER_EVENT_FRAME and kind != "drift"
                if is_event:
                    delays, gains = apply_event(ch, delays, gains, kind)
                truth, Y_all, nv = observe(delays, gains, nz)
                Y_fit, Y_mon = Y_all[fit_pos, :], Y_all[mon_pos, :]
                nc = {**controls, "noise_variance": nv}

                t0 = time.perf_counter_ns()
                full = somp_precomputed(Y_all, precomputed, **nc)
                t_full = time.perf_counter_ns() - t0
                full_cfr = refit_cfr(full.support, Y_all)
                nm_full = nmse_db(full_cfr, truth)

                t0 = time.perf_counter_ns()
                if rd_support is None:
                    rd_res, rd_csize = full, G
                else:
                    cand = local_neighborhood(rd_support, radius, G)
                    rd_res = somp_precomputed(
                        Y_all, precomputed, candidate=cand, **nc)
                    rd_csize = int(cand.size)
                t_rd = time.perf_counter_ns() - t0
                rd_support = rd_res.support

                t0 = time.perf_counter_ns()
                h_new, state_new, audit_new = rg_lg_somp(
                    Y_fit, Y_mon, Y_all, A_fit, A_mon, A_all, scales,
                    state_new, router_cfg_new, nv,
                    precomputed_fit=precomputed_fit)
                t_new = time.perf_counter_ns() - t0

                t0 = time.perf_counter_ns()
                h_old, state_old, audit_old = rg_lg_somp(
                    Y_fit, Y_mon, Y_all, A_fit, A_mon, A_all, scales,
                    state_old, router_cfg_old, nv,
                    precomputed_fit=precomputed_fit)
                t_old = time.perf_counter_ns() - t0

                _, true_grid, _ = map_delays_to_nearest_grid(delays, q, G)
                ocand = local_neighborhood(true_grid, radius, G)
                t0 = time.perf_counter_ns()
                orc = somp_precomputed(Y_all, precomputed, candidate=ocand,
                                       **nc)
                t_orc = time.perf_counter_ns() - t0

                for method, sup, cfr, csize, tns, audit in (
                    ("Full-SOMP", full.support, full_cfr, G, t_full, None),
                    ("Fixed-RD-SOMP", rd_res.support,
                     refit_cfr(rd_res.support, Y_all), rd_csize, t_rd, None),
                    ("RG-LG-new-tau", audit_new["support"], F_act @ h_new,
                     audit_new["candidate_size"], t_new, audit_new),
                    ("RG-LG-old-tau", audit_old["support"], F_act @ h_old,
                     audit_old["candidate_size"], t_old, audit_old),
                    ("Oracle-RD-SOMP", orc.support,
                     refit_cfr(orc.support, Y_all), int(ocand.size), t_orc,
                     None),
                ):
                    nm = nmse_db(cfr, truth)
                    row = {
                        "seed": seed, "rho": rho, "track": track_i,
                        "kind": kind, "frame": f, "method": method,
                        "nmse_db": nm, "delta_vs_full_db": nm - nm_full,
                        "candidate_ratio": csize / G,
                        "latency_ns": int(tns),
                        "recall_diag": match_delays_one_to_one(
                            sup / q, delays, diag_tol)["recall"],
                        "absolute_failure": bool(nm > -5.0),
                        "is_event": is_event,
                    }
                    if audit is not None:
                        row.update({
                            "mode": audit["mode"],
                            "escalated": audit["mode"] != "local",
                            "hard_fallback": audit["hard_fallback"],
                            "monitor_residual": audit["monitor_residual"],
                            "scout_score": audit["scout_score"],
                            "boundary_hit": audit["boundary_hit"],
                            "scout_hit": audit["scout_hit"],
                            "final_noise_consistent":
                                audit["final_noise_consistent"],
                            "stop_reason": audit["stop_reason"],
                        })
                    rows.append(row)
    raw = pd.DataFrame(rows)
    raw.to_csv(out / "verification_frame_results.csv", index=False)

    fu = raw[raw.method == "Full-SOMP"]

    def arm_metrics(name: str) -> dict:
        sub = raw[raw.method == name]
        metrics = {
            "median_delta_db": float(sub.delta_vs_full_db.median()),
            "relative_disaster_rate": float(
                (sub.delta_vs_full_db > 3.0).mean()),
            "absolute_failure_rate": float(sub.absolute_failure.mean()),
            "mean_candidate_ratio": float(sub.candidate_ratio.mean()),
            "median_latency_ratio": float(
                sub.latency_ns.median() / fu.latency_ns.median()),
            "median_recall_diag": float(sub.recall_diag.median()),
        }
        if "mode" in sub.columns and sub["mode"].notna().any():
            metrics["mode_counts"] = (
                sub["mode"].value_counts().astype(int).to_dict())
            ev = sub[sub.is_event.astype(bool)]
            metrics["event_escalation_recall"] = (
                float(ev.escalated.astype(bool).mean()) if len(ev)
                else float("nan"))
        return metrics

    arms = {name: arm_metrics(name) for name in (
        "Full-SOMP", "Fixed-RD-SOMP", "RG-LG-new-tau", "RG-LG-old-tau",
        "Oracle-RD-SOMP")}

    new_arm = arms["RG-LG-new-tau"]
    old_arm = arms["RG-LG-old-tau"]
    expectation_results = {
        "new_tau_relative_disaster<=2%":
            new_arm["relative_disaster_rate"]
            <= EXPECTATIONS["new_tau_relative_disaster<=2%"],
        "new_tau_median_delta<=0.5dB":
            new_arm["median_delta_db"]
            <= EXPECTATIONS["new_tau_median_delta<=0.5dB"],
        "new_tau_event_recall>=80%":
            new_arm["event_escalation_recall"]
            >= EXPECTATIONS["new_tau_event_recall>=80%"],
        "old_tau_reproduces_alarm(>2%_and_>new_arm)":
            old_arm["relative_disaster_rate"]
            > EXPECTATIONS["old_tau_reproduces_alarm(>2%_and_>new_arm)"]
            and old_arm["relative_disaster_rate"]
            > new_arm["relative_disaster_rate"],
    }
    new_arm_ok = all(v for k, v in expectation_results.items()
                     if k.startswith("new_tau"))
    alarm_reproduced = expectation_results[
        "old_tau_reproduces_alarm(>2%_and_>new_arm)"]
    if new_arm_ok and alarm_reproduced:
        attribution = "tau_miscalibration_confirmed"
    elif new_arm_ok:
        attribution = ("inconclusive_alarm_not_reproduced: a follow-up arm "
                       "at the E5 caliber (50-frame tracks, event@25) is "
                       "required before any small-sample-noise conclusion")
    else:
        attribution = ("structural_problem_suspected: investigate "
                       "parameters -> papers -> code before concluding")
    expectations_met = new_arm_ok

    summary = {
        "schema_version": SCHEMA_VERSION, "run_id": run_id,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": ("attribute the E5 q=8 precision alarm: tau "
                    "mis-calibration vs structural; PRECHECK, no v6 gate "
                    "implication; mvp.yaml untouched"),
        "scale": {
            "q": q, "G": G, "radius_cells": radius,
            "radius_samples": radius / q,
            "expanded_radius_cells": expanded_radius,
            "scout_stride": SCOUT_STRIDE_NEW,
            "scout_spacing_samples": SCOUT_STRIDE_NEW / q,
            "force_full_period": int(prop["force_full_period"]),
        },
        "calibration": {
            "seeds": CAL_SEEDS,
            "probe_frames": len(cal),
            "event_frames": int(cal.is_event.sum()),
            "tau_monitor_candidates": tau_monitor_candidates,
            "selected": {
                "tau_monitor": new_tau_monitor,
                "tau_monitor_quantile": str(best.tau_monitor_quantile),
                "tau_scout": new_tau_scout,
                "false_accept_rate": float(best.false_accept_rate),
                "event_recall": float(best.event_recall),
                "accepted_median_delta_db": float(
                    best.accepted_median_delta_db),
                "expected_candidate_ratio": float(
                    best.expected_candidate_ratio),
            },
            "old_tau_for_control_arm": {
                "tau_monitor": old_tau_monitor, "tau_scout": old_tau_scout,
                "source": "mvp.yaml (G=816 v6 calibration, frozen)",
            },
            "absolute_failure_rates": {
                "local": float(cal.absolute_failure_local.mean()),
                "full": float(cal.absolute_failure_full.mean()),
                "unsafe_abs_or_rel_frames": int(unsafe_label.sum()),
            },
            "scout_audit": {
                "min_distance_median_samples": float(
                    cal.min_scout_distance_samples.median()),
                "min_distance_p90_samples": float(
                    cal.min_scout_distance_samples.quantile(0.90)),
                "min_distance_max_samples": float(
                    cal.min_scout_distance_samples.max()),
                "scout_score_max_observed": float(cal.scout_score.max()),
                "tau_scout_feasible_tie_count": int(
                    (feasible.expected_candidate_ratio
                     == float(best.expected_candidate_ratio)).sum()),
                "identifiability_note": (
                    "if all grid values are feasible and tied, the "
                    "calibration set never approached the scout channel; "
                    "tie-break takes the largest (most conservative) value"),
            },
            "latency_constraint_note": (
                "§11.3 item 5 (median CPU latency below full-SOMP) is "
                "closed by Part B's measured median_latency_ratio for the "
                "new-tau arm (expected <1); Part A uses the candidate-ratio "
                "proxy exactly as the G=816 calibration did."),
        },
        "verification": {
            "seeds": VER_SEEDS,
            "seed_provenance": (
                "seed integers shared with precheck_stage3_router_rescue_"
                "h1h4 (its SeedSequence suffixes 0/1); this script uses "
                "suffixes 40/41, so the random streams are independent - "
                "'fresh integers' is NOT claimed"),
            "frames": int(len(fu)),
            "event_frames": int(
                (fu.is_event.astype(bool)).sum()),
            "tracks_per_rho": len(VER_TRACK_MIX),
            "track_mix_per_rho": VER_TRACK_MIX,
            "frames_per_track": VER_FRAMES_PER_TRACK,
            "event_frame": VER_EVENT_FRAME,
            "arms": arms,
        },
        "pre_registered_expectations": EXPECTATIONS,
        "expectation_results": expectation_results,
        "expectations_met": bool(expectations_met),
        "attribution": attribution,
        "notes": [
            "mvp.yaml is NOT modified; the G=1632 taus live only in this "
            "run directory (v6 G=816 protocol stays frozen).",
            "per-frame jitter is Uniform[-1/q,1/q] samples by registration "
            "- physical drift at q=8 is half of q=4.",
            "birth-event gain-row ordering mirrors run_e1_mvp.py exactly "
            "(recorded generator behaviour, kept for comparability).",
            "fit-Gram cache at G=1632 needs ~40 MiB (4x the G=816 case).",
            "latency ratios here are diagnostics, not the §17 E5 protocol: "
            "Fixed-RD/Oracle use the precomputed path (E1 uses reference "
            "somp), the Fixed-RD first frame reuses the full result inside "
            "the timer, and warmup is 10 frames (E1 uses 20) - do not "
            "compare these ratios with E1/E5 numbers.",
            "recall_diag tolerance is 1/q = 0.125 samples at q=8, twice as "
            "strict as the G=816 runs - not comparable across scales.",
            "Part A probe streams reuse the G=816 calibration SeedSequence "
            "prefixes, so probe realisations are aligned with the original "
            "calibration by design (only jitter amplitude scales with q).",
        ],
    }
    (out / "precision_summary.json").write_text(
        json.dumps(summary, indent=2), "utf-8")

    mpl.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei",
                                       "DejaVu Sans"]
    mpl.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.6),
                             constrained_layout=True)
    ax = axes[0]
    safe_r = cal.loc[~unsafe_label, "monitor_residual"]
    unsafe_r = cal.loc[unsafe_label, "monitor_residual"]
    bins = np.geomspace(max(1e-2, float(cal.monitor_residual.min())),
                        float(cal.monitor_residual.max()) + 1, 40)
    ax.hist(safe_r, bins=bins, alpha=0.7, color="#2D5FA8",
            label="safe (Δ≤3 dB)")
    ax.hist(unsafe_r, bins=bins, alpha=0.7, color="#B4540A",
            label="unsafe (Δ>3 dB)")
    ax.axvline(new_tau_monitor, color="#1B7F5C", linewidth=2, linestyle="--",
               label=f"new tau_monitor={new_tau_monitor:.3f}")
    ax.axvline(old_tau_monitor, color="#B4540A", linewidth=2, linestyle=":",
               label=f"old tau_monitor={old_tau_monitor:.3f}")
    ax.set_xscale("log")
    ax.set_xlabel("monitor 残差 r (G=1632 标定探针)")
    ax.set_ylabel("帧数")
    ax.set_title("G=1632 monitor 残差分布与新旧阈值")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    names = ["RG-LG-new-tau", "RG-LG-old-tau", "Fixed-RD-SOMP"]
    dis = [arms[n]["relative_disaster_rate"] * 100 for n in names]
    colors = ["#1B7F5C", "#B4540A", "#5A6B7A"]
    ax.bar(range(len(names)), dis, color=colors)
    ax.axhline(2.0, color="#B4540A", linestyle="--", label="预期 ≤2%")
    ax.set_xticks(range(len(names)),
                  ["新 tau", "旧 tau(G=816)", "Fixed-RD"])
    ax.set_ylabel("相对灾难率 (%)")
    ax.set_title(f"500 帧验证:灾难率对比 (G={G})")
    for i, v in enumerate(dis):
        ax.text(i, v, f"{v:.1f}%", ha="center", va="bottom", fontsize=9)
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.3, axis="y")

    ax = axes[2]
    for name, color in (("RG-LG-new-tau", "#1B7F5C"),
                        ("RG-LG-old-tau", "#B4540A")):
        sub = raw[raw.method == name]
        ax.scatter(sub.monitor_residual, sub.delta_vs_full_db, s=12,
                   alpha=0.5, color=color, label=name)
    ax.axvline(new_tau_monitor, color="#1B7F5C", linestyle="--", linewidth=1)
    ax.axvline(old_tau_monitor, color="#B4540A", linestyle=":", linewidth=1)
    ax.axhline(3.0, color="#5A6B7A", linewidth=0.8, linestyle="--")
    ax.set_xlabel("monitor 残差")
    ax.set_ylabel("ΔNMSE vs Full (dB)")
    ax.set_title("验证帧:残差 vs 精度损失")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.suptitle(f"G=1632 tau 重标定 + 精度复核预检 — {run_id}", fontsize=11)
    fig.savefig(out / "precision_precheck.png", dpi=160)

    print(f"[G1632] run_id={run_id}")
    print(f"[G1632] calibration: tau_monitor={new_tau_monitor:.4f} "
          f"({best.tau_monitor_quantile}), tau_scout={new_tau_scout:g}, "
          f"FAR={float(best.false_accept_rate):.4f}, "
          f"recall={float(best.event_recall):.3f}, "
          f"E[cand]={float(best.expected_candidate_ratio):.3f}")
    for name in ("RG-LG-new-tau", "RG-LG-old-tau", "Fixed-RD-SOMP"):
        m = arms[name]
        recall = m.get("event_escalation_recall", float("nan"))
        print(f"[G1632] {name}: disaster={m['relative_disaster_rate']:.3f}, "
              f"delta={m['median_delta_db']:.3f} dB, "
              f"cand={m['mean_candidate_ratio']:.3f}, "
              f"lat_ratio={m['median_latency_ratio']:.3f}, "
              f"recall={recall}")
    print(f"[G1632] expectations_met={expectations_met}")
    print(f"[G1632] attribution={attribution}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
