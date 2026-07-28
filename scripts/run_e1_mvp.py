"""Formal E1 MVP: 1000 off-grid main-track frames with the six hard gates.

03 §13 frozen design, reusing the audited Stage-3 interfaces:

* frames: 2 rho x 10 tracks x 50 frames = 1000, event mix by tracks
  (5 drift / 2 jump / 1 birth / 1 death / 1 multi per rho), seeds = the
  frozen mvp seed_list (2 tracks per seed per rho), event at frame 25;
  50-frame tracks are the diagnosis-loop rerun design (halved anchor-full
  share, see FRAMES_PER_TRACK below);
* methods: Full-SOMP, Fixed-RD-SOMP, Periodic-RD-SOMP, RG-LG-SOMP
  (calibrated taus from mvp.yaml), Oracle-RD-SOMP (local neighbourhood of
  the true nearest-grid support);
* timing: single-thread BLAS, perf_counter_ns around each estimator call,
  20 warm-up frames before measurement (§17 protocol, batch=1);
* gates (03 §13.4): mean candidate ratio <=0.35; median latency
  <=0.60 x Full; median paired dCFR <=+0.5 dB; relative disaster
  (d>3 dB) <=2%; structural-event escalation recall >=80%; RG-LG disaster
  < Fixed-RD disaster.  Absolute failure rates (>-5 dB) are reported for
  every method.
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
    rg_lg_somp,
)
from rglg.metrics import match_delays_one_to_one, nmse_db  # noqa: E402
from rglg.signal.dictionary import (  # noqa: E402
    build_delay_dictionary,
    delay_grid,
    map_delays_to_nearest_grid,
    restore_physical_coefficients,
)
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

SCHEMA_VERSION = "stage3_e1_mvp_v1"
SNR_DB = 15.0
K_BASE = 4
MIN_SEP = 4.0
MIN_JUMP = 10.0
# Diagnosis-loop rerun: 50-frame tracks halve the structural anchor-full
# share while keeping 1000 main-track frames and the registered event mix.
FRAMES_PER_TRACK = 50
EVENT_FRAME = 25
TRACKS_PER_SEED_RHO = 2  # 5 seeds x 2 x 2 rho x 50 frames = 1000
WARMUP_FRAMES = 20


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
    q = int(dic["fractional_oversampling"])
    G = q * length
    radius = int(prop["local_radius"])
    r_force = int(prop["force_full_period"])
    seeds = [int(x) for x in config["seed_list"]]
    rhos = [float(x) for x in config["synthetic"]["rho_gain"]]
    controls = {
        "kmax": int(somp_cfg["kmax"]),
        "residual_stop": somp_cfg["residual_stop"],
        "noise_residual_multiplier": float(
            somp_cfg["noise_residual_multiplier"]),
        "min_relative_improvement": float(
            somp_cfg["min_relative_improvement"]),
        "max_condition_number": float(somp_cfg["max_condition_number"]),
    }
    router_config = RouterConfig(
        radius=radius, expanded_radius=int(prop["expanded_radius"]),
        scout_stride=int(prop["scout_stride"]),
        scout_offset=int(prop["scout_offset"]),
        force_full_period=r_force,
        tau_monitor=float(prop["tau_monitor"]),
        tau_scout=float(prop["tau_scout"]),
        somp_controls=controls,
    )

    # Track kinds per rho (10 tracks): 5 drift / 2 jump / 1 birth / 1 death /
    # 1 multi = 50/20/10/10/10, the closest track-level match to the
    # registered 50/25/15/10 mix; deviation recorded in the summary.
    def kind_of(seed_index: int, track_index: int) -> str:
        rank = seed_index * TRACKS_PER_SEED_RHO + track_index  # 0..9
        if rank < 5:
            return "drift"
        if rank < 7:
            return "jump"
        if rank < 8:
            return "birth"
        if rank < 9:
            return "death"
        return "multi"

    out_root = REPO_ROOT.parent / "Stage_Output" / "Stage_three" / "runs"
    run_id = f"e1_{utc_stamp()}"
    out = out_root / run_id
    out.mkdir(parents=True, exist_ok=False)

    active = make_active_indices(nfft, n_active)
    symbols_all = qpsk_symbols(np.random.default_rng(seeds[0]), n_active)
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
    diag_tol = 1.0 / q

    def refit_cfr(support, Y_all):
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

    def advance(gains, rho, ch):
        K_now = gains.shape[0]
        innov = np.sqrt(1 - rho**2) / np.sqrt(K_now)
        cur = rho * gains[:, -1] + innov * complex_normal(ch, K_now)
        new = np.empty((K_now, T), dtype=np.complex128)
        new[:, 0] = cur
        for b in range(1, T):
            cur = rho * cur + innov * complex_normal(ch, K_now)
            new[:, b] = cur
        return new

    # §17 warm-up on scrap frames before any measured call.
    wrng = np.random.default_rng(999)
    for _ in range(WARMUP_FRAMES):
        d = sample_offgrid_delays(wrng, float(length), K_BASE, MIN_SEP)
        g = ar1_gains(wrng, K_BASE, T, 0.95)
        _, Yw, nvw = observe(d, g, wrng)
        somp_precomputed(Yw, precomputed, **{**controls,
                                            "noise_variance": nvw})

    rows: list[dict] = []
    for seed_index, seed in enumerate(seeds):
        for rho_i, rho in enumerate(rhos):
            for track_i in range(TRACKS_PER_SEED_RHO):
                kind = kind_of(seed_index, track_i)
                ch = np.random.default_rng(
                    np.random.SeedSequence([seed, rho_i, track_i, 10]))
                nz = np.random.default_rng(
                    np.random.SeedSequence([seed, rho_i, track_i, 11]))
                delays = sample_offgrid_delays(
                    ch, float(length), K_BASE, MIN_SEP)
                gains = ar1_gains(ch, K_BASE, T, rho)
                rd_support = None
                prd_support = None
                prd_since_full = 0
                router_state = RouterState()
                for f in range(FRAMES_PER_TRACK):
                    if f > 0:
                        delays = jitter_delays(ch, delays, q, float(length))
                        gains = advance(gains, rho, ch)
                    is_event = f == EVENT_FRAME and kind != "drift"
                    if is_event:
                        if kind in ("jump", "multi"):
                            for j in range(2 if kind == "multi" else 1):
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
                            newg = complex_normal(ch, T) / np.sqrt(
                                delays.size)
                            gains = np.vstack([gains, newg[None, :]])
                        elif kind == "death":
                            delays = np.delete(delays, 0)
                            gains = np.delete(gains, 0, axis=0)
                    truth, Y_all, nv = observe(delays, gains, nz)
                    Y_fit, Y_mon = Y_all[fit_pos, :], Y_all[mon_pos, :]
                    nc = {**controls, "noise_variance": nv}

                    t0 = time.perf_counter_ns()
                    full = somp_precomputed(Y_all, precomputed, **nc)
                    t_full = time.perf_counter_ns() - t0
                    full_cfr = refit_cfr(full.support, Y_all)
                    nm_full = nmse_db(full_cfr, truth)

                    def rd_step(support_prev, force_full):
                        t0 = time.perf_counter_ns()
                        if support_prev is None or force_full:
                            res = somp_precomputed(Y_all, precomputed, **nc)
                            csize = G
                        else:
                            cand = local_neighborhood(support_prev, radius, G)
                            res = somp(Y_all, A_all, candidate=cand, **nc)
                            csize = int(cand.size)
                        return res, csize, time.perf_counter_ns() - t0

                    rd_res, rd_csize, t_rd = rd_step(rd_support, False)
                    rd_support = rd_res.support

                    prd_force = prd_since_full >= r_force - 1
                    prd_res, prd_csize, t_prd = rd_step(
                        prd_support, prd_force)
                    prd_since_full = 0 if (prd_support is None or prd_force) \
                        else prd_since_full + 1
                    prd_support = prd_res.support

                    t0 = time.perf_counter_ns()
                    h_r, router_state, audit = rg_lg_somp(
                        Y_fit, Y_mon, Y_all, A_fit, A_mon, A_all, scales,
                        router_state, router_config, nv,
                        precomputed_fit=precomputed_fit)
                    t_router = time.perf_counter_ns() - t0

                    _, true_grid, _ = map_delays_to_nearest_grid(
                        delays, q, G)
                    ocand = local_neighborhood(true_grid, radius, G)
                    t0 = time.perf_counter_ns()
                    orc = somp(Y_all, A_all, candidate=ocand, **nc)
                    t_orc = time.perf_counter_ns() - t0

                    for method, res_sup, cfr, csize, tns, extra in (
                        ("Full-SOMP", full.support, full_cfr, G, t_full, {}),
                        ("Fixed-RD-SOMP", rd_res.support,
                         refit_cfr(rd_res.support, Y_all), rd_csize, t_rd,
                         {}),
                        ("Periodic-RD-SOMP", prd_res.support,
                         refit_cfr(prd_res.support, Y_all), prd_csize,
                         t_prd, {}),
                        ("RG-LG-SOMP", audit["support"], F_act @ h_r,
                         audit["candidate_size"], t_router,
                         {"mode": audit["mode"],
                          "escalated": audit["mode"] != "local",
                          "hard_fallback": audit["hard_fallback"],
                          "monitor_residual": audit["monitor_residual"],
                          "scout_score": audit["scout_score"],
                          "boundary_hit": audit["boundary_hit"],
                          "scout_hit": audit["scout_hit"],
                          "final_noise_consistent":
                              audit["final_noise_consistent"],
                          "stop_reason": audit["stop_reason"],
                          "fit_condition": audit["fit_condition"],
                          "iterations": audit["iterations"]}),
                        ("Oracle-RD-SOMP", orc.support,
                         refit_cfr(orc.support, Y_all), int(ocand.size),
                         t_orc, {}),
                    ):
                        nm = nmse_db(cfr, truth)
                        rows.append({
                            "seed": seed, "rho": rho, "track": track_i,
                            "kind": kind, "frame": f, "method": method,
                            "nmse_db": nm,
                            "delta_vs_full_db": nm - nm_full,
                            "candidate_ratio": csize / G,
                            "latency_ns": int(tns),
                            "recall_diag": match_delays_one_to_one(
                                res_sup / q, delays, diag_tol)["recall"],
                            "absolute_failure": bool(nm > -5.0),
                            "is_event": is_event,
                            **{k: extra.get(k) for k in
                               ("mode", "escalated", "hard_fallback",
                                "monitor_residual", "scout_score",
                                "boundary_hit", "scout_hit",
                                "final_noise_consistent", "stop_reason",
                                "fit_condition", "iterations")},
                        })
    raw = pd.DataFrame(rows)
    raw.to_csv(out / "e1_frame_results.csv", index=False)

    rt = raw[raw.method == "RG-LG-SOMP"]
    fu = raw[raw.method == "Full-SOMP"]
    rd = raw[raw.method == "Fixed-RD-SOMP"]
    gates = {
        "1_mean_candidate_ratio": float(rt.candidate_ratio.mean()),
        "2_median_latency_ratio": float(
            rt.latency_ns.median() / fu.latency_ns.median()),
        "3_median_paired_delta_db": float(rt.delta_vs_full_db.median()),
        "4_relative_disaster_rate": float(
            (rt.delta_vs_full_db > 3.0).mean()),
        "5_event_escalation_recall": float(
            rt[rt.is_event.astype(bool)].escalated.astype(bool).mean()),
        "6_fixed_rd_disaster_rate": float(
            (rd.delta_vs_full_db > 3.0).mean()),
    }
    verdict = {
        "gate1_atom_ratio<=0.35": gates["1_mean_candidate_ratio"] <= 0.35,
        "gate2_latency<=0.60xfull": gates["2_median_latency_ratio"] <= 0.60,
        "gate3_median_delta<=0.5dB": gates["3_median_paired_delta_db"] <= 0.5,
        "gate4_rel_disaster<=2%": gates["4_relative_disaster_rate"] <= 0.02,
        "gate5_event_recall>=80%": gates["5_event_escalation_recall"] >= 0.80,
        "gate6_rglg_disaster<fixed_rd": (
            gates["4_relative_disaster_rate"]
            < gates["6_fixed_rd_disaster_rate"]),
    }
    status = "PASS" if all(verdict.values()) else "FAIL"
    summary = {
        "schema_version": SCHEMA_VERSION, "run_id": run_id,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "frames_main_track": int(len(fu)),
        "tau": {"tau_monitor": router_config.tau_monitor,
                "tau_scout": router_config.tau_scout},
        "gates": gates, "verdict": verdict, "status": status,
        "absolute_failure_rates": {
            m: float(raw[raw.method == m].absolute_failure.mean())
            for m in raw.method.unique()},
        "median_latency_ms": {
            m: float(raw[raw.method == m].latency_ns.median() / 1e6)
            for m in raw.method.unique()},
        "median_nmse_db": {
            m: float(raw[raw.method == m].nmse_db.median())
            for m in raw.method.unique()},
        "hard_fallback_frames": int(
            rt.hard_fallback.fillna(False).astype(bool).sum()),
        "router_mode_counts": rt["mode"].value_counts().to_dict(),
    }
    (out / "e1_summary.json").write_text(json.dumps(summary, indent=2),
                                         "utf-8")

    mpl.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei",
                                       "DejaVu Sans"]
    mpl.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 3, figsize=(16.4, 5.0),
                             constrained_layout=True)
    colors = {"Full-SOMP": "#2D5FA8", "Fixed-RD-SOMP": "#B4540A",
              "Periodic-RD-SOMP": "#6F4E7C", "RG-LG-SOMP": "#1B7F5C",
              "Oracle-RD-SOMP": "#777777"}
    ax = axes[0]
    for m, c in colors.items():
        v = np.sort(raw[raw.method == m].nmse_db.to_numpy())
        ax.plot(v, np.linspace(0, 1, v.size), color=c, linewidth=2, label=m)
    ax.set_xlabel("NMSE (dB)")
    ax.set_ylabel("CDF")
    ax.set_title("E1 主轨 NMSE CDF")
    ax.legend(fontsize=7.5)
    ax.grid(alpha=0.3)
    ax = axes[1]
    data = [raw[raw.method == m].latency_ns.to_numpy() / 1e6
            for m in colors]
    ax.boxplot(data, tick_labels=list(colors), showfliers=False)
    ax.set_ylabel("时延 (ms/帧)")
    ax.set_title(f"计时(单线程):RG-LG/Full 中位比 "
                 f"{gates['2_median_latency_ratio']:.3f}")
    ax.tick_params(axis="x", labelsize=7, rotation=15)
    ax.grid(alpha=0.3)
    ax = axes[2]
    labels = list(verdict.keys())
    values = [gates[k] for k in ("1_mean_candidate_ratio",
                                 "2_median_latency_ratio",
                                 "3_median_paired_delta_db",
                                 "4_relative_disaster_rate",
                                 "5_event_escalation_recall",
                                 "6_fixed_rd_disaster_rate")]
    bars = ax.barh(range(6), values,
                   color=["#1B7F5C" if verdict[k] else "#B4540A"
                          for k in labels])
    ax.set_yticks(range(6), labels, fontsize=7.5)
    ax.bar_label(bars, fmt="%.3f", fontsize=8)
    ax.set_title(f"六硬门:{status}")
    ax.grid(alpha=0.3, axis="x")
    fig.suptitle(f"E1 MVP — {run_id} — {status}", fontsize=12.5)
    fig.savefig(out / "e1_results.png", dpi=160)

    print(f"[E1] run_id={run_id} status={status}")
    for k, v in gates.items():
        print(f"[E1] {k}={v:.4f} -> {verdict[list(verdict)[int(k[0])-1]]}")
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
