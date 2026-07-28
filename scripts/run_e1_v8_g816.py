"""Formal v8 E1 at G=816: 1000 off-grid frames, revised escalation semantics.

Pre-registration: docs/protocol_v8_escalation.md (frozen before this run).

Structure mirrors run_e1_mvp.py bit-for-bit (q=4/G=816, radius=4, stride=15,
offset=1, R_force=16, 2 rho x 10 tracks x 50 frames, event@25, mvp seeds,
20 warm-up frames, single-thread BLAS, perf_counter_ns).  Pre-registered
deltas only:

* router semantics: ``boundary_escalates=False`` (audit-only) and the
  decoupled, calibrated ``state_noise_multiplier``;
* taus from configs/v8_escalation.yaml (v8 calibration writer);
* v7 label system at the anchor scale: the anchor IS the same-scale full,
  so ``delta_anchor == delta_same`` and ``anchored_disaster ==
  absolute_failure OR delta_same>3`` (stricter than the v6 gate4 label);
* gate battery mirrors protocol_v7_aperture.md §4 with 3b==3a degenerate.
"""

from __future__ import annotations

import argparse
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

SCHEMA_VERSION = "stage3_e1_v8_g816_v1"
SNR_DB = 15.0
K_BASE = 4
MIN_SEP = 4.0
MIN_JUMP = 10.0
FRAMES_PER_TRACK = 50
EVENT_FRAME = 25
TRACKS_PER_SEED_RHO = 2
WARMUP_FRAMES = 20
RESCUE_KINDS = ("jump", "birth", "multi")
AUDIT_KEYS = ("mode", "hard_fallback", "monitor_residual", "scout_score",
              "boundary_hit", "scout_hit", "final_noise_consistent",
              "state_inherit_ok", "stop_reason", "fit_condition",
              "iterations")


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def kind_of(seed_index: int, track_index: int) -> str:
    rank = seed_index * TRACKS_PER_SEED_RHO + track_index
    if rank < 5:
        return "drift"
    if rank < 7:
        return "jump"
    if rank < 8:
        return "birth"
    if rank < 9:
        return "death"
    return "multi"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true",
                        help="1 seed, 10-frame tracks; pipeline check only")
    args = parser.parse_args()

    config = yaml.safe_load(
        (REPO_ROOT / "configs" / "mvp.yaml").read_text("utf-8"))
    v8 = yaml.safe_load(
        (REPO_ROOT / "configs" / "v8_escalation.yaml").read_text("utf-8"))
    if (v8["calibrated"]["tau_monitor"] is None
            or v8["semantics"]["state_noise_multiplier"] is None):
        raise SystemExit("v8 constants are uncalibrated; run "
                         "calibrate_stage3_v8_g816.py first")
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
    abs_fail_db = float(v8["aperture"]["absolute_failure_db"])
    rel_db = float(v8["aperture"]["relative_disaster_db"])
    seeds = [int(x) for x in config["seed_list"]]
    rhos = [float(x) for x in config["synthetic"]["rho_gain"]]
    frames_per_track = 10 if args.smoke else FRAMES_PER_TRACK
    event_frame = 5 if args.smoke else EVENT_FRAME
    if args.smoke:
        seeds = seeds[:1]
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
        tau_monitor=float(v8["calibrated"]["tau_monitor"]),
        tau_scout=float(v8["calibrated"]["tau_scout"]),
        somp_controls=controls,
        boundary_escalates=bool(v8["semantics"]["boundary_escalates"]),
        state_noise_multiplier=float(
            v8["semantics"]["state_noise_multiplier"]),
    )

    out_root = REPO_ROOT.parent / "Stage_Output" / "Stage_three" / "runs"
    run_id = ("e1_v8_g816_" + ("smoke_" if args.smoke else "")
              + utc_stamp())
    out = out_root / run_id
    out.mkdir(parents=True, exist_ok=False)

    active = make_active_indices(nfft, n_active)
    symbols_all = qpsk_symbols(
        np.random.default_rng(int(config["seed_list"][0])), n_active)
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
                for f in range(frames_per_track):
                    if f > 0:
                        delays = jitter_delays(ch, delays, q, float(length))
                        gains = advance(gains, rho, ch)
                    is_event = f == event_frame and kind != "drift"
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
                         {key: audit[key] for key in AUDIT_KEYS}
                         | {"escalated": audit["mode"] != "local"}),
                        ("Oracle-RD-SOMP", orc.support,
                         refit_cfr(orc.support, Y_all), int(ocand.size),
                         t_orc, {}),
                    ):
                        nm = nmse_db(cfr, truth)
                        d_same = nm - nm_full
                        abs_fail = bool(nm > abs_fail_db)
                        rows.append({
                            "seed": seed, "rho": rho, "track": track_i,
                            "kind": kind, "frame": f, "method": method,
                            "nmse_db": nm,
                            "delta_same_db": d_same,
                            "absolute_failure": abs_fail,
                            "anchored_disaster": bool(
                                abs_fail or d_same > rel_db),
                            "candidate_ratio": csize / G,
                            "latency_ns": int(tns),
                            "recall_diag": match_delays_one_to_one(
                                res_sup / q, delays, diag_tol)["recall"],
                            "is_event": is_event,
                            **{k: extra.get(k) for k in
                               (*AUDIT_KEYS, "escalated")},
                        })
    raw = pd.DataFrame(rows)
    raw.to_csv(out / "e1_frame_results.csv", index=False)

    rt = raw[raw.method == "RG-LG-SOMP"]
    fu = raw[raw.method == "Full-SOMP"]
    rd = raw[raw.method == "Fixed-RD-SOMP"]
    rescue = rt[rt.is_event.astype(bool) & rt.kind.isin(RESCUE_KINDS)]
    death_ev = rt[rt.is_event.astype(bool) & (rt.kind == "death")]
    med_delta = float(rt.delta_same_db.median())
    gates = {
        "1_mean_candidate_ratio": float(rt.candidate_ratio.mean()),
        "2_median_latency_ratio": float(
            rt.latency_ns.median() / fu.latency_ns.median()),
        "3a_median_delta_same_db": med_delta,
        "3b_median_delta_anchor_db": med_delta,  # anchor==same at G=816
        "4a_absolute_failure_rate": float(rt.absolute_failure.mean()),
        "4b_anchored_disaster_rate": float(rt.anchored_disaster.mean()),
        "5_rescue_event_recall": (
            float(rescue.escalated.astype(bool).mean()) if len(rescue)
            else float("nan")),
        "6_fixed_rd_anchored_disaster_rate": float(
            rd.anchored_disaster.mean()),
    }
    verdict = {
        "gate1_atom_ratio<=0.35": gates["1_mean_candidate_ratio"] <= 0.35,
        "gate2_latency<=0.60xfull": gates["2_median_latency_ratio"] <= 0.60,
        "gate3a_median_delta_same<=0.5dB":
            gates["3a_median_delta_same_db"] <= 0.5,
        "gate3b_median_delta_anchor<=0.5dB":
            gates["3b_median_delta_anchor_db"] <= 0.5,
        "gate4a_absolute_failure<=2%":
            gates["4a_absolute_failure_rate"] <= 0.02,
        "gate4b_anchored_disaster<=2%":
            gates["4b_anchored_disaster_rate"] <= 0.02,
        "gate5_rescue_recall>=80%": gates["5_rescue_event_recall"] >= 0.80,
        "gate6_rglg_disaster<fixed_rd": (
            gates["4b_anchored_disaster_rate"]
            < gates["6_fixed_rd_anchored_disaster_rate"]),
    }
    status = ("SMOKE_NOT_A_GATE" if args.smoke
              else ("PASS" if all(verdict.values()) else "FAIL"))

    def method_report(method: str) -> dict:
        sub = raw[raw.method == method]
        return {
            "absolute_failure_rate": float(sub.absolute_failure.mean()),
            "same_scale_gt3_rate": float((sub.delta_same_db > rel_db).mean()),
            "anchored_disaster_rate": float(sub.anchored_disaster.mean()),
            "median_delta_same_db": float(sub.delta_same_db.median()),
            "median_nmse_db": float(sub.nmse_db.median()),
            "median_latency_ms": float(sub.latency_ns.median() / 1e6),
            "p95_latency_ms": float(sub.latency_ns.quantile(0.95) / 1e6),
        }

    esc = rt[rt.escalated.fillna(False).astype(bool)]
    local_rows = rt[rt["mode"] == "local"]
    summary = {
        "schema_version": SCHEMA_VERSION, "run_id": run_id,
        "smoke": bool(args.smoke),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": v8["protocol_version"],
        "preregistration": "docs/protocol_v8_escalation.md",
        "frames_main_track": int(len(fu)),
        "semantics": {
            "boundary_escalates": router_config.boundary_escalates,
            "state_noise_multiplier": router_config.state_noise_multiplier,
        },
        "tau": {"tau_monitor": router_config.tau_monitor,
                "tau_scout": router_config.tau_scout,
                "calibration_run_id": v8["calibrated"][
                    "calibration_run_id"]},
        "gates": gates, "verdict": verdict, "status": status,
        "dual_aperture_report": {
            m: method_report(m) for m in raw.method.unique()},
        "death_escalation_rate_report_only": (
            float(death_ev.escalated.astype(bool).mean())
            if len(death_ev) else float("nan")),
        "router_mode_counts": rt["mode"].value_counts().to_dict(),
        "escalation_rate": float(len(esc) / len(rt)) if len(rt) else None,
        "escalation_trigger_breakdown": {
            "monitor_gt_tau": int((esc.monitor_residual
                                   > router_config.tau_monitor).sum()),
            "scout_hit": int(esc.scout_hit.fillna(False).sum()),
            "boundary_hit_audit_only_rate": float(
                rt.boundary_hit.fillna(False).astype(bool).mean()),
        },
        "state_inherit_false_frames": int(
            (~rt.state_inherit_ok.fillna(True).astype(bool)).sum()),
        "old_1p10_would_invalidate_frames": int(
            (~rt.final_noise_consistent.fillna(True).astype(bool)).sum()),
        "local_frame_median_latency_ms": (
            float(local_rows.latency_ns.median() / 1e6)
            if len(local_rows) else None),
        "hard_fallback_frames": int(
            rt.hard_fallback.fillna(False).astype(bool).sum()),
        "notes": [
            "at G=816 the anchor is the same-scale full: gate3b==gate3a and "
            "anchored_disaster = absolute OR delta_same>3 (stricter than "
            "the v6 gate4 label)",
            "boundary_hit remains an audit column; it no longer escalates",
            "v6 verdicts unchanged; mvp.yaml untouched",
        ],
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
    ax.set_title(f"v8 E1@G={G} NMSE CDF")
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
                                 "3a_median_delta_same_db",
                                 "3b_median_delta_anchor_db",
                                 "4a_absolute_failure_rate",
                                 "4b_anchored_disaster_rate",
                                 "5_rescue_event_recall",
                                 "6_fixed_rd_anchored_disaster_rate")]
    bars = ax.barh(range(len(labels)), values,
                   color=["#1B7F5C" if verdict[k] else "#B4540A"
                          for k in labels])
    ax.set_yticks(range(len(labels)), labels, fontsize=7)
    ax.bar_label(bars, fmt="%.3f", fontsize=7.5)
    ax.set_title(f"v8 门电池:{status}")
    ax.grid(alpha=0.3, axis="x")
    fig.suptitle(f"v8 E1 @ G={G} — {run_id} — {status}", fontsize=12.5)
    fig.savefig(out / "e1_results.png", dpi=160)

    print(f"[V8-E1] run_id={run_id} status={status}")
    for k, v in gates.items():
        print(f"[V8-E1] {k}={v:.4f}")
    for k, v in verdict.items():
        print(f"[V8-E1] {k} -> {v}")
    print(f"[V8-E1] modes={summary['router_mode_counts']} "
          f"esc_rate={summary['escalation_rate']}")
    print(f"[V8-E1] state_inherit_false={summary['state_inherit_false_frames']}"
          f" (old 1.10 would invalidate "
          f"{summary['old_1p10_would_invalidate_frames']})")
    return 0 if status in ("PASS", "SMOKE_NOT_A_GATE") else 1


if __name__ == "__main__":
    raise SystemExit(main())
