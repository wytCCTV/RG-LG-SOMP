"""v7 tau calibration at G=1632 under the anchored precision aperture.

Pre-registration: docs/protocol_v7_aperture.md (frozen before this run).

Mirrors the audited §11 probe design of precheck_stage3_g1632_tau_precision.py
Part A bit-for-bit (seeds [211,223,227,229,233], 4/2/1/1 track mix, 16 frames,
event@8, q=8 physical scaling, v6 router semantics incl. boundary), adding per
frame the ANCHOR instrument: a q=4/G=816 Full-SOMP + all-pilot refit on the
identical observation ``Y_all`` (the observation is dictionary-independent).

v7 label system (protocol §2):
* FAR unsafe label   = absolute_failure_local (NMSE > -5 dB);
* safe set           = non-event AND delta_anchor <= 0.5 AND not abs-failure;
* recall             = rescue events only (jump/multi here; birth is covered
                       by E1), death escalation reported separately;
* accepted-median    = delta_anchor median <= 0.5 dB.
Grid, objective (min expected candidate ratio) and largest-tau_scout
tie-break are frozen unchanged from 03 §11.2/§11.3.

The selected pair is written to configs/v7_aperture.yaml and this run
directory only - mvp.yaml is NEVER touched (now.md §6).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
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
    local_boundary_atoms,
    scout_grid,
)
from rglg.metrics import nmse_db  # noqa: E402
from rglg.signal.dictionary import (  # noqa: E402
    build_delay_dictionary,
    delay_grid,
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

SCHEMA_VERSION = "stage3_v7_tau_calibration_v1"
CAL_SEEDS = [211, 223, 227, 229, 233]
SNR_DB = 15.0
K_BASE = 4
FRAMES_PER_TRACK = 16
EVENT_FRAME = 8
TRACK_MIX = ["drift"] * 4 + ["jump"] * 2 + ["death"] + ["multi"]
MONITOR_QUANTILES = [0.80, 0.85, 0.90, 0.95, 0.975, 0.99]
SCOUT_GRID_VALUES = [0.25, 0.5, 0.75, 1.0, 1.5]
MIN_SEP = 4.0
MIN_JUMP = 10.0
RESCUE_KINDS = ("jump", "birth", "multi")


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true",
                        help="1 seed, no config write; pipeline check only")
    args = parser.parse_args()

    config = yaml.safe_load(
        (REPO_ROOT / "configs" / "mvp.yaml").read_text("utf-8"))
    v7_path = REPO_ROOT / "configs" / "v7_aperture.yaml"
    v7 = yaml.safe_load(v7_path.read_text("utf-8"))
    ofdm, dic, somp_cfg = (config["ofdm"], config["dictionary"],
                           config["somp"])
    nfft = int(ofdm["nfft"])
    n_active = int(ofdm["active_subcarriers"])
    T = int(ofdm["temporal_blocks"])
    ratio = float(ofdm["pilot_ratios"][0])
    length = int(dic["effective_cir_length"])
    rhos = [float(x) for x in config["synthetic"]["rho_gain"]]
    q = int(v7["scale"]["fractional_oversampling"])
    G = q * length
    q_anchor = int(dic["fractional_oversampling"])          # 4
    G_anchor = q_anchor * length                            # 816
    radius = int(v7["scale"]["local_radius_cells"])
    stride = int(v7["scale"]["scout_stride"])
    offset = int(v7["scale"]["scout_offset"])
    abs_fail_db = float(v7["aperture"]["absolute_failure_db"])
    controls = {
        "kmax": int(somp_cfg["kmax"]),
        "residual_stop": somp_cfg["residual_stop"],
        "noise_residual_multiplier": float(
            somp_cfg["noise_residual_multiplier"]),
        "min_relative_improvement": float(
            somp_cfg["min_relative_improvement"]),
        "max_condition_number": float(somp_cfg["max_condition_number"]),
    }
    seeds = CAL_SEEDS[:1] if args.smoke else CAL_SEEDS

    out_root = REPO_ROOT.parent / "Stage_Output" / "Stage_three" / "prechecks"
    run_id = ("stage3_v7_tau_calibration_"
              + ("smoke_" if args.smoke else "") + utc_stamp())
    out = out_root / run_id
    out.mkdir(parents=True, exist_ok=False)

    active = make_active_indices(nfft, n_active)
    symbols_all = qpsk_symbols(np.random.default_rng(config["seed_list"][0]),
                               n_active)
    pilot_bins = make_pilot_indices(active, ratio, kind=ofdm["pilot_pattern"])
    pos_map = {int(b): i for i, b in enumerate(active)}
    positions = np.asarray([pos_map[int(b)] for b in pilot_bins])
    pilot_symbols = symbols_all[positions]

    # --- q=8 working-scale objects ---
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
    scout = scout_grid(G, stride, offset)

    # --- q=4 anchor instrument (frozen v6 recipe) ---
    fine_a = delay_grid(length, q_anchor)
    A_all_a, _, scales_a = build_delay_dictionary(
        pilot_bins, nfft, fine_a, pilot_symbols=pilot_symbols,
        normalize_columns=True)
    precomputed_a = PrecomputedDictionary.from_matrix(A_all_a)
    F_act_a, _, _ = build_delay_dictionary(
        active, nfft, fine_a,
        pilot_symbols=np.ones(active.size, dtype=complex),
        normalize_columns=False)

    def refit_cfr(support, Y_all):
        coef = least_squares(A_all[:, support], Y_all)
        phys = restore_physical_coefficients(coef, scales[support])
        return F_act @ scatter_to_full(phys, support, G)

    def anchor_nmse(Y_all, truth, nv):
        res = somp_precomputed(Y_all, precomputed_a,
                               **{**controls, "noise_variance": nv})
        coef = least_squares(A_all_a[:, res.support], Y_all)
        phys = restore_physical_coefficients(coef, scales_a[res.support])
        cfr = F_act_a @ scatter_to_full(phys, res.support, G_anchor)
        return nmse_db(cfr, truth)

    rows: list[dict] = []
    for seed in seeds:
        for rho_i, rho in enumerate(rhos):
            for track_i, kind in enumerate(TRACK_MIX):
                ch = np.random.default_rng(
                    np.random.SeedSequence([seed, rho_i, track_i, 0]))
                nz = np.random.default_rng(
                    np.random.SeedSequence([seed, rho_i, track_i, 1]))
                delays = sample_offgrid_delays(ch, float(length), K_BASE,
                                               MIN_SEP)
                gains = ar1_gains(ch, K_BASE, T, rho)
                innov = np.sqrt(1 - rho**2)
                prev_full_support: np.ndarray | None = None
                for f in range(FRAMES_PER_TRACK):
                    if f > 0:
                        delays = jitter_delays(ch, delays, q, float(length))
                        last = gains[:, -1]
                        K_now = delays.size
                        gains = np.empty((K_now, T), dtype=np.complex128)
                        cur = rho * last + innov / np.sqrt(K_now) * (
                            complex_normal(ch, K_now))
                        gains[:, 0] = cur
                        for b in range(1, T):
                            cur = rho * cur + innov / np.sqrt(K_now) * (
                                complex_normal(ch, K_now))
                            gains[:, b] = cur
                    is_event = f == EVENT_FRAME and kind != "drift"
                    if is_event:
                        if kind in ("jump", "multi"):
                            n_jump = 2 if kind == "multi" else 1
                            for j in range(n_jump):
                                others = np.delete(delays, j)
                                old = float(delays[j])
                                for _ in range(1000):
                                    cand = float(ch.uniform(0, length))
                                    if (np.all(np.abs(others - cand)
                                               >= MIN_SEP)
                                            and abs(cand - old) >= MIN_JUMP):
                                        break
                                delays = delays.copy()
                                delays[j] = cand
                        elif kind == "death":
                            delays = np.delete(delays, 0)
                            gains = np.delete(gains, 0, axis=0)

                    Fa, _, _ = build_delay_dictionary(
                        active, nfft, delays,
                        pilot_symbols=np.ones(active.size, dtype=complex),
                        normalize_columns=False)
                    truth = Fa @ gains
                    std_noise = complex_normal(nz, (active.size, T))
                    _, nscale = add_scaled_noise(truth, std_noise, SNR_DB)
                    nv = float(nscale**2 * np.mean(np.abs(std_noise) ** 2))
                    Ap, _, _ = build_delay_dictionary(
                        pilot_bins, nfft, delays, pilot_symbols=pilot_symbols,
                        normalize_columns=False)
                    Y_all = Ap @ gains + nscale * std_noise[positions, :]
                    Y_fit, Y_mon = Y_all[fit_pos, :], Y_all[mon_pos, :]
                    nc = {**controls, "noise_variance": nv}

                    full = somp_precomputed(Y_all, precomputed, **nc)
                    nmse_full = nmse_db(refit_cfr(full.support, Y_all), truth)
                    nmse_anchor = anchor_nmse(Y_all, truth, nv)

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
                        rows.append({
                            "seed": seed, "rho": rho, "track": track_i,
                            "kind": kind, "frame": f, "is_event": is_event,
                            "monitor_residual": r_mon,
                            "scout_score": s_score,
                            "boundary_hit": b_hit,
                            "nmse_local_db": nmse_local,
                            "nmse_full_db": nmse_full,
                            "nmse_anchor_db": nmse_anchor,
                            "delta_same_db": nmse_local - nmse_full,
                            "delta_anchor_db": nmse_local - nmse_anchor,
                            "absolute_failure_local": bool(
                                nmse_local > abs_fail_db),
                            "absolute_failure_full": bool(
                                nmse_full > abs_fail_db),
                            "local_candidate_ratio": cand.size / G,
                        })
                    prev_full_support = full.support
    cal = pd.DataFrame(rows)
    cal.to_csv(out / "calibration_probe_frames.csv", index=False)

    # ---- v7 label system (protocol §2/§3) ----
    unsafe_far = cal.absolute_failure_local
    conj_unsafe = cal.absolute_failure_local | (
        (cal.delta_same_db > 3.0) & (cal.delta_anchor_db > 3.0))
    safe = cal[(~cal.is_event) & (cal.delta_anchor_db <= 0.5)
               & (~cal.absolute_failure_local)]
    if safe.empty:
        raise SystemExit("no safe probe frames; v7 calibration FAILED")
    tau_monitor_candidates = {
        f"q{quant:g}": float(np.quantile(safe.monitor_residual, quant))
        for quant in MONITOR_QUANTILES
    }

    rescue_ev = cal.is_event & cal.kind.isin(RESCUE_KINDS)
    death_ev = cal.is_event & (cal.kind == "death")
    grid_rows = []
    for q_name, tau_m in tau_monitor_candidates.items():
        for tau_s in SCOUT_GRID_VALUES:
            escalate = ((cal.monitor_residual > tau_m)
                        | (cal.scout_score > tau_s)
                        | cal.boundary_hit
                        | ~np.isfinite(cal.monitor_residual))
            accepted = ~escalate
            n_unsafe = int(unsafe_far.sum())
            far = (float((unsafe_far & accepted).sum()) / n_unsafe
                   if n_unsafe else 0.0)
            n_conj = int(conj_unsafe.sum())
            far_conj = (float((conj_unsafe & accepted).sum()) / n_conj
                        if n_conj else 0.0)
            recall = (float((rescue_ev & escalate).sum())
                      / int(rescue_ev.sum())
                      if int(rescue_ev.sum()) else float("nan"))
            death_esc = (float((death_ev & escalate).sum())
                         / int(death_ev.sum())
                         if int(death_ev.sum()) else float("nan"))
            med = (float(cal.loc[accepted, "delta_anchor_db"].median())
                   if int(accepted.sum()) else float("nan"))
            ratio = float(
                np.where(accepted, cal.local_candidate_ratio, 1.0).mean())
            grid_rows.append({
                "tau_monitor_quantile": q_name, "tau_monitor": tau_m,
                "tau_scout": tau_s, "false_accept_rate": far,
                "conjunction_far_report_only": far_conj,
                "rescue_event_recall": recall,
                "death_escalation_rate_report_only": death_esc,
                "accepted_median_delta_anchor_db": med,
                "expected_candidate_ratio": ratio,
                "acceptance_rate": float(accepted.mean()),
                "feasible": bool(far <= 0.02 and recall >= 0.80
                                 and med <= 0.5),
            })
    grid = pd.DataFrame(grid_rows)
    grid.to_csv(out / "calibration_grid.csv", index=False)
    feasible = grid[grid.feasible]
    if feasible.empty:
        raise SystemExit("no feasible (tau_monitor, tau_scout) pair; "
                         "v7 calibration FAILED per protocol §3")
    best = feasible.sort_values(
        ["expected_candidate_ratio", "tau_scout"], ascending=[True, False]
    ).iloc[0]
    tau_monitor = round(float(best.tau_monitor), 6)
    tau_scout = float(best.tau_scout)

    if not args.smoke:
        v7["calibrated"]["tau_monitor"] = tau_monitor
        v7["calibrated"]["tau_scout"] = tau_scout
        v7["calibrated"]["calibration_run_id"] = run_id
        v7_path.write_text(
            yaml.safe_dump(v7, sort_keys=False, allow_unicode=True), "utf-8")

    summary = {
        "schema_version": SCHEMA_VERSION, "run_id": run_id,
        "smoke": bool(args.smoke),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": v7["protocol_version"],
        "preregistration": "docs/protocol_v7_aperture.md",
        "calibration_seeds": seeds,
        "track_mix_per_seed_rho": TRACK_MIX,
        "probe_frames": len(cal),
        "event_frames": int(cal.is_event.sum()),
        "rescue_event_frames": int(rescue_ev.sum()),
        "death_event_frames": int(death_ev.sum()),
        "scale": {"q": q, "G": G, "radius_cells": radius,
                  "scout_stride": stride, "scout_offset": offset},
        "anchor": {"q": q_anchor, "G": G_anchor,
                   "recipe": "full_somp_precomputed + all-pilot refit"},
        "tau_monitor_candidates": tau_monitor_candidates,
        "selected": {
            "tau_monitor": tau_monitor,
            "tau_monitor_quantile": str(best.tau_monitor_quantile),
            "tau_scout": tau_scout,
            "false_accept_rate_absolute_label": float(
                best.false_accept_rate),
            "conjunction_far_report_only": float(
                best.conjunction_far_report_only),
            "rescue_event_recall": float(best.rescue_event_recall),
            "death_escalation_rate_report_only": float(
                best.death_escalation_rate_report_only),
            "accepted_median_delta_anchor_db": float(
                best.accepted_median_delta_anchor_db),
            "expected_candidate_ratio": float(
                best.expected_candidate_ratio),
        },
        "label_report": {
            "absolute_failure_local_rate": float(
                cal.absolute_failure_local.mean()),
            "absolute_failure_full_rate": float(
                cal.absolute_failure_full.mean()),
            "same_scale_gt3_rate": float((cal.delta_same_db > 3.0).mean()),
            "anchored_gt3_rate": float((cal.delta_anchor_db > 3.0).mean()),
            "conjunction_rate": float(conj_unsafe.mean()),
            "median_delta_anchor_db": float(cal.delta_anchor_db.median()),
        },
        "written_to": (None if args.smoke else str(v7_path)),
        "notes": [
            "probe design mirrors precheck_stage3_g1632_tau_precision.py "
            "Part A bit-for-bit (same SeedSequence prefixes 0/1)",
            "anchor timing is NOT measured anywhere - it is an instrument",
            "mvp.yaml untouched; v6 verdicts unchanged",
        ],
    }
    (out / "calibration_summary.json").write_text(
        json.dumps(summary, indent=2), "utf-8")

    mpl.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei",
                                       "DejaVu Sans"]
    mpl.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8),
                             constrained_layout=True)
    ax = axes[0]
    bins = np.geomspace(max(1e-2, float(cal.monitor_residual.min())),
                        float(cal.monitor_residual.max()) + 1, 40)
    ax.hist(cal.loc[~unsafe_far, "monitor_residual"], bins=bins, alpha=0.7,
            color="#2D5FA8", label="非绝对失败帧")
    ax.hist(cal.loc[unsafe_far, "monitor_residual"], bins=bins, alpha=0.85,
            color="#B4540A", label="绝对失败帧(FAR 标签)")
    ax.axvline(tau_monitor, color="#1B7F5C", linewidth=2, linestyle="--",
               label=f"tau_monitor={tau_monitor:.3f} "
                     f"({best.tau_monitor_quantile})")
    ax.set_xscale("log")
    ax.set_xlabel("monitor 残差 r(G=1632 探针)")
    ax.set_ylabel("帧数")
    ax.set_title("v7 锚定口径:monitor 残差与选中阈值")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax = axes[1]
    ax.scatter(cal.delta_same_db, cal.delta_anchor_db, s=10, alpha=0.5,
               c=np.where(conj_unsafe, "#B4540A", "#2D5FA8"))
    ax.axvline(3.0, color="#5A6B7A", linestyle="--", linewidth=0.8)
    ax.axhline(3.0, color="#5A6B7A", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Δ_same (dB)")
    ax.set_ylabel("Δ_anchor (dB)")
    ax.set_title("双参考平面:conjunction 灾难标签(橙)")
    ax.grid(alpha=0.3)
    fig.suptitle(f"v7 tau 标定 — {run_id}", fontsize=11.5)
    fig.savefig(out / "calibration.png", dpi=160)

    print(f"[V7-CAL] run_id={run_id} smoke={args.smoke}")
    print(f"[V7-CAL] probe frames={len(cal)}, rescue events="
          f"{int(rescue_ev.sum())}, death events={int(death_ev.sum())}")
    print(f"[V7-CAL] selected tau_monitor={tau_monitor:.4f} "
          f"({best.tau_monitor_quantile}), tau_scout={tau_scout:g}")
    print(f"[V7-CAL] FAR(abs)={float(best.false_accept_rate):.4f}, "
          f"rescue_recall={float(best.rescue_event_recall):.3f}, "
          f"medDeltaAnchor={float(best.accepted_median_delta_anchor_db):.3f},"
          f" E[cand]={float(best.expected_candidate_ratio):.3f}")
    print(f"[V7-CAL] report-only: conjFAR="
          f"{float(best.conjunction_far_report_only):.3f}, death_esc="
          f"{float(best.death_escalation_rate_report_only):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
