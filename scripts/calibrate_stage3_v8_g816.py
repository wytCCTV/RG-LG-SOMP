"""v8 calibration at G=816: taus under the v8 escalation predicate plus the
decoupled state-inheritance noise multiplier.

Pre-registration: docs/protocol_v8_escalation.md (frozen before this run).

Probe design mirrors calibrate_stage3_router.py bit-for-bit (seeds
[211,223,227,229,233], drift/jump/death/multi = 4/2/1/1, 16 frames, event@8,
q=4/G=816, SeedSequence prefixes 0/1).  Deltas, all pre-registered:

* grid escalation predicate is the v8 one - ``monitor>tau | scout>tau_s |
  ~isfinite(monitor)`` (boundary demoted to an audit column);
* v7 label system at the anchor scale (delta_anchor == delta_same, the
  anchor IS the same-scale full): FAR label = absolute failure; safe set =
  non-event AND delta_same<=0.5 AND not abs-failure; accepted-median on
  delta_same; recall over rescue events (jump/multi here), death separate;
* ``state_noise_multiplier`` = q0.99 of the healthy-frame all-pilot refit
  residual ratio ``E_refit/(Np*T*sigma^2)``, POOLED over the probe full
  chain (all-pilot SOMP) and local chain (fit-row SOMP - the router's
  actual path), rounded to 1e-6.  Pre-run amendment 1 in the protocol doc:
  the original full-only reference distribution missed that the router
  never runs SOMP on all pilot rows.

Writes tau_monitor/tau_scout/state_noise_multiplier into
configs/v8_escalation.yaml and this run directory only; mvp.yaml untouched.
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

SCHEMA_VERSION = "stage3_v8_calibration_v1"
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
STATE_MULTIPLIER_QUANTILE = 0.99


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true",
                        help="1 seed, no config write; pipeline check only")
    args = parser.parse_args()

    config = yaml.safe_load(
        (REPO_ROOT / "configs" / "mvp.yaml").read_text("utf-8"))
    v8_path = REPO_ROOT / "configs" / "v8_escalation.yaml"
    v8 = yaml.safe_load(v8_path.read_text("utf-8"))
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
    rhos = [float(x) for x in config["synthetic"]["rho_gain"]]
    abs_fail_db = float(v8["aperture"]["absolute_failure_db"])
    controls = {
        "kmax": int(somp_cfg["kmax"]),
        "residual_stop": somp_cfg["residual_stop"],
        "noise_residual_multiplier": float(
            somp_cfg["noise_residual_multiplier"]),
        "min_relative_improvement": float(
            somp_cfg["min_relative_improvement"]),
        "max_condition_number": float(somp_cfg["max_condition_number"]),
    }
    old_multiplier = controls["noise_residual_multiplier"]
    seeds = CAL_SEEDS[:1] if args.smoke else CAL_SEEDS

    out_root = REPO_ROOT.parent / "Stage_Output" / "Stage_three" / "prechecks"
    run_id = ("stage3_v8_calibration_"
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
    scout = scout_grid(G, int(prop["scout_stride"]), int(prop["scout_offset"]))

    def refit(support, Y_all):
        coef = least_squares(A_all[:, support], Y_all)
        phys = restore_physical_coefficients(coef, scales[support])
        cfr = F_act @ scatter_to_full(phys, support, G)
        resid = Y_all - A_all[:, support] @ coef
        return cfr, float(np.vdot(resid, resid).real)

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
                    full_cfr, full_refit_energy = refit(full.support, Y_all)
                    nmse_full = nmse_db(full_cfr, truth)
                    full_refit_ratio = full_refit_energy / (
                        Y_all.size * nv)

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
                        loc_cfr, loc_refit_energy = refit(loc.support, Y_all)
                        nmse_local = nmse_db(loc_cfr, truth)
                        local_refit_ratio = loc_refit_energy / (
                            Y_all.size * nv)
                        rows.append({
                            "seed": seed, "rho": rho, "track": track_i,
                            "kind": kind, "frame": f, "is_event": is_event,
                            "monitor_residual": r_mon,
                            "scout_score": s_score,
                            "boundary_hit": b_hit,
                            "nmse_local_db": nmse_local,
                            "nmse_full_db": nmse_full,
                            "delta_same_db": nmse_local - nmse_full,
                            "absolute_failure_local": bool(
                                nmse_local > abs_fail_db),
                            "absolute_failure_full": bool(
                                nmse_full > abs_fail_db),
                            "full_refit_ratio": full_refit_ratio,
                            "local_refit_ratio": local_refit_ratio,
                            "local_candidate_ratio": cand.size / G,
                        })
                    prev_full_support = full.support
    cal = pd.DataFrame(rows)
    cal.to_csv(out / "calibration_probe_frames.csv", index=False)

    # ---- state-inheritance multiplier (protocol §2, pre-run amendment 1:
    # pool the full-chain and local-chain healthy refit ratios) ----
    healthy = cal[(~cal.is_event) & (~cal.absolute_failure_full)
                  & (~cal.absolute_failure_local)]
    pooled = np.concatenate([healthy.full_refit_ratio.to_numpy(),
                             healthy.local_refit_ratio.to_numpy()])
    state_multiplier = round(float(np.quantile(
        pooled, STATE_MULTIPLIER_QUANTILE)), 6)
    old_reject_rate = float((pooled > old_multiplier).mean())
    new_reject_rate = float((pooled > state_multiplier).mean())

    # ---- v7 label system at the anchor scale ----
    unsafe_far = cal.absolute_failure_local
    safe = cal[(~cal.is_event) & (cal.delta_same_db <= 0.5)
               & (~cal.absolute_failure_local)]
    if safe.empty:
        raise SystemExit("no safe probe frames; v8 calibration FAILED")
    tau_monitor_candidates = {
        f"q{quant:g}": float(np.quantile(safe.monitor_residual, quant))
        for quant in MONITOR_QUANTILES
    }

    rescue_ev = cal.is_event & cal.kind.isin(RESCUE_KINDS)
    death_ev = cal.is_event & (cal.kind == "death")
    conj_unsafe = cal.absolute_failure_local | (cal.delta_same_db > 3.0)
    grid_rows = []
    for q_name, tau_m in tau_monitor_candidates.items():
        for tau_s in SCOUT_GRID_VALUES:
            # v8 escalation predicate: boundary demoted to audit-only.
            escalate = ((cal.monitor_residual > tau_m)
                        | (cal.scout_score > tau_s)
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
            med = (float(cal.loc[accepted, "delta_same_db"].median())
                   if int(accepted.sum()) else float("nan"))
            ratio = float(
                np.where(accepted, cal.local_candidate_ratio, 1.0).mean())
            grid_rows.append({
                "tau_monitor_quantile": q_name, "tau_monitor": tau_m,
                "tau_scout": tau_s, "false_accept_rate": far,
                "conjunction_far_report_only": far_conj,
                "rescue_event_recall": recall,
                "death_escalation_rate_report_only": death_esc,
                "accepted_median_delta_db": med,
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
                         "v8 calibration FAILED per protocol §3")
    best = feasible.sort_values(
        ["expected_candidate_ratio", "tau_scout"], ascending=[True, False]
    ).iloc[0]
    tau_monitor = round(float(best.tau_monitor), 6)
    tau_scout = float(best.tau_scout)

    if not args.smoke:
        v8["semantics"]["state_noise_multiplier"] = state_multiplier
        v8["calibrated"]["tau_monitor"] = tau_monitor
        v8["calibrated"]["tau_scout"] = tau_scout
        v8["calibrated"]["calibration_run_id"] = run_id
        v8_path.write_text(
            yaml.safe_dump(v8, sort_keys=False, allow_unicode=True), "utf-8")

    summary = {
        "schema_version": SCHEMA_VERSION, "run_id": run_id,
        "smoke": bool(args.smoke),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": v8["protocol_version"],
        "preregistration": "docs/protocol_v8_escalation.md",
        "calibration_seeds": seeds,
        "track_mix_per_seed_rho": TRACK_MIX,
        "probe_frames": len(cal),
        "event_frames": int(cal.is_event.sum()),
        "rescue_event_frames": int(rescue_ev.sum()),
        "death_event_frames": int(death_ev.sum()),
        "state_noise_multiplier": {
            "value": state_multiplier,
            "quantile": STATE_MULTIPLIER_QUANTILE,
            "rule": "pooled full-chain + local-chain healthy refit ratios "
                    "(pre-run amendment 1 in protocol doc)",
            "healthy_frames": int(len(healthy)),
            "old_1p10_reject_rate_on_pooled": old_reject_rate,
            "new_reject_rate_on_pooled": new_reject_rate,
            "full_chain": {
                "p50": float(healthy.full_refit_ratio.median()),
                "p99": float(healthy.full_refit_ratio.quantile(0.99)),
                "reject_at_1p10": float(
                    (healthy.full_refit_ratio > old_multiplier).mean()),
            },
            "local_chain": {
                "p50": float(healthy.local_refit_ratio.median()),
                "p99": float(healthy.local_refit_ratio.quantile(0.99)),
                "reject_at_1p10": float(
                    (healthy.local_refit_ratio > old_multiplier).mean()),
            },
        },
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
            "accepted_median_delta_db": float(
                best.accepted_median_delta_db),
            "expected_candidate_ratio": float(
                best.expected_candidate_ratio),
            "probe_escalation_rate": 1.0 - float(best.acceptance_rate),
        },
        "boundary_audit": {
            "boundary_hit_rate": float(cal.boundary_hit.mean()),
            "note": "boundary demoted to audit-only in the v8 predicate",
        },
        "written_to": (None if args.smoke else str(v8_path)),
        "notes": [
            "probe design mirrors calibrate_stage3_router.py bit-for-bit "
            "(same SeedSequence prefixes 0/1)",
            "at G=816 the anchor is the same-scale full: "
            "delta_anchor == delta_same",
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
    ax.set_xlabel("monitor 残差 r(G=816 探针,v8 谓词)")
    ax.set_ylabel("帧数")
    ax.set_title("v8 标定:monitor 残差与选中阈值")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax = axes[1]
    ax.hist(healthy.full_refit_ratio, bins=40, color="#2D5FA8", alpha=0.6,
            label="full 链")
    ax.hist(healthy.local_refit_ratio, bins=40, color="#6F4E7C", alpha=0.6,
            label="local 链(router 路径)")
    ax.axvline(old_multiplier, color="#B4540A", linestyle=":", linewidth=2,
               label=f"SOMP 停止乘子 {old_multiplier:g}"
                     f"(合并拒绝率 {old_reject_rate:.1%})")
    ax.axvline(state_multiplier, color="#1B7F5C", linestyle="--", linewidth=2,
               label=f"state 乘子 q0.99={state_multiplier:.4f}"
                     f"(拒绝率 {new_reject_rate:.1%})")
    ax.set_xlabel("all-pilot refit 残差比(healthy 帧)")
    ax.set_ylabel("帧数")
    ax.set_title("状态继承乘子解耦")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.suptitle(f"v8 标定 — {run_id}", fontsize=11.5)
    fig.savefig(out / "calibration.png", dpi=160)

    print(f"[V8-CAL] run_id={run_id} smoke={args.smoke}")
    print(f"[V8-CAL] probe frames={len(cal)}, rescue events="
          f"{int(rescue_ev.sum())}, death events={int(death_ev.sum())}")
    print(f"[V8-CAL] state_noise_multiplier={state_multiplier:.6f} "
          f"(healthy reject {old_reject_rate:.1%} -> {new_reject_rate:.1%})")
    print(f"[V8-CAL] selected tau_monitor={tau_monitor:.4f} "
          f"({best.tau_monitor_quantile}), tau_scout={tau_scout:g}")
    print(f"[V8-CAL] FAR(abs)={float(best.false_accept_rate):.4f}, "
          f"rescue_recall={float(best.rescue_event_recall):.3f}, "
          f"medDelta={float(best.accepted_median_delta_db):.3f}, "
          f"E[cand]={float(best.expected_candidate_ratio):.3f}, "
          f"probe_esc={float(1.0 - best.acceptance_rate):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
