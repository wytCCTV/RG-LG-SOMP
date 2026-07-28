"""Calibrate ``tau_monitor``/``tau_scout`` from the pre-registered grids.

03 §11 contract: only this script writes the two thresholds into mvp.yaml.
Probing frames pair a LOCAL-candidate fit (previous full-SOMP support ->
``local_neighborhood ∪ scout``) with the FULL fit on identical observations;
labels follow §11.1 (`relative_unsafe_local`: ΔCFR>3 dB, `acceptable`:
≤0.5 dB).  The threshold pair is chosen from the frozen 6×5 grid by
minimising the expected candidate-atom ratio subject to the §11.3
constraints.  Escalated frames are conservatively costed as a FULL search;
recorded as an assumption.

Calibration seeds [211, 223, 227, 229, 233] are disjoint from the v6
confirmation seeds and the E2 seeds.  Track event mix approximates the E1
registration (drift/jump/death/multi = 4/2/1/1 tracks per seed-rho).
"""

from __future__ import annotations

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

SCHEMA_VERSION = "stage3_tau_calibration_v1"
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


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def main() -> int:
    config_path = REPO_ROOT / "configs" / "mvp.yaml"
    config = yaml.safe_load(config_path.read_text("utf-8"))
    ofdm, dic, prop, somp_cfg = (
        config["ofdm"], config["dictionary"], config["proposed"], config["somp"]
    )
    nfft = int(ofdm["nfft"])
    n_active = int(ofdm["active_subcarriers"])
    T = int(ofdm["temporal_blocks"])
    ratio = float(ofdm["pilot_ratios"][0])
    length = int(dic["effective_cir_length"])
    q = int(dic["fractional_oversampling"])
    G = q * length
    radius = int(prop["local_radius"])
    rhos = [float(x) for x in config["synthetic"]["rho_gain"]]
    controls = {
        "kmax": int(somp_cfg["kmax"]),
        "residual_stop": somp_cfg["residual_stop"],
        "noise_residual_multiplier": float(somp_cfg["noise_residual_multiplier"]),
        "min_relative_improvement": float(somp_cfg["min_relative_improvement"]),
        "max_condition_number": float(somp_cfg["max_condition_number"]),
    }

    output_root = REPO_ROOT.parent / "Stage_Output" / "Stage_three" / "prechecks"
    run_id = f"stage3_tau_calibration_{utc_stamp()}"
    out = output_root / run_id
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
        normalize_columns=True,
    )
    precomputed = PrecomputedDictionary.from_matrix(A_all)
    F_act, _, _ = build_delay_dictionary(
        active, nfft, fine, pilot_symbols=np.ones(active.size, dtype=complex),
        normalize_columns=False,
    )
    fit_pos, mon_pos = split_fit_monitor_positions(
        pilot_bins.size, float(ofdm["monitor_fraction_of_pilots"])
    )
    A_fit, A_mon = A_all[fit_pos, :], A_all[mon_pos, :]
    scout = scout_grid(G, int(prop["scout_stride"]), int(prop["scout_offset"]))

    def refit_cfr(support: np.ndarray, Y_all: np.ndarray) -> np.ndarray:
        coef = least_squares(A_all[:, support], Y_all)
        phys = restore_physical_coefficients(coef, scales[support])
        return F_act @ scatter_to_full(phys, support, G)

    rows: list[dict] = []
    for seed in CAL_SEEDS:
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
                                    if (np.all(np.abs(others - cand) >= MIN_SEP)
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
                        normalize_columns=False,
                    )
                    truth = Fa @ gains
                    std_noise = complex_normal(nz, (active.size, T))
                    _, nscale = add_scaled_noise(truth, std_noise, SNR_DB)
                    nv = float(nscale**2 * np.mean(np.abs(std_noise) ** 2))
                    Ap, _, _ = build_delay_dictionary(
                        pilot_bins, nfft, delays, pilot_symbols=pilot_symbols,
                        normalize_columns=False,
                    )
                    Y_all = Ap @ gains + nscale * std_noise[positions, :]
                    Y_fit, Y_mon = Y_all[fit_pos, :], Y_all[mon_pos, :]
                    nc = {**controls, "noise_variance": nv}

                    full = somp_precomputed(Y_all, precomputed, **nc)
                    full_cfr = refit_cfr(full.support, Y_all)
                    nmse_full = nmse_db(full_cfr, truth)

                    if prev_full_support is not None:
                        local = local_neighborhood(prev_full_support, radius, G)
                        cand = np.union1d(local, scout)
                        loc = somp(Y_fit, A_fit, candidate=cand, **nc)
                        pred_mon = A_mon[:, loc.support] @ loc.coefficient
                        r_mon = normalized_monitor_residual(Y_mon, pred_mon, nv)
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
                            s_score = float(np.max(rp)) / op if op > 0 else np.inf
                        else:
                            s_score = float("nan")
                        loc_cfr = refit_cfr(loc.support, Y_all)
                        nmse_local = nmse_db(loc_cfr, truth)
                        delta = nmse_local - nmse_full
                        scout_distance = float(np.min(np.abs(
                            delays.reshape(-1, 1)
                            - (scout / q).reshape(1, -1))))
                        rows.append({
                            "nmse_local_db": nmse_local,
                            "absolute_failure_local": bool(nmse_local > -5.0),
                            "absolute_failure_full": bool(nmse_full > -5.0),
                            "true_delays": ";".join(
                                f"{v:.6f}" for v in delays),
                            "min_scout_distance_samples": scout_distance,
                            "seed": seed, "rho": rho, "track": track_i,
                            "kind": kind, "frame": f, "is_event": is_event,
                            "monitor_residual": r_mon,
                            "scout_score": s_score,
                            "boundary_hit": b_hit,
                            "delta_cfr_db": delta,
                            "local_candidate_ratio": cand.size / G,
                            "nmse_full_db": nmse_full,
                        })
                    prev_full_support = full.support
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "calibration_probe_frames.csv", index=False)

    # 03 §11.1: relative label AND per-method absolute failures; the safe set
    # for the quantile excludes events, relative loss, and absolute failures.
    unsafe_relative = frame.delta_cfr_db > 3.0
    unsafe_label = (
        unsafe_relative | frame.absolute_failure_local
    )  # unsafe_abs_or_rel
    safe = frame[(~frame.is_event) & (frame.delta_cfr_db <= 0.5)
                 & (~frame.absolute_failure_local)]
    tau_monitor_candidates = {
        f"q{quant:g}": float(np.quantile(safe.monitor_residual, quant))
        for quant in MONITOR_QUANTILES
    }

    results = []
    for q_name, tau_m in tau_monitor_candidates.items():
        for tau_s in SCOUT_GRID_VALUES:
            escalate = (
                (frame.monitor_residual > tau_m)
                | (frame.scout_score > tau_s)
                | frame.boundary_hit
                | ~np.isfinite(frame.monitor_residual)
            )
            accepted = ~escalate
            n_accepted = int(accepted.sum())
            # §11.3 semantics (FAR): fraction of unsafe frames accepted.
            n_unsafe = int(unsafe_label.sum())
            false_accept = (
                float((unsafe_label & accepted).sum()) / n_unsafe
                if n_unsafe else 0.0
            )
            events = frame.is_event
            recall = (
                float((events & escalate).sum()) / int(events.sum())
                if int(events.sum()) else float("nan")
            )
            med_delta = (
                float(frame.loc[accepted, "delta_cfr_db"].median())
                if n_accepted else float("nan")
            )
            atom_ratio = float(
                np.where(accepted, frame.local_candidate_ratio, 1.0).mean()
            )
            results.append({
                "tau_monitor_quantile": q_name, "tau_monitor": tau_m,
                "tau_scout": tau_s, "false_accept_rate": false_accept,
                "event_recall": recall, "accepted_median_delta_db": med_delta,
                "expected_candidate_ratio": atom_ratio,
                "acceptance_rate": n_accepted / len(frame),
                "feasible": bool(
                    false_accept <= 0.02 and recall >= 0.80
                    and med_delta <= 0.5
                ),
            })
    grid = pd.DataFrame(results)
    grid.to_csv(out / "calibration_grid.csv", index=False)
    feasible = grid[grid.feasible]
    if feasible.empty:
        raise SystemExit("no feasible (tau_monitor, tau_scout) pair; "
                         "calibration FAILED per 03 §11.3")
    # Tie-break: prefer the LARGEST tau_scout (fewest spurious scout trips).
    best = feasible.sort_values(
        ["expected_candidate_ratio", "tau_scout"], ascending=[True, False]
    ).iloc[0]

    config["proposed"]["tau_monitor"] = round(float(best.tau_monitor), 6)
    config["proposed"]["tau_scout"] = float(best.tau_scout)
    config_path.write_text(
        yaml.safe_dump(config, sort_keys=False, allow_unicode=True), "utf-8"
    )

    summary = {
        "schema_version": SCHEMA_VERSION, "run_id": run_id,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "calibration_seeds": CAL_SEEDS,
        "track_mix_per_seed_rho": TRACK_MIX,
        "probe_frames": len(frame),
        "event_frames": int(frame.is_event.sum()),
        "monitor_quantile_grid": MONITOR_QUANTILES,
        "tau_monitor_candidates": tau_monitor_candidates,
        "tau_scout_grid": SCOUT_GRID_VALUES,
        "selected": {
            "tau_monitor": float(best.tau_monitor),
            "tau_monitor_quantile": best.tau_monitor_quantile,
            "tau_scout": float(best.tau_scout),
            "false_accept_rate": float(best.false_accept_rate),
            "event_recall": float(best.event_recall),
            "accepted_median_delta_db": float(best.accepted_median_delta_db),
            "expected_candidate_ratio": float(best.expected_candidate_ratio),
        },
        "absolute_failure_rates": {
            "local": float(frame.absolute_failure_local.mean()),
            "full": float(frame.absolute_failure_full.mean()),
            "unsafe_abs_or_rel_frames": int(unsafe_label.sum()),
        },
        "scout_audit_calibration_seeds": {
            "min_distance_median_samples": float(
                frame.min_scout_distance_samples.median()),
            "min_distance_p90_samples": float(
                frame.min_scout_distance_samples.quantile(0.90)),
            "min_distance_max_samples": float(
                frame.min_scout_distance_samples.max()),
            "event_frame_median_samples": float(
                frame.loc[frame.is_event,
                          "min_scout_distance_samples"].median()),
            "scout_score_max_observed": float(frame.scout_score.max()),
            "tau_scout_identifiability_note": (
                "if all grid values are feasible and tied, the calibration "
                "set never approached the scout channel; tie-break takes "
                "the largest (most conservative) value"),
        },
        "latency_constraint_evidence": (
            "§11.3 item 5 (median CPU latency below full-SOMP) is argued by "
            "proxy: expected candidate ratio is monotone in latency and the "
            "frozen H2 precheck measured reset latency ratio 0.50771<=0.60 "
            "at the same (radius,stride,R_force) candidate; no wall-clock "
            "timing is claimed here - E1 §17 will measure it."),
        "assumptions": [
            "Escalated frames are costed as a FULL search (candidate ratio 1)"
            " - conservative for the H1 objective.",
            "The probe local chain uses the previous-frame full-SOMP support"
            " as support_prev (healthy-tracking approximation).",
            "Both CFR NMSEs use the all-pilot refit output convention.",
        ],
        "written_to": str(config_path),
    }
    (out / "calibration_summary.json").write_text(
        json.dumps(summary, indent=2), "utf-8")

    mpl.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei",
                                       "DejaVu Sans"]
    mpl.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8), constrained_layout=True)
    ax = axes[0]
    safe_r = frame.loc[~unsafe_label, "monitor_residual"]
    unsafe_r = frame.loc[unsafe_label, "monitor_residual"]
    bins = np.geomspace(
        max(1e-2, float(frame.monitor_residual.min())),
        float(frame.monitor_residual.max()) + 1, 40)
    ax.hist(safe_r, bins=bins, alpha=0.7, color="#2D5FA8",
            label="safe (Δ≤3 dB)")
    ax.hist(unsafe_r, bins=bins, alpha=0.7, color="#B4540A",
            label="unsafe (Δ>3 dB)")
    ax.axvline(float(best.tau_monitor), color="#1B7F5C", linewidth=2,
               linestyle="--",
               label=f"tau_monitor={float(best.tau_monitor):.3f} "
                     f"({best.tau_monitor_quantile})")
    ax.set_xscale("log")
    ax.set_xlabel("monitor 残差 r")
    ax.set_ylabel("帧数")
    ax.set_title("monitor 残差分布与选中阈值")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.3)

    ax = axes[1]
    pivot = grid.pivot_table(index="tau_monitor_quantile", columns="tau_scout",
                             values="expected_candidate_ratio")
    im = ax.imshow(pivot.to_numpy(), cmap="Blues", aspect="auto")
    for i, qn in enumerate(pivot.index):
        for j, ts in enumerate(pivot.columns):
            row = grid[(grid.tau_monitor_quantile == qn)
                       & (grid.tau_scout == ts)].iloc[0]
            mark = "" if row.feasible else " ×"
            sel = ((qn == best.tau_monitor_quantile)
                   and (ts == best.tau_scout))
            ax.text(j, i, f"{row.expected_candidate_ratio:.3f}{mark}",
                    ha="center", va="center",
                    fontsize=8, fontweight="bold" if sel else "normal",
                    color="#B4540A" if sel else "#1A2733")
    ax.set_xticks(range(len(pivot.columns)),
                  [f"{v:g}" for v in pivot.columns])
    ax.set_yticks(range(len(pivot.index)), list(pivot.index))
    ax.set_xlabel("tau_scout")
    ax.set_ylabel("tau_monitor 分位")
    ax.set_title("期望候选原子比(× = 不满足约束;橙色 = 选中)")
    fig.colorbar(im, ax=ax, shrink=0.85)
    fig.suptitle("Stage-3 tau 标定 — 预注册网格,校准种子 [211,223,227,229,233]",
                 fontsize=12)
    fig.savefig(out / "calibration.png", dpi=160)

    print(f"[TAU-CALIBRATION] run_id={run_id}")
    print(f"[TAU-CALIBRATION] probe frames={len(frame)}, "
          f"events={int(frame.is_event.sum())}")
    print(f"[TAU-CALIBRATION] selected tau_monitor="
          f"{float(best.tau_monitor):.4f} ({best.tau_monitor_quantile}), "
          f"tau_scout={float(best.tau_scout):g}")
    print(f"[TAU-CALIBRATION] false_accept={float(best.false_accept_rate):.4f},"
          f" event_recall={float(best.event_recall):.3f}, "
          f"median_delta={float(best.accepted_median_delta_db):.3f} dB, "
          f"E[candidate_ratio]={float(best.expected_candidate_ratio):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
