"""E5 dictionary-scale sweep (03 §17.1): does the latency gain appear as G grows?

G grows via the pre-registered oversampling axis q in {4, 8, 16, 20}
(G = q*L in {816, 1632, 3264, 4080}); L=204 is frozen and cannot grow past
the comb-4 alias period 256.  Physical quantities are held fixed: local
radius = 1 sample (radius=q cells), expanded = 3 samples, scout spacing
~3.75 samples with gcd(stride, q) = 1 (strides 15/31/61/77, offset 1).
Calibrated dimensionless taus are reused.  One condition (rho=0.95,
SNR=15, K=4), 4 tracks x 50 frames per G (2 drift / 1 jump / 1 birth),
single-thread timing per §17.2 with warm-up.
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
    somp_precomputed,
)
from rglg.estimators.reduced_dictionary import local_neighborhood  # noqa: E402
from rglg.estimators.router import (  # noqa: E402
    RouterConfig,
    RouterState,
    rg_lg_somp,
)
from rglg.metrics import nmse_db  # noqa: E402
from rglg.signal.dictionary import (  # noqa: E402
    build_delay_dictionary,
    delay_grid,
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

SCHEMA_VERSION = "stage3_e5_scale_sweep_v1"
SNR_DB = 15.0
K_BASE = 4
RHO = 0.95
MIN_SEP = 4.0
MIN_JUMP = 10.0
FRAMES_PER_TRACK = 50
EVENT_FRAME = 25
TRACK_KINDS = ["drift", "drift", "jump", "birth"]
WARMUP_FRAMES = 10
SWEEP = [  # (q, scout_stride) with gcd(stride, q) = 1, spacing ~3.75 samples
    (4, 15), (8, 31), (16, 61), (20, 77),
]


def main() -> int:
    config = yaml.safe_load(
        (REPO_ROOT / "configs" / "mvp.yaml").read_text("utf-8"))
    ofdm, prop, somp_cfg = (config["ofdm"], config["proposed"],
                            config["somp"])
    nfft = int(ofdm["nfft"])
    n_active = int(ofdm["active_subcarriers"])
    T = int(ofdm["temporal_blocks"])
    ratio = float(ofdm["pilot_ratios"][0])
    length = int(config["dictionary"]["effective_cir_length"])
    seeds = [int(x) for x in config["seed_list"]]
    controls = {
        "kmax": int(somp_cfg["kmax"]),
        "residual_stop": somp_cfg["residual_stop"],
        "noise_residual_multiplier": float(
            somp_cfg["noise_residual_multiplier"]),
        "min_relative_improvement": float(
            somp_cfg["min_relative_improvement"]),
        "max_condition_number": float(somp_cfg["max_condition_number"]),
    }

    out_root = REPO_ROOT.parent / "Stage_Output" / "Stage_three" / "prechecks"
    run_id = "stage3_e5_scale_sweep_" + datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ")
    out = out_root / run_id
    out.mkdir(parents=True, exist_ok=False)

    active = make_active_indices(nfft, n_active)
    symbols_all = qpsk_symbols(np.random.default_rng(seeds[0]), n_active)
    pilot_bins = make_pilot_indices(active, ratio, kind=ofdm["pilot_pattern"])
    pos_map = {int(b): i for i, b in enumerate(active)}
    positions = np.asarray([pos_map[int(b)] for b in pilot_bins])
    pilot_symbols = symbols_all[positions]
    fit_pos, mon_pos = split_fit_monitor_positions(
        pilot_bins.size, float(ofdm["monitor_fraction_of_pilots"]))

    rows: list[dict] = []
    for q, stride in SWEEP:
        G = q * length
        fine = delay_grid(length, q)
        A_all, _, scales = build_delay_dictionary(
            pilot_bins, nfft, fine, pilot_symbols=pilot_symbols,
            normalize_columns=True)
        precomputed = PrecomputedDictionary.from_matrix(A_all)
        F_act, _, _ = build_delay_dictionary(
            active, nfft, fine,
            pilot_symbols=np.ones(active.size, dtype=complex),
            normalize_columns=False)
        A_fit, A_mon = A_all[fit_pos, :], A_all[mon_pos, :]
        precomputed_fit = PrecomputedDictionary.from_matrix(A_fit)
        radius = q          # 1 sample
        router_config = RouterConfig(
            radius=radius, expanded_radius=3 * q, scout_stride=stride,
            scout_offset=int(prop["scout_offset"]),
            force_full_period=int(prop["force_full_period"]),
            tau_monitor=float(prop["tau_monitor"]),
            tau_scout=float(prop["tau_scout"]),
            somp_controls=controls,
        )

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

        wrng = np.random.default_rng(999)
        for _ in range(WARMUP_FRAMES):
            d = sample_offgrid_delays(wrng, float(length), K_BASE, MIN_SEP)
            g = ar1_gains(wrng, K_BASE, T, RHO)
            _, Yw, nvw = observe(d, g, wrng)
            somp_precomputed(Yw, precomputed,
                             **{**controls, "noise_variance": nvw})

        for track_i, kind in enumerate(TRACK_KINDS):
            seed = seeds[track_i % len(seeds)]
            ch = np.random.default_rng(
                np.random.SeedSequence([seed, q, track_i, 20]))
            nz = np.random.default_rng(
                np.random.SeedSequence([seed, q, track_i, 21]))
            delays = sample_offgrid_delays(ch, float(length), K_BASE, MIN_SEP)
            gains = ar1_gains(ch, K_BASE, T, RHO)
            rd_support = None
            router_state = RouterState()
            innov_base = np.sqrt(1 - RHO**2)
            for f in range(FRAMES_PER_TRACK):
                if f > 0:
                    delays = jitter_delays(ch, delays, q, float(length))
                    K_now = gains.shape[0]
                    innov = innov_base / np.sqrt(K_now)
                    cur = RHO * gains[:, -1] + innov * complex_normal(
                        ch, K_now)
                    new = np.empty((K_now, T), dtype=np.complex128)
                    new[:, 0] = cur
                    for b in range(1, T):
                        cur = RHO * cur + innov * complex_normal(ch, K_now)
                        new[:, b] = cur
                    gains = new
                if f == EVENT_FRAME and kind != "drift":
                    if kind == "jump":
                        others = np.delete(delays, 1)
                        old = float(delays[1])
                        for _ in range(1000):
                            c = float(ch.uniform(0, length))
                            if (np.all(np.abs(others - c) >= MIN_SEP)
                                    and abs(c - old) >= MIN_JUMP):
                                break
                        delays = delays.copy()
                        delays[1] = c
                    else:  # birth
                        for _ in range(1000):
                            c = float(ch.uniform(0, length))
                            if np.all(np.abs(delays - c) >= MIN_SEP):
                                break
                        delays = np.sort(np.append(delays, c))
                        gains = np.vstack([
                            gains,
                            (complex_normal(ch, T)
                             / np.sqrt(delays.size))[None, :],
                        ])
                truth, Y_all, nv = observe(delays, gains, nz)
                Y_fit, Y_mon = Y_all[fit_pos, :], Y_all[mon_pos, :]
                nc = {**controls, "noise_variance": nv}

                t0 = time.perf_counter_ns()
                full = somp_precomputed(Y_all, precomputed, **nc)
                t_full = time.perf_counter_ns() - t0
                nm_full = nmse_db(refit_cfr(full.support, Y_all), truth)

                t0 = time.perf_counter_ns()
                if rd_support is None:
                    rd_res = full
                    rd_csize = G
                else:
                    cand = local_neighborhood(rd_support, radius, G)
                    rd_res = somp_precomputed(
                        Y_all, precomputed, candidate=cand, **nc)
                    rd_csize = int(cand.size)
                t_rd = time.perf_counter_ns() - t0
                rd_support = rd_res.support
                nm_rd = nmse_db(refit_cfr(rd_res.support, Y_all), truth)

                t0 = time.perf_counter_ns()
                h_r, router_state, audit = rg_lg_somp(
                    Y_fit, Y_mon, Y_all, A_fit, A_mon, A_all, scales,
                    router_state, router_config, nv,
                    precomputed_fit=precomputed_fit)
                t_router = time.perf_counter_ns() - t0
                nm_router = nmse_db(F_act @ h_r, truth)

                for method, nm, csize, tns, extra in (
                    ("Full-SOMP", nm_full, G, t_full, {}),
                    ("Fixed-RD-SOMP", nm_rd, rd_csize, t_rd, {}),
                    ("RG-LG-SOMP", nm_router, audit["candidate_size"],
                     t_router, {"mode": audit["mode"]}),
                ):
                    rows.append({
                        "q": q, "G": G, "stride": stride, "track": track_i,
                        "kind": kind, "frame": f, "method": method,
                        "nmse_db": nm, "delta_vs_full_db": nm - nm_full,
                        "candidate_ratio": csize / G,
                        "latency_ns": int(tns),
                        **{k: extra.get(k) for k in ("mode",)},
                    })
        print(f"[E5] G={G} (q={q}) done")

    raw = pd.DataFrame(rows)
    raw.to_csv(out / "e5_frame_results.csv", index=False)
    agg = []
    for (q, G), sub in raw.groupby(["q", "G"]):
        rt = sub[sub.method == "RG-LG-SOMP"]
        fu = sub[sub.method == "Full-SOMP"]
        agg.append({
            "q": int(q), "G": int(G),
            "median_latency_ratio": float(
                rt.latency_ns.median() / fu.latency_ns.median()),
            "mean_candidate_ratio": float(rt.candidate_ratio.mean()),
            "median_delta_db": float(rt.delta_vs_full_db.median()),
            "relative_disaster_rate": float(
                (rt.delta_vs_full_db > 3.0).mean()),
            "full_median_latency_ms": float(fu.latency_ns.median() / 1e6),
            "router_median_latency_ms": float(rt.latency_ns.median() / 1e6),
        })
    aggregate = pd.DataFrame(agg).sort_values("G")
    aggregate.to_csv(out / "e5_aggregates.csv", index=False)
    summary = {
        "schema_version": SCHEMA_VERSION, "run_id": run_id,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "condition": {"rho": RHO, "snr_db": SNR_DB, "k": K_BASE,
                      "frames_per_G": len(TRACK_KINDS) * FRAMES_PER_TRACK},
        "physical_scaling": {
            "radius_samples": 1, "expanded_samples": 3,
            "scout_spacing_samples": [s / q for q, s in SWEEP]},
        "aggregates": agg,
    }
    (out / "e5_summary.json").write_text(json.dumps(summary, indent=2),
                                         "utf-8")

    mpl.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei",
                                       "DejaVu Sans"]
    mpl.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6), constrained_layout=True)
    ax = axes[0]
    ax.plot(aggregate.G, aggregate.median_latency_ratio, "o-",
            color="#1B7F5C", linewidth=2.2, label="RG-LG / Full 中位时延比")
    ax.axhline(0.60, color="#B4540A", linestyle="--", label="H2 门槛 0.60")
    ax.axhline(1.0, color="#999999", linewidth=0.8)
    ax.set_xlabel("字典规模 G")
    ax.set_ylabel("中位时延比")
    ax.set_title("时延收益 vs 字典规模")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.3)
    ax = axes[1]
    ax.plot(aggregate.G, aggregate.mean_candidate_ratio, "s-",
            color="#2D5FA8", linewidth=2.2, label="平均候选原子比")
    ax.axhline(0.35, color="#B4540A", linestyle="--", label="H1 门槛 0.35")
    ax.set_xlabel("字典规模 G")
    ax.set_ylabel("候选比")
    ax.set_title("候选原子比 vs 字典规模")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.3)
    fig.suptitle("E5 规模扫描 — q∈{4,8,16,20}, 物理邻域固定", fontsize=12)
    fig.savefig(out / "e5_results.png", dpi=160)

    print(f"[E5] run_id={run_id}")
    for record in agg:
        print(f"[E5] G={record['G']}: latency_ratio="
              f"{record['median_latency_ratio']:.3f}, candidate_ratio="
              f"{record['mean_candidate_ratio']:.3f}, delta="
              f"{record['median_delta_db']:.3f} dB, full="
              f"{record['full_median_latency_ms']:.2f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
