"""G=1632 health prerequisites for the v7 claim scale (audit-gap closure).

Three pre-registered checks that existed only at q=4 and were never run at
the v7 claim scale (deviation-audit findings, 2026-07-26):

1. On-grid +/-1 fine-grid support-recall admission (03 §13.4 prerequisite:
   per-stratum mean >= 0.90 at the core condition) - the only item here
   with a frozen threshold; PASS/FAIL is reported for the prerequisite.
2. Dual-oracle off-grid decomposition (03 §20.1): basis_mismatch_gap =
   grid-oracle - continuous-oracle, search_gap = full - grid-oracle;
   report-only (off-grid health thresholds were never frozen at any scale).
3. Scout coverage/resonance audit at q=8/(31,1) (03 §8.3): distance from
   continuous delays to the nearest scout atom (bound 31/16 = 1.9375
   samples), mod-q class uniformity (chi-square), per-class distance means.

Report-only except item 1's frozen prerequisite. No gate re-runs, no config
writes, no frozen-verdict changes.  Seed streams: SeedSequence suffixes
50 (channel) / 51 (noise) - disjoint from 0/1 (calibration), 10/11 (E1),
20/21 (E5), 40/41 (g1632 verification).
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
from scipy.stats import chisquare  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from rglg.estimators import (  # noqa: E402
    PrecomputedDictionary,
    least_squares,
    scatter_to_full,
    somp_precomputed,
)
from rglg.estimators.router import scout_grid  # noqa: E402
from rglg.metrics import (  # noqa: E402
    fractional_grid_audit,
    match_delays_one_to_one,
    nmse_db,
    support_recall,
)
from rglg.signal.dictionary import (  # noqa: E402
    build_delay_dictionary,
    delay_grid,
    map_delays_to_nearest_grid,
    restore_physical_coefficients,
)
from rglg.signal.pilots import (  # noqa: E402
    make_active_indices,
    make_pilot_indices,
)
from rglg.signal.synthetic import (  # noqa: E402
    add_scaled_noise,
    ar1_gains,
    complex_normal,
    qpsk_symbols,
    sample_offgrid_delays,
    select_separated_integer_support,
)

SCHEMA_VERSION = "stage3_v7_g1632_health_v1"
SNR_DB = 15.0
K_BASE = 4
MIN_SEP = 4.0
FRAMES_PER_SEED_RHO = 25          # x 5 seeds x 2 rho = 250 per track type


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def main() -> int:
    config = yaml.safe_load(
        (REPO_ROOT / "configs" / "mvp.yaml").read_text("utf-8"))
    v7 = yaml.safe_load(
        (REPO_ROOT / "configs" / "v7_aperture.yaml").read_text("utf-8"))
    ofdm, dic, somp_cfg = (config["ofdm"], config["dictionary"],
                           config["somp"])
    nfft = int(ofdm["nfft"])
    n_active = int(ofdm["active_subcarriers"])
    T = int(ofdm["temporal_blocks"])
    ratio = float(ofdm["pilot_ratios"][0])
    length = int(dic["effective_cir_length"])
    q = int(v7["scale"]["fractional_oversampling"])
    G = q * length
    stride = int(v7["scale"]["scout_stride"])
    offset = int(v7["scale"]["scout_offset"])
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

    out_root = REPO_ROOT.parent / "Stage_Output" / "Stage_three" / "prechecks"
    run_id = f"stage3_v7_g1632_health_{utc_stamp()}"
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
    scout = scout_grid(G, stride, offset)
    scout_delays = scout / q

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

    def full_cfr_nmse(Y_all, truth, nv):
        res = somp_precomputed(Y_all, precomputed,
                               **{**controls, "noise_variance": nv})
        coef = least_squares(A_all[:, res.support], Y_all)
        phys = restore_physical_coefficients(coef, scales[res.support])
        cfr = F_act @ scatter_to_full(phys, res.support, G)
        return res, nmse_db(cfr, truth)

    # ------------------------------------------------------------------
    # 1. On-grid +/-1 admission at q=8 (frozen prerequisite >= 0.90)
    # ------------------------------------------------------------------
    ongrid_rows = []
    for seed in seeds:
        for rho_i, rho in enumerate(rhos):
            ch = np.random.default_rng(
                np.random.SeedSequence([seed, rho_i, 0, 50]))
            nz = np.random.default_rng(
                np.random.SeedSequence([seed, rho_i, 0, 51]))
            for f in range(FRAMES_PER_SEED_RHO):
                support = select_separated_integer_support(
                    ch, length, K_BASE, q, int(MIN_SEP))
                delays = support / q          # integer samples, on grid
                gains = ar1_gains(ch, K_BASE, T, rho)
                truth, Y_all, nv = observe(delays, gains, nz)
                res, nm = full_cfr_nmse(Y_all, truth, nv)
                ongrid_rows.append({
                    "seed": seed, "rho": rho, "frame": f,
                    "recall_pm1": support_recall(res.support, support,
                                                 tolerance=1),
                    "nmse_db": nm,
                    "absolute_failure": bool(nm > -5.0),
                })
    ongrid = pd.DataFrame(ongrid_rows)
    ongrid.to_csv(out / "ongrid_admission_frames.csv", index=False)
    strata = ongrid.groupby("rho").recall_pm1.mean()
    admission_pass = bool((strata >= 0.90).all())

    # ------------------------------------------------------------------
    # 2. Dual-oracle off-grid decomposition + 3. scout audit at q=8
    # ------------------------------------------------------------------
    off_rows = []
    for seed in seeds:
        for rho_i, rho in enumerate(rhos):
            ch = np.random.default_rng(
                np.random.SeedSequence([seed, rho_i, 1, 50]))
            nz = np.random.default_rng(
                np.random.SeedSequence([seed, rho_i, 1, 51]))
            for f in range(FRAMES_PER_SEED_RHO):
                delays = sample_offgrid_delays(ch, float(length), K_BASE,
                                               MIN_SEP)
                gains = ar1_gains(ch, K_BASE, T, rho)
                truth, Y_all, nv = observe(delays, gains, nz)

                # continuous-delay oracle LS (03 §20.1 oracle 1)
                Ac, _, _ = build_delay_dictionary(
                    pilot_bins, nfft, delays, pilot_symbols=pilot_symbols,
                    normalize_columns=False)
                coef_c = least_squares(Ac, Y_all)
                Fc, _, _ = build_delay_dictionary(
                    active, nfft, delays,
                    pilot_symbols=np.ones(active.size, dtype=complex),
                    normalize_columns=False)
                nm_cont = nmse_db(Fc @ coef_c, truth)

                # nearest-grid oracle LS (oracle 2, merged collisions)
                _, uniq, collisions = map_delays_to_nearest_grid(
                    delays, q, G)
                coef_g = least_squares(A_all[:, uniq], Y_all)
                phys_g = restore_physical_coefficients(coef_g, scales[uniq])
                nm_grid = nmse_db(
                    F_act @ scatter_to_full(phys_g, uniq, G), truth)

                res, nm_full = full_cfr_nmse(Y_all, truth, nv)
                audit = fractional_grid_audit(delays, q)
                min_scout = float(np.min(np.abs(
                    delays.reshape(-1, 1)
                    - scout_delays.reshape(1, -1))))
                off_rows.append({
                    "seed": seed, "rho": rho, "frame": f,
                    "nmse_continuous_oracle_db": nm_cont,
                    "nmse_grid_oracle_db": nm_grid,
                    "nmse_full_db": nm_full,
                    "basis_mismatch_gap_db": nm_grid - nm_cont,
                    "search_gap_db": nm_full - nm_grid,
                    "grid_collisions": collisions,
                    "recall_half_cell": match_delays_one_to_one(
                        res.support / q, delays, 1.0 / (2 * q))["recall"],
                    "recall_one_cell": match_delays_one_to_one(
                        res.support / q, delays, 1.0 / q)["recall"],
                    "min_scout_distance_samples": min_scout,
                    "mod_q_classes": ";".join(
                        map(str, np.mod(audit["nearest_fine_indices"], q))),
                    "fractional_residuals": ";".join(
                        f"{v:.4f}" for v in audit["fractional_residuals"]),
                })
    off = pd.DataFrame(off_rows)
    off.to_csv(out / "offgrid_dual_oracle_frames.csv", index=False)

    all_classes = np.concatenate([
        np.array([int(x) for x in s.split(";")])
        for s in off.mod_q_classes])
    class_counts = np.bincount(all_classes, minlength=q)
    chi_mod = chisquare(class_counts)
    all_fracs = np.concatenate([
        np.array([float(x) for x in s.split(";")])
        for s in off.fractional_residuals])
    frac_hist, _ = np.histogram(all_fracs, bins=8, range=(-0.5, 0.5))
    chi_frac = chisquare(frac_hist)
    per_class_dist = {
        int(c): float(np.mean([
            row.min_scout_distance_samples for _, row in off.iterrows()
            if c in [int(x) for x in row.mod_q_classes.split(";")]
        ])) for c in range(q)
    }
    scout_bound = stride / (2 * q)

    summary = {
        "schema_version": SCHEMA_VERSION, "run_id": run_id,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": ("close the deviation-audit gaps: v7 claim-scale "
                    "(G=1632) health prerequisites never before executed; "
                    "report-only except the frozen on-grid admission"),
        "scale": {"q": q, "G": G, "scout_stride": stride,
                  "scout_offset": offset},
        "seed_streams": "SeedSequence suffixes 50/51 (fresh)",
        "ongrid_admission": {
            "frames": len(ongrid),
            "per_rho_mean_recall_pm1": {
                f"rho={k:g}": round(float(v), 4)
                for k, v in strata.items()},
            "threshold": 0.90,
            "prerequisite_pass": admission_pass,
            "absolute_failures": int(ongrid.absolute_failure.sum()),
        },
        "dual_oracle": {
            "frames": len(off),
            "basis_mismatch_gap_db": {
                "median": float(off.basis_mismatch_gap_db.median()),
                "p90": float(off.basis_mismatch_gap_db.quantile(0.9)),
            },
            "search_gap_db": {
                "median": float(off.search_gap_db.median()),
                "p90": float(off.search_gap_db.quantile(0.9)),
                "negative_fraction": float(
                    (off.search_gap_db < 0).mean()),
            },
            "q4_reference": ("registered q=4 precheck: basis approx 6.7 dB "
                             "median, search approx 0"),
            "recall_half_cell_mean": float(off.recall_half_cell.mean()),
            "recall_one_cell_mean": float(off.recall_one_cell.mean()),
            "grid_collision_frames": int((off.grid_collisions > 0).sum()),
        },
        "scout_audit": {
            "bound_samples": scout_bound,
            "min_distance_median": float(
                off.min_scout_distance_samples.median()),
            "min_distance_p90": float(
                off.min_scout_distance_samples.quantile(0.9)),
            "min_distance_max": float(off.min_scout_distance_samples.max()),
            "max_below_bound": bool(
                off.min_scout_distance_samples.max() < scout_bound),
            "mod_q_class_counts": class_counts.tolist(),
            "mod_q_chisquare_p": float(chi_mod.pvalue),
            "fractional_residual_chisquare_p": float(chi_frac.pvalue),
            "per_mod_q_class_mean_scout_distance": per_class_dist,
        },
    }
    (out / "health_summary.json").write_text(
        json.dumps(summary, indent=2), "utf-8")

    print(f"[V7-HEALTH] run_id={run_id}")
    print(f"[V7-HEALTH] on-grid admission: per-rho recall "
          f"{dict((f'{k:g}', round(float(v), 4)) for k, v in strata.items())}"
          f" -> prerequisite {'PASS' if admission_pass else 'FAIL'}")
    print(f"[V7-HEALTH] dual oracle: basis_gap median "
          f"{summary['dual_oracle']['basis_mismatch_gap_db']['median']:.3f} "
          f"dB, search_gap median "
          f"{summary['dual_oracle']['search_gap_db']['median']:.3f} dB, "
          f"recall(1/2q)={summary['dual_oracle']['recall_half_cell_mean']:.3f}")
    print(f"[V7-HEALTH] scout: max {summary['scout_audit']['min_distance_max']:.4f}"
          f" < bound {scout_bound:.4f}: "
          f"{summary['scout_audit']['max_below_bound']}; "
          f"mod-q chi2 p={summary['scout_audit']['mod_q_chisquare_p']:.3f}, "
          f"frac chi2 p="
          f"{summary['scout_audit']['fractional_residual_chisquare_p']:.3f}")
    return 0 if admission_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
