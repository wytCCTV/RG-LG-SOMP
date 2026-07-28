"""Stage-3 off-grid oracle-track precheck (route.md §7.2 items 1-4).

Runs the frozen v6 core condition (pilot=1/4, SNR=15 dB, K=4, both rho) on
independent OFF-GRID frames and reports, without freezing any new gate:

* Full-SOMP, `Oracle-continuous-delay-LS`, and `Oracle-nearest-grid-LS`
  active-band CFR NMSE on identical frames;
* per-frame `basis_mismatch_gap = grid_oracle - continuous_oracle` and
  `search_gap = full - grid_oracle`;
* one-to-one physical-delay support matching at 1/(2q) (hard) and 1/q
  (diagnostic) samples;
* the mod-q / fractional-residual audits and the frozen scout candidate's
  truth-to-scout distance audit;
* an on-grid coincidence sanity block where both oracles must agree.

Channel and noise use independent random streams as required for the off-grid
main track.  Off-grid health thresholds are NOT decided here: they must be
frozen later on calibration data (03 §20.1).
"""

from __future__ import annotations

import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

# Pin BLAS threading before NumPy loads so results are bit-reproducible.
for _thread_variable in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_thread_variable] = "1"

import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import matplotlib as mpl  # noqa: E402

mpl.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from scipy.stats import chisquare  # noqa: E402

from rglg.estimators import (  # noqa: E402
    PrecomputedDictionary,
    least_squares,
    oracle_support_ls,
    scatter_to_full,
    somp_precomputed,
)
from rglg.metrics import (  # noqa: E402
    fractional_grid_audit,
    match_delays_one_to_one,
    nmse_db,
)
from rglg.signal.dictionary import (  # noqa: E402
    build_delay_dictionary,
    delay_grid,
    map_delays_to_nearest_grid,
    restore_physical_coefficients,
)
from rglg.signal.pilots import make_active_indices, make_pilot_indices  # noqa: E402
from rglg.signal.synthetic import (  # noqa: E402
    add_scaled_noise,
    ar1_gains,
    complex_normal,
    qpsk_symbols,
    sample_offgrid_delays,
    select_separated_integer_support,
)

SCHEMA_VERSION = "stage3_offgrid_precheck_v1"
CORE_SNR_DB = 15.0
CORE_PATH_COUNT = 4
FRAMES_PER_SEED_RHO = 25
ONGRID_SANITY_FRAMES_PER_RHO = 10
MINIMUM_SEPARATION_SAMPLES = 4.0


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def main() -> int:
    config = yaml.safe_load((REPO_ROOT / "configs" / "mvp.yaml").read_text("utf-8"))
    ofdm = config["ofdm"]
    dictionary = config["dictionary"]
    proposed = config["proposed"]
    somp_cfg = config["somp"]
    seeds = [int(item) for item in config["seed_list"]]
    rhos = [float(item) for item in config["synthetic"]["rho_gain"]]

    nfft = int(ofdm["nfft"])
    n_active = int(ofdm["active_subcarriers"])
    temporal_blocks = int(ofdm["temporal_blocks"])
    pilot_ratio = float(ofdm["pilot_ratios"][0])
    length = int(dictionary["effective_cir_length"])
    oversampling = int(dictionary["fractional_oversampling"])
    grid_size = oversampling * length
    scout_stride = int(proposed["scout_stride"])
    scout_offset = int(proposed["scout_offset"])

    controls = {
        "kmax": int(somp_cfg["kmax"]),
        "residual_stop": somp_cfg["residual_stop"],
        "noise_residual_multiplier": float(somp_cfg["noise_residual_multiplier"]),
        "min_relative_improvement": float(somp_cfg["min_relative_improvement"]),
        "max_condition_number": float(somp_cfg["max_condition_number"]),
    }

    hard_tolerance = 1.0 / (2.0 * oversampling)
    diagnostic_tolerance = 1.0 / oversampling

    output_root = REPO_ROOT.parent / "Stage_Output" / "Stage_three" / "prechecks"
    run_id = f"stage3_offgrid_track_{utc_stamp()}"
    output_dir = output_root / run_id
    output_dir.mkdir(parents=True, exist_ok=False)

    # --- frozen dictionary objects (mirrors run_e0.build_dictionary_bundles) ---
    active = make_active_indices(nfft, n_active)
    symbols_all = qpsk_symbols(np.random.default_rng(seeds[0]), n_active)
    pilot_bins = make_pilot_indices(active, pilot_ratio, kind=ofdm["pilot_pattern"])
    active_position = {int(raw): index for index, raw in enumerate(active)}
    positions = np.asarray([active_position[int(item)] for item in pilot_bins])
    pilot_symbols = symbols_all[positions]
    fine_delays = delay_grid(length, oversampling)
    matrix, _, scales = build_delay_dictionary(
        pilot_bins,
        nfft,
        fine_delays,
        pilot_symbols=pilot_symbols,
        normalize_columns=bool(dictionary["normalize_columns"]),
    )
    matrix_physical = matrix * scales.reshape(1, -1)
    precomputed = PrecomputedDictionary.from_matrix(matrix)
    active_response_matrix, _, _ = build_delay_dictionary(
        active,
        nfft,
        fine_delays,
        pilot_symbols=np.ones(active.size, dtype=complex),
        normalize_columns=False,
    )

    scout_indices = np.arange(scout_offset, grid_size, scout_stride)
    scout_delays = scout_indices / oversampling

    rows: list[dict] = []
    all_true_delays: list[np.ndarray] = []
    scout_distances: list[np.ndarray] = []

    def run_frame(
        seed: int,
        rho_index: int,
        rho: float,
        frame_index: int,
        true_delays: np.ndarray,
        track: str,
    ) -> None:
        channel_rng = np.random.default_rng(
            np.random.SeedSequence([seed, rho_index, frame_index, 0])
        )
        noise_rng = np.random.default_rng(
            np.random.SeedSequence([seed, rho_index, frame_index, 1])
        )
        gains = ar1_gains(channel_rng, true_delays.size, temporal_blocks, rho)

        response_active, _, _ = build_delay_dictionary(
            active,
            nfft,
            true_delays,
            pilot_symbols=np.ones(active.size, dtype=complex),
            normalize_columns=False,
        )
        truth_frequency = response_active @ gains
        standard_noise_active = complex_normal(
            noise_rng, (active.size, temporal_blocks)
        )
        _, noise_scale = add_scaled_noise(
            truth_frequency, standard_noise_active, CORE_SNR_DB
        )
        noise_variance = float(
            noise_scale**2 * np.mean(np.abs(standard_noise_active) ** 2)
        )

        atoms_pilot, _, _ = build_delay_dictionary(
            pilot_bins,
            nfft,
            true_delays,
            pilot_symbols=pilot_symbols,
            normalize_columns=False,
        )
        clean_pilot = atoms_pilot @ gains
        observation = (
            clean_pilot + noise_scale * standard_noise_active[positions, :]
        )

        noisy_controls = {**controls, "noise_variance": noise_variance}
        full_result = somp_precomputed(observation, precomputed, **noisy_controls)
        full_coefficients = restore_physical_coefficients(
            full_result.coefficient, scales[full_result.support]
        )
        full_cir = scatter_to_full(
            full_coefficients, full_result.support, grid_size
        )
        full_frequency = active_response_matrix @ full_cir

        continuous_gains = least_squares(atoms_pilot, observation)
        continuous_frequency = response_active @ continuous_gains

        per_delay, unique_indices, collisions = map_delays_to_nearest_grid(
            true_delays, oversampling, grid_size
        )
        grid_cir = oracle_support_ls(observation, matrix_physical, unique_indices)
        grid_frequency = active_response_matrix @ grid_cir

        nmse_full = nmse_db(full_frequency, truth_frequency)
        nmse_continuous = nmse_db(continuous_frequency, truth_frequency)
        nmse_grid = nmse_db(grid_frequency, truth_frequency)

        estimated_delays = full_result.support / oversampling
        hard = match_delays_one_to_one(
            estimated_delays, true_delays, hard_tolerance
        )
        diagnostic = match_delays_one_to_one(
            estimated_delays, true_delays, diagnostic_tolerance
        )

        rows.append(
            {
                "track": track,
                "seed": seed,
                "rho_gain": rho,
                "frame_index": frame_index,
                "snr_db": CORE_SNR_DB,
                "pilot_ratio": pilot_ratio,
                "path_count": int(true_delays.size),
                "true_delays": ";".join(f"{value:.6f}" for value in true_delays),
                "nmse_full_db": nmse_full,
                "nmse_continuous_oracle_db": nmse_continuous,
                "nmse_grid_oracle_db": nmse_grid,
                "basis_mismatch_gap_db": nmse_grid - nmse_continuous,
                "search_gap_db": nmse_full - nmse_grid,
                "grid_oracle_collisions": collisions,
                "somp_iterations": int(full_result.iterations),
                "somp_stop_reason": full_result.stop_reason,
                "support_recall_hard": hard["recall"],
                "support_precision_hard": hard["precision"],
                "support_recall_diag": diagnostic["recall"],
                "support_precision_diag": diagnostic["precision"],
                "noise_variance": noise_variance,
            }
        )
        if track == "offgrid":
            all_true_delays.append(true_delays.copy())
            distance = np.min(
                np.abs(true_delays.reshape(-1, 1) - scout_delays.reshape(1, -1)),
                axis=1,
            )
            scout_distances.append(distance)

    # --- off-grid main block -------------------------------------------------
    for seed in seeds:
        for rho_index, rho in enumerate(rhos):
            for frame_index in range(FRAMES_PER_SEED_RHO):
                delay_rng = np.random.default_rng(
                    np.random.SeedSequence([seed, rho_index, frame_index, 2])
                )
                true_delays = sample_offgrid_delays(
                    delay_rng,
                    float(length),
                    CORE_PATH_COUNT,
                    MINIMUM_SEPARATION_SAMPLES,
                )
                run_frame(seed, rho_index, rho, frame_index, true_delays, "offgrid")

    # --- on-grid coincidence sanity -----------------------------------------
    coincidence_failures = 0
    for rho_index, rho in enumerate(rhos):
        for frame_index in range(ONGRID_SANITY_FRAMES_PER_RHO):
            delay_rng = np.random.default_rng(
                np.random.SeedSequence([seeds[0], rho_index, frame_index, 3])
            )
            support = select_separated_integer_support(
                delay_rng,
                length,
                CORE_PATH_COUNT,
                oversampling,
                int(MINIMUM_SEPARATION_SAMPLES),
            )
            true_delays = support / oversampling
            run_frame(
                seeds[0],
                rho_index,
                rho,
                1000 + frame_index,
                true_delays,
                "ongrid_sanity",
            )
            gap = rows[-1]["basis_mismatch_gap_db"]
            if not math.isfinite(gap) or abs(gap) > 1.0e-9:
                coincidence_failures += 1

    raw = pd.DataFrame(rows)
    raw.to_csv(output_dir / "offgrid_frame_results.csv", index=False)

    # --- aggregates ----------------------------------------------------------
    offgrid = raw[raw.track == "offgrid"]
    aggregates: list[dict] = []
    for rho in rhos:
        subset = offgrid[offgrid.rho_gain == rho]
        record = {"rho_gain": rho, "frames": int(len(subset))}
        for column in (
            "nmse_full_db",
            "nmse_continuous_oracle_db",
            "nmse_grid_oracle_db",
            "basis_mismatch_gap_db",
            "search_gap_db",
        ):
            record[f"{column}_median"] = float(subset[column].median())
            record[f"{column}_p90"] = float(subset[column].quantile(0.90))
        for column in (
            "support_recall_hard",
            "support_recall_diag",
            "support_precision_diag",
        ):
            record[f"{column}_mean"] = float(subset[column].mean())
        record["kmax_stop_fraction"] = float(
            (subset.somp_stop_reason == "kmax").mean()
        )
        aggregates.append(record)
    aggregate_frame = pd.DataFrame(aggregates)
    aggregate_frame.to_csv(output_dir / "offgrid_aggregates.csv", index=False)

    # --- audits --------------------------------------------------------------
    pooled_delays = np.concatenate(all_true_delays)
    audit = fractional_grid_audit(pooled_delays, oversampling)
    mod_counts = audit["mod_q_counts"]
    mod_chi = chisquare(mod_counts)
    residual_histogram, _ = np.histogram(
        audit["fractional_residuals"], bins=8, range=(-0.5, 0.5)
    )
    residual_chi = chisquare(residual_histogram)
    pooled_scout = np.concatenate(scout_distances)
    scout_cell = scout_stride / oversampling
    resonance = {
        str(cls): float(
            np.mean(pooled_scout[audit["nearest_fine_indices"] % oversampling == cls])
        )
        for cls in range(oversampling)
    }

    summary = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_version": config["protocol_version"],
        "core_condition": {
            "pilot_ratio": pilot_ratio,
            "snr_db": CORE_SNR_DB,
            "path_count": CORE_PATH_COUNT,
            "rho_gain": rhos,
            "seeds": seeds,
            "frames_per_seed_rho": FRAMES_PER_SEED_RHO,
            "temporal_blocks": temporal_blocks,
            "minimum_separation_samples": MINIMUM_SEPARATION_SAMPLES,
        },
        "random_streams": {
            "channel": "SeedSequence([seed, rho_index, frame_index, 0])",
            "noise": "SeedSequence([seed, rho_index, frame_index, 1])",
            "delays": "SeedSequence([seed, rho_index, frame_index, 2])",
            "ongrid_sanity_delays": "SeedSequence([seed, rho_index, frame_index, 3])",
        },
        "somp_controls": controls,
        "support_tolerances_samples": {
            "hard": hard_tolerance,
            "diagnostic": diagnostic_tolerance,
        },
        "aggregates": aggregates,
        "ongrid_sanity": {
            "frames": int((raw.track == "ongrid_sanity").sum()),
            "oracle_coincidence_failures": int(coincidence_failures),
            "max_abs_basis_mismatch_gap_db": float(
                raw[raw.track == "ongrid_sanity"]["basis_mismatch_gap_db"]
                .abs()
                .max()
            ),
        },
        "audits": {
            "pooled_true_delay_count": int(pooled_delays.size),
            "mod_q_counts": [int(value) for value in mod_counts],
            "mod_q_chisquare_pvalue": float(mod_chi.pvalue),
            "fractional_residual_histogram_8bin": [
                int(value) for value in residual_histogram
            ],
            "fractional_residual_chisquare_pvalue": float(residual_chi.pvalue),
            "scout": {
                "stride": scout_stride,
                "offset": scout_offset,
                "gcd_stride_q": int(np.gcd(scout_stride, oversampling)),
                "offset_mod_q": int(scout_offset % oversampling),
                "atom_count": int(scout_indices.size),
                "truth_distance_median_samples": float(np.median(pooled_scout)),
                "truth_distance_p90_samples": float(
                    np.quantile(pooled_scout, 0.90)
                ),
                "truth_distance_max_samples": float(np.max(pooled_scout)),
                "worst_case_half_cell_samples": float(scout_cell / 2.0),
                "mean_distance_by_mod_q_class": resonance,
            },
        },
        "notes": [
            "No off-grid gate threshold is frozen here; calibration must do "
            "that separately (03 §20.1).",
            "CIR-domain NMSE is undefined against continuous-delay truth and "
            "is intentionally absent; active-band CFR is the primary metric.",
            "All-pilot estimation as in E0; the fit/monitor split enters only "
            "with the Stage-3 router.",
        ],
    }
    (output_dir / "offgrid_summary.json").write_text(
        json.dumps(summary, indent=2), "utf-8"
    )

    # --- figure --------------------------------------------------------------
    mpl.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    mpl.rcParams["axes.unicode_minus"] = False
    figure, axes = plt.subplots(2, 2, figsize=(12.6, 9.2), constrained_layout=True)

    palette = {
        "nmse_continuous_oracle_db": ("#2D5FA8", "Oracle-continuous-delay-LS"),
        "nmse_grid_oracle_db": ("#B4540A", "Oracle-nearest-grid-LS"),
        "nmse_full_db": ("#1B7F5C", "Full-SOMP"),
    }
    axis = axes[0, 0]
    for column, (color, label) in palette.items():
        for rho, style in zip(rhos, ("-", "--")):
            values = np.sort(offgrid[offgrid.rho_gain == rho][column].to_numpy())
            axis.plot(
                values,
                np.linspace(0.0, 1.0, values.size, endpoint=True),
                style,
                color=color,
                linewidth=2,
                label=f"{label} (ρ={rho:.2f})",
            )
    axis.set_xlabel("Active-band CFR NMSE (dB)")
    axis.set_ylabel("经验 CDF")
    axis.set_title("off-grid 核心条件:方法 NMSE CDF")
    axis.legend(fontsize=7.5)
    axis.grid(alpha=0.3)

    axis = axes[0, 1]
    axis.hist(
        offgrid["basis_mismatch_gap_db"],
        bins=30,
        color="#B4540A",
        alpha=0.75,
        label="basis_mismatch_gap",
    )
    axis.hist(
        offgrid["search_gap_db"],
        bins=30,
        color="#1B7F5C",
        alpha=0.6,
        label="search_gap",
    )
    axis.set_xlabel("gap (dB)")
    axis.set_ylabel("帧数")
    axis.set_title("basis mismatch 与 search gap 分布")
    axis.legend(fontsize=8.5)
    axis.grid(alpha=0.3)

    axis = axes[1, 0]
    axis.hist(
        audit["fractional_residuals"],
        bins=16,
        range=(-0.5, 0.5),
        color="#2D5FA8",
        alpha=0.8,
    )
    axis.set_xlabel("分数残差(细格单位)")
    axis.set_ylabel("路径数")
    axis.set_title(
        "真延迟到最近细格的分数残差 "
        f"(χ² p={residual_chi.pvalue:.3f}; mod-q p={mod_chi.pvalue:.3f})"
    )
    axis.grid(alpha=0.3)

    axis = axes[1, 1]
    axis.hist(pooled_scout, bins=24, color="#6F4E7C", alpha=0.8)
    axis.axvline(
        scout_cell / 2.0,
        color="#B4540A",
        linewidth=2,
        linestyle="--",
        label=f"最坏半格 {scout_cell / 2.0:.3f} samples",
    )
    axis.set_xlabel("真延迟到最近 scout 原子距离 (samples)")
    axis.set_ylabel("路径数")
    axis.set_title(
        f"scout 距离审计 (stride={scout_stride}, offset={scout_offset})"
    )
    axis.legend(fontsize=8.5)
    axis.grid(alpha=0.3)

    figure.suptitle(
        "Stage-3 off-grid oracle 预检 — pilot 1/4, SNR 15 dB, K=4, "
        f"{int(len(offgrid))} off-grid 帧",
        fontsize=13,
    )
    figure.savefig(output_dir / "offgrid_precheck.png", dpi=160)
    plt.close(figure)

    # --- report --------------------------------------------------------------
    lines = [
        "# Stage-3 off-grid oracle 预检报告",
        "",
        f"run_id: `{run_id}`  ",
        f"schema: `{SCHEMA_VERSION}`  ",
        f"协议: `{config['protocol_version']}`(参数全部取自冻结 mvp.yaml)",
        "",
        "本预检不冻结任何 off-grid 门槛;门槛必须由 calibration 独立标定"
        "(03 §20.1)。CIR NMSE 对连续延迟真值无定义,故只报 active-band CFR。",
        "",
        "## 逐 rho 汇总(off-grid 250 帧)",
        "",
        "| rho | 帧数 | full median/P90 | cont-oracle median/P90 | "
        "grid-oracle median/P90 | basis gap median/P90 | "
        "search gap median/P90 | recall hard/diag |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for record in aggregates:
        lines.append(
            f"| {record['rho_gain']:.2f} | {record['frames']} "
            f"| {record['nmse_full_db_median']:.2f} / "
            f"{record['nmse_full_db_p90']:.2f} "
            f"| {record['nmse_continuous_oracle_db_median']:.2f} / "
            f"{record['nmse_continuous_oracle_db_p90']:.2f} "
            f"| {record['nmse_grid_oracle_db_median']:.2f} / "
            f"{record['nmse_grid_oracle_db_p90']:.2f} "
            f"| {record['basis_mismatch_gap_db_median']:.2f} / "
            f"{record['basis_mismatch_gap_db_p90']:.2f} "
            f"| {record['search_gap_db_median']:.2f} / "
            f"{record['search_gap_db_p90']:.2f} "
            f"| {record['support_recall_hard_mean']:.3f} / "
            f"{record['support_recall_diag_mean']:.3f} |"
        )
    ongrid_info = summary["ongrid_sanity"]
    audit_info = summary["audits"]
    scout_info = audit_info["scout"]
    lines += [
        "",
        "## on-grid 重合 sanity",
        "",
        f"- 帧数 {ongrid_info['frames']},双 oracle 不重合帧数 "
        f"{ongrid_info['oracle_coincidence_failures']},最大 |gap| "
        f"{ongrid_info['max_abs_basis_mismatch_gap_db']:.2e} dB。",
        "",
        "## 审计",
        "",
        f"- 真延迟总数 {audit_info['pooled_true_delay_count']};"
        f"最近细格 mod-q 计数 {audit_info['mod_q_counts']}"
        f"(χ² p={audit_info['mod_q_chisquare_pvalue']:.3f});"
        f"分数残差 8-bin χ² p="
        f"{audit_info['fractional_residual_chisquare_pvalue']:.3f}。",
        f"- scout(stride={scout_info['stride']}, offset={scout_info['offset']}):"
        f"gcd(stride,q)={scout_info['gcd_stride_q']},offset mod q="
        f"{scout_info['offset_mod_q']},原子数 {scout_info['atom_count']};"
        f"真延迟到最近 scout 原子距离 median/P90/max = "
        f"{scout_info['truth_distance_median_samples']:.3f}/"
        f"{scout_info['truth_distance_p90_samples']:.3f}/"
        f"{scout_info['truth_distance_max_samples']:.3f} samples"
        f"(理论最坏半格 {scout_info['worst_case_half_cell_samples']:.3f});"
        f"各 mod-q 类平均距离 {scout_info['mean_distance_by_mod_q_class']}。",
        "",
        "## 解读边界",
        "",
        "- `search_gap` 为 Full-SOMP 相对离散字典 oracle 的搜索损失;"
        "`basis_mismatch_gap` 为离散字典本身相对连续延迟的表示损失。",
        "- 本预检使用全部 128 导频(与 E0 同口径);fit/monitor 拆分随 "
        "Stage-3 路由器引入。",
        "- 每帧通道/噪声/延迟使用互相独立的确定性随机流(见 summary)。",
    ]
    (output_dir / "offgrid_report.md").write_text("\n".join(lines), "utf-8")

    print(f"[OFFGRID-PRECHECK] run_id={run_id}")
    for record in aggregates:
        print(
            f"[OFFGRID-PRECHECK] rho={record['rho_gain']:.2f} "
            f"full median={record['nmse_full_db_median']:.2f} dB, "
            f"basis gap median={record['basis_mismatch_gap_db_median']:.2f} dB, "
            f"search gap median={record['search_gap_db_median']:.2f} dB, "
            f"recall(hard)={record['support_recall_hard_mean']:.3f}"
        )
    print(
        "[OFFGRID-PRECHECK] on-grid coincidence failures="
        f"{coincidence_failures}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
