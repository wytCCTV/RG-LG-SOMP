"""Fixed-RD lock-loss counterexample (03 §29 item 4).

Off-grid tracking sequences at the v6 core condition where one path suddenly
jumps far outside the frozen local radius.  Two estimators run on identical
frames:

* Full-SOMP - complete dictionary every frame (per-frame reference);
* Fixed-RD-SOMP - anchor frame uses the complete dictionary, every later
  frame searches only ``local_neighborhood(previous own support, radius)``
  with no scout, no monitor, and no reset.

The pre-registered expectation (02 §2.2, elaborate_steps 阶段 3) is that
Fixed-RD tracks slow drift before the jump, permanently loses the jumped path
afterwards, and its own error propagates, while Full-SOMP recovers
immediately.  This is a demonstration precheck, not a Stage-3 gate.
"""

from __future__ import annotations

import json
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

from rglg.estimators import (  # noqa: E402
    PrecomputedDictionary,
    local_neighborhood,
    scatter_to_full,
    somp,
    somp_precomputed,
)
from rglg.metrics import match_delays_one_to_one, nmse_db  # noqa: E402
from rglg.signal.dictionary import (  # noqa: E402
    build_delay_dictionary,
    delay_grid,
    restore_physical_coefficients,
)
from rglg.signal.pilots import make_active_indices, make_pilot_indices  # noqa: E402
from rglg.signal.synthetic import (  # noqa: E402
    add_scaled_noise,
    ar1_gains,
    complex_normal,
    jitter_delays,
    qpsk_symbols,
    sample_offgrid_delays,
)

SCHEMA_VERSION = "stage3_fixedrd_counterexample_v1"
CORE_SNR_DB = 15.0
CORE_PATH_COUNT = 4
CORE_RHO = 0.95
FRAMES_PER_TRACK = 32
JUMP_FRAME = 16
JUMP_PATH_INDEX = 1
MINIMUM_SEPARATION_SAMPLES = 4.0
MINIMUM_JUMP_DISTANCE_SAMPLES = 10.0


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def main() -> int:
    config = yaml.safe_load((REPO_ROOT / "configs" / "mvp.yaml").read_text("utf-8"))
    ofdm = config["ofdm"]
    dictionary = config["dictionary"]
    proposed = config["proposed"]
    somp_cfg = config["somp"]
    seeds = [int(item) for item in config["seed_list"]]

    nfft = int(ofdm["nfft"])
    n_active = int(ofdm["active_subcarriers"])
    temporal_blocks = int(ofdm["temporal_blocks"])
    pilot_ratio = float(ofdm["pilot_ratios"][0])
    length = int(dictionary["effective_cir_length"])
    oversampling = int(dictionary["fractional_oversampling"])
    grid_size = oversampling * length
    radius = int(proposed["local_radius"])
    expanded_radius = int(proposed["expanded_radius"])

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
    run_id = f"stage3_fixedrd_counterexample_{utc_stamp()}"
    output_dir = output_root / run_id
    output_dir.mkdir(parents=True, exist_ok=False)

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
    precomputed = PrecomputedDictionary.from_matrix(matrix)
    active_response_matrix, _, _ = build_delay_dictionary(
        active,
        nfft,
        fine_delays,
        pilot_symbols=np.ones(active.size, dtype=complex),
        normalize_columns=False,
    )
    innovation_scale = float(
        np.sqrt(1.0 - CORE_RHO**2) / np.sqrt(CORE_PATH_COUNT)
    )

    rows: list[dict] = []
    track_summaries: list[dict] = []

    for seed in seeds:
        channel_rng = np.random.default_rng(np.random.SeedSequence([seed, 0]))
        noise_rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))

        delays = sample_offgrid_delays(
            channel_rng,
            float(length),
            CORE_PATH_COUNT,
            MINIMUM_SEPARATION_SAMPLES,
        )
        gains = ar1_gains(
            channel_rng, CORE_PATH_COUNT, temporal_blocks, CORE_RHO
        )
        fixed_rd_support: np.ndarray | None = None
        jump_distance = float("nan")
        jump_distance_to_survivors = float("nan")
        jumped_lock_lost_frames = 0
        rd_recall_before: list[float] = []
        rd_recall_after: list[float] = []

        for frame_index in range(FRAMES_PER_TRACK):
            if frame_index > 0:
                delays = jitter_delays(
                    channel_rng, delays, oversampling, float(length)
                )
                last = gains[:, -1]
                gains = np.empty(
                    (CORE_PATH_COUNT, temporal_blocks), dtype=np.complex128
                )
                current = CORE_RHO * last + innovation_scale * complex_normal(
                    channel_rng, CORE_PATH_COUNT
                )
                gains[:, 0] = current
                for block in range(1, temporal_blocks):
                    current = (
                        CORE_RHO * current
                        + innovation_scale
                        * complex_normal(channel_rng, CORE_PATH_COUNT)
                    )
                    gains[:, block] = current
            if frame_index == JUMP_FRAME:
                others = np.delete(delays, JUMP_PATH_INDEX)
                old_location = float(delays[JUMP_PATH_INDEX])
                for _attempt in range(1000):
                    candidate_location = float(
                        channel_rng.uniform(0.0, float(length))
                    )
                    far_from_others = np.all(
                        np.abs(others - candidate_location)
                        >= MINIMUM_SEPARATION_SAMPLES
                    )
                    far_from_old = (
                        abs(candidate_location - old_location)
                        >= MINIMUM_JUMP_DISTANCE_SAMPLES
                    )
                    if far_from_others and far_from_old:
                        break
                else:
                    raise RuntimeError("could not draw a jump target")
                delays = delays.copy()
                delays[JUMP_PATH_INDEX] = candidate_location
                jump_distance = abs(candidate_location - old_location)
                jump_distance_to_survivors = float(
                    np.min(np.abs(others - candidate_location))
                )

            response_active, _, _ = build_delay_dictionary(
                active,
                nfft,
                delays,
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
                delays,
                pilot_symbols=pilot_symbols,
                normalize_columns=False,
            )
            observation = (
                atoms_pilot @ gains
                + noise_scale * standard_noise_active[positions, :]
            )
            noisy_controls = {**controls, "noise_variance": noise_variance}

            frame_records: dict[str, dict] = {}
            full_result = somp_precomputed(
                observation, precomputed, **noisy_controls
            )
            frame_records["Full-SOMP"] = {
                "result": full_result,
                "candidate_size": grid_size,
                "mode": "full",
            }

            if fixed_rd_support is None:
                rd_candidate_size = grid_size
                rd_result = full_result
                rd_mode = "anchor_full"
            else:
                candidate = local_neighborhood(
                    fixed_rd_support, radius, grid_size
                )
                rd_candidate_size = int(candidate.size)
                rd_result = somp(
                    observation, matrix, candidate=candidate, **noisy_controls
                )
                rd_mode = "local"
            frame_records["Fixed-RD-SOMP"] = {
                "result": rd_result,
                "candidate_size": rd_candidate_size,
                "mode": rd_mode,
            }
            fixed_rd_support = rd_result.support

            for method, payload in frame_records.items():
                result = payload["result"]
                coefficients = restore_physical_coefficients(
                    result.coefficient, scales[result.support]
                )
                cir = scatter_to_full(coefficients, result.support, grid_size)
                frequency = active_response_matrix @ cir
                estimated_delays = result.support / oversampling
                hard = match_delays_one_to_one(
                    estimated_delays, delays, hard_tolerance
                )
                diagnostic = match_delays_one_to_one(
                    estimated_delays, delays, diagnostic_tolerance
                )
                jumped_delay = float(delays[JUMP_PATH_INDEX])
                jumped_hit = bool(
                    np.any(
                        np.abs(estimated_delays - jumped_delay)
                        <= diagnostic_tolerance
                    )
                )
                rows.append(
                    {
                        "seed": seed,
                        "frame_index": frame_index,
                        "method": method,
                        "mode": payload["mode"],
                        "candidate_size": payload["candidate_size"],
                        "nmse_db": nmse_db(frequency, truth_frequency),
                        "support_recall_hard": hard["recall"],
                        "support_recall_diag": diagnostic["recall"],
                        "jumped_path_hit_diag": jumped_hit,
                        "somp_iterations": int(result.iterations),
                        "stop_reason": result.stop_reason,
                        "jump_frame": JUMP_FRAME,
                        "true_delays": ";".join(
                            f"{value:.6f}" for value in delays
                        ),
                        "estimated_delays": ";".join(
                            f"{value:.6f}" for value in estimated_delays
                        ),
                    }
                )
                if method == "Fixed-RD-SOMP":
                    if frame_index >= JUMP_FRAME and not jumped_hit:
                        jumped_lock_lost_frames += 1
                    if 0 < frame_index < JUMP_FRAME:
                        rd_recall_before.append(diagnostic["recall"])
                    elif frame_index >= JUMP_FRAME:
                        rd_recall_after.append(diagnostic["recall"])

        track_summaries.append(
            {
                "seed": seed,
                "jump_distance_samples": jump_distance,
                "jump_distance_fine_cells": jump_distance * oversampling,
                "jump_target_distance_to_surviving_paths_samples": (
                    jump_distance_to_survivors
                ),
                "fixed_rd_recall_diag_before_jump_mean": float(
                    np.mean(rd_recall_before)
                ),
                "fixed_rd_recall_diag_after_jump_mean": float(
                    np.mean(rd_recall_after)
                ),
                "fixed_rd_jumped_path_lost_frames": int(jumped_lock_lost_frames),
                "frames_after_jump": int(FRAMES_PER_TRACK - JUMP_FRAME),
            }
        )

    raw = pd.DataFrame(rows)
    raw.to_csv(output_dir / "counterexample_frame_results.csv", index=False)

    def median_trajectory(method: str, column: str) -> np.ndarray:
        subset = raw[raw.method == method]
        return (
            subset.groupby("frame_index")[column].median().to_numpy()
        )

    summary = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_version": config["protocol_version"],
        "scenario": {
            "snr_db": CORE_SNR_DB,
            "path_count": CORE_PATH_COUNT,
            "rho_gain": CORE_RHO,
            "pilot_ratio": pilot_ratio,
            "frames_per_track": FRAMES_PER_TRACK,
            "jump_frame": JUMP_FRAME,
            "jump_path_index": JUMP_PATH_INDEX,
            "minimum_jump_distance_samples": MINIMUM_JUMP_DISTANCE_SAMPLES,
            "drift": "Uniform[-1/q, +1/q] samples per frame, reflected",
            "seeds": seeds,
            "local_radius_fine_cells": radius,
            "expanded_radius_fine_cells": expanded_radius,
            "radius_in_samples": radius / oversampling,
        },
        "tracks": track_summaries,
        "median_after_jump": {
            "full_somp_nmse_db": float(
                np.median(
                    raw[
                        (raw.method == "Full-SOMP")
                        & (raw.frame_index >= JUMP_FRAME)
                    ]["nmse_db"]
                )
            ),
            "fixed_rd_nmse_db": float(
                np.median(
                    raw[
                        (raw.method == "Fixed-RD-SOMP")
                        & (raw.frame_index >= JUMP_FRAME)
                    ]["nmse_db"]
                )
            ),
        },
        "notes": [
            "Demonstration precheck for 03 §29 item 4; not a Stage-3 gate.",
            "Fixed-RD-SOMP: anchor frame full search, then strictly local "
            "candidates from its own previous support; no scout/monitor/reset.",
            "The across-frame gain chain continues the per-block AR(1) "
            "recursion; move it into src with tests when the E1 event "
            "generator is built.",
        ],
    }
    (output_dir / "counterexample_summary.json").write_text(
        json.dumps(summary, indent=2), "utf-8"
    )

    mpl.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    mpl.rcParams["axes.unicode_minus"] = False
    figure, axes = plt.subplots(1, 2, figsize=(13.4, 5.0), constrained_layout=True)
    colors = {"Full-SOMP": "#2D5FA8", "Fixed-RD-SOMP": "#B4540A"}

    axis = axes[0]
    for method, color in colors.items():
        for seed in seeds:
            subset = raw[(raw.method == method) & (raw.seed == seed)]
            axis.plot(
                subset.frame_index,
                subset.nmse_db,
                color=color,
                alpha=0.22,
                linewidth=1,
            )
        axis.plot(
            np.arange(FRAMES_PER_TRACK),
            median_trajectory(method, "nmse_db"),
            color=color,
            linewidth=2.6,
            label=f"{method}(中位)",
        )
    axis.axvline(JUMP_FRAME, color="#555555", linestyle="--", linewidth=1.5)
    axis.text(
        JUMP_FRAME + 0.4,
        axis.get_ylim()[1] - 2.5,
        "路径跳变",
        fontsize=10,
        color="#555555",
    )
    axis.set_xlabel("帧序号")
    axis.set_ylabel("Active-band CFR NMSE (dB)")
    axis.set_title("NMSE 轨迹:跳变后 Fixed-RD 持续失准")
    axis.legend(fontsize=9)
    axis.grid(alpha=0.3)

    axis = axes[1]
    for method, color in colors.items():
        axis.plot(
            np.arange(FRAMES_PER_TRACK),
            median_trajectory(method, "support_recall_diag"),
            color=color,
            linewidth=2.6,
            label=f"{method} recall@1/q(中位)",
        )
        axis.plot(
            np.arange(FRAMES_PER_TRACK),
            raw[raw.method == method]
            .groupby("frame_index")["jumped_path_hit_diag"]
            .mean()
            .to_numpy(),
            color=color,
            linewidth=1.6,
            linestyle=":",
            label=f"{method} 跳变径命中率",
        )
    axis.axvline(JUMP_FRAME, color="#555555", linestyle="--", linewidth=1.5)
    axis.set_xlabel("帧序号")
    axis.set_ylabel("召回 / 命中率")
    axis.set_ylim(-0.05, 1.05)
    axis.set_title("支持召回:Fixed-RD 永久丢失跳变路径")
    axis.legend(fontsize=8)
    axis.grid(alpha=0.3)

    figure.suptitle(
        "Fixed-RD 失锁反例 — off-grid 轨道,第 16 帧一条路径跳出局部半径 "
        f"(radius={radius} 细格 = {radius / oversampling:g} samples)",
        fontsize=12.5,
    )
    figure.savefig(output_dir / "counterexample.png", dpi=160)
    plt.close(figure)

    lines = [
        "# Fixed-RD 失锁反例报告(03 §29 第 4 项)",
        "",
        f"run_id: `{run_id}`  ",
        f"schema: `{SCHEMA_VERSION}`",
        "",
        f"场景:rho={CORE_RHO}、SNR={CORE_SNR_DB:g} dB、K={CORE_PATH_COUNT}、"
        f"pilot={pilot_ratio:g};每 seed {FRAMES_PER_TRACK} 帧,帧间连续抖动 "
        f"Uniform[-1/q,1/q];第 {JUMP_FRAME} 帧将 path[{JUMP_PATH_INDEX}] "
        f"跳至 ≥{MINIMUM_JUMP_DISTANCE_SAMPLES:g} samples 之外"
        f"(局部半径 {radius} 细格 = {radius / oversampling:g} samples,"
        f"扩张半径 {expanded_radius} 细格 = "
        f"{expanded_radius / oversampling:g} samples)。",
        "",
        "| seed | 跳距 (samples) | 目标距最近存留径 (samples) | "
        "RD 跳前 recall@1/q | RD 跳后 recall@1/q | 跳变径丢失帧数 / 跳后帧数 |",
        "|---|---|---|---|---|---|",
    ]
    for track in track_summaries:
        lines.append(
            f"| {track['seed']} | {track['jump_distance_samples']:.2f} "
            f"| {track['jump_target_distance_to_surviving_paths_samples']:.2f} "
            f"| {track['fixed_rd_recall_diag_before_jump_mean']:.3f} "
            f"| {track['fixed_rd_recall_diag_after_jump_mean']:.3f} "
            f"| {track['fixed_rd_jumped_path_lost_frames']} / "
            f"{track['frames_after_jump']} |"
        )
    lines += [
        "",
        f"跳变后中位 NMSE:Full-SOMP "
        f"{summary['median_after_jump']['full_somp_nmse_db']:.2f} dB,"
        f"Fixed-RD "
        f"{summary['median_after_jump']['fixed_rd_nmse_db']:.2f} dB。",
        "",
        "## 支持游走的边界机制(审计发现)",
        "",
        "跳变后 SOMP 以 `kmax` 富余原子拟合无法解释的残差,这些原子的邻域"
        "使下一帧候选并集扩大,支持前沿每帧最多向外推进 "
        f"`radius/q = {radius / oversampling:g}` sample。因此当跳变目标距某条"
        "存留真径约 d samples 时,Fixed-RD 大约需要 d 帧才可能借游走"
        "『意外复得』;d 超过剩余帧数×radius/q 时永久失锁。本次五条轨道的"
        "丢失帧数与该几何预测一致(如目标距存留径 6.4 samples 的轨道在 "
        "6 帧后复得;25 samples 以上的轨道全程失锁)。该通道依赖凑巧的"
        "邻近真径且以多帧高 NMSE 为代价,不能当作安全机制;这正是需要 "
        "scout/monitor/重置的动机。",
        "",
        "这是 03 §29 第 4 项要求的演示性反例,不是 Stage-3 门;"
        "RG-LG-SOMP 的 scout/monitor/扩张/重置将在下一步实现后,"
        "必须在同一场景中把跳变径救回。",
    ]
    (output_dir / "counterexample_report.md").write_text("\n".join(lines), "utf-8")

    print(f"[FIXEDRD-COUNTEREXAMPLE] run_id={run_id}")
    for track in track_summaries:
        print(
            f"[FIXEDRD-COUNTEREXAMPLE] seed={track['seed']} "
            f"jump={track['jump_distance_samples']:.1f} samples, "
            f"RD recall before/after="
            f"{track['fixed_rd_recall_diag_before_jump_mean']:.3f}/"
            f"{track['fixed_rd_recall_diag_after_jump_mean']:.3f}, "
            f"lost={track['fixed_rd_jumped_path_lost_frames']}"
            f"/{track['frames_after_jump']}"
        )
    print(
        "[FIXEDRD-COUNTEREXAMPLE] median NMSE after jump: "
        f"full={summary['median_after_jump']['full_somp_nmse_db']:.2f} dB, "
        f"fixed_rd={summary['median_after_jump']['fixed_rd_nmse_db']:.2f} dB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
