"""Preliminary Blue-1 calibration of the effective CIR window.

This script is deliberately narrower than Gate 0 and Stage 2:

* it reads only the calibration file ``blue_1.mat``;
* it calls the official local ``uwa_channels.unpack`` implementation;
* it restores all 2553 stored time snapshots by requesting ``fs=fs_time``;
* it adds no delay-axis buffer and never resamples the delay axis;
* it measures the minimum prefix containing 99% of CIR energy per snapshot;
* it takes the empirical higher 95th percentile of those lengths; and
* it writes a new, isolated evidence bundle below
  ``Stage_Output/Stage_one/calibration``.

The array-0 result is primary because the experiment protocol freezes
``array_index=0``.  Pooled and per-array results are emitted only as a
sensitivity analysis.  The result is a single-file preliminary value, not a
Blue-1--10 freeze and not a CP-length decision.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import json
import math
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import h5py
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parent
DEFAULT_CHANNEL_PATH = WORKSPACE_ROOT / "blue_1.mat"
DEFAULT_OUTPUT_ROOT = (
    WORKSPACE_ROOT / "Stage_Output" / "Stage_one" / "calibration"
)
OFFICIAL_TOOLBOX_SRC = WORKSPACE_ROOT / "python-main" / "python-main" / "src"
EXPECTED_BLUE_1_MD5 = "6776481ad636e40b1d6038fa37121fb7"
EXPECTED_BLUE_1_SIZE = 206_132_594
PRIMARY_ARRAY_INDEX = 0
ENERGY_FRACTION = 0.99
SNAPSHOT_COVERAGE = 0.95
BASEBAND_FS_HZ = 8_000.0
CP_CANDIDATES = (128, 256, 512, 1024)
RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")

if str(OFFICIAL_TOOLBOX_SRC) not in sys.path:
    sys.path.insert(0, str(OFFICIAL_TOOLBOX_SRC))

from uwa_channels import unpack  # noqa: E402


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def default_run_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return f"blue1_cir_window_{stamp}"


def jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return str(value)
    return value


def write_json(destination: Path, payload: dict[str, Any]) -> None:
    destination.write_text(
        json.dumps(
            jsonable(payload),
            indent=2,
            ensure_ascii=False,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def hash_file(
    path: Path,
    *,
    chunk_bytes: int = 8 * 1024 * 1024,
) -> dict[str, str]:
    sha256 = hashlib.sha256()
    md5 = hashlib.md5()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_bytes):
            sha256.update(chunk)
            md5.update(chunk)
    return {"sha256": sha256.hexdigest(), "md5": md5.hexdigest()}


def empirical_higher_quantile(values: np.ndarray, probability: float) -> int:
    """Return an observed integer quantile with NumPy's ``higher`` rule."""

    array = np.asarray(values)
    if array.size == 0:
        raise ValueError("quantile input must not be empty")
    if not 0.0 <= probability <= 1.0:
        raise ValueError("probability must lie in [0, 1]")
    return int(np.quantile(array, probability, method="higher"))


def required_tap_counts(
    cir_delay_array_time: np.ndarray,
    *,
    energy_fraction: float = ENERGY_FRACTION,
) -> dict[str, np.ndarray]:
    """Compute required prefix lengths for individual and pooled CIRs.

    Parameters
    ----------
    cir_delay_array_time
        Complex CIR with official unpack axis order ``(delay, array, time)``.
    energy_fraction
        Fraction of total snapshot energy that the prefix must contain.

    Returns
    -------
    dict
        ``individual`` has shape ``(array, time)``. ``pooled`` has shape
        ``(time,)`` and is calculated after summing energy across arrays at
        every delay tap; it is not an average of per-array tap counts.
    """

    cir = np.asarray(cir_delay_array_time)
    if cir.ndim != 3:
        raise ValueError("CIR must have axis order (delay, array, time)")
    if cir.shape[0] < 1 or cir.shape[1] < 1 or cir.shape[2] < 1:
        raise ValueError("CIR dimensions must all be nonempty")
    if not 0.0 < energy_fraction <= 1.0:
        raise ValueError("energy_fraction must lie in (0, 1]")
    if not np.all(np.isfinite(cir)):
        raise ValueError("CIR contains nonfinite values")

    magnitude = np.abs(cir)
    np.square(magnitude, out=magnitude)
    energy = magnitude
    totals = np.sum(energy, axis=0)
    if np.any(totals <= 0.0):
        raise ValueError("every array/time CIR must have positive energy")

    cumulative = np.cumsum(energy, axis=0)
    individual = (
        np.argmax(
            cumulative >= energy_fraction * totals[np.newaxis, :, :],
            axis=0,
        )
        + 1
    )

    pooled_energy = np.sum(energy, axis=1)
    pooled_totals = np.sum(pooled_energy, axis=0)
    pooled_cumulative = np.cumsum(pooled_energy, axis=0)
    pooled = (
        np.argmax(
            pooled_cumulative
            >= energy_fraction * pooled_totals[np.newaxis, :],
            axis=0,
        )
        + 1
    )
    return {
        "individual": individual.astype(np.int64, copy=False),
        "pooled": pooled.astype(np.int64, copy=False),
    }


def length_summary(
    required_native_taps: np.ndarray,
    *,
    fs_delay_hz: float,
    baseband_fs_hz: float = BASEBAND_FS_HZ,
    coverage: float = SNAPSHOT_COVERAGE,
) -> dict[str, Any]:
    """Summarize integer lengths and their physical/baseband equivalents."""

    values = np.asarray(required_native_taps, dtype=np.int64).reshape(-1)
    if values.size == 0 or np.any(values <= 0):
        raise ValueError("required tap counts must be positive and nonempty")
    if fs_delay_hz <= 0.0 or baseband_fs_hz <= 0.0:
        raise ValueError("sampling rates must be positive")

    baseband_counts = np.ceil(values * baseband_fs_hz / fs_delay_hz).astype(
        np.int64
    )
    quantile_probabilities = {
        "p50": 0.50,
        "p90": 0.90,
        "p95": 0.95,
        "p99": 0.99,
        "max": 1.00,
    }
    native_quantiles = {
        name: empirical_higher_quantile(values, probability)
        for name, probability in quantile_probabilities.items()
    }
    baseband_quantiles = {
        name: empirical_higher_quantile(baseband_counts, probability)
        for name, probability in quantile_probabilities.items()
    }
    selected_native = empirical_higher_quantile(values, coverage)
    selected_baseband = empirical_higher_quantile(baseband_counts, coverage)
    return {
        "observations": int(values.size),
        "quantile_method": "numpy.quantile(method='higher')",
        "coverage_probability": float(coverage),
        "selected_native_taps": selected_native,
        "selected_duration_ms": selected_native / fs_delay_hz * 1e3,
        "selected_last_included_tap_delay_ms": (
            (selected_native - 1) / fs_delay_hz * 1e3
        ),
        "selected_baseband_sample_equivalent": (
            selected_native * baseband_fs_hz / fs_delay_hz
        ),
        "selected_coverage_safe_baseband_samples": selected_baseband,
        "native_tap_quantiles": native_quantiles,
        "baseband_sample_quantiles": baseband_quantiles,
        "minimum_native_taps": int(np.min(values)),
    }


def cp_coverage(
    required_native_taps: np.ndarray,
    *,
    fs_delay_hz: float,
    baseband_fs_hz: float = BASEBAND_FS_HZ,
    candidates: Sequence[int] = CP_CANDIDATES,
) -> dict[str, float]:
    values = np.asarray(required_native_taps, dtype=np.int64).reshape(-1)
    required_baseband = np.ceil(
        values * baseband_fs_hz / fs_delay_hz
    ).astype(np.int64)
    return {
        str(int(candidate)): float(np.mean(required_baseband <= int(candidate)))
        for candidate in candidates
    }


def _scalar(dataset: h5py.Dataset) -> float:
    return float(np.asarray(dataset)[0, 0])


def inspect_channel(channel: h5py.File) -> dict[str, Any]:
    required = {"h_hat", "params", "phi_hat"}
    missing = sorted(required.difference(channel.keys()))
    if missing:
        raise ValueError(f"missing required Blue channel fields: {missing}")

    shape = tuple(int(value) for value in channel["h_hat"]["real"].shape)
    if len(shape) != 3:
        raise ValueError("h_hat storage must be three-dimensional")
    n_time, n_arrays, n_delay = shape
    fs_delay = _scalar(channel["params"]["fs_delay"])
    fs_time = _scalar(channel["params"]["fs_time"])
    fc = _scalar(channel["params"]["fc"])
    return {
        "hdf5_h_hat_shape": list(shape),
        "hdf5_axis_order_used_by_official_python": [
            "time_snapshot",
            "hydrophone",
            "delay_tap",
        ],
        "time_snapshots": n_time,
        "hydrophones": n_arrays,
        "delay_taps": n_delay,
        "fs_delay_hz": fs_delay,
        "fs_time_hz": fs_time,
        "fc_hz": fc,
        "stored_delay_span_ms": n_delay / fs_delay * 1e3,
        "stored_delay_span_baseband_sample_equivalent": (
            n_delay * BASEBAND_FS_HZ / fs_delay
        ),
    }


def write_snapshot_csv(
    destination: Path,
    *,
    individual: np.ndarray,
    pooled: np.ndarray,
    fs_time_hz: float,
    fs_delay_hz: float,
    array_indices: Sequence[int],
    primary_array_index: int,
) -> None:
    primary_position = list(array_indices).index(primary_array_index)
    primary = individual[primary_position, :]
    all_p95 = np.array(
        [
            empirical_higher_quantile(individual[:, snapshot], 0.95)
            for snapshot in range(individual.shape[1])
        ],
        dtype=np.int64,
    )
    all_max = np.max(individual, axis=0)

    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "snapshot_index",
                "time_s",
                "array0_required_native_taps",
                "array0_required_ms",
                "array0_required_8khz_samples_ceiling",
                "all_arrays_pooled_required_native_taps",
                "all_arrays_pooled_required_ms",
                "all_arrays_individual_p95_native_taps",
                "all_arrays_individual_max_native_taps",
            ]
        )
        for snapshot in range(individual.shape[1]):
            writer.writerow(
                [
                    snapshot,
                    f"{snapshot / fs_time_hz:.12g}",
                    int(primary[snapshot]),
                    f"{primary[snapshot] / fs_delay_hz * 1e3:.12g}",
                    int(
                        math.ceil(
                            primary[snapshot] * BASEBAND_FS_HZ / fs_delay_hz
                        )
                    ),
                    int(pooled[snapshot]),
                    f"{pooled[snapshot] / fs_delay_hz * 1e3:.12g}",
                    int(all_p95[snapshot]),
                    int(all_max[snapshot]),
                ]
            )


def write_array_sensitivity_csv(
    destination: Path,
    *,
    individual: np.ndarray,
    array_indices: Sequence[int],
    fs_delay_hz: float,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for position, array_index in enumerate(array_indices):
        summary = length_summary(
            individual[position, :],
            fs_delay_hz=fs_delay_hz,
        )
        records.append(
            {
                "array_index": int(array_index),
                "snapshots": int(individual.shape[1]),
                "p50_native_taps": summary["native_tap_quantiles"]["p50"],
                "p90_native_taps": summary["native_tap_quantiles"]["p90"],
                "p95_native_taps": summary["native_tap_quantiles"]["p95"],
                "p95_duration_ms": summary["selected_duration_ms"],
                "p95_8khz_samples_ceiling": summary[
                    "selected_coverage_safe_baseband_samples"
                ],
                "p99_native_taps": summary["native_tap_quantiles"]["p99"],
                "max_native_taps": summary["native_tap_quantiles"]["max"],
            }
        )

    fieldnames = list(records[0])
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
    return records


def render_report(summary: dict[str, Any]) -> str:
    result = summary["results"]
    primary = result["array0_primary"]
    pooled = result["all_arrays_energy_pooled_per_snapshot"]
    independent = result["all_arrays_individual_cirs"]
    raw = result["compressed_h_hat_sensitivity"]
    raw_primary = raw["array0"]
    raw_pooled = raw["all_arrays_energy_pooled_per_snapshot"]
    provisional = result["single_file_preliminary_recommendation"]
    identity = summary["input"]
    contract = summary["axis_and_sampling_contract"]

    lines = [
        "# Blue 1 有效 CIR 窗初步标定",
        "",
        f"- 状态：**{summary['status']}**",
        "- 结论级别：**blue_1 单文件初步值；待 Blue 1–10 正式标定**",
        f"- 输入：`{identity['path']}`",
        f"- MD5：`{identity['hashes']['md5']}`",
        f"- 官方 unpack 源码 SHA-256：`{summary['official_unpack']['sha256']}`",
        "",
        "## 口径",
        "",
        f"- 存储轴：`h_hat={contract['hdf5_h_hat_shape']}`，解释为 "
        "`(time_snapshot, hydrophone, delay_tap)`。",
        f"- 官方 unpack 输出轴：`{contract['official_unpack_output_shape']}`，"
        "解释为 `(delay, hydrophone, time_snapshot)`。",
        f"- 时间轴请求 `fs=fs_time={contract['fs_time_hz']:.9g} Hz`，"
        f"因此保留全部 {contract['time_snapshots']} 个快拍。",
        f"- 时延轴保持 `fs_delay={contract['fs_delay_hz']:.9g} Hz`；"
        "官方实现只重采样时间轴，未重采样 delay 轴。",
        "- `buffer_left=buffer_right=0`，没有人为延长时延窗。",
        "- 每个 CIR 找到累计能量首次达到 99% 的最小 tap 数，再取"
        "经验 higher 95% 分位。",
        "- `n taps` 表示前缀索引 `[0,n-1]`；用于 L/G 的窗长按"
        "`n/fs_delay` 换算，8 kHz 的覆盖安全整数为"
        "`ceil(n*8000/fs_delay)`。末个入选 tap 的坐标另记为"
        "`(n-1)/fs_delay`，不把两种端点口径混用。",
        "",
        "## 结果",
        "",
        "| 聚合口径 | 观测数 | P95 native taps | P95 时长 (ms) | "
        "8 kHz 覆盖安全样本数 |",
        "|---|---:|---:|---:|---:|",
        f"| array 0（主口径） | {primary['observations']} | "
        f"{primary['selected_native_taps']} | "
        f"{primary['selected_duration_ms']:.4f} | "
        f"{primary['selected_coverage_safe_baseband_samples']} |",
        f"| 12 阵元能量先合并、逐快拍 | {pooled['observations']} | "
        f"{pooled['selected_native_taps']} | "
        f"{pooled['selected_duration_ms']:.4f} | "
        f"{pooled['selected_coverage_safe_baseband_samples']} |",
        f"| 12×快拍分别作为 CIR | {independent['observations']} | "
        f"{independent['selected_native_taps']} | "
        f"{independent['selected_duration_ms']:.4f} | "
        f"{independent['selected_coverage_safe_baseband_samples']} |",
        "",
        "对照地，若跳过官方 unpack、直接在压缩 `h_hat` 上计算，"
        f"array 0 得到 {raw_primary['selected_native_taps']} taps / "
        f"{raw_primary['selected_duration_ms']:.4f} ms / "
        f"{raw_primary['selected_coverage_safe_baseband_samples']} samples "
        f"@ 8 kHz；跨 12 阵元逐快拍先合能量得到 "
        f"{raw_pooled['selected_native_taps']} taps / "
        f"{raw_pooled['selected_duration_ms']:.4f} ms / "
        f"{raw_pooled['selected_coverage_safe_baseband_samples']} samples。"
        "该差异来自 `phi_hat` 时延漂移的恢复，因此压缩域结果只作"
        "敏感性，不替代 replay-reference 主口径。",
        "",
        f"按主论文冻结的 `array_index=0` 口径，blue_1 的初步有效 CIR "
        f"长度为 **{provisional['effective_cir_length_samples_at_8khz']} "
        f"samples @ 8 kHz（{provisional['duration_ms']:.4f} ms）**。"
        f"这短于文件完整的 {contract['delay_taps']} 个 native taps"
        f"（{contract['stored_delay_span_ms']:.4f} ms，约 "
        f"{contract['stored_delay_span_baseband_sample_equivalent']:.3f} "
        "个 8 kHz 样本）。",
        "",
        "## 边界",
        "",
        "- 该数只用于当前 G/H2 可行性预检的 provisional 输入；"
        "不修改 `mvp.yaml`，也不冻结最终 L。",
        "- CP 与 L 分开标定。候选 CP 覆盖率作为诊断输出，但本报告"
        "不据 blue_1 单文件冻结 CP。",
        "- Blue 2–10 未参与；正式标定必须按同一代码和同一分位规则"
        "汇总 calibration split。",
        "",
        "## 产物",
        "",
        "- `calibration_summary.json`：完整机器可读口径、检查和结果。",
        "- `snapshot_required_lengths.csv`：2553 个快拍的主口径及"
        "跨阵元敏感性。",
        "- `array_sensitivity.csv`：12 个阵元各自的长度分位数。",
        "",
    ]
    return "\n".join(lines)


def calibrate(
    channel_path: Path,
    *,
    output_root: Path,
    run_id: str,
) -> Path:
    if not RUN_ID_PATTERN.fullmatch(run_id):
        raise ValueError(f"invalid run id: {run_id!r}")
    if not channel_path.is_file():
        raise FileNotFoundError(channel_path)

    output_root.mkdir(parents=True, exist_ok=True)
    output_dir = output_root / run_id
    output_dir.mkdir(exist_ok=False)
    started_at = utc_now()
    started_clock = time.perf_counter()

    input_hashes = hash_file(channel_path)
    identity_ok = (
        channel_path.stat().st_size == EXPECTED_BLUE_1_SIZE
        and input_hashes["md5"] == EXPECTED_BLUE_1_MD5
    )
    if not identity_ok:
        raise RuntimeError(
            "blue_1 identity mismatch against Zenodo record 21287414"
        )

    unpack_source = Path(inspect.getsourcefile(unpack) or "")
    unpack_hashes = hash_file(unpack_source)

    print("[RUN] Reading Blue-1 metadata and official unpack", flush=True)
    with h5py.File(channel_path, "r") as channel:
        channel_contract = inspect_channel(channel)
        array_indices = list(range(channel_contract["hydrophones"]))
        fs_time_hz = channel_contract["fs_time_hz"]
        raw_h_hat = np.asarray(channel["h_hat"]["real"]) + 1j * np.asarray(
            channel["h_hat"]["imag"]
        )
        raw_counts = required_tap_counts(
            np.transpose(raw_h_hat, (2, 1, 0)),
            energy_fraction=ENERGY_FRACTION,
        )
        del raw_h_hat
        unpacked = unpack(
            fs_time_hz,
            array_indices,
            channel,
            0.0,
            0.0,
        )

    expected_shape = (
        channel_contract["delay_taps"],
        channel_contract["hydrophones"],
        channel_contract["time_snapshots"],
    )
    if unpacked.shape != expected_shape:
        raise RuntimeError(
            f"official unpack shape {unpacked.shape} != expected {expected_shape}"
        )
    print(
        f"[INFO] Official unpack output {unpacked.shape} in "
        f"{time.perf_counter() - started_clock:.2f} s",
        flush=True,
    )

    counts = required_tap_counts(
        unpacked,
        energy_fraction=ENERGY_FRACTION,
    )
    del unpacked
    individual = counts["individual"]
    pooled = counts["pooled"]
    primary_position = array_indices.index(PRIMARY_ARRAY_INDEX)
    primary = individual[primary_position, :]
    fs_delay_hz = channel_contract["fs_delay_hz"]

    primary_summary = length_summary(
        primary,
        fs_delay_hz=fs_delay_hz,
    )
    pooled_summary = length_summary(
        pooled,
        fs_delay_hz=fs_delay_hz,
    )
    independent_summary = length_summary(
        individual,
        fs_delay_hz=fs_delay_hz,
    )
    raw_individual = raw_counts["individual"]
    raw_pooled = raw_counts["pooled"]
    raw_primary_summary = length_summary(
        raw_individual[primary_position, :],
        fs_delay_hz=fs_delay_hz,
    )
    raw_pooled_summary = length_summary(
        raw_pooled,
        fs_delay_hz=fs_delay_hz,
    )
    raw_independent_summary = length_summary(
        raw_individual,
        fs_delay_hz=fs_delay_hz,
    )

    snapshot_csv = output_dir / "snapshot_required_lengths.csv"
    write_snapshot_csv(
        snapshot_csv,
        individual=individual,
        pooled=pooled,
        fs_time_hz=fs_time_hz,
        fs_delay_hz=fs_delay_hz,
        array_indices=array_indices,
        primary_array_index=PRIMARY_ARRAY_INDEX,
    )
    array_csv = output_dir / "array_sensitivity.csv"
    array_records = write_array_sensitivity_csv(
        array_csv,
        individual=individual,
        array_indices=array_indices,
        fs_delay_hz=fs_delay_hz,
    )

    checks = {
        "authoritative_blue_1_identity": identity_ok,
        "official_unpack_source_present": unpack_source.is_file(),
        "all_2553_time_snapshots_preserved": (
            channel_contract["time_snapshots"] == 2553
            and individual.shape[1] == 2553
        ),
        "all_12_hydrophones_in_sensitivity": (
            channel_contract["hydrophones"] == 12
            and individual.shape[0] == 12
        ),
        "delay_tap_count_preserved_without_buffer": (
            individual.shape[0] == channel_contract["hydrophones"]
            and expected_shape[0] == channel_contract["delay_taps"]
        ),
        "all_required_lengths_positive": bool(np.all(individual > 0)),
        "all_required_lengths_within_stored_window": bool(
            np.all(individual <= channel_contract["delay_taps"])
        ),
        "csv_outputs_nonempty": snapshot_csv.stat().st_size > 0
        and array_csv.stat().st_size > 0,
    }
    passed = all(checks.values())
    elapsed = time.perf_counter() - started_clock

    axis_contract = {
        **channel_contract,
        "official_unpack_output_shape": list(expected_shape),
        "official_unpack_output_axis_order": [
            "delay_tap",
            "hydrophone",
            "time_snapshot",
        ],
        "official_unpack_requested_fs_hz": fs_time_hz,
        "time_resampling_ratio": 1.0,
        "buffer_left": 0.0,
        "buffer_right": 0.0,
        "delay_axis_resampled": False,
        "delay_axis_evidence": (
            "The official unpack implementation defines delays=np.arange(K)"
            "/fs_delay and only applies scipy.signal.resample_poly along "
            "axis=0 of its time-major temporary. frac_2 is computed but never "
            "used; the returned first axis therefore remains at fs_delay."
        ),
    }
    summary: dict[str, Any] = {
        "schema_version": "blue1-cir-window-calibration-v1",
        "status": "PASS" if passed else "FAIL",
        "run_id": run_id,
        "started_at_utc": started_at,
        "completed_at_utc": utc_now(),
        "elapsed_seconds": elapsed,
        "scope": {
            "classification": "single_file_preliminary",
            "calibration_file_used": "blue_1.mat",
            "files_not_used": "Blue 2-10 and all validation/ID/OOD files",
            "pending": "repeat and aggregate with Blue 1-10 before freezing L",
            "does_not_modify_mvp_yaml": True,
            "does_not_freeze_cp": True,
        },
        "input": {
            "path": str(channel_path.resolve()),
            "size_bytes": channel_path.stat().st_size,
            "hashes": input_hashes,
            "authority": {
                "zenodo_record": "21287414",
                "expected_md5": EXPECTED_BLUE_1_MD5,
                "expected_size_bytes": EXPECTED_BLUE_1_SIZE,
            },
        },
        "official_unpack": {
            "path": str(unpack_source.resolve()),
            "sha256": unpack_hashes["sha256"],
            "signature": str(inspect.signature(unpack)),
        },
        "protocol": {
            "primary_array_index": PRIMARY_ARRAY_INDEX,
            "energy_fraction_per_cir": ENERGY_FRACTION,
            "snapshot_coverage_quantile": SNAPSHOT_COVERAGE,
            "quantile_method": "numpy.quantile(method='higher')",
            "tap_prefix_endpoint_rule": (
                "n native taps means indices [0,n-1]; window duration for "
                "L/G is n/fs_delay; the last included tap coordinate is "
                "(n-1)/fs_delay"
            ),
            "baseband_integer_rule": "ceil(n * baseband_fs / fs_delay)",
            "baseband_fs_hz": BASEBAND_FS_HZ,
            "all_array_sensitivity": {
                "energy_pooled_per_snapshot": True,
                "individual_array_snapshot_cirs": True,
            },
        },
        "axis_and_sampling_contract": axis_contract,
        "results": {
            "array0_primary": {
                **primary_summary,
                "cp_candidate_coverage": cp_coverage(
                    primary,
                    fs_delay_hz=fs_delay_hz,
                ),
            },
            "all_arrays_energy_pooled_per_snapshot": {
                **pooled_summary,
                "cp_candidate_coverage": cp_coverage(
                    pooled,
                    fs_delay_hz=fs_delay_hz,
                ),
            },
            "all_arrays_individual_cirs": {
                **independent_summary,
                "cp_candidate_coverage": cp_coverage(
                    individual,
                    fs_delay_hz=fs_delay_hz,
                ),
            },
            "compressed_h_hat_sensitivity": {
                "status": (
                    "diagnostic_only; phi_hat delay drift is not restored"
                ),
                "array0": raw_primary_summary,
                "all_arrays_energy_pooled_per_snapshot": raw_pooled_summary,
                "all_arrays_individual_cirs": raw_independent_summary,
            },
            "per_array_sensitivity": array_records,
            "single_file_preliminary_recommendation": {
                "effective_cir_length_samples_at_8khz": primary_summary[
                    "selected_coverage_safe_baseband_samples"
                ],
                "native_taps_at_9765_625hz": primary_summary[
                    "selected_native_taps"
                ],
                "duration_ms": primary_summary["selected_duration_ms"],
                "basis": (
                    "array_index=0; minimum prefix containing 99% energy per "
                    "snapshot; empirical higher P95 across all 2553 snapshots"
                ),
                "status": "provisional_pending_blue_1_to_10",
            },
        },
        "checks": checks,
        "artifacts": {
            "summary_json": "calibration_summary.json",
            "snapshot_csv": snapshot_csv.name,
            "array_sensitivity_csv": array_csv.name,
            "report_md": "calibration_report.md",
        },
    }
    write_json(output_dir / "calibration_summary.json", summary)
    (output_dir / "calibration_report.md").write_text(
        render_report(summary),
        encoding="utf-8",
    )

    pointer = {
        "schema_version": "blue1-cir-window-calibration-pointer-v1",
        "run_id": run_id,
        "status": summary["status"],
        "run_directory": run_id,
        "summary": f"{run_id}/calibration_summary.json",
        "updated_at_utc": utc_now(),
    }
    temporary_pointer = output_root / (
        f".latest_blue1_cir_window.{os.getpid()}.tmp"
    )
    write_json(temporary_pointer, pointer)
    temporary_pointer.replace(output_root / "latest_blue1_cir_window.json")

    print(
        "[RESULT] array0 preliminary effective CIR length: "
        f"{primary_summary['selected_native_taps']} native taps, "
        f"{primary_summary['selected_duration_ms']:.4f} ms, "
        f"{primary_summary['selected_coverage_safe_baseband_samples']} "
        "samples @ 8 kHz",
        flush=True,
    )
    print(f"[RESULT] status={summary['status']} output={output_dir}", flush=True)
    return output_dir


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--channel",
        type=Path,
        default=DEFAULT_CHANNEL_PATH,
        help="Path to the authoritative blue_1.mat file.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Root for isolated calibration runs.",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Optional caller-supplied isolated run identifier.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    run_id = args.run_id or default_run_id()
    calibrate(
        args.channel.resolve(),
        output_root=args.output_root.resolve(),
        run_id=run_id,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
