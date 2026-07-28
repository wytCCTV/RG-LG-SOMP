"""Precheck Stage-3 search/reset feasibility without implementing the router.

This script deliberately answers a narrower question than ``tune_gate``:

* what candidate-count floor follows from local/scout geometry and periodic
  full resets;
* whether a small, fixed-workload timing benchmark leaves any H2 candidates;
* how Gram setup and memory change the interpretation of that timing ratio.

It does not simulate routing labels, path events, H1 acceptance quality, or H4.
Consequently, a row marked ``h2_pass`` is only a timing candidate for Stage 3,
not evidence that the joint H1/H2/H4 constraint set is non-empty.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import platform
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

# Freeze BLAS before NumPy loads. This affects only this process.
for _thread_variable in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_thread_variable] = "1"

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = REPO_ROOT.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from rglg.estimators.greedy import (  # noqa: E402
    PrecomputedDictionary,
    somp,
    somp_precomputed,
)
from rglg.estimators.ls import least_squares  # noqa: E402
from rglg.signal.dictionary import build_delay_dictionary, delay_grid  # noqa: E402
from rglg.signal.pilots import (  # noqa: E402
    make_active_indices,
    make_pilot_indices,
    split_fit_monitor_positions,
)


DEFAULT_CONFIG = REPO_ROOT / "configs" / "mvp.yaml"
DEFAULT_OUTPUT_ROOT = WORKSPACE_ROOT / "Stage_Output" / "Stage_three" / "prechecks"
CANDIDATE_COUNT_LIMIT = 0.35
H2_LIMIT = 0.60


@dataclass(frozen=True)
class TimingSummary:
    median_ms: float
    p90_ms: float
    p95_ms: float
    minimum_ms: float
    maximum_ms: float
    warmup_runs: int
    measured_runs: int


@dataclass(frozen=True)
class Problem:
    length: int
    oversampling: int
    grid_size: int
    nfft: int
    n_active: int
    pilot_ratio: float
    n_pilots: int
    n_fit: int
    n_monitor: int
    temporal_blocks: int
    support: np.ndarray
    matrix_all: np.ndarray
    matrix_fit: np.ndarray
    matrix_monitor: np.ndarray
    observation_all: np.ndarray
    observation_fit: np.ndarray
    observation_monitor: np.ndarray


def _parse_ints(text: str) -> list[int]:
    values = [int(item.strip()) for item in text.split(",") if item.strip()]
    if not values or any(item < 1 for item in values):
        raise argparse.ArgumentTypeError("expected comma-separated positive integers")
    return values


def _parse_floats(text: str) -> list[float]:
    values = [float(item.strip()) for item in text.split(",") if item.strip()]
    if not values or any(not (0.0 <= item <= 1.0) for item in values):
        raise argparse.ArgumentTypeError(
            "expected comma-separated probabilities in [0, 1]"
        )
    return values


def _time_callable(
    function: Callable[[], Any], warmup_runs: int, measured_runs: int
) -> TimingSummary:
    for _ in range(warmup_runs):
        function()
    samples = np.empty(measured_runs, dtype=float)
    for index in range(measured_runs):
        started = time.perf_counter_ns()
        function()
        samples[index] = (time.perf_counter_ns() - started) / 1.0e6
    return TimingSummary(
        median_ms=float(np.median(samples)),
        p90_ms=float(np.percentile(samples, 90)),
        p95_ms=float(np.percentile(samples, 95)),
        minimum_ms=float(np.min(samples)),
        maximum_ms=float(np.max(samples)),
        warmup_runs=warmup_runs,
        measured_runs=measured_runs,
    )


def _time_interleaved(
    functions: dict[str, Callable[[], Any]],
    warmup_runs: int,
    measured_runs: int,
) -> dict[str, TimingSummary]:
    """Time each function once per cycle with a rotating execution order."""
    names = list(functions)
    if not names:
        raise ValueError("at least one function is required")
    for cycle in range(warmup_runs):
        shift = cycle % len(names)
        order = names[shift:] + names[:shift]
        for name in order:
            functions[name]()
    samples = {
        name: np.empty(measured_runs, dtype=float)
        for name in names
    }
    for cycle in range(measured_runs):
        shift = cycle % len(names)
        order = names[shift:] + names[:shift]
        for name in order:
            started = time.perf_counter_ns()
            functions[name]()
            samples[name][cycle] = (
                time.perf_counter_ns() - started
            ) / 1.0e6
    return {
        name: TimingSummary(
            median_ms=float(np.median(values)),
            p90_ms=float(np.percentile(values, 90)),
            p95_ms=float(np.percentile(values, 95)),
            minimum_ms=float(np.min(values)),
            maximum_ms=float(np.max(values)),
            warmup_runs=warmup_runs,
            measured_runs=measured_runs,
        )
        for name, values in samples.items()
    }


def _representative_support(grid_size: int, path_count: int, q: int) -> np.ndarray:
    """Return an interior, separated, integer-sample support for timing."""
    if path_count * q >= grid_size:
        raise ValueError("grid is too small for the requested support")
    locations = np.linspace(
        0.08 * grid_size,
        0.92 * grid_size,
        path_count,
        dtype=float,
    )
    support = q * np.rint(locations / q).astype(int)
    if len(np.unique(support)) != path_count:
        raise RuntimeError("representative support contains duplicates")
    return support


def _candidate(
    support: np.ndarray,
    radius: int,
    grid_size: int,
    scout_stride: int | None,
    scout_offset: int,
) -> np.ndarray:
    local_parts = [
        np.arange(
            max(0, int(center) - radius),
            min(grid_size, int(center) + radius + 1),
            dtype=np.intp,
        )
        for center in support
    ]
    local = np.unique(np.concatenate(local_parts))
    if scout_stride is None:
        return local
    scout = np.arange(scout_offset, grid_size, scout_stride, dtype=np.intp)
    return np.union1d(local, scout)


def _build_problem(
    config: dict[str, Any],
    length: int,
    seed: int,
    path_count: int,
) -> Problem:
    ofdm = config["ofdm"]
    dictionary = config["dictionary"]
    nfft = int(ofdm["nfft"])
    n_active = int(ofdm["active_subcarriers"])
    temporal_blocks = int(ofdm["temporal_blocks"])
    oversampling = int(dictionary["fractional_oversampling"])
    pilot_ratio = max(float(item) for item in ofdm["pilot_ratios"])
    active = make_active_indices(nfft, n_active)
    pilots = make_pilot_indices(
        active,
        pilot_ratio,
        kind=str(ofdm["pilot_pattern"]),
        seed=(
            None
            if ofdm.get("pilot_pattern_seed") is None
            else int(ofdm["pilot_pattern_seed"])
        ),
    )
    rng = np.random.default_rng(seed)
    symbol_indices = rng.integers(0, 4, size=pilots.size)
    symbols = np.exp(0.5j * np.pi * symbol_indices)
    matrix_all, _, _ = build_delay_dictionary(
        pilots,
        nfft,
        delay_grid(length, oversampling),
        pilot_symbols=symbols,
        normalize_columns=bool(dictionary["normalize_columns"]),
    )
    fit_positions, monitor_positions = split_fit_monitor_positions(
        pilots.size, float(ofdm["monitor_fraction_of_pilots"])
    )
    matrix_fit = matrix_all[fit_positions]
    matrix_monitor = matrix_all[monitor_positions]
    grid_size = length * oversampling
    support = _representative_support(grid_size, path_count, oversampling)

    coefficients = np.empty((path_count, temporal_blocks), dtype=np.complex128)
    base_phase = np.exp(2j * np.pi * rng.random(path_count))
    for block in range(temporal_blocks):
        drift = np.exp(0.08j * block * np.arange(1, path_count + 1))
        coefficients[:, block] = base_phase * drift
    clean = matrix_all[:, support] @ coefficients
    noise = (
        rng.standard_normal(clean.shape) + 1j * rng.standard_normal(clean.shape)
    ) / np.sqrt(2.0)
    noise_scale = np.sqrt(
        np.mean(np.abs(clean) ** 2)
        / (10.0 * np.mean(np.abs(noise) ** 2))
    )
    observation_all = clean + noise_scale * noise
    return Problem(
        length=length,
        oversampling=oversampling,
        grid_size=grid_size,
        nfft=nfft,
        n_active=n_active,
        pilot_ratio=pilot_ratio,
        n_pilots=pilots.size,
        n_fit=fit_positions.size,
        n_monitor=monitor_positions.size,
        temporal_blocks=temporal_blocks,
        support=support,
        matrix_all=matrix_all,
        matrix_fit=matrix_fit,
        matrix_monitor=matrix_monitor,
        observation_all=observation_all,
        observation_fit=observation_all[fit_positions],
        observation_monitor=observation_all[monitor_positions],
    )


def _greedy_controls(
    config: dict[str, Any], workload_kmax: int
) -> dict[str, Any]:
    somp_config = config["somp"]
    return {
        "kmax": workload_kmax,
        # Fixed K makes the timing comparison independent of a lucky early stop.
        "residual_stop": None,
        "min_relative_improvement": None,
        "max_condition_number": float(somp_config["max_condition_number"]),
        "noise_variance": None,
    }


def _monitor_and_refit(problem: Problem, result: Any) -> None:
    prediction = (
        problem.matrix_monitor[:, result.support] @ result.coefficient
    )
    residual = problem.observation_monitor - prediction
    _ = float(np.vdot(residual, residual).real)
    _ = least_squares(
        problem.matrix_all[:, result.support],
        problem.observation_all,
    )


def _benchmark_length(
    config: dict[str, Any],
    length: int,
    radii: Iterable[int],
    scout_strides: Iterable[int],
    expanded_radii: Iterable[int],
    warmup_runs: int,
    measured_runs: int,
    seed: int,
    workload_kmax: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    problem = _build_problem(config, length, seed, workload_kmax)
    controls = _greedy_controls(config, workload_kmax)
    component_rows: list[dict[str, Any]] = []

    setup_started = time.perf_counter_ns()
    full_cache = PrecomputedDictionary.from_matrix(problem.matrix_all)
    all_gram_setup_ms = (time.perf_counter_ns() - setup_started) / 1.0e6
    all_gram_bytes = int(full_cache.gram.nbytes)

    def full_online(
        cache: PrecomputedDictionary = full_cache,
    ) -> None:
        result = somp_precomputed(
            problem.observation_all,
            cache,
            **controls,
        )
        if result.iterations != int(controls["kmax"]):
            raise RuntimeError("full timing workload did not reach fixed Kmax")

    full_timing = _time_callable(full_online, warmup_runs, measured_runs)
    component_rows.append(
        {
            "length": length,
            "grid_size": problem.grid_size,
            "component": "full_all_pilot_precomputed_gram",
            **asdict(full_timing),
        }
    )
    setup_started = time.perf_counter_ns()
    fit_cache = PrecomputedDictionary.from_matrix(problem.matrix_fit)
    fit_gram_setup_ms = (time.perf_counter_ns() - setup_started) / 1.0e6
    fit_gram_bytes = int(fit_cache.gram.nbytes)

    def gram_reset(
        cache: PrecomputedDictionary = fit_cache,
    ) -> None:
        result = somp_precomputed(
            problem.observation_fit,
            cache,
            **controls,
        )
        _monitor_and_refit(problem, result)

    gram_reset_timing = _time_callable(
        gram_reset, warmup_runs, measured_runs
    )
    component_rows.append(
        {
            "length": length,
            "grid_size": problem.grid_size,
            "component": "full_fit_precomputed_gram_plus_monitor_refit",
            **asdict(gram_reset_timing),
        }
    )
    def reference_reset() -> None:
        result = somp(
            problem.observation_fit,
            problem.matrix_fit,
            **controls,
        )
        _monitor_and_refit(problem, result)

    reference_reset_timing = _time_callable(
        reference_reset, warmup_runs, measured_runs
    )
    component_rows.append(
        {
            "length": length,
            "grid_size": problem.grid_size,
            "component": "full_fit_no_gram_plus_monitor_refit",
            **asdict(reference_reset_timing),
        }
    )

    route_timings: dict[tuple[int, int | None], TimingSummary] = {}
    for radius in radii:
        for stride in [None, *scout_strides]:

            def local_route(
                radius_value: int = radius,
                stride_value: int | None = stride,
            ) -> None:
                candidates = _candidate(
                    problem.support,
                    radius_value,
                    problem.grid_size,
                    stride_value,
                    int(config["proposed"]["scout_offset"]),
                )
                result = somp(
                    problem.observation_fit,
                    problem.matrix_fit,
                    candidate=candidates,
                    **controls,
                )
                _monitor_and_refit(problem, result)

            timing = _time_callable(
                local_route, warmup_runs, measured_runs
            )
            route_timings[(radius, stride)] = timing
            component_rows.append(
                {
                    "length": length,
                    "grid_size": problem.grid_size,
                    "component": (
                        f"local_radius_{radius}_scout_"
                        f"{'none' if stride is None else stride}"
                    ),
                    **asdict(timing),
                }
            )

    expanded_timings: dict[tuple[int, int, int], TimingSummary] = {}
    for radius in radii:
        for stride in scout_strides:
            for expanded_radius in expanded_radii:

                def expanded_route(
                    radius_value: int = radius,
                    stride_value: int = stride,
                    expanded_radius_value: int = expanded_radius,
                ) -> None:
                    local_candidates = _candidate(
                        problem.support,
                        radius_value,
                        problem.grid_size,
                        stride_value,
                        int(config["proposed"]["scout_offset"]),
                    )
                    first = somp(
                        problem.observation_fit,
                        problem.matrix_fit,
                        candidate=local_candidates,
                        **controls,
                    )
                    prediction = (
                        problem.matrix_monitor[:, first.support]
                        @ first.coefficient
                    )
                    _ = float(
                        np.vdot(
                            problem.observation_monitor - prediction,
                            problem.observation_monitor - prediction,
                        ).real
                    )
                    expanded_candidates = _candidate(
                        problem.support,
                        expanded_radius_value,
                        problem.grid_size,
                        stride_value,
                        int(config["proposed"]["scout_offset"]),
                    )
                    second = somp(
                        problem.observation_fit,
                        problem.matrix_fit,
                        candidate=expanded_candidates,
                        **controls,
                    )
                    _monitor_and_refit(problem, second)

                timing = _time_callable(
                    expanded_route, warmup_runs, measured_runs
                )
                key = (radius, stride, expanded_radius)
                expanded_timings[key] = timing
                component_rows.append(
                    {
                        "length": length,
                        "grid_size": problem.grid_size,
                        "component": (
                            f"expanded_after_r{radius}_s{stride}_"
                            f"er{expanded_radius}"
                        ),
                        **asdict(timing),
                    }
                )

    radius_values = list(radii)
    stride_values = list(scout_strides)
    config_radius = int(config["proposed"]["local_radius"])
    config_stride = int(config["proposed"]["scout_stride"])
    metadata_radius = (
        config_radius if config_radius in radius_values else radius_values[0]
    )
    metadata_stride = (
        config_stride if config_stride in stride_values else stride_values[0]
    )

    def reported_local_only() -> None:
        candidates = _candidate(
            problem.support,
            metadata_radius,
            problem.grid_size,
            None,
            int(config["proposed"]["scout_offset"]),
        )
        result = somp(
            problem.observation_fit,
            problem.matrix_fit,
            candidate=candidates,
            **controls,
        )
        _monitor_and_refit(problem, result)

    def reported_local_scout() -> None:
        candidates = _candidate(
            problem.support,
            metadata_radius,
            problem.grid_size,
            metadata_stride,
            int(config["proposed"]["scout_offset"]),
        )
        result = somp(
            problem.observation_fit,
            problem.matrix_fit,
            candidate=candidates,
            **controls,
        )
        _monitor_and_refit(problem, result)

    paired = _time_interleaved(
        {
            "full": full_online,
            "gram_reset": gram_reset,
            "reference_reset": reference_reset,
            "local_only": reported_local_only,
            "local_scout": reported_local_scout,
        },
        warmup_runs,
        measured_runs,
    )
    full_timing = paired["full"]
    gram_reset_timing = paired["gram_reset"]
    reference_reset_timing = paired["reference_reset"]
    route_timings[(metadata_radius, None)] = paired["local_only"]
    route_timings[(metadata_radius, metadata_stride)] = paired["local_scout"]
    for component, timing in paired.items():
        component_rows.append(
            {
                "length": length,
                "grid_size": problem.grid_size,
                "component": f"decision_interleaved_{component}",
                **asdict(timing),
            }
        )

    metadata = {
        "length": length,
        "grid_size": problem.grid_size,
        "oversampling": problem.oversampling,
        "nfft": problem.nfft,
        "n_active": problem.n_active,
        "pilot_ratio": problem.pilot_ratio,
        "n_pilots": problem.n_pilots,
        "n_fit": problem.n_fit,
        "n_monitor": problem.n_monitor,
        "temporal_blocks": problem.temporal_blocks,
        "path_count": int(problem.support.size),
        "fixed_iterations": int(controls["kmax"]),
        "full_median_ms": full_timing.median_ms,
        "gram_reset_median_ms": gram_reset_timing.median_ms,
        "reference_reset_median_ms": reference_reset_timing.median_ms,
        "all_gram_setup_ms": all_gram_setup_ms,
        "fit_gram_setup_ms": fit_gram_setup_ms,
        "all_gram_bytes": all_gram_bytes,
        "fit_gram_bytes": fit_gram_bytes,
        "all_gram_mib": all_gram_bytes / 2**20,
        "fit_gram_mib": fit_gram_bytes / 2**20,
        "setup_in_online_timing": False,
        "decision_timing_order": (
            "rotating_interleaved_full_reset_local_within_each_cycle"
        ),
        "support": problem.support.tolist(),
        "reported_radius": metadata_radius,
        "reported_scout_stride": metadata_stride,
        "local_only_ratio_at_reported_radius": (
            route_timings[(metadata_radius, None)].median_ms
            / full_timing.median_ms
        ),
        "local_scout_ratio_at_reported_grid": (
            route_timings[(metadata_radius, metadata_stride)].median_ms
            / full_timing.median_ms
        ),
    }
    benchmark = {
        "problem": problem,
        "full_timing": full_timing,
        "gram_reset_timing": gram_reset_timing,
        "reference_reset_timing": reference_reset_timing,
        "route_timings": route_timings,
        "expanded_timings": expanded_timings,
    }
    del full_online, gram_reset, full_cache, fit_cache
    gc.collect()
    return component_rows, {"metadata": metadata, "benchmark": benchmark}


def _make_grid_rows(
    config: dict[str, Any],
    result: dict[str, Any],
    radii: Iterable[int],
    scout_strides: Iterable[int],
    force_periods: Iterable[int],
    expanded_radii: Iterable[int],
    expansion_rates: Iterable[float],
) -> list[dict[str, Any]]:
    benchmark = result["benchmark"]
    problem: Problem = benchmark["problem"]
    full_ms = benchmark["full_timing"].median_ms
    gram_reset_ratio = benchmark["gram_reset_timing"].median_ms / full_ms
    reference_reset_ratio = (
        benchmark["reference_reset_timing"].median_ms / full_ms
    )
    rows: list[dict[str, Any]] = []
    offset = int(config["proposed"]["scout_offset"])
    for radius in radii:
        for stride in scout_strides:
            local = _candidate(
                problem.support,
                radius,
                problem.grid_size,
                stride,
                offset,
            )
            local_ratio = (
                benchmark["route_timings"][(radius, stride)].median_ms / full_ms
            )
            for expanded_radius in expanded_radii:
                expanded = _candidate(
                    problem.support,
                    expanded_radius,
                    problem.grid_size,
                    stride,
                    offset,
                )
                expanded_ratio = (
                    benchmark["expanded_timings"][
                        (radius, stride, expanded_radius)
                    ].median_ms
                    / full_ms
                )
                for force_period in force_periods:
                    full_fraction = 1.0 / force_period
                    nonfull_fraction = 1.0 - full_fraction
                    for expansion_rate in expansion_rates:
                        # An expanded frame pays for both the local and expanded
                        # searches; expanded_ratio is measured that way.
                        nonfull_atom_ratio = (
                            local.size
                            + expansion_rate * expanded.size
                        ) / problem.grid_size
                        atom_ratio = (
                            full_fraction
                            + nonfull_fraction * nonfull_atom_ratio
                        )
                        nonfull_latency_ratio = (
                            (1.0 - expansion_rate) * local_ratio
                            + expansion_rate * expanded_ratio
                        )
                        ideal_reset_latency_ratio = (
                            nonfull_fraction * nonfull_latency_ratio
                            + full_fraction
                        )
                        gram_reset_latency_ratio = (
                            nonfull_fraction * nonfull_latency_ratio
                            + full_fraction * gram_reset_ratio
                        )
                        memory_lean_latency_ratio = (
                            nonfull_fraction * nonfull_latency_ratio
                            + full_fraction * reference_reset_ratio
                        )
                        rows.append(
                            {
                                "length": problem.length,
                                "grid_size": problem.grid_size,
                                "path_count": int(problem.support.size),
                                "radius": radius,
                                "scout_stride": stride,
                                "scout_stride_gcd_q": math.gcd(
                                    stride, problem.oversampling
                                ),
                                "off_grid_stride_coprime_pass": bool(
                                    math.gcd(stride, problem.oversampling) == 1
                                ),
                                "force_full_period": force_period,
                                "expanded_radius": expanded_radius,
                                "assumed_expansion_rate": expansion_rate,
                                "local_candidate_count": int(local.size),
                                "expanded_candidate_count": int(expanded.size),
                                "local_candidate_fraction": (
                                    local.size / problem.grid_size
                                ),
                                "periodic_cumulative_atom_ratio": atom_ratio,
                                "candidate_count_necessary_condition_pass": bool(
                                    atom_ratio <= CANDIDATE_COUNT_LIMIT
                                ),
                                "h1_status": (
                                    "unknown_requires_dynamic_routing_experiment"
                                ),
                                "local_route_latency_ratio": local_ratio,
                                "expanded_route_latency_ratio": expanded_ratio,
                                "periodic_latency_ratio_reset_equals_full": (
                                    ideal_reset_latency_ratio
                                ),
                                "periodic_latency_ratio_gram_reset": (
                                    gram_reset_latency_ratio
                                ),
                                "periodic_latency_ratio_memory_lean_reset": (
                                    memory_lean_latency_ratio
                                ),
                                "h2_pass_reset_equals_full": bool(
                                    ideal_reset_latency_ratio <= H2_LIMIT
                                ),
                                "h2_pass_gram_reset": bool(
                                    gram_reset_latency_ratio <= H2_LIMIT
                                ),
                                "h2_pass_memory_lean_reset": bool(
                                    memory_lean_latency_ratio <= H2_LIMIT
                                ),
                                "periodic_full_fraction": full_fraction,
                                "max_nonfull_frames_between_resets": (
                                    force_period - 1
                                ),
                                "h4_status": "unknown_requires_event_experiment",
                            }
                        )
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("cannot write an empty CSV")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _selected_rows(
    rows: list[dict[str, Any]], *, expansion_rate: float = 0.0
) -> list[dict[str, Any]]:
    return [
        row
        for row in rows
        if row["assumed_expansion_rate"] == expansion_rate
        and row["off_grid_stride_coprime_pass"]
        and row["candidate_count_necessary_condition_pass"]
        and row["h2_pass_gram_reset"]
    ]


def _write_report(
    path: Path,
    config: dict[str, Any],
    metadata: list[dict[str, Any]],
    grid_rows: list[dict[str, Any]],
) -> None:
    lines = [
        "# Stage 3 H2 / R_force 约束可行性预检",
        "",
        "> 这是 Stage 3 开工前的小规模、固定 K 工作量预检，不是 E1/H1～H4",
        "> 的正式实验。计时只用于排除明显空域；任何 `PASS` 都必须由动态路径事件实验",
        "> 再验证 H1、H3、H4。",
        "",
        "## 口径",
        "",
        "- full 分母：128 个导频（pilot=1/4）的 all-pilot Full-SOMP，完整 Gram",
        "  预计算，setup 不计 online 时延，Gram RAM 单独报告。",
        "- local/scout：约 80% fit pilots 上直接候选相关，不预计算 Gram；计入候选构造、",
        "  monitor 预测/残差和 all-pilot 最终 LS 重估。",
        "- 周期重置用两种实现校正：fit-Gram+refit，以及完全不保存 Gram 的",
        "  reference+refit；另保留“reset 恰等于 full 分母”的用户解析口径。",
        "- 周期约定为每 `R_force` 帧恰有 1 帧 full，即 full 比例 `1/R_force`；",
        "  最大连续非 full 帧数为 `R_force-1`。",
        "- off-grid 主轨要求 `gcd(scout_stride,q)=1`；不互素的 stride 只可作为",
        "  乐观下界诊断，不能进入最终候选域。",
        "- H1 几何列按每帧累计搜索原子计数；expanded 帧同时计 local 和 expanded",
        "  两次搜索。H2 主列采用实测 fit-Gram reset。",
        "",
        "## 组件计时",
        "",
        "| L | G | K | Full median ms | local-only ratio | local+scout ratio | "
        "Gram reset ratio | no-Gram reset ratio | Gram RAM |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in metadata:
        full_ms = float(item["full_median_ms"])
        lines.append(
            "| {length} | {grid_size} | {path_count} | {full:.4f} | {local:.3f} | "
            "{scout:.3f} | {gram:.3f} | {reference:.3f} | {ram:.0f} MiB |".format(
                length=item["length"],
                grid_size=item["grid_size"],
                path_count=item["path_count"],
                full=full_ms,
                local=item["local_only_ratio_at_reported_radius"],
                scout=item["local_scout_ratio_at_reported_grid"],
                gram=float(item["gram_reset_median_ms"]) / full_ms,
                reference=float(item["reference_reset_median_ms"]) / full_ms,
                ram=item["fit_gram_mib"],
            )
        )
    lines.extend(
        [
            "",
            "上述 local-only 与 local+scout 都使用配置半径/stride；二者之差不能归因于",
            "`R_force`。若用 `a=local+scout ratio`、暂设 reset ratio=1，则",
            "`R_force=8` 的解析比为 `(7/8)a+1/8`。",
            "",
            "## p_expand=0 的候选计数必要条件 + H2 候选",
            "",
            "| L | G | K | radius | stride | R_force | atom ratio | latency ratio | "
            "max non-full run |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    selected = _selected_rows(grid_rows)
    # expanded_radius is irrelevant at p_expand=0, so de-duplicate it.
    unique: dict[tuple[int, int, int, int], dict[str, Any]] = {}
    for row in selected:
        key = (
            int(row["length"]),
            int(row["radius"]),
            int(row["scout_stride"]),
            int(row["force_full_period"]),
        )
        unique.setdefault(key, row)
    if unique:
        for row in unique.values():
            lines.append(
                "| {length} | {grid_size} | {path_count} | {radius} | {stride} | {period} | "
                "{atoms:.3f} | {latency:.3f} | {run} |".format(
                    length=row["length"],
                    grid_size=row["grid_size"],
                    path_count=row["path_count"],
                    radius=row["radius"],
                    stride=row["scout_stride"],
                    period=row["force_full_period"],
                    atoms=row["periodic_cumulative_atom_ratio"],
                    latency=row["periodic_latency_ratio_gram_reset"],
                    run=row["max_nonfull_frames_between_resets"],
                )
            )
    else:
        lines.append("| — | — | — | — | — | — | — | — | — |")
    lines.extend(
        [
            "",
            "## 能与不能从本预检推出的结论",
            "",
            "- `candidate_count_necessary_condition_pass` 只表示候选原子计数下界未超",
            "  0.35；H1 仍标记为未知，因为真实 local/expanded/full 路由率、支持覆盖",
            "  和回退次数都必须由动态序列实测。",
            "- `h2_pass_gram_reset` 表示在本机固定 K 工作量下存在时延候选；它不是",
            "  1000 帧正式 median/P95/P99 结果。",
            "- H4 在所有行均保持 `unknown_requires_event_experiment`。增大 `R_force`",
            "  只把周期机制保证的最大非 full 连续长度从 `R_force-1` 放宽；不能据此",
            "  计算 `Delta>3 dB` 灾难率或主动下调 H4。",
            "- 使用周期 Gram reset 时 proposed 仍需保存 fit Gram，不能同时声称",
            "  “无 Gram RAM”。若选择 memory-lean 路径，必须使用报告中的 no-Gram",
            "  reset 时延，不能沿用 reset=full 的乐观解析值。",
            "",
            "## 三条决策路径",
            "",
            "1. 若 Blue 初标对应 G 上存在 `R_force<=16` 的候选：只把这些候选送入",
            "   Stage 3 calibration，H1/H4 仍按原阈值实测。",
            "2. 若只有 `R_force>=32` 可达 H2：可把 32/64 加入预注册搜索域，但不应",
            "   先下调 H4；应先用出生/消失/跳变轨验证更长失锁上界是否仍满足 2%。",
            "3. 若到 `R_force=64` 仍无 H2 候选：在实现完整 tune_gate 前冻结当前",
            "   `median<=0.60×full` 主张，转为预注册的时延—内存双指标；不能在结果",
            "   出来后临时更换分母或只报告内存。",
            "",
            "完整网格和 expansion-rate 敏感性见 `h2_feasibility_grid.csv`；原始组件",
            "计时见 `timing_components.csv`。",
            "",
            "## 复现",
            "",
            "```powershell",
            "D:\\miniconda\\envs\\uwa\\python.exe "
            "scripts\\precheck_stage3_feasibility.py "
            "--lengths "
            + ",".join(str(item["length"]) for item in metadata),
            "```",
            "",
            "配置协议：`{}`。".format(config["protocol_version"]),
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--lengths",
        type=_parse_ints,
        default=[512, 1024],
        help="Effective CIR lengths; G=L*q (default: 512,1024).",
    )
    parser.add_argument("--radii", type=_parse_ints, default=[2, 4, 8])
    parser.add_argument(
        "--scout-strides", type=_parse_ints, default=[7, 15, 31]
    )
    parser.add_argument(
        "--force-periods", type=_parse_ints, default=[4, 8, 16, 32, 64]
    )
    parser.add_argument(
        "--expanded-radii", type=_parse_ints, default=[8, 12, 16]
    )
    parser.add_argument(
        "--expansion-rates",
        type=_parse_floats,
        default=[0.0, 0.05, 0.10],
    )
    parser.add_argument("--warmup-runs", type=int, default=10)
    parser.add_argument("--measured-runs", type=int, default=40)
    parser.add_argument(
        "--workload-kmax",
        type=int,
        help="Fixed path count/iteration workload (default: config somp.kmax).",
    )
    parser.add_argument("--seed", type=int, default=20260726)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.warmup_runs < 0 or args.measured_runs < 5:
        parser.error("warmup-runs must be >=0 and measured-runs must be >=5")

    config_path = args.config.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    workload_kmax = (
        int(config["somp"]["kmax"])
        if args.workload_kmax is None
        else args.workload_kmax
    )
    if workload_kmax < 1:
        parser.error("workload-kmax must be >=1")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else DEFAULT_OUTPUT_ROOT / f"h2_precheck_{timestamp}"
    )
    output_dir.mkdir(parents=True, exist_ok=False)

    all_components: list[dict[str, Any]] = []
    all_grid_rows: list[dict[str, Any]] = []
    metadata: list[dict[str, Any]] = []
    for length in args.lengths:
        print(f"[PRECHECK] L={length}, G={length * int(config['dictionary']['fractional_oversampling'])}")
        components, result = _benchmark_length(
            config,
            length,
            args.radii,
            args.scout_strides,
            args.expanded_radii,
            args.warmup_runs,
            args.measured_runs,
            args.seed,
            workload_kmax,
        )
        grid_rows = _make_grid_rows(
            config,
            result,
            args.radii,
            args.scout_strides,
            args.force_periods,
            args.expanded_radii,
            args.expansion_rates,
        )
        all_components.extend(components)
        all_grid_rows.extend(grid_rows)
        metadata.append(result["metadata"])
        print(
            "[PRECHECK] "
            f"full={result['metadata']['full_median_ms']:.4f} ms, "
            "local+scout/full="
            f"{result['metadata']['local_scout_ratio_at_reported_grid']:.3f}"
        )

    _write_csv(output_dir / "timing_components.csv", all_components)
    _write_csv(output_dir / "h2_feasibility_grid.csv", all_grid_rows)
    _write_report(
        output_dir / "stage3_h2_feasibility_report.md",
        config,
        metadata,
        all_grid_rows,
    )
    summary = {
        "schema": "stage3_h2_precheck_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(config_path),
        "protocol_version": config["protocol_version"],
        "limits": {
            "candidate_count_necessary_condition": CANDIDATE_COUNT_LIMIT,
            "h2_latency_ratio": H2_LIMIT,
        },
        "timing_scope": (
            "small fixed-K workload; precomputation setup excluded; "
            "not a formal Stage-3 claim"
        ),
        "period_convention": (
            "one full frame per R_force frames; max non-full run R_force-1"
        ),
        "off_grid_stride_rule": {
            "requirement": "gcd(scout_stride, fractional_oversampling) == 1",
            "fractional_oversampling": int(
                config["dictionary"]["fractional_oversampling"]
            ),
        },
        "machine": {
            "platform": platform.platform(),
            "python": sys.version,
            "processor": platform.processor(),
            "thread_environment": {
                name: os.environ.get(name)
                for name in (
                    "OMP_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS",
                )
            },
        },
        "arguments": {
            "lengths": args.lengths,
            "radii": args.radii,
            "scout_strides": args.scout_strides,
            "force_periods": args.force_periods,
            "expanded_radii": args.expanded_radii,
            "expansion_rates": args.expansion_rates,
            "warmup_runs": args.warmup_runs,
            "measured_runs": args.measured_runs,
            "workload_kmax": workload_kmax,
            "seed": args.seed,
        },
        "per_length": metadata,
        "candidate_count_necessary_condition_and_h2_gram_rows_at_zero_expansion": len(
            _selected_rows(all_grid_rows)
        ),
        "h1_status": "unknown_requires_dynamic_routing_experiment",
        "h4_status": "unknown_requires_event_experiment",
    }
    (output_dir / "precheck_summary.json").write_text(
        json.dumps(_jsonable(summary), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"[PRECHECK] artifacts: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
