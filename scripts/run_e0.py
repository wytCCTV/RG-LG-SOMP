"""Run the Stage-2 E0 baseline gate and save a complete evidence bundle.

The default invocation consumes ``configs/mvp.yaml`` without overrides and
writes only to ``../Stage_Output/Stage_two``.  It deliberately stops before
Stage 3: no reduced dictionary, scout, residual gate, or reset logic lives in
this file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

# These must be frozen before NumPy loads its BLAS backend.
for _thread_variable in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_thread_variable] = "1"

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import matplotlib as mpl  # noqa: E402

mpl.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import psutil  # noqa: E402
import yaml  # noqa: E402

from rglg.estimators import (  # noqa: E402
    PrecomputedDictionary,
    full_somp,
    least_squares,
    omp,
    omp_incremental_qr,
    omp_precomputed,
    oracle_support_ls,
    pilot_ls_interpolate,
    somp,
    somp_incremental_qr,
    somp_precomputed,
)
from rglg.metrics import linear_to_db, squared_error_energy, support_recall  # noqa: E402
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
    complex_normal,
    qpsk_symbols,
    select_separated_integer_support,
    shared_support_channel,
)
from rglg.utils.fft import fft_norm, ifft_norm  # noqa: E402

WORKSPACE_ROOT = REPO_ROOT.parent
DEFAULT_CONFIG = REPO_ROOT / "configs" / "mvp.yaml"
DEFAULT_OUTPUT = WORKSPACE_ROOT / "Stage_Output" / "Stage_two"
SCHEMA_VERSION = "stage2_e0_v6"
BOOTSTRAP_SEED = 20260722
BOOTSTRAP_REPLICATES = 5000
BOOTSTRAP_BLOCK_LENGTH = 5
# Comb-4 pilots observing a length-204 integer delay window form a
# bandlimited-extrapolation problem: the numerical rank is about
# Np*L/(nfft/comb_step) = 128*204/256 ~ 102 and the singular-value spectrum
# collapses from ~1e-1 to below 1e-6 within a few indices past it.  The
# default pinv cutoff (1e-15) keeps those collapsed directions, inflating
# ||h_minnorm|| by ~1e12 and the active-band NMSE to ~+190 dB.  Truncating
# inside the spectral gap restores the numerically stable minimum-norm
# solution; the result varies by <0.3 dB for cutoffs between 1e-1 and 1e-3.
MINNORM_PINV_RCOND = 1e-2

EXPECTED_PROTOCOL: dict[str, Any] = {
    "protocol_version": "rg_lg_somp_mvp_v6",
    "seed_list": [17, 31, 53, 73, 107],
    "ofdm": {
        "fs_baseband_hz": 8000,
        "nfft": 1024,
        "active_subcarriers": 512,
        "modulation": "qpsk",
        "pilot_pattern": "comb",
        "pilot_indexing": "numpy_raw_bins_in_signed_frequency_order",
        "pilot_ratios": [0.25],
        "monitor_fraction_of_pilots": 0.20,
        "temporal_blocks": 4,
    },
    "dictionary": {
        "effective_cir_length": 204,
        "effective_cir_length_status": (
            "blue1_single_file_preliminary_pending_blue1_to10"
        ),
        "fractional_oversampling": 4,
        "normalize_columns": True,
    },
    "somp": {
        "kmax": 8,
        "residual_stop": None,
        "noise_residual_multiplier": 1.10,
        "min_relative_improvement": 1.0e-4,
        "max_condition_number": 1.0e8,
    },
    "baseline_health": {
        "primary_metric": "active_band_frequency_nmse",
        "disaster_threshold_db": -5.0,
        "max_disaster_rate": 0.05,
        "max_p90_oracle_gap_db": 1.5,
        "min_mean_support_recall_pm1": 0.90,
        "minimum_frames_per_health_stratum": 15,
        "stage3_admissibility_core": {
            "pilot_ratio": 0.25,
            "minimum_snr_db": 15,
            "maximum_path_count": 4,
            "rho_scope": "all_configured",
        },
        "far_coherence_exclusion_samples": 4,
        "max_far_coherence": 0.40,
    },
    "synthetic": {
        "snr_db": [0, 5, 10, 15],
        "rho_gain": [0.80, 0.95],
        "path_count_min": 4,
        "path_count_max": 8,
        "frames_per_cell_per_seed": 25,
    },
    "timing": {
        "warmup_runs": 100,
        "measured_runs": 1000,
        "cpu_threads": 1,
    },
}


@dataclass(frozen=True)
class DictionaryBundle:
    """One frozen pilot design and all reusable Stage-2 operators."""

    pilot_ratio: float
    pilot_bins: np.ndarray
    active_positions: np.ndarray
    pilot_symbols: np.ndarray
    matrix_normalized: np.ndarray
    matrix_physical: np.ndarray
    column_scales: np.ndarray
    precomputed: PrecomputedDictionary
    integer_matrix_physical: np.ndarray
    integer_pseudoinverse: np.ndarray


class RunLog:
    """Small stdout tee whose text is persisted as the run log."""

    def __init__(self) -> None:
        self.lines: list[str] = []

    def __call__(self, message: str) -> None:
        clean = str(message)
        self.lines.append(clean)
        print(clean, flush=True)

    def write(self, destination: Path) -> None:
        destination.write_text("\n".join(self.lines) + "\n", encoding="utf-8")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def write_json_atomic(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    write_json(temporary, value)
    temporary.replace(path)


def snapshot_runtime_sources(output_dir: Path, config_path: Path) -> dict[str, Any]:
    """Archive and hash every local Python/config file needed to replay E0."""
    source_paths = sorted((REPO_ROOT / "src" / "rglg").rglob("*.py"))
    source_paths.extend([Path(__file__).resolve(), config_path.resolve()])
    lock_path = WORKSPACE_ROOT / "requirements-lock.txt"
    if lock_path.is_file():
        source_paths.append(lock_path)

    unique_paths = sorted(set(source_paths), key=lambda path: path.as_posix())
    entries: dict[str, dict[str, Any]] = {}
    archive_path = output_dir / "runtime_source_snapshot.zip"
    with zipfile.ZipFile(
        archive_path,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=9,
    ) as archive:
        for path in unique_paths:
            relative = (
                path.relative_to(REPO_ROOT).as_posix()
                if path.is_relative_to(REPO_ROOT)
                else f"workspace/{path.name}"
            )
            archive.write(path, arcname=relative)
            entries[relative] = {
                "size_bytes": path.stat().st_size,
                "sha256": file_hash(path),
            }

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "created_utc": utc_now(),
        "scope": "all local Python sources imported from rglg plus runner/config/lock",
        "file_count": len(entries),
        "files": entries,
        "archive": {
            "file": archive_path.name,
            "size_bytes": archive_path.stat().st_size,
            "sha256": file_hash(archive_path),
        },
    }
    write_json(output_dir / "runtime_source_manifest.json", manifest)
    return manifest


def _run_git(*arguments: str) -> str | None:
    command = [
        "git",
        "-c",
        f"safe.directory={REPO_ROOT.as_posix()}",
        *arguments,
    ]
    try:
        completed = subprocess.run(
            command,
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout.strip()


def git_snapshot() -> dict[str, Any]:
    status = _run_git("status", "--short")
    return {
        "commit": _run_git("rev-parse", "HEAD"),
        "branch": _run_git("branch", "--show-current"),
        "dirty": bool(status) if status is not None else None,
        "status_short": status.splitlines() if status else [],
    }


def load_and_validate_config(path: Path) -> tuple[dict[str, Any], str]:
    raw = path.read_bytes()
    config = yaml.safe_load(raw)
    if not isinstance(config, dict):
        raise ValueError("MVP config must be a mapping")

    def equivalent(observed_value: Any, expected_value: Any) -> bool:
        if isinstance(expected_value, bool):
            return observed_value is expected_value
        if isinstance(expected_value, (int, float)):
            try:
                return float(observed_value) == float(expected_value)
            except (TypeError, ValueError):
                return False
        return observed_value == expected_value

    failures: list[str] = []
    for section, expected in EXPECTED_PROTOCOL.items():
        observed = config.get(section)
        if isinstance(expected, dict):
            if not isinstance(observed, dict):
                failures.append(f"{section}: expected mapping, observed {observed!r}")
                continue
            for key, expected_value in expected.items():
                observed_value = observed.get(key)
                if not equivalent(observed_value, expected_value):
                    failures.append(
                        f"{section}.{key}: expected {expected_value!r}, "
                        f"observed {observed_value!r}"
                    )
        elif not equivalent(observed, expected):
            failures.append(
                f"{section}: expected {expected!r}, observed {observed!r}"
            )
    if failures:
        raise ValueError("frozen MVP config mismatch:\n" + "\n".join(failures))
    return config, hashlib.sha256(raw).hexdigest()


def greedy_controls(config: dict[str, Any]) -> dict[str, Any]:
    values = config["somp"]
    return {
        "kmax": int(values["kmax"]),
        "residual_stop": (
            None
            if values["residual_stop"] is None
            else float(values["residual_stop"])
        ),
        "noise_residual_multiplier": float(values["noise_residual_multiplier"]),
        "min_relative_improvement": float(values["min_relative_improvement"]),
        "max_condition_number": float(values["max_condition_number"]),
    }


def build_dictionary_bundles(config: dict[str, Any], log: RunLog) -> tuple[np.ndarray, np.ndarray, dict[float, DictionaryBundle]]:
    ofdm = config["ofdm"]
    dictionary = config["dictionary"]
    nfft = int(ofdm["nfft"])
    n_active = int(ofdm["active_subcarriers"])
    length = int(dictionary["effective_cir_length"])
    oversampling = int(dictionary["fractional_oversampling"])
    active = make_active_indices(nfft, n_active)

    # A fixed pilot sequence is a design object, not a Monte-Carlo variable.
    pilot_sequence_seed = int(config["seed_list"][0])
    symbols_all = qpsk_symbols(np.random.default_rng(pilot_sequence_seed), n_active)
    fine_delays = delay_grid(length, oversampling)
    active_position = {int(raw_bin): index for index, raw_bin in enumerate(active)}

    bundles: dict[float, DictionaryBundle] = {}
    for ratio_value in ofdm["pilot_ratios"]:
        ratio = float(ratio_value)
        pilot_bins = make_pilot_indices(
            active,
            ratio,
            kind=ofdm["pilot_pattern"],
        )
        positions = np.asarray([active_position[int(item)] for item in pilot_bins])
        pilot_symbols = symbols_all[positions]
        matrix, _, scales = build_delay_dictionary(
            pilot_bins,
            nfft,
            fine_delays,
            pilot_symbols=pilot_symbols,
            normalize_columns=bool(dictionary["normalize_columns"]),
        )
        physical = matrix * scales.reshape(1, -1)
        integer_matrix, _, _ = build_delay_dictionary(
            pilot_bins,
            nfft,
            np.arange(length, dtype=float),
            pilot_symbols=pilot_symbols,
            normalize_columns=False,
        )
        started = time.perf_counter()
        cache = PrecomputedDictionary.from_matrix(matrix)
        cache_seconds = time.perf_counter() - started
        started = time.perf_counter()
        integer_singular_values = np.linalg.svd(integer_matrix, compute_uv=False)
        integer_numerical_rank = int(
            np.sum(integer_singular_values > MINNORM_PINV_RCOND * integer_singular_values[0])
        )
        integer_pseudoinverse = np.linalg.pinv(
            integer_matrix, rcond=MINNORM_PINV_RCOND
        )
        pinv_seconds = time.perf_counter() - started
        bundles[ratio] = DictionaryBundle(
            pilot_ratio=ratio,
            pilot_bins=pilot_bins,
            active_positions=positions,
            pilot_symbols=pilot_symbols,
            matrix_normalized=matrix,
            matrix_physical=physical,
            column_scales=scales,
            precomputed=cache,
            integer_matrix_physical=integer_matrix,
            integer_pseudoinverse=integer_pseudoinverse,
        )
        log(
            f"[DICT] pilot={ratio:g}, Np={pilot_bins.size}, G={matrix.shape[1]}, "
            f"Gram={cache.gram.nbytes / 2**20:.1f} MiB, setup={cache_seconds:.3f}s, "
            f"integer-pinv={pinv_seconds:.3f}s, "
            f"minnorm-rcond={MINNORM_PINV_RCOND:g}, "
            f"minnorm-rank={integer_numerical_rank}/{integer_matrix.shape[1]}"
        )
    return active, symbols_all, bundles


def evaluate_pilot_dictionary_health(
    config: dict[str, Any],
    bundles: dict[float, DictionaryBundle],
    log: RunLog,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Audit near-alias sidelobes for all-pilot and Stage-3 fit dictionaries."""
    health = config["baseline_health"]
    oversampling = int(config["dictionary"]["fractional_oversampling"])
    exclusion_samples = float(health["far_coherence_exclusion_samples"])
    minimum_far_lag = int(np.ceil(exclusion_samples * oversampling))
    maximum_allowed = float(health["max_far_coherence"])
    rows: list[dict[str, Any]] = []

    for ratio, bundle in sorted(bundles.items()):
        fit_positions, _monitor_positions = split_fit_monitor_positions(
            bundle.pilot_bins.size,
            float(config["ofdm"]["monitor_fraction_of_pilots"]),
        )
        for subset_name, raw_matrix in (
            ("all", bundle.matrix_normalized),
            ("fit", bundle.matrix_normalized[fit_positions, :]),
        ):
            column_norms = np.linalg.norm(raw_matrix, axis=0)
            matrix = raw_matrix / column_norms.reshape(1, -1)
            lag_profile = np.abs(matrix[:, 0].conj() @ matrix)
            nonzero = lag_profile[1:]
            far = lag_profile[minimum_far_lag:]
            maximum_index = int(np.argmax(nonzero) + 1)
            far_index = int(np.argmax(far) + minimum_far_lag)
            far_coherence = float(lag_profile[far_index])
            passed = far_coherence <= maximum_allowed
            rows.append(
                {
                    "pilot_ratio": float(ratio),
                    "subset": subset_name,
                    "pilot_rows": int(matrix.shape[0]),
                    "global_mutual_coherence": float(
                        lag_profile[maximum_index]
                    ),
                    "global_peak_lag_grid": maximum_index,
                    "global_peak_lag_samples": maximum_index / oversampling,
                    "far_exclusion_samples": exclusion_samples,
                    "far_mutual_coherence": far_coherence,
                    "far_peak_lag_grid": far_index,
                    "far_peak_lag_samples": far_index / oversampling,
                    "maximum_allowed_far_coherence": maximum_allowed,
                    "pass": bool(passed),
                }
            )
            log(
                f"[{'PASS' if passed else 'FAIL'}] pilot={ratio:g} "
                f"subset={subset_name} far coherence={far_coherence:.6f} "
                f"at {far_index / oversampling:g} samples"
            )

    frame = pd.DataFrame.from_records(rows)
    return frame, {
        "all_pass": bool(frame["pass"].all()),
        "checks": {
            f"pilot_{row.pilot_ratio:g}_{row.subset}_far_coherence": bool(
                row.pass_
            )
            for row in frame.rename(columns={"pass": "pass_"}).itertuples(
                index=False
            )
        },
        "far_exclusion_samples": exclusion_samples,
        "maximum_allowed_far_coherence": maximum_allowed,
        "worst_far_coherence": float(frame["far_mutual_coherence"].max()),
        "interpretation": (
            "Global mutual coherence is dominated by deliberately adjacent "
            "fractional-delay atoms. The blocking metric excludes the local "
            "neighbourhood and detects distant near-alias sidelobes."
        ),
    }


def crossfield_fixed_k_somp(Y: np.ndarray, A: np.ndarray, path_count: int) -> tuple[np.ndarray, np.ndarray]:
    """Independent fixed-K SOMP fixture matching the public MATLAB structure."""
    residual = np.asarray(Y, dtype=np.complex128).copy()
    column_norms = np.linalg.norm(A, axis=0)
    support: list[int] = []
    coefficient = np.zeros((0, residual.shape[1]), dtype=np.complex128)
    for _ in range(int(path_count)):
        correlations = A.conj().T @ residual
        scores = np.sum(np.abs(correlations / column_norms[:, None]) ** 2, axis=1)
        if support:
            scores[np.asarray(support)] = -np.inf
        chosen = int(np.argmax(scores))
        support.append(chosen)
        coefficient = np.linalg.pinv(A[:, support]) @ Y
        residual = Y - A[:, support] @ coefficient
    full = np.zeros((A.shape[1], Y.shape[1]), dtype=np.complex128)
    full[np.asarray(support), :] = coefficient
    return np.asarray(support, dtype=int), full


def _relative_error(estimate: np.ndarray, truth: np.ndarray) -> float:
    return float(np.linalg.norm(estimate - truth) / np.linalg.norm(truth))


def run_noiseless_gate(
    config: dict[str, Any],
    active: np.ndarray,
    symbols_all: np.ndarray,
    bundles: dict[float, DictionaryBundle],
) -> dict[str, Any]:
    """Execute all hard deterministic E0 assertions on frozen operators."""
    ofdm = config["ofdm"]
    dictionary = config["dictionary"]
    nfft = int(ofdm["nfft"])
    length = int(dictionary["effective_cir_length"])
    oversampling = int(dictionary["fractional_oversampling"])
    grid_size = length * oversampling
    controls = {
        **greedy_controls(config),
        "residual_stop": 1.0e-12,
    }

    transmitted = np.zeros(nfft, dtype=np.complex128)
    transmitted[active] = symbols_all
    demodulated = fft_norm(ifft_norm(transmitted))[active]
    identity_error = float(np.max(np.abs(demodulated - symbols_all)))

    short_length = 16
    short_matrix, _, _ = build_delay_dictionary(
        active,
        nfft,
        np.arange(short_length, dtype=float),
        pilot_symbols=symbols_all,
        normalize_columns=False,
    )
    short_truth = np.zeros((short_length, int(ofdm["temporal_blocks"])), dtype=complex)
    short_support = np.array([0, 3, 7, 15])
    short_truth[short_support, :] = np.array(
        [1.0, 0.45j, -0.2 + 0.1j, 0.08 - 0.03j]
    )[:, None] * np.exp(1j * np.arange(short_truth.shape[1])[None, :] * 0.09)
    short_observation = short_matrix @ short_truth
    short_estimate = least_squares(short_matrix, short_observation)
    short_ls_error = _relative_error(short_estimate, short_truth)

    bundle = bundles[0.25]
    support = np.array([32, 200, 480, 760], dtype=int)
    # This deterministic noiseless fixture uses a numerical residual stop; the
    # noisy Monte Carlo uses the separately tested noise-energy stop.
    amplitudes = np.array([1.0, 0.4, 0.16, 0.064])
    block_phase = np.arange(int(ofdm["temporal_blocks"])) * 0.1
    path_phase = np.arange(support.size) * 0.2
    gains = amplitudes[:, None] * np.exp(
        1j * (path_phase[:, None] + block_phase[None, :])
    )
    truth = np.zeros((grid_size, gains.shape[1]), dtype=np.complex128)
    truth[support, :] = gains
    observation = bundle.matrix_physical @ truth

    omp_reference = omp(observation[:, 0], bundle.matrix_normalized, **controls)
    omp_pre = omp_precomputed(observation[:, 0], bundle.precomputed, **controls)
    omp_qr = omp_incremental_qr(observation[:, 0], bundle.matrix_normalized, **controls)
    omp_reference_physical = restore_physical_coefficients(
        omp_reference.coefficients, bundle.column_scales
    )

    somp_reference = full_somp(observation, bundle.matrix_normalized, **controls)
    somp_explicit = somp(
        observation,
        bundle.matrix_normalized,
        candidates=np.arange(grid_size),
        **controls,
    )
    somp_pre = somp_precomputed(observation, bundle.precomputed, **controls)
    somp_qr = somp_incremental_qr(observation, bundle.matrix_normalized, **controls)
    crossfield_support, crossfield_coefficients = crossfield_fixed_k_somp(
        observation, bundle.matrix_normalized, support.size
    )

    checks = {
        "identity_channel_demodulation_numerical": identity_error < 1.0e-12,
        "full_pilot_short_cir_ls_recovery": short_ls_error < 1.0e-10,
        "sparse_pilot_omp_exact_support": np.array_equal(
            np.sort(omp_reference.support), support
        ),
        "sparse_pilot_omp_physical_coefficient_recovery": _relative_error(
            omp_reference_physical, truth[:, 0]
        )
        < 1.0e-10,
        "four_block_somp_exact_support": np.array_equal(
            np.sort(somp_reference.support), support
        ),
        "full_somp_equals_explicit_all_candidates": np.array_equal(
            somp_reference.support, somp_explicit.support
        )
        and np.array_equal(somp_reference.coefficients, somp_explicit.coefficients),
        "precomputed_omp_equals_reference": np.array_equal(
            omp_reference.support, omp_pre.support
        )
        and np.allclose(
            omp_reference.coefficients,
            omp_pre.coefficients,
            rtol=1.0e-11,
            atol=1.0e-11,
        ),
        "incremental_qr_omp_equals_reference": np.array_equal(
            omp_reference.support, omp_qr.support
        )
        and np.allclose(
            omp_reference.coefficients,
            omp_qr.coefficients,
            rtol=1.0e-11,
            atol=1.0e-11,
        ),
        "precomputed_somp_equals_reference": np.array_equal(
            somp_reference.support, somp_pre.support
        )
        and np.allclose(
            somp_reference.coefficients,
            somp_pre.coefficients,
            rtol=1.0e-11,
            atol=1.0e-11,
        ),
        "incremental_qr_somp_equals_reference": np.array_equal(
            somp_reference.support, somp_qr.support
        )
        and np.allclose(
            somp_reference.coefficients,
            somp_qr.coefficients,
            rtol=1.0e-11,
            atol=1.0e-11,
        ),
        "crossfield_fixed_k_fixture_support_matches": np.array_equal(
            somp_reference.support, crossfield_support
        ),
        "crossfield_fixed_k_fixture_coefficients_match": np.allclose(
            somp_reference.coefficients,
            crossfield_coefficients,
            rtol=1.0e-10,
            atol=1.0e-10,
        ),
    }
    return {
        "checks": {key: bool(value) for key, value in checks.items()},
        "measurements": {
            "identity_max_abs_error": identity_error,
            "short_cir_ls_relative_error": short_ls_error,
            "omp_physical_relative_error": _relative_error(
                omp_reference_physical, truth[:, 0]
            ),
            "reference_precomputed_omp_max_abs_difference": float(
                np.max(np.abs(omp_reference.coefficients - omp_pre.coefficients))
            ),
            "reference_incremental_qr_omp_max_abs_difference": float(
                np.max(np.abs(omp_reference.coefficients - omp_qr.coefficients))
            ),
            "reference_crossfield_somp_max_abs_difference": float(
                np.max(np.abs(somp_reference.coefficients - crossfield_coefficients))
            ),
        },
        "fixture": {
            "pilot_ratio": 0.25,
            "support": support.tolist(),
            "path_amplitudes": amplitudes.tolist(),
            "temporal_blocks": gains.shape[1],
            "note": (
                "A deterministic, separated, on-grid fixture makes exact support "
                "recovery a hard numerical assertion; it is not a theorem for all "
                "coherent overcomplete dictionaries."
            ),
        },
    }


def run_noiseless_support_sweep(
    config: dict[str, Any],
    bundles: dict[float, DictionaryBundle],
    log: RunLog,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run 100 controlled separated on-grid channels as a hard recovery audit."""
    ofdm = config["ofdm"]
    dictionary = config["dictionary"]
    temporal_blocks = int(ofdm["temporal_blocks"])
    length = int(dictionary["effective_cir_length"])
    oversampling = int(dictionary["fractional_oversampling"])
    grid_size = length * oversampling
    controls = {
        **greedy_controls(config),
        "residual_stop": 1.0e-12,
    }
    rows: list[dict[str, Any]] = []

    # The v6 Blue-1 preliminary window gives G=204*4=816.  The final
    # translation is +396 grid points, so this fixture remains inside the
    # frozen grid while spanning it broadly.
    base_support = np.array([20, 120, 260, 400], dtype=int)
    amplitudes = np.array([1.0, 0.4, 0.16, 0.064])
    for seed_index, seed in enumerate(
        [int(item) for item in config["seed_list"]]
    ):
        for frame_index in range(20):
            global_frame_index = 20 * seed_index + frame_index
            rng = np.random.default_rng(
                np.random.SeedSequence([seed, 100_000, frame_index])
            )
            path_count = base_support.size
            support = base_support + oversampling * global_frame_index
            global_phase = float(rng.uniform(-np.pi, np.pi))
            path_phase = np.arange(path_count) * 0.2 + global_phase
            block_phase = np.arange(temporal_blocks) * 0.1
            gains = amplitudes[:, None] * np.exp(
                1j * (path_phase[:, None] + block_phase[None, :])
            )
            truth = np.zeros((grid_size, temporal_blocks), dtype=np.complex128)
            truth[support, :] = gains

            for ratio in [float(item) for item in ofdm["pilot_ratios"]]:
                bundle = bundles[ratio]
                observation = bundle.matrix_physical @ truth
                full_result = full_somp(
                    observation, bundle.matrix_normalized, **controls
                )
                full_physical = restore_physical_coefficients(
                    full_result.coefficients, bundle.column_scales
                )
                rows.append(
                    {
                        "seed": seed,
                        "frame_index": frame_index,
                        "fixture_translation_grid_points": (
                            oversampling * global_frame_index
                        ),
                        "pilot_ratio": ratio,
                        "algorithm": "Full-SOMP",
                        "temporal_block": -1,
                        "path_count": path_count,
                        "true_support": ",".join(str(int(item)) for item in support),
                        "estimated_support": ",".join(
                            str(int(item)) for item in full_result.support
                        ),
                        "exact_support": bool(
                            np.array_equal(np.sort(full_result.support), support)
                        ),
                        "coefficient_relative_error": _relative_error(
                            full_physical, truth
                        ),
                        "relative_residual": float(
                            np.linalg.norm(full_result.residual)
                            / np.linalg.norm(observation)
                        ),
                        "stop_reason": full_result.stop_reason,
                    }
                )
                for block in range(temporal_blocks):
                    block_result = omp(
                        observation[:, block], bundle.matrix_normalized, **controls
                    )
                    block_physical = restore_physical_coefficients(
                        block_result.coefficients, bundle.column_scales
                    )
                    rows.append(
                        {
                            "seed": seed,
                            "frame_index": frame_index,
                            "fixture_translation_grid_points": (
                                oversampling * global_frame_index
                            ),
                            "pilot_ratio": ratio,
                            "algorithm": "Block-OMP",
                            "temporal_block": block,
                            "path_count": path_count,
                            "true_support": ",".join(
                                str(int(item)) for item in support
                            ),
                            "estimated_support": ",".join(
                                str(int(item)) for item in block_result.support
                            ),
                            "exact_support": bool(
                                np.array_equal(np.sort(block_result.support), support)
                            ),
                            "coefficient_relative_error": _relative_error(
                                block_physical, truth[:, block]
                            ),
                            "relative_residual": float(
                                np.linalg.norm(block_result.residual)
                                / np.linalg.norm(observation[:, block])
                            ),
                            "stop_reason": block_result.stop_reason,
                        }
                    )

    sweep = pd.DataFrame.from_records(rows)
    full = sweep[sweep["algorithm"] == "Full-SOMP"]
    block = sweep[sweep["algorithm"] == "Block-OMP"]
    checks = {
        "100_controlled_on_grid_frames_present": bool(
            sweep[["seed", "frame_index"]].drop_duplicates().shape[0] == 100
        ),
        "full_somp_exact_support_all_100_frames_at_pilot_quarter": bool(
            full.shape[0] == 100 and full["exact_support"].all()
        ),
        "block_omp_exact_support_all_blocks_at_pilot_quarter": bool(
            block.shape[0] == 400 and block["exact_support"].all()
        ),
        "all_noiseless_coefficients_accurate": bool(
            (sweep["coefficient_relative_error"] < 1.0e-9).all()
        ),
        "all_noiseless_residuals_accurate": bool(
            (sweep["relative_residual"] < 1.0e-9).all()
        ),
    }
    summary = {
        "checks": checks,
        "all_pass": all(checks.values()),
        "controlled_base_frames": 100,
        "recovery_cases": int(sweep.shape[0]),
        "full_somp_cases": int(full.shape[0]),
        "block_omp_cases": int(block.shape[0]),
        "maximum_coefficient_relative_error": float(
            sweep["coefficient_relative_error"].max()
        ),
        "maximum_relative_residual": float(sweep["relative_residual"].max()),
        "design": (
            "One explicitly recoverable four-path integer-grid fixture translated "
            "through 100 distinct delay positions, with a seeded global phase, four "
            "temporal blocks, and the frozen one-quarter comb pilots."
        ),
        "boundary": (
            "This controlled simple-sparse family implements E0's numerical hard gate; "
            "it is not a universal guarantee for arbitrary coherent supports, random "
            "relative phases, K=5..8, or vanishing paths."
        ),
    }
    log(
        f"[NOISELESS-SWEEP] 100 base frames, {sweep.shape[0]} recovery cases, "
        f"status={'PASS' if summary['all_pass'] else 'FAIL'}"
    )
    return sweep, summary


def _restore_full(result: Any, scales: np.ndarray) -> np.ndarray:
    return restore_physical_coefficients(result.coefficients, scales)


def _method_record(
    *,
    method: str,
    estimate_frequency: np.ndarray,
    truth_frequency: np.ndarray,
    estimate_cir: np.ndarray | None,
    truth_cir: np.ndarray,
    estimated_supports: list[np.ndarray] | None,
    true_support: np.ndarray,
    iterations: float,
    condition: float,
    stop_reason: str,
    measurement_residual_energy: float = np.nan,
    measurement_residual_ratio: float = np.nan,
    noise_normalized_residual: float = np.nan,
) -> dict[str, Any]:
    frequency_error, frequency_truth = squared_error_energy(
        estimate_frequency, truth_frequency
    )
    frequency_nmse = frequency_error / frequency_truth
    if estimate_cir is None:
        cir_error = np.nan
        cir_truth = float(np.vdot(truth_cir, truth_cir).real)
        cir_nmse = np.nan
    else:
        cir_error, cir_truth = squared_error_energy(estimate_cir, truth_cir)
        cir_nmse = cir_error / cir_truth

    if estimated_supports is None:
        recall_exact = np.nan
        recall_pm1 = np.nan
        support_text = ""
    else:
        recall_exact = float(
            np.mean(
                [support_recall(item, true_support, tolerance=0) for item in estimated_supports]
            )
        )
        recall_pm1 = float(
            np.mean(
                [support_recall(item, true_support, tolerance=1) for item in estimated_supports]
            )
        )
        support_text = "/".join(
            ",".join(str(int(index)) for index in item) for item in estimated_supports
        )

    finite = bool(
        np.all(np.isfinite(estimate_frequency))
        and (estimate_cir is None or np.all(np.isfinite(estimate_cir)))
    )
    return {
        "method": method,
        "frequency_error_energy": frequency_error,
        "frequency_truth_energy": frequency_truth,
        "frequency_nmse_linear": frequency_nmse,
        "frequency_nmse_db": linear_to_db(frequency_nmse),
        "cir_error_energy": cir_error,
        "cir_truth_energy": cir_truth,
        "cir_nmse_linear": cir_nmse,
        "cir_nmse_db": linear_to_db(cir_nmse) if np.isfinite(cir_nmse) else np.nan,
        "support_recall_exact": recall_exact,
        "support_recall_pm1": recall_pm1,
        "estimated_support": support_text,
        "iterations": float(iterations),
        "condition_number": float(condition),
        "stop_reason": stop_reason,
        "measurement_residual_energy": float(measurement_residual_energy),
        "measurement_residual_ratio": float(measurement_residual_ratio),
        "noise_normalized_residual": float(noise_normalized_residual),
        "finite_output": finite,
    }


def estimate_frame(
    observation: np.ndarray,
    truth_cir: np.ndarray,
    true_support: np.ndarray,
    active: np.ndarray,
    active_response_matrix: np.ndarray,
    bundle: DictionaryBundle,
    controls: dict[str, Any],
    noise_variance: float,
    nfft: int,
    oversampling: int,
) -> list[dict[str, Any]]:
    """Run every E0 baseline on exactly the same MMV observation."""
    truth_frequency = active_response_matrix @ truth_cir
    noisy_controls = {**controls, "noise_variance": float(noise_variance)}
    observation_energy = float(np.vdot(observation, observation).real)
    expected_noise_energy = float(observation.size * noise_variance)

    pilot_ls_frequency = pilot_ls_interpolate(
        observation,
        bundle.pilot_bins,
        bundle.pilot_symbols,
        active,
        nfft,
    )

    integer_estimate = bundle.integer_pseudoinverse @ observation
    minimum_norm_cir = np.zeros_like(truth_cir)
    minimum_norm_cir[np.arange(integer_estimate.shape[0]) * oversampling, :] = (
        integer_estimate
    )
    minimum_norm_frequency = active_response_matrix @ minimum_norm_cir

    block_results = [
        omp_precomputed(
            observation[:, block], bundle.precomputed, **noisy_controls
        )
        for block in range(observation.shape[1])
    ]
    block_cir = np.column_stack(
        [_restore_full(result, bundle.column_scales) for result in block_results]
    )
    block_frequency = active_response_matrix @ block_cir
    block_residual_energy = float(
        sum(np.vdot(result.residual, result.residual).real for result in block_results)
    )

    full_result = somp_precomputed(
        observation, bundle.precomputed, **noisy_controls
    )
    full_cir = _restore_full(full_result, bundle.column_scales)
    full_frequency = active_response_matrix @ full_cir

    oracle_cir = oracle_support_ls(
        observation, bundle.matrix_physical, true_support
    )
    oracle_frequency = active_response_matrix @ oracle_cir

    return [
        _method_record(
            method="Pilot-LS-linear",
            estimate_frequency=pilot_ls_frequency,
            truth_frequency=truth_frequency,
            estimate_cir=None,
            truth_cir=truth_cir,
            estimated_supports=None,
            true_support=true_support,
            iterations=0.0,
            condition=np.nan,
            stop_reason="not_applicable",
        ),
        _method_record(
            method="DFT-LS-minnorm",
            estimate_frequency=minimum_norm_frequency,
            truth_frequency=truth_frequency,
            estimate_cir=minimum_norm_cir,
            truth_cir=truth_cir,
            estimated_supports=None,
            true_support=true_support,
            iterations=0.0,
            condition=np.nan,
            stop_reason="underdetermined_minimum_norm",
        ),
        _method_record(
            method="Block-OMP",
            estimate_frequency=block_frequency,
            truth_frequency=truth_frequency,
            estimate_cir=block_cir,
            truth_cir=truth_cir,
            estimated_supports=[result.support for result in block_results],
            true_support=true_support,
            iterations=float(np.mean([result.iterations for result in block_results])),
            condition=float(np.max([result.condition for result in block_results])),
            stop_reason="/".join(result.stop_reason for result in block_results),
            measurement_residual_energy=block_residual_energy,
            measurement_residual_ratio=block_residual_energy / observation_energy,
            noise_normalized_residual=block_residual_energy / expected_noise_energy,
        ),
        _method_record(
            method="Full-SOMP",
            estimate_frequency=full_frequency,
            truth_frequency=truth_frequency,
            estimate_cir=full_cir,
            truth_cir=truth_cir,
            estimated_supports=[full_result.support],
            true_support=true_support,
            iterations=float(full_result.iterations),
            condition=float(full_result.condition),
            stop_reason=full_result.stop_reason,
            measurement_residual_energy=float(
                np.vdot(full_result.residual, full_result.residual).real
            ),
            measurement_residual_ratio=full_result.residual_ratio,
            noise_normalized_residual=float(
                np.vdot(full_result.residual, full_result.residual).real
                / expected_noise_energy
            ),
        ),
        _method_record(
            method="Oracle-support-LS",
            estimate_frequency=oracle_frequency,
            truth_frequency=truth_frequency,
            estimate_cir=oracle_cir,
            truth_cir=truth_cir,
            estimated_supports=[true_support],
            true_support=true_support,
            iterations=float(true_support.size),
            condition=float(np.linalg.cond(bundle.matrix_physical[:, true_support])),
            stop_reason="known_grid_support",
        ),
    ]


def run_monte_carlo(
    config: dict[str, Any],
    config_hash: str,
    git: dict[str, Any],
    run_id: str,
    active: np.ndarray,
    bundles: dict[float, DictionaryBundle],
    frames_per_cell: int,
    seeds: list[int],
    log: RunLog,
) -> pd.DataFrame:
    """Run the paired Stage-2 synthetic grid and return one-method/frame rows."""
    ofdm = config["ofdm"]
    dictionary = config["dictionary"]
    synthetic = config["synthetic"]
    nfft = int(ofdm["nfft"])
    temporal_blocks = int(ofdm["temporal_blocks"])
    length = int(dictionary["effective_cir_length"])
    oversampling = int(dictionary["fractional_oversampling"])
    grid_size = length * oversampling
    controls = greedy_controls(config)
    active_response_matrix, _, _ = build_delay_dictionary(
        active,
        nfft,
        delay_grid(length, oversampling),
        pilot_symbols=np.ones(active.size, dtype=complex),
        normalize_columns=False,
    )

    rows: list[dict[str, Any]] = []
    base_frame_count = 0
    for seed in seeds:
        for rho_index, rho_value in enumerate(synthetic["rho_gain"]):
            rho = float(rho_value)
            for frame_index in range(frames_per_cell):
                rng = np.random.default_rng(
                    np.random.SeedSequence([int(seed), int(rho_index), int(frame_index)])
                )
                path_count = int(
                    rng.integers(
                        int(synthetic["path_count_min"]),
                        int(synthetic["path_count_max"]) + 1,
                    )
                )
                support = select_separated_integer_support(
                    rng,
                    length,
                    path_count,
                    oversampling,
                    minimum_separation_samples=4,
                )
                truth_cir = shared_support_channel(
                    rng,
                    grid_size,
                    temporal_blocks,
                    support,
                    rho,
                )
                path_energies = np.sum(
                    np.abs(truth_cir[support, :]) ** 2, axis=1
                )
                path_power_fractions = path_energies / np.sum(path_energies)
                path_dynamic_range_db = float(
                    10.0
                    * np.log10(
                        np.max(path_energies)
                        / max(np.min(path_energies), np.finfo(float).tiny)
                    )
                )
                clean_active = active_response_matrix @ truth_cir
                standard_noise_active = complex_normal(
                    rng, (active.size, temporal_blocks)
                )
                active_clean_power = float(np.mean(np.abs(clean_active) ** 2))
                active_standard_noise_power = float(
                    np.mean(np.abs(standard_noise_active) ** 2)
                )
                frame_key = f"seed{seed}_rho{rho:.2f}_frame{frame_index:03d}"
                base_frame_count += 1

                for snr_value in synthetic["snr_db"]:
                    snr_db = float(snr_value)
                    _, noise_scale = add_scaled_noise(
                        clean_active, standard_noise_active, snr_db
                    )
                    noise_variance = (
                        noise_scale**2 * active_standard_noise_power
                    )
                    for ratio in [float(item) for item in ofdm["pilot_ratios"]]:
                        bundle = bundles[ratio]
                        clean = bundle.matrix_physical @ truth_cir
                        standard_noise = standard_noise_active[
                            bundle.active_positions, :
                        ]
                        observation = clean + noise_scale * standard_noise
                        clean_power = float(np.mean(np.abs(clean) ** 2))
                        realized_noise_power = float(
                            np.mean(np.abs(noise_scale * standard_noise) ** 2)
                        )
                        realized_pilot_snr_db = float(
                            10.0 * np.log10(clean_power / realized_noise_power)
                        )
                        method_rows = estimate_frame(
                            observation,
                            truth_cir,
                            support,
                            active,
                            active_response_matrix,
                            bundle,
                            controls,
                            noise_variance,
                            nfft,
                            oversampling,
                        )
                        common = {
                            "schema_version": SCHEMA_VERSION,
                            "run_id": run_id,
                            "config_hash": config_hash,
                            "git_commit": git["commit"],
                            "git_dirty": git["dirty"],
                            "seed": int(seed),
                            "rho_gain": rho,
                            "frame_index": int(frame_index),
                            "frame_key": frame_key,
                            "path_count": path_count,
                            "minimum_path_power_fraction": float(
                                np.min(path_power_fractions)
                            ),
                            "path_dynamic_range_db": path_dynamic_range_db,
                            "true_support": ",".join(str(int(item)) for item in support),
                            "pilot_ratio": ratio,
                            "pilot_count": int(bundle.pilot_bins.size),
                            "snr_db": snr_db,
                            "temporal_blocks": temporal_blocks,
                            "clean_receive_power": clean_power,
                            "snr_reference": "measured_full_active_band",
                            "snr_reference_clean_receive_power": active_clean_power,
                            "snr_reference_standard_noise_power": (
                                active_standard_noise_power
                            ),
                            "noise_scale": noise_scale,
                            "assumed_noise_variance": noise_variance,
                            "realized_pilot_noise_power": realized_noise_power,
                            "realized_pilot_snr_db": realized_pilot_snr_db,
                        }
                        rows.extend([{**common, **item} for item in method_rows])
            log(
                f"[GRID] seed={seed}, rho={rho:.2f}: {frames_per_cell} paired base frames complete"
            )
    log(
        f"[GRID] complete: {base_frame_count} base channels, "
        f"{base_frame_count * len(ofdm['pilot_ratios']) * len(synthetic['snr_db'])} "
        f"condition-frames, {len(rows)} method rows"
    )
    return pd.DataFrame.from_records(rows)


def build_pairing_audit(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Audit the frozen one-quarter condition and active-band SNR scale."""
    group_columns = ["seed", "rho_gain", "frame_index", "frame_key", "snr_db"]
    audit_rows: list[dict[str, Any]] = []
    for keys, frame in raw.groupby(group_columns, sort=True):
        expected_scale = np.sqrt(
            frame["snr_reference_clean_receive_power"].iloc[0]
            / (
                10.0 ** (frame["snr_db"].iloc[0] / 10.0)
                * frame["snr_reference_standard_noise_power"].iloc[0]
            )
        )
        audit_rows.append(
            {
                **dict(zip(group_columns, keys)),
                "pilot_ratio_count": int(frame["pilot_ratio"].nunique()),
                "method_count": int(frame["method"].nunique()),
                "noise_scale_unique_count": int(frame["noise_scale"].nunique()),
                "noise_scale_spread": float(
                    frame["noise_scale"].max() - frame["noise_scale"].min()
                ),
                "noise_scale_formula_abs_error": float(
                    np.max(np.abs(frame["noise_scale"] - expected_scale))
                ),
                "snr_reference_unique_count": int(
                    frame["snr_reference"].nunique()
                ),
                "active_clean_power_unique_count": int(
                    frame["snr_reference_clean_receive_power"].nunique()
                ),
                "active_noise_power_unique_count": int(
                    frame["snr_reference_standard_noise_power"].nunique()
                ),
                "realized_pilot_snr_min_db": float(
                    frame["realized_pilot_snr_db"].min()
                ),
                "realized_pilot_snr_max_db": float(
                    frame["realized_pilot_snr_db"].max()
                ),
            }
        )
    audit = pd.DataFrame.from_records(audit_rows)
    checks = {
        "one_frozen_pilot_ratio_per_base_frame_snr": bool(
            (audit["pilot_ratio_count"] == 1).all()
        ),
        "all_methods_per_base_frame_snr": bool(
            (audit["method_count"] == raw["method"].nunique()).all()
        ),
        "single_noise_scale_per_base_frame_snr": bool(
            (audit["noise_scale_unique_count"] == 1).all()
            and np.allclose(audit["noise_scale_spread"], 0.0, atol=0.0, rtol=0.0)
        ),
        "active_band_scale_matches_snr_formula": bool(
            np.allclose(
                audit["noise_scale_formula_abs_error"], 0.0, atol=1e-15, rtol=0.0
            )
        ),
        "single_active_band_reference_per_base_frame_snr": bool(
            (audit["snr_reference_unique_count"] == 1).all()
            and (audit["active_clean_power_unique_count"] == 1).all()
            and (audit["active_noise_power_unique_count"] == 1).all()
        ),
    }
    summary = {
        "checks": checks,
        "all_pass": all(checks.values()),
        "audit_rows": int(audit.shape[0]),
        "maximum_noise_scale_spread": float(audit["noise_scale_spread"].max()),
        "maximum_scale_formula_abs_error": float(
            audit["noise_scale_formula_abs_error"].max()
        ),
        "realized_pilot_snr_range_db": [
            float(audit["realized_pilot_snr_min_db"].min()),
            float(audit["realized_pilot_snr_max_db"].max()),
        ],
    }
    return audit, summary


def aggregate_results(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    group_seed = ["method", "rho_gain", "pilot_ratio", "snr_db", "seed"]
    seed_rows: list[dict[str, Any]] = []
    for keys, frame in raw.groupby(group_seed, sort=True):
        frequency_linear = frame["frequency_error_energy"].sum() / frame[
            "frequency_truth_energy"
        ].sum()
        finite_cir = frame["cir_error_energy"].notna()
        if finite_cir.any():
            cir_linear = frame.loc[finite_cir, "cir_error_energy"].sum() / frame.loc[
                finite_cir, "cir_truth_energy"
            ].sum()
        else:
            cir_linear = np.nan
        seed_rows.append(
            {
                **dict(zip(group_seed, keys)),
                "frames": int(frame.shape[0]),
                "frequency_global_nmse_linear": frequency_linear,
                "frequency_global_nmse_db": linear_to_db(frequency_linear),
                "frequency_mean_frame_nmse_db": float(frame["frequency_nmse_db"].mean()),
                "frequency_median_frame_nmse_db": float(frame["frequency_nmse_db"].median()),
                "cir_global_nmse_linear": cir_linear,
                "cir_global_nmse_db": linear_to_db(cir_linear) if np.isfinite(cir_linear) else np.nan,
                "mean_support_recall_exact": float(frame["support_recall_exact"].mean()),
                "mean_support_recall_pm1": float(frame["support_recall_pm1"].mean()),
                "finite_output_fraction": float(frame["finite_output"].mean()),
                "mean_iterations": float(frame["iterations"].mean()),
            }
        )
    seed_aggregate = pd.DataFrame.from_records(seed_rows)

    group_all = ["method", "rho_gain", "pilot_ratio", "snr_db"]
    aggregate_rows: list[dict[str, Any]] = []
    for keys, frame in raw.groupby(group_all, sort=True):
        frequency_linear = frame["frequency_error_energy"].sum() / frame[
            "frequency_truth_energy"
        ].sum()
        finite_cir = frame["cir_error_energy"].notna()
        cir_linear = (
            frame.loc[finite_cir, "cir_error_energy"].sum()
            / frame.loc[finite_cir, "cir_truth_energy"].sum()
            if finite_cir.any()
            else np.nan
        )
        matching_seed = seed_aggregate
        for column, value in zip(group_all, keys):
            matching_seed = matching_seed[matching_seed[column] == value]
        seed_db = matching_seed["frequency_global_nmse_db"]
        aggregate_rows.append(
            {
                **dict(zip(group_all, keys)),
                "frames": int(frame.shape[0]),
                "seeds": int(matching_seed["seed"].nunique()),
                "frequency_global_nmse_linear": frequency_linear,
                "frequency_global_nmse_db": linear_to_db(frequency_linear),
                "mean_seed_global_nmse_db": float(seed_db.mean()),
                "seed_global_nmse_db_se": float(seed_db.std(ddof=1) / np.sqrt(seed_db.size))
                if seed_db.size > 1
                else 0.0,
                "frequency_mean_frame_nmse_db": float(frame["frequency_nmse_db"].mean()),
                "frequency_median_frame_nmse_db": float(frame["frequency_nmse_db"].median()),
                "cir_global_nmse_linear": cir_linear,
                "cir_global_nmse_db": linear_to_db(cir_linear) if np.isfinite(cir_linear) else np.nan,
                "mean_support_recall_exact": float(frame["support_recall_exact"].mean()),
                "mean_support_recall_pm1": float(frame["support_recall_pm1"].mean()),
                "finite_output_fraction": float(frame["finite_output"].mean()),
                "mean_iterations": float(frame["iterations"].mean()),
            }
        )
    return seed_aggregate, pd.DataFrame.from_records(aggregate_rows)


def evaluate_baseline_health(
    raw: pd.DataFrame,
    config: dict[str, Any],
    *,
    allow_insufficient_skip: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Evaluate the v6 Stage-3 core without hiding full-grid boundaries."""
    settings = config["baseline_health"]
    disaster_threshold = float(settings["disaster_threshold_db"])
    maximum_disaster_rate = float(settings["max_disaster_rate"])
    maximum_p90_oracle_gap = float(settings["max_p90_oracle_gap_db"])
    minimum_support_recall_pm1 = float(
        settings["min_mean_support_recall_pm1"]
    )
    minimum_frames = int(settings["minimum_frames_per_health_stratum"])
    core = settings["stage3_admissibility_core"]
    core_pilot_ratio = float(core["pilot_ratio"])
    core_minimum_snr = float(core["minimum_snr_db"])
    core_maximum_path_count = int(core["maximum_path_count"])
    if core["rho_scope"] != "all_configured":
        raise ValueError(
            "v6 baseline health requires rho_scope='all_configured'"
        )
    keys = [
        "seed",
        "rho_gain",
        "frame_index",
        "pilot_ratio",
        "snr_db",
        "path_count",
    ]
    full = raw[raw["method"] == "Full-SOMP"].copy()
    oracle = raw[raw["method"] == "Oracle-support-LS"].copy()
    full_key_set = {
        tuple(item) for item in full[keys].itertuples(index=False, name=None)
    }
    oracle_key_set = {
        tuple(item) for item in oracle[keys].itertuples(index=False, name=None)
    }
    if full_key_set != oracle_key_set:
        raise ValueError(
            "Full-SOMP and Oracle-support-LS pairing keys differ: "
            f"full_only={len(full_key_set - oracle_key_set)}, "
            f"oracle_only={len(oracle_key_set - full_key_set)}"
        )
    paired = full.merge(
        oracle,
        on=keys,
        suffixes=("_full", "_oracle"),
        validate="one_to_one",
    )
    paired["frequency_oracle_gap_db"] = (
        paired["frequency_nmse_db_full"]
        - paired["frequency_nmse_db_oracle"]
    )
    paired["cir_oracle_gap_db"] = (
        paired["cir_nmse_db_full"] - paired["cir_nmse_db_oracle"]
    )

    def classify_stratum(
        values: dict[str, Any],
        *,
        path_resolved: bool,
    ) -> tuple[bool, bool, str]:
        condition_band = bool(
            np.isclose(float(values["pilot_ratio"]), core_pilot_ratio)
            and float(values["snr_db"]) >= core_minimum_snr
        )
        admissible = bool(
            path_resolved
            and condition_band
            and int(values["path_count"]) <= core_maximum_path_count
        )
        if admissible:
            role = "HARD_STAGE3_ADMISSIBILITY_CORE"
        elif path_resolved:
            role = "BOUNDARY_REPORT_ONLY"
        else:
            role = "MIXED_K_AGGREGATE_REPORT_ONLY"
        return condition_band, admissible, role

    def summarize(grouping: list[str]) -> pd.DataFrame:
        records: list[dict[str, Any]] = []
        for group_keys, frame in paired.groupby(grouping, sort=True):
            if not isinstance(group_keys, tuple):
                group_keys = (group_keys,)
            group_values = dict(zip(grouping, group_keys))
            frames = int(frame.shape[0])
            frequency_full_global = (
                frame["frequency_error_energy_full"].sum()
                / frame["frequency_truth_energy_full"].sum()
            )
            frequency_oracle_global = (
                frame["frequency_error_energy_oracle"].sum()
                / frame["frequency_truth_energy_oracle"].sum()
            )
            cir_full_global = (
                frame["cir_error_energy_full"].sum()
                / frame["cir_truth_energy_full"].sum()
            )
            cir_oracle_global = (
                frame["cir_error_energy_oracle"].sum()
                / frame["cir_truth_energy_oracle"].sum()
            )
            frequency_disaster_rate = float(
                (frame["frequency_nmse_db_full"] > disaster_threshold).mean()
            )
            cir_disaster_rate = float(
                (frame["cir_nmse_db_full"] > disaster_threshold).mean()
            )
            frequency_median_gap = float(
                frame["frequency_oracle_gap_db"].median()
            )
            frequency_p90_gap = float(
                frame["frequency_oracle_gap_db"].quantile(0.90)
            )
            cir_median_gap = float(frame["cir_oracle_gap_db"].median())
            cir_p90_gap = float(
                frame["cir_oracle_gap_db"].quantile(0.90)
            )
            mean_support_recall_pm1 = float(
                frame["support_recall_pm1_full"].mean()
            )
            evaluated = frames >= minimum_frames
            comparison_tolerance = 64.0 * np.finfo(float).eps
            frequency_disaster_pass = (
                frequency_disaster_rate
                <= maximum_disaster_rate + comparison_tolerance
            )
            frequency_gap_pass = (
                frequency_p90_gap
                <= maximum_p90_oracle_gap + comparison_tolerance
            )
            support_recall_pass = (
                mean_support_recall_pm1
                >= minimum_support_recall_pm1 - comparison_tolerance
            )
            criteria_pass = bool(
                frequency_disaster_pass
                and frequency_gap_pass
                and support_recall_pass
            )
            condition_band, admissible, reporting_role = classify_stratum(
                group_values,
                path_resolved="path_count" in grouping,
            )
            records.append(
                {
                    **group_values,
                    "frames": frames,
                    "frequency_global_nmse_db": linear_to_db(
                        frequency_full_global
                    ),
                    "frequency_median_frame_nmse_db": float(
                        frame["frequency_nmse_db_full"].median()
                    ),
                    "frequency_disaster_rate": frequency_disaster_rate,
                    "frequency_median_oracle_gap_db": frequency_median_gap,
                    "frequency_p90_oracle_gap_db": frequency_p90_gap,
                    "frequency_oracle_global_nmse_db": linear_to_db(
                        frequency_oracle_global
                    ),
                    "cir_global_nmse_db": linear_to_db(cir_full_global),
                    "cir_median_frame_nmse_db": float(
                        frame["cir_nmse_db_full"].median()
                    ),
                    "cir_disaster_rate": cir_disaster_rate,
                    "cir_median_oracle_gap_db": cir_median_gap,
                    "cir_p90_oracle_gap_db": cir_p90_gap,
                    "cir_oracle_global_nmse_db": linear_to_db(
                        cir_oracle_global
                    ),
                    "mean_support_recall_exact": float(
                        frame["support_recall_exact_full"].mean()
                    ),
                    "mean_support_recall_pm1": mean_support_recall_pm1,
                    "mean_iterations": float(
                        frame["iterations_full"].mean()
                    ),
                    "kmax_stop_fraction": float(
                        (frame["stop_reason_full"] == "kmax").mean()
                    ),
                    "noise_floor_stop_fraction": float(
                        (frame["stop_reason_full"] == "noise_floor").mean()
                    ),
                    "median_noise_normalized_residual": float(
                        frame["noise_normalized_residual_full"].median()
                    ),
                    "median_minimum_path_power_fraction": float(
                        frame["minimum_path_power_fraction_full"].median()
                    ),
                    "median_path_dynamic_range_db": float(
                        frame["path_dynamic_range_db_full"].median()
                    ),
                    "health_evaluated": bool(evaluated),
                    "stage3_core_condition_band": condition_band,
                    "admissible_stage3_core": admissible,
                    "reporting_role": reporting_role,
                    "frequency_disaster_pass": bool(
                        frequency_disaster_pass
                    ),
                    "frequency_oracle_gap_pass": bool(frequency_gap_pass),
                    "support_recall_pm1_pass": bool(support_recall_pass),
                    "criteria_pass": criteria_pass,
                    "health_result": (
                        "PASS"
                        if evaluated and criteria_pass
                        else "FAIL" if evaluated else "SKIP_INSUFFICIENT"
                    ),
                    "health_pass": (
                        bool(criteria_pass) if evaluated else np.nan
                    ),
                    "hard_gate_pass": (
                        bool(criteria_pass)
                        if evaluated and admissible
                        else np.nan
                    ),
                }
            )
        return pd.DataFrame.from_records(records)

    cell = summarize(["rho_gain", "pilot_ratio", "snr_db"])
    by_path = summarize(
        ["rho_gain", "pilot_ratio", "snr_db", "path_count"]
    )
    evaluated_cell = cell[cell["health_evaluated"]]
    evaluated_path = by_path[by_path["health_evaluated"]]
    admissible_path = by_path[by_path["admissible_stage3_core"]]
    evaluated_admissible_path = admissible_path[
        admissible_path["health_evaluated"]
    ]
    boundary_path = by_path[~by_path["admissible_stage3_core"]]
    evaluated_boundary_path = boundary_path[
        boundary_path["health_evaluated"]
    ]
    full_stop_counts = {
        str(key): int(value)
        for key, value in full["stop_reason"].value_counts().items()
    }
    unique_channels = full.drop_duplicates(
        ["seed", "rho_gain", "frame_index"]
    )
    path_fraction_quantiles = unique_channels[
        "minimum_path_power_fraction"
    ].quantile([0.0, 0.1, 0.5, 0.9, 1.0])

    configured_rhos = tuple(float(item) for item in config["synthetic"]["rho_gain"])
    configured_pilots = tuple(
        float(item) for item in config["ofdm"]["pilot_ratios"]
    )
    configured_snrs = tuple(
        float(item) for item in config["synthetic"]["snr_db"]
    )
    configured_paths = tuple(
        range(
            int(config["synthetic"]["path_count_min"]),
            int(config["synthetic"]["path_count_max"]) + 1,
        )
    )
    expected_core_key_set = {
        (rho, pilot, snr, path_count)
        for rho in configured_rhos
        for pilot in configured_pilots
        for snr in configured_snrs
        for path_count in configured_paths
        if np.isclose(pilot, core_pilot_ratio)
        and snr >= core_minimum_snr
        and path_count <= core_maximum_path_count
    }
    expected_core_strata = len(expected_core_key_set)
    expected_path_key_set = {
        (rho, pilot, snr, path_count)
        for rho in configured_rhos
        for pilot in configured_pilots
        for snr in configured_snrs
        for path_count in configured_paths
    }
    configured_path_strata = len(expected_path_key_set)
    expected_boundary_strata = configured_path_strata - expected_core_strata
    path_key_columns = ["rho_gain", "pilot_ratio", "snr_db", "path_count"]
    observed_path_key_set = {
        tuple(item)
        for item in by_path[path_key_columns].itertuples(index=False, name=None)
    }
    observed_core_key_set = {
        tuple(item)
        for item in admissible_path[path_key_columns].itertuples(
            index=False, name=None
        )
    }
    evaluated_core_key_set = {
        tuple(item)
        for item in evaluated_admissible_path[path_key_columns].itertuples(
            index=False, name=None
        )
    }
    evaluated_core_count = int(evaluated_admissible_path.shape[0])
    core_evaluation_complete = bool(
        expected_core_strata > 0
        and evaluated_core_key_set == expected_core_key_set
    )
    no_core_stratum_evaluated = evaluated_admissible_path.empty
    core_criteria_pass = bool(
        core_evaluation_complete
        and evaluated_admissible_path["criteria_pass"].all()
    )
    if no_core_stratum_evaluated and allow_insufficient_skip:
        hard_gate_state = "SKIPPED_INSUFFICIENT_SAMPLE"
        all_pass = True
    elif not core_evaluation_complete:
        hard_gate_state = "FAIL_INCOMPLETE_CORE"
        all_pass = False
    elif core_criteria_pass:
        hard_gate_state = "PASS"
        all_pass = True
    else:
        hard_gate_state = "FAIL"
        all_pass = False
    statistical_evaluation_available = core_evaluation_complete
    boundary_failed = evaluated_boundary_path[
        ~evaluated_boundary_path["criteria_pass"]
    ]
    summary = {
        "all_pass": all_pass,
        "statistical_evaluation_available": statistical_evaluation_available,
        "hard_gate_state": hard_gate_state,
        "checks": {
            "stage3_core_evaluation_complete": core_evaluation_complete,
            "all_stage3_core_k_strata_meet_health": core_criteria_pass,
            "boundary_strata_are_report_only": True,
        },
        "primary_metric": settings["primary_metric"],
        "disaster_threshold_db": disaster_threshold,
        "maximum_disaster_rate": maximum_disaster_rate,
        "maximum_p90_oracle_gap_db": maximum_p90_oracle_gap,
        "minimum_mean_support_recall_pm1": minimum_support_recall_pm1,
        "minimum_frames_per_health_stratum": minimum_frames,
        "stage3_admissibility_core": {
            "pilot_ratio": core_pilot_ratio,
            "minimum_snr_db": core_minimum_snr,
            "maximum_path_count": core_maximum_path_count,
            "rho_scope": core["rho_scope"],
        },
        "evaluated_cells": int(evaluated_cell.shape[0]),
        "failed_cells": int(
            evaluated_cell.shape[0] - evaluated_cell["health_pass"].sum()
        ),
        "evaluated_path_strata": int(evaluated_path.shape[0]),
        "failed_path_strata": int(
            evaluated_path.shape[0] - evaluated_path["health_pass"].sum()
        ),
        "configured_path_strata": configured_path_strata,
        "expected_admissible_path_strata": int(expected_core_strata),
        "observed_admissible_path_strata": int(admissible_path.shape[0]),
        "evaluated_admissible_path_strata": evaluated_core_count,
        "missing_observed_admissible_path_strata": [
            {
                "rho_gain": float(item[0]),
                "pilot_ratio": float(item[1]),
                "snr_db": float(item[2]),
                "path_count": int(item[3]),
            }
            for item in sorted(expected_core_key_set - observed_core_key_set)
        ],
        "missing_evaluated_admissible_path_strata": [
            {
                "rho_gain": float(item[0]),
                "pilot_ratio": float(item[1]),
                "snr_db": float(item[2]),
                "path_count": int(item[3]),
            }
            for item in sorted(expected_core_key_set - evaluated_core_key_set)
        ],
        "failed_admissible_path_strata": int(
            evaluated_admissible_path.shape[0]
            - evaluated_admissible_path["criteria_pass"].sum()
        ),
        "expected_boundary_path_strata": int(expected_boundary_strata),
        "observed_boundary_path_strata": int(boundary_path.shape[0]),
        "observed_configured_path_strata": int(
            len(observed_path_key_set)
        ),
        "missing_configured_path_strata_report_only": int(
            len(expected_path_key_set - observed_path_key_set)
        ),
        "unexpected_path_strata": int(
            len(observed_path_key_set - expected_path_key_set)
        ),
        "evaluated_boundary_path_strata": int(
            evaluated_boundary_path.shape[0]
        ),
        "failed_boundary_path_strata_report_only": int(
            boundary_failed.shape[0]
        ),
        "full_somp_stop_reason_counts": full_stop_counts,
        "full_somp_kmax_stop_fraction": float(
            (full["stop_reason"] == "kmax").mean()
        ),
        "minimum_path_power_fraction_quantiles": {
            str(index): float(value)
            for index, value in path_fraction_quantiles.items()
        },
        "interpretation": (
            "Only path-count-resolved strata in the frozen Stage-3 admissibility "
            "core enter the hard gate. Every other generated SNR/K/pilot stratum "
            "is retained as an explicit applicability boundary and may fail its "
            "diagnostic criteria without changing the gate. Active-band CFR is "
            "the blocking metric; CIR and median oracle gap remain diagnostics."
        ),
    }
    return cell, by_path, summary


def _bootstrap_rng(label: str) -> np.random.Generator:
    label_word = int.from_bytes(
        hashlib.sha256(label.encode("utf-8")).digest()[:4], "little"
    )
    return np.random.default_rng(np.random.SeedSequence([BOOTSTRAP_SEED, label_word]))


def _circular_block_indices(
    length: int,
    block_length: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if length <= 0:
        raise ValueError("bootstrap sequence must be non-empty")
    width = min(int(block_length), int(length))
    block_count = int(np.ceil(length / width))
    starts = rng.integers(0, length, size=block_count)
    offsets = np.arange(width)
    return ((starts[:, None] + offsets[None, :]) % length).ravel()[:length]


def _circular_block_index_matrix(
    replicates: int,
    length: int,
    block_length: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Vectorized circular moving-block indices, one row per replicate."""
    if length <= 0:
        raise ValueError("bootstrap sequence must be non-empty")
    width = min(int(block_length), int(length))
    block_count = int(np.ceil(length / width))
    starts = rng.integers(0, length, size=(replicates, block_count))
    offsets = np.arange(width)
    return (
        (starts[:, :, None] + offsets[None, None, :]) % length
    ).reshape(replicates, -1)[:, :length]


def _paired_difference_by_seed(
    left: pd.DataFrame,
    right: pd.DataFrame,
    join_columns: list[str],
    label: str,
    value_column: str = "frequency_nmse_db",
) -> dict[str, Any]:
    paired = left[join_columns + ["seed", value_column]].merge(
        right[join_columns + ["seed", value_column]],
        on=join_columns + ["seed"],
        suffixes=("_left", "_right"),
        validate="one_to_one",
    )
    paired["difference_db"] = paired[f"{value_column}_left"] - paired[
        f"{value_column}_right"
    ]
    seed_difference = paired.groupby("seed")["difference_db"].mean()
    mean = float(seed_difference.mean())
    seeds = np.sort(paired["seed"].unique())
    inner_group_columns = [
        column for column in join_columns if column != "frame_index"
    ]
    sequences: dict[int, list[np.ndarray]] = {}
    for seed in seeds:
        seed_frame = paired[paired["seed"] == seed]
        if inner_group_columns:
            grouped = seed_frame.groupby(inner_group_columns, sort=True)
            sequences[int(seed)] = [
                group.sort_values("frame_index")["difference_db"].to_numpy()
                for _, group in grouped
            ]
        else:
            sequences[int(seed)] = [
                seed_frame.sort_values("frame_index")["difference_db"].to_numpy()
            ]

    rng = _bootstrap_rng(f"paired:{label}")
    bootstrap = np.empty(BOOTSTRAP_REPLICATES, dtype=float)
    for replicate in range(BOOTSTRAP_REPLICATES):
        sampled_seeds = rng.choice(seeds, size=seeds.size, replace=True)
        sampled_seed_means: list[float] = []
        for sampled_seed in sampled_seeds:
            sampled_sequences: list[np.ndarray] = []
            for values in sequences[int(sampled_seed)]:
                indices = _circular_block_indices(
                    values.size, BOOTSTRAP_BLOCK_LENGTH, rng
                )
                sampled_sequences.append(values[indices])
            sampled_seed_means.append(
                float(np.mean(np.concatenate(sampled_sequences)))
            )
        bootstrap[replicate] = float(np.mean(sampled_seed_means))
    lower, upper = np.percentile(bootstrap, [2.5, 97.5])
    return {
        "left_minus_right_mean_db": mean,
        "hierarchical_bootstrap_95_ci_lower_db": float(lower),
        "hierarchical_bootstrap_95_ci_upper_db": float(upper),
        "paired_condition_frames": int(paired.shape[0]),
        "random_effect_units": int(seed_difference.size),
        "random_effect_unit": "seed",
        "bootstrap": {
            "method": "outer seed + inner circular moving-frame-block percentile",
            "seed": BOOTSTRAP_SEED,
            "replicates": BOOTSTRAP_REPLICATES,
            "inner_block_length_frames": BOOTSTRAP_BLOCK_LENGTH,
        },
    }


def hierarchical_condition_bootstrap(raw: pd.DataFrame) -> pd.DataFrame:
    """Bootstrap pooled NMSE and support recall for each plotted condition."""
    group_columns = ["method", "pilot_ratio", "snr_db"]
    rows: list[dict[str, Any]] = []
    for keys, frame in raw.groupby(group_columns, sort=True):
        label = ":".join(str(item) for item in keys)
        rng = _bootstrap_rng(f"condition:{label}")
        seeds = np.sort(frame["seed"].unique())
        rho_values = np.sort(frame["rho_gain"].unique())
        metric_names = (
            "frequency_error_energy",
            "frequency_truth_energy",
            "support_recall_exact",
            "support_recall_pm1",
        )
        metric_arrays: list[np.ndarray] = []
        for metric in metric_names:
            seed_arrays: list[np.ndarray] = []
            for seed in seeds:
                rho_arrays: list[np.ndarray] = []
                for rho in rho_values:
                    cell = frame[
                        (frame["seed"] == seed) & (frame["rho_gain"] == rho)
                    ].sort_values("frame_index")
                    rho_arrays.append(cell[metric].to_numpy())
                seed_arrays.append(np.stack(rho_arrays))
            metric_arrays.append(np.stack(seed_arrays))
        error_array, truth_array, exact_array, pm1_array = metric_arrays
        cell_length = int(error_array.shape[2])
        outer_seeds = rng.integers(
            0, seeds.size, size=(BOOTSTRAP_REPLICATES, seeds.size)
        )
        error_sum = np.zeros(BOOTSTRAP_REPLICATES, dtype=float)
        truth_sum = np.zeros(BOOTSTRAP_REPLICATES, dtype=float)
        exact_sum = np.zeros(BOOTSTRAP_REPLICATES, dtype=float)
        pm1_sum = np.zeros(BOOTSTRAP_REPLICATES, dtype=float)
        for outer_slot in range(seeds.size):
            selected_seed = outer_seeds[:, outer_slot, None]
            for rho_index in range(rho_values.size):
                indices = _circular_block_index_matrix(
                    BOOTSTRAP_REPLICATES,
                    cell_length,
                    BOOTSTRAP_BLOCK_LENGTH,
                    rng,
                )
                error_sum += error_array[selected_seed, rho_index, indices].sum(axis=1)
                truth_sum += truth_array[selected_seed, rho_index, indices].sum(axis=1)
                exact_sum += exact_array[selected_seed, rho_index, indices].sum(axis=1)
                pm1_sum += pm1_array[selected_seed, rho_index, indices].sum(axis=1)
        sample_count = seeds.size * rho_values.size * cell_length
        nmse_samples = 10.0 * np.log10(error_sum / truth_sum)
        exact_samples = exact_sum / sample_count
        pm1_samples = pm1_sum / sample_count

        nmse = linear_to_db(
            frame["frequency_error_energy"].sum()
            / frame["frequency_truth_energy"].sum()
        )
        nmse_ci = np.percentile(nmse_samples, [2.5, 97.5])
        exact_ci = np.percentile(exact_samples, [2.5, 97.5])
        pm1_ci = np.percentile(pm1_samples, [2.5, 97.5])
        rows.append(
            {
                **dict(zip(group_columns, keys)),
                "frequency_global_nmse_db": float(nmse),
                "frequency_global_nmse_ci_lower_db": float(nmse_ci[0]),
                "frequency_global_nmse_ci_upper_db": float(nmse_ci[1]),
                "mean_support_recall_exact": float(
                    frame["support_recall_exact"].mean()
                ),
                "support_recall_exact_ci_lower": float(exact_ci[0]),
                "support_recall_exact_ci_upper": float(exact_ci[1]),
                "mean_support_recall_pm1": float(frame["support_recall_pm1"].mean()),
                "support_recall_pm1_ci_lower": float(pm1_ci[0]),
                "support_recall_pm1_ci_upper": float(pm1_ci[1]),
                "seeds": int(seeds.size),
                "bootstrap_seed": BOOTSTRAP_SEED,
                "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                "inner_block_length_frames": BOOTSTRAP_BLOCK_LENGTH,
            }
        )
    return pd.DataFrame.from_records(rows)


def evaluate_statistical_expectations(
    raw: pd.DataFrame,
    aggregate: pd.DataFrame,
) -> dict[str, Any]:
    full = raw[raw["method"] == "Full-SOMP"]
    block = raw[raw["method"] == "Block-OMP"]
    pilot_ls = raw[raw["method"] == "Pilot-LS-linear"]
    minimum_norm_ls = raw[raw["method"] == "DFT-LS-minnorm"]

    snr_low = full[full["snr_db"] == 0.0]
    snr_high = full[full["snr_db"] == 15.0]
    snr_pairing = _paired_difference_by_seed(
        snr_high,
        snr_low,
        ["rho_gain", "pilot_ratio", "frame_index"],
        "full_somp_15db_minus_0db",
    )

    method_pairing = _paired_difference_by_seed(
        full,
        block,
        ["rho_gain", "pilot_ratio", "snr_db", "frame_index"],
        "full_somp_minus_block_omp",
    )
    omp_vs_ls = _paired_difference_by_seed(
        block,
        pilot_ls,
        ["rho_gain", "pilot_ratio", "snr_db", "frame_index"],
        "block_omp_minus_pilot_ls_linear",
    )
    omp_vs_minimum_norm = _paired_difference_by_seed(
        block,
        minimum_norm_ls,
        ["rho_gain", "pilot_ratio", "snr_db", "frame_index"],
        "block_omp_minus_dft_ls_minnorm",
    )

    full_aggregate = aggregate[aggregate["method"] == "Full-SOMP"]
    monotonic_cells: list[dict[str, Any]] = []
    for (rho, ratio), cell in full_aggregate.groupby(
        ["rho_gain", "pilot_ratio"], sort=True
    ):
        ordered = cell.sort_values("snr_db")
        values = ordered["frequency_global_nmse_db"].to_numpy()
        monotonic_cells.append(
            {
                "rho_gain": float(rho),
                "pilot_ratio": float(ratio),
                "snr_db": ordered["snr_db"].tolist(),
                "global_nmse_db": values.tolist(),
                "strictly_decreasing": bool(np.all(np.diff(values) < 0.0)),
                "endpoint_improvement_db": float(values[-1] - values[0]),
            }
        )

    checks = {
        "all_method_outputs_finite": bool(raw["finite_output"].all()),
        "full_somp_15db_better_than_0db_paired_mean": (
            snr_pairing["left_minus_right_mean_db"] < 0.0
        ),
        "full_somp_not_worse_than_block_omp_paired_mean": (
            method_pairing["left_minus_right_mean_db"] <= 0.0
        ),
        "block_omp_better_than_linear_pilot_ls_paired_mean": (
            omp_vs_ls["left_minus_right_mean_db"] < 0.0
        ),
        "block_omp_better_than_dft_ls_minnorm_paired_mean": (
            omp_vs_minimum_norm["left_minus_right_mean_db"] < 0.0
        ),
    }
    return {
        "checks": {key: bool(value) for key, value in checks.items()},
        "paired_effects": {
            "full_somp_15db_minus_0db": snr_pairing,
            "full_somp_minus_block_omp": method_pairing,
            "block_omp_minus_pilot_ls_linear": omp_vs_ls,
            "block_omp_minus_dft_ls_minnorm": omp_vs_minimum_norm,
        },
        "full_somp_snr_cells": monotonic_cells,
        "diagnostics": {
            "strictly_monotonic_cell_fraction": float(
                np.mean([item["strictly_decreasing"] for item in monotonic_cells])
            )
        },
        "interpretation": (
            "Noisy finite-sample trends are paired statistical expectations, not "
            "mathematical identities. Hard E0 assertions remain the noiseless and "
            "implementation-consistency checks. Confidence intervals use the frozen "
            "outer-seed/inner-circular-frame-block hierarchical bootstrap."
        ),
    }


def run_timing_benchmark(
    config: dict[str, Any],
    bundle: DictionaryBundle,
    warmup_runs: int,
    measured_runs: int,
    log: RunLog,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Measure reference/precomputed/incremental-QR online OMP latency."""
    controls = greedy_controls(config)
    support = np.array([32, 200, 480, 760], dtype=int)
    if int(np.max(support)) >= bundle.matrix_physical.shape[1]:
        raise ValueError("timing fixture support exceeds the frozen delay grid")
    physical = np.zeros(bundle.matrix_physical.shape[1], dtype=np.complex128)
    physical[support] = np.array([1.0, 0.2j, -0.04, 0.008j])
    clean = bundle.matrix_physical @ physical
    noise = complex_normal(np.random.default_rng(101), clean.shape)
    observation, noise_scale = add_scaled_noise(clean, noise, 10.0)
    noise_variance = float(
        noise_scale**2 * np.mean(np.abs(noise) ** 2)
    )
    timing_controls = {**controls, "noise_variance": noise_variance}

    setup_started = time.perf_counter_ns()
    timing_cache = PrecomputedDictionary.from_matrix(bundle.matrix_normalized)
    setup_ms = (time.perf_counter_ns() - setup_started) / 1.0e6

    algorithms: list[tuple[str, Callable[[], Any]]] = [
        (
            "Reference OMP",
            lambda: omp(
                observation, bundle.matrix_normalized, **timing_controls
            ),
        ),
        (
            "Precomputed Gram OMP",
            lambda: omp_precomputed(
                observation, timing_cache, **timing_controls
            ),
        ),
        (
            "Incremental QR OMP",
            lambda: omp_incremental_qr(
                observation, bundle.matrix_normalized, **timing_controls
            ),
        ),
    ]
    reference_result = algorithms[0][1]()
    consistency: dict[str, Any] = {}
    for name, function in algorithms[1:]:
        result = function()
        consistency[name] = {
            "support_equal": bool(
                np.array_equal(reference_result.support, result.support)
            ),
            "coefficient_max_abs_difference": float(
                np.max(np.abs(reference_result.coefficients - result.coefficients))
            ),
            "coefficient_allclose_1e_11": bool(
                np.allclose(
                    reference_result.coefficients,
                    result.coefficients,
                    rtol=1.0e-11,
                    atol=1.0e-11,
                )
            ),
        }

    samples: list[dict[str, Any]] = []
    for algorithm_name, function in algorithms:
        for _ in range(warmup_runs):
            function()
        for measured_index in range(measured_runs):
            started = time.perf_counter_ns()
            result = function()
            elapsed_ms = (time.perf_counter_ns() - started) / 1.0e6
            samples.append(
                {
                    "algorithm": algorithm_name,
                    "measured_index": measured_index,
                    "latency_ms": elapsed_ms,
                    "iterations": result.iterations,
                    "stop_reason": result.stop_reason,
                }
            )
        log(
            f"[TIMING] {algorithm_name}: {warmup_runs} warm-up + "
            f"{measured_runs} measured runs complete"
        )
    sample_frame = pd.DataFrame.from_records(samples)
    summary = (
        sample_frame.groupby("algorithm", sort=False)["latency_ms"]
        .agg(
            median_ms="median",
            p95_ms=lambda values: float(np.percentile(values, 95)),
            minimum_ms="min",
            maximum_ms="max",
            measured_runs="size",
        )
        .reset_index()
    )
    metadata = {
        "warmup_runs": warmup_runs,
        "measured_runs": measured_runs,
        "cpu_threads": int(config["timing"]["cpu_threads"]),
        "noise_variance": noise_variance,
        "noise_residual_multiplier": float(
            controls["noise_residual_multiplier"]
        ),
        "online_measurement_includes": (
            "correlation search, stopping checks, coefficient construction, and "
            "GreedyResult allocation"
        ),
        "precomputed_setup_ms_single_measurement": setup_ms,
        "precomputed_gram_bytes": int(timing_cache.gram.nbytes),
        "precomputed_gram_mib": timing_cache.gram.nbytes / 2**20,
        "consistency": consistency,
        "qiao_boundary": (
            "The exact Gram and incremental-QR variants are engineering analogues. "
            "They are not a reproduction of Qiao's approximate per-path gain update."
        ),
    }
    return sample_frame, summary, metadata


def _plot_seed_summary(seed_aggregate: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        seed_aggregate.groupby(["method", "pilot_ratio", "snr_db", "seed"])
        .agg(
            nmse_db=("frequency_global_nmse_db", "mean"),
            recall_exact=("mean_support_recall_exact", "mean"),
            recall_pm1=("mean_support_recall_pm1", "mean"),
        )
        .reset_index()
    )
    return (
        grouped.groupby(["method", "pilot_ratio", "snr_db"])
        .agg(
            nmse_db=("nmse_db", "mean"),
            nmse_db_se=("nmse_db", lambda values: values.std(ddof=1) / np.sqrt(values.size)),
            recall_exact=("recall_exact", "mean"),
            recall_exact_se=(
                "recall_exact",
                lambda values: values.std(ddof=1) / np.sqrt(values.size),
            ),
            recall_pm1=("recall_pm1", "mean"),
            recall_pm1_se=(
                "recall_pm1",
                lambda values: values.std(ddof=1) / np.sqrt(values.size),
            ),
            seeds=("seed", "nunique"),
        )
        .reset_index()
    )


def render_stage2_figure(
    bootstrap_summary: pd.DataFrame,
    timing_summary: pd.DataFrame,
    output_dir: Path,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Render the quantitative Stage-2 evidence plate in three formats."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7.5,
            "axes.labelsize": 8,
            "axes.titlesize": 8.5,
            "legend.fontsize": 6.8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "savefig.facecolor": "white",
        }
    )
    plot_data = bootstrap_summary.rename(
        columns={
            "frequency_global_nmse_db": "nmse_db",
            "frequency_global_nmse_ci_lower_db": "nmse_ci_lower_db",
            "frequency_global_nmse_ci_upper_db": "nmse_ci_upper_db",
            "mean_support_recall_exact": "recall_exact",
            "support_recall_exact_ci_lower": "recall_exact_ci_lower",
            "support_recall_exact_ci_upper": "recall_exact_ci_upper",
            "mean_support_recall_pm1": "recall_pm1",
            "support_recall_pm1_ci_lower": "recall_pm1_ci_lower",
            "support_recall_pm1_ci_upper": "recall_pm1_ci_upper",
        }
    ).copy()
    colors = {
        "Pilot-LS-linear": "#999999",
        "DFT-LS-minnorm": "#6F4E7C",
        "Block-OMP": "#D55E00",
        "Full-SOMP": "#0072B2",
        "Oracle-support-LS": "#009E73",
    }
    markers = {
        "Pilot-LS-linear": "s",
        "DFT-LS-minnorm": "v",
        "Block-OMP": "^",
        "Full-SOMP": "o",
        "Oracle-support-LS": "D",
    }

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(183.0 / 25.4, 145.0 / 25.4),
        constrained_layout=True,
    )
    layout_engine = fig.get_layout_engine()
    if layout_engine is not None:
        layout_engine.set(w_pad=0.10, h_pad=0.08, wspace=0.08, hspace=0.08)
    axis_a, axis_b, axis_c, axis_d = axes.ravel()

    full = plot_data[plot_data["method"] == "Full-SOMP"]
    line = full[full["pilot_ratio"] == 0.25].sort_values("snr_db")
    axis_a.errorbar(
        line["snr_db"],
        line["nmse_db"],
        yerr=np.vstack(
            [
                np.maximum(line["nmse_db"] - line["nmse_ci_lower_db"], 0.0),
                np.maximum(line["nmse_ci_upper_db"] - line["nmse_db"], 0.0),
            ]
        ),
        label="Pilot 1/4",
        color="#0072B2",
        marker="o",
        linewidth=1.2,
        markersize=3.8,
        capsize=2,
    )
    axis_a.set_title("Full-SOMP at pilot 1/4")
    axis_a.set_xlabel("SNR (dB)")
    axis_a.set_ylabel("Active-band NMSE (dB)")
    axis_a.legend(frameon=False)
    axis_a.grid(alpha=0.2, linewidth=0.5)

    for method in (
        "Pilot-LS-linear",
        "DFT-LS-minnorm",
        "Block-OMP",
        "Full-SOMP",
        "Oracle-support-LS",
    ):
        line = plot_data[
            (plot_data["method"] == method) & (plot_data["pilot_ratio"] == 0.25)
        ].sort_values("snr_db")
        axis_b.plot(
            line["snr_db"],
            line["nmse_db"],
            label=method,
            color=colors[method],
            marker=markers[method],
            linewidth=1.1,
            markersize=3.5,
        )
    axis_b.set_title("Baseline comparison at pilot 1/4")
    axis_b.set_xlabel("SNR (dB)")
    axis_b.set_ylabel("Active-band NMSE (dB)")
    axis_b.legend(frameon=False, ncol=2)
    axis_b.grid(alpha=0.2, linewidth=0.5)

    line = full[full["pilot_ratio"] == 0.25].sort_values("snr_db")
    axis_c.errorbar(
        line["snr_db"],
        line["recall_exact"],
        yerr=np.vstack(
            [
                np.maximum(
                    line["recall_exact"] - line["recall_exact_ci_lower"], 0.0
                ),
                np.maximum(
                    line["recall_exact_ci_upper"] - line["recall_exact"], 0.0
                ),
            ]
        ),
        color="#0072B2",
        marker="o",
        linewidth=1.2,
        markersize=3.8,
        capsize=2,
        label="Exact support",
    )
    axis_c.errorbar(
        line["snr_db"],
        line["recall_pm1"],
        yerr=np.vstack(
            [
                np.maximum(
                    line["recall_pm1"] - line["recall_pm1_ci_lower"], 0.0
                ),
                np.maximum(
                    line["recall_pm1_ci_upper"] - line["recall_pm1"], 0.0
                ),
            ]
        ),
        color="#CC79A7",
        marker="s",
        linewidth=1.0,
        linestyle="--",
        markersize=3.2,
        capsize=2,
        label="+/-1 atom",
    )
    axis_c.set_ylim(-0.02, 1.02)
    axis_c.set_title("Full-SOMP support recall")
    axis_c.set_xlabel("SNR (dB)")
    axis_c.set_ylabel("Recall")
    axis_c.legend(frameon=False, ncol=2)
    axis_c.grid(alpha=0.2, linewidth=0.5)

    timing = timing_summary.copy()
    positions = np.arange(timing.shape[0])
    width = 0.34
    axis_d.barh(
        positions - width / 2,
        timing["median_ms"],
        height=width,
        color="#56B4E9",
        label="Median",
    )
    axis_d.barh(
        positions + width / 2,
        timing["p95_ms"],
        height=width,
        color="#E69F00",
        label="P95",
    )
    axis_d.set_yticks(positions, timing["algorithm"])
    axis_d.invert_yaxis()
    axis_d.set_title("Online OMP latency (single thread)")
    axis_d.set_xlabel("Latency (ms/frame)")
    axis_d.legend(frameon=False)
    axis_d.grid(axis="x", alpha=0.2, linewidth=0.5)

    for label, axis in zip(("a", "b", "c", "d"), axes.ravel()):
        axis.text(
            -0.10,
            1.045,
            label,
            transform=axis.transAxes,
            fontsize=10,
            fontweight="bold",
            va="top",
        )

    base = output_dir / "stage2_e0_results"
    paths = {extension: base.with_suffix(f".{extension}") for extension in ("svg", "pdf", "png")}
    fig.savefig(paths["svg"])
    fig.savefig(paths["pdf"])
    fig.savefig(paths["png"], dpi=600)
    plt.close(fig)

    svg_text = paths["svg"].read_text(encoding="utf-8")
    figure_source = plot_data.copy()
    figure_source["source_role"] = "nmse_and_support_panels"
    timing_source = timing.copy()
    timing_source["source_role"] = "timing_panel"
    figure_source = pd.concat([figure_source, timing_source], ignore_index=True, sort=False)
    exact_rows = plot_data[
        ["recall_exact", "recall_exact_ci_lower", "recall_exact_ci_upper"]
    ].notna().all(axis=1)
    pm1_rows = plot_data[
        ["recall_pm1", "recall_pm1_ci_lower", "recall_pm1_ci_upper"]
    ].notna().all(axis=1)
    central_within_ci = bool(
        exact_rows.any()
        and pm1_rows.any()
        and (plot_data["nmse_db"] >= plot_data["nmse_ci_lower_db"] - 1.0e-12).all()
        and (plot_data["nmse_db"] <= plot_data["nmse_ci_upper_db"] + 1.0e-12).all()
        and (
            plot_data.loc[exact_rows, "recall_exact"]
            >= plot_data.loc[exact_rows, "recall_exact_ci_lower"] - 1.0e-12
        ).all()
        and (
            plot_data.loc[exact_rows, "recall_exact"]
            <= plot_data.loc[exact_rows, "recall_exact_ci_upper"] + 1.0e-12
        ).all()
        and (
            plot_data.loc[pm1_rows, "recall_pm1"]
            >= plot_data.loc[pm1_rows, "recall_pm1_ci_lower"] - 1.0e-12
        ).all()
        and (
            plot_data.loc[pm1_rows, "recall_pm1"]
            <= plot_data.loc[pm1_rows, "recall_pm1_ci_upper"] + 1.0e-12
        ).all()
    )
    metadata = {
        "contract": {
            "core_conclusion": (
                "The Stage-2 baseline chain is numerically consistent, while "
                "Full-SOMP improves with SNR at the frozen one-quarter pilot density."
            ),
            "archetype": "four-panel quantitative evidence plate",
            "backend": "Python/matplotlib only",
            "primary_metric": "active-band frequency-response NMSE",
            "uncertainty": (
                "95% percentile intervals from an outer-seed/inner-circular-"
                "frame-block hierarchical bootstrap"
            ),
            "source_data": "stage2_figure_source.csv",
        },
        "exports": {
            extension: {
                "file": path.name,
                "size_bytes": path.stat().st_size,
                "sha256": file_hash(path),
            }
            for extension, path in paths.items()
        },
        "qa": {
            "all_exports_nonempty": all(path.stat().st_size > 0 for path in paths.values()),
            "svg_contains_editable_text": "<text" in svg_text,
            "svg_text_tag_count": svg_text.count("<text"),
            "pdf_magic_valid": paths["pdf"].read_bytes()[:4] == b"%PDF",
            "png_dpi": 600,
            "no_rainbow_colormap": True,
            "central_estimates_within_bootstrap_ci_tolerance": central_within_ci,
        },
    }
    return metadata, figure_source


def environment_manifest() -> dict[str, Any]:
    package_versions = {
        name: __import__(name).__version__
        for name in ("numpy", "pandas", "matplotlib", "yaml", "psutil")
    }
    return {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "physical_cpu_count": psutil.cpu_count(logical=False),
        "logical_cpu_count": psutil.cpu_count(logical=True),
        "ram_bytes": int(psutil.virtual_memory().total),
        "packages": package_versions,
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
        "plot_backend": {
            "backend": mpl.get_backend(),
            "svg_fonttype": "none",
            "pdf_fonttype": 42,
        },
    }


def artifact_inventory(output_dir: Path, names: list[str]) -> dict[str, Any]:
    inventory: dict[str, Any] = {}
    for name in names:
        path = output_dir / name
        inventory[name] = {
            "exists": path.is_file(),
            "size_bytes": path.stat().st_size if path.is_file() else None,
            "sha256": file_hash(path) if path.is_file() else None,
        }
    return inventory


def write_stage2_report(
    destination: Path,
    summary: dict[str, Any],
    aggregate: pd.DataFrame,
    timing_summary: pd.DataFrame,
    baseline_health: pd.DataFrame,
    baseline_health_by_path: pd.DataFrame,
    pilot_health: pd.DataFrame,
) -> None:
    status = summary["gate"]["status"]
    parameters = summary["frozen_parameters"]
    noiseless = summary["noiseless_gate"]["checks"]
    noiseless_sweep = summary["noiseless_support_sweep"]
    trends = summary["statistical_expectations"]["checks"]
    pairing = summary["pairing_audit"]["checks"]
    health = summary["baseline_health"]
    pilot_health_summary = summary["pilot_dictionary_health"]
    effects = summary["statistical_expectations"]["paired_effects"]
    lines = [
        "# Stage 2 / Gate E0 verification report",
        "",
        f"**Result: {status}**",
        "",
        "`PASS_WITH_BOUNDARY` means every implementation/coherence hard check "
        "passed and every statistically evaluated Stage-3 admissibility-core "
        "K-stratum passed. In smoke mode the core is explicitly marked "
        "`SKIPPED_INSUFFICIENT_SAMPLE`, so this status validates the pipeline, "
        "not statistical Stage-3 admission. The complete frozen grid is generated; "
        "non-core strata are boundary evidence and never enter the hard decision.",
        "",
        "This run implements Stage 2 only. It does not contain reduced-dictionary, "
        "scout, monitor-gate, expansion, or reset logic from Stage 3.",
        "",
        "## Frozen protocol",
        "",
        f"- Protocol: `{parameters['protocol_version']}`",
        f"- Seeds: `{parameters['seed_list']}`",
        f"- OFDM: NFFT `{parameters['nfft']}`, active `{parameters['active_subcarriers']}`, "
        f"QPSK, T `{parameters['temporal_blocks']}`",
        f"- Pilot ratio: `{parameters['pilot_ratios']}`; pattern "
        f"`{parameters['pilot_pattern']}`",
        f"- Dictionary: L `{parameters['effective_cir_length']}`, q "
        f"`{parameters['fractional_oversampling']}`, G `{parameters['grid_size']}`; "
        f"L status `{parameters['effective_cir_length_status']}`",
        f"- SNR: `{parameters['snr_db']}` dB; rho `{parameters['rho_gain']}`; "
        f"K `{parameters['path_count']}`",
        f"- Greedy controls: Kmax `{parameters['kmax']}`; noise floor "
        f"`||R||_F^2 <= {parameters['noise_residual_multiplier']} * Np * T * "
        f"sigma_hat^2`; fixed relative residual `{parameters['residual_stop']}`; "
        f"improvement `{parameters['min_relative_improvement']}` twice; condition "
        f"`{parameters['max_condition_number']}`",
        f"- Monte Carlo: `{parameters['frames_per_cell_per_seed']}` frames/cell/seed; "
        f"`{parameters['base_channel_frames']}` paired base channels",
        "",
        "## Hard noiseless and implementation checks",
        "",
        "| Check | Result |",
        "|---|---|",
    ]
    lines.extend(
        f"| `{name}` | {'PASS' if passed else 'FAIL'} |"
        for name, passed in noiseless.items()
    )
    lines.extend(
        [
            "",
            "### 100-frame controlled noiseless sweep",
            "",
            f"The sweep contains `{noiseless_sweep['controlled_base_frames']}` base "
            f"channels and `{noiseless_sweep['recovery_cases']}` recovery cases.",
            "",
            "| Check | Result |",
            "|---|---|",
        ]
    )
    lines.extend(
        f"| `{name}` | {'PASS' if passed else 'FAIL'} |"
        for name, passed in noiseless_sweep["checks"].items()
    )
    lines.extend(
        [
            "",
            "## Pilot dictionary health",
            "",
            "The blocking coherence metric excludes the local fractional-delay "
            "neighbourhood. Global mutual coherence is still reported because adjacent "
            "0.25-sample atoms are intentionally similar.",
            "",
            "| Pilot | Subset | Rows | Global mu | Global lag (samples) | Far mu | "
            "Far lag (samples) | Result |",
            "|---:|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in pilot_health.to_dict(orient="records"):
        lines.append(
            f"| {row['pilot_ratio']:g} | {row['subset']} | {row['pilot_rows']} | "
            f"{row['global_mutual_coherence']:.4f} | "
            f"{row['global_peak_lag_samples']:.2f} | "
            f"{row['far_mutual_coherence']:.4f} | "
            f"{row['far_peak_lag_samples']:.2f} | "
            f"{'PASS' if row['pass'] else 'FAIL'} |"
        )
    lines.extend(
        [
            "",
            f"Pilot-health status: "
            f"**{'PASS' if pilot_health_summary['all_pass'] else 'FAIL'}**; "
            f"maximum allowed far coherence "
            f"`{pilot_health_summary['maximum_allowed_far_coherence']}`.",
        ]
    )
    lines.extend(
        [
            "",
            "## Paired noisy expectations",
            "",
            "These are finite-sample full-grid diagnostics, not mathematical "
            "identities. In v6 they are report-only because they mix the Stage-3 "
            "core with explicit applicability-boundary strata.",
            "",
            "| Check | Result |",
            "|---|---|",
        ]
    )
    lines.extend(
        f"| `{name}` | {'PASS' if passed else 'FAIL'} |"
        for name, passed in trends.items()
    )
    lines.extend(
        [
            "",
            "Paired effects use a 95% percentile interval from the frozen outer-seed "
            "+ inner circular moving-frame-block hierarchical bootstrap.",
            "",
            "| Effect (left - right) | Mean (dB) | 95% CI (dB) |",
            "|---|---:|---:|",
        ]
    )
    for name, effect in effects.items():
        lines.append(
            f"| `{name}` | {effect['left_minus_right_mean_db']:.3f} | "
            f"[{effect['hierarchical_bootstrap_95_ci_lower_db']:.3f}, "
            f"{effect['hierarchical_bootstrap_95_ci_upper_db']:.3f}] |"
        )
    lines.extend(
        [
            "",
            "## Frozen-condition pairing audit",
            "",
            "The target SNR is defined from the measured full active-band noiseless "
            "response and one full active-band standard-noise realization. The frozen "
            "one-quarter pilot set slices that realization with one auditable scale. "
            "Its realized pilot-only SNR may differ from the target because the subset "
            "has finite-sample signal/noise power variation.",
            "",
            "| Check | Result |",
            "|---|---|",
        ]
    )
    lines.extend(
        f"| `{name}` | {'PASS' if passed else 'FAIL'} |"
        for name, passed in pairing.items()
    )

    lines.extend(
        [
            "",
            "## Absolute Full-SOMP baseline health",
            "",
            "The hard decision is made only on path-count-resolved Stage-3 core "
            "strata. Each such stratum must simultaneously have CFR disaster rate "
            f"(`NMSE > {health['disaster_threshold_db']:.1f} dB`) at most "
            f"`{100 * health['maximum_disaster_rate']:.1f}%`, P90 paired "
            "Full-SOMP-minus-oracle CFR gap at most "
            f"`{health['maximum_p90_oracle_gap_db']:.1f} dB`, and mean fine-grid "
            f"+/-1 support recall at least "
            f"`{health['minimum_mean_support_recall_pm1']:.2f}`.",
            "",
            f"Frozen core: pilot `{health['stage3_admissibility_core']['pilot_ratio']}`, "
            f"SNR >= `{health['stage3_admissibility_core']['minimum_snr_db']:g}` dB, "
            f"K <= `{health['stage3_admissibility_core']['maximum_path_count']}`, "
            "all configured rho values.",
            "",
            f"Configured full-grid K-strata: `{health['configured_path_strata']}`; "
            f"observed: `{health['observed_configured_path_strata']}`.",
            "",
            f"Core hard-gate state: **`{health['hard_gate_state']}`**. Core K-strata "
            f"expected/observed/evaluated: "
            f"`{health['expected_admissible_path_strata']}/"
            f"{health['observed_admissible_path_strata']}/"
            f"{health['evaluated_admissible_path_strata']}`; failed: "
            f"`{health['failed_admissible_path_strata']}`.",
            "",
            f"Boundary K-strata are report-only; expected/observed/evaluated: "
            f"`{health['expected_boundary_path_strata']}/"
            f"{health['observed_boundary_path_strata']}/"
            f"{health['evaluated_boundary_path_strata']}`; diagnostic failures "
            f"`{health['failed_boundary_path_strata_report_only']}`. These failures "
            "remain in the CSV/report and do not veto `PASS_WITH_BOUNDARY`.",
            "",
            "### Stage-3 admissibility-core K-strata (hard)",
            "",
            "| rho | Pilot | SNR | K | Frames | CFR median | CFR disaster | "
            "Gap median | Gap P90 | Recall +/-1 | Result |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    core_path = baseline_health_by_path[
        baseline_health_by_path["admissible_stage3_core"]
    ]
    for row in core_path.itertuples(index=False):
        result = (
            "SKIP_INSUFFICIENT"
            if not row.health_evaluated
            else "PASS" if row.criteria_pass else "FAIL"
        )
        lines.append(
            f"| {row.rho_gain:.2f} | {row.pilot_ratio:g} | {row.snr_db:g} | "
            f"{row.path_count} | {row.frames} | "
            f"{row.frequency_median_frame_nmse_db:.3f} | "
            f"{100 * row.frequency_disaster_rate:.1f}% | "
            f"{row.frequency_median_oracle_gap_db:.3f} | "
            f"{row.frequency_p90_oracle_gap_db:.3f} | "
            f"{row.mean_support_recall_pm1:.3f} | {result} |"
        )
    if core_path.empty:
        lines.append("| - | - | - | - | - | - | - | - | - | - | - |")

    failing_boundary = baseline_health_by_path[
        baseline_health_by_path["health_evaluated"]
        & ~baseline_health_by_path["admissible_stage3_core"]
        & ~baseline_health_by_path["criteria_pass"]
    ]
    lines.extend(
        [
            "",
            "### Boundary diagnostic failures (report-only)",
            "",
            "The complete stratified table is in "
            "`e0_baseline_health_by_path_count.csv`.",
            "",
            "| rho | Pilot | SNR | K | Frames | CFR median | CFR disaster | "
            "Gap median | Gap P90 | Recall +/-1 |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in failing_boundary.itertuples(index=False):
        lines.append(
            f"| {row.rho_gain:.2f} | {row.pilot_ratio:g} | {row.snr_db:g} | "
            f"{row.path_count} | {row.frames} | "
            f"{row.frequency_median_frame_nmse_db:.3f} | "
            f"{100 * row.frequency_disaster_rate:.1f}% | "
            f"{row.frequency_median_oracle_gap_db:.3f} | "
            f"{row.frequency_p90_oracle_gap_db:.3f} | "
            f"{row.mean_support_recall_pm1:.3f} |"
        )
    if failing_boundary.empty:
        lines.append("| - | - | - | - | - | - | - | - | - | - |")

    lines.extend(
        [
            "",
            "### Mixed-K cell aggregates (report-only)",
            "",
            "These rows preserve the original rho x pilot x SNR view, but they mix "
            "core and boundary K values and therefore never enter the v6 hard gate.",
            "",
            "| rho | Pilot | SNR | CFR global | CFR median | CFR disaster | "
            "Gap median | Gap P90 | Recall +/-1 | Diagnostic |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in baseline_health.itertuples(index=False):
        diagnostic = (
            "SKIP_INSUFFICIENT"
            if not row.health_evaluated
            else "PASS" if row.criteria_pass else "FAIL"
        )
        lines.append(
            f"| {row.rho_gain:.2f} | {row.pilot_ratio:g} | {row.snr_db:g} | "
            f"{row.frequency_global_nmse_db:.3f} | "
            f"{row.frequency_median_frame_nmse_db:.3f} | "
            f"{100 * row.frequency_disaster_rate:.1f}% | "
            f"{row.frequency_median_oracle_gap_db:.3f} | "
            f"{row.frequency_p90_oracle_gap_db:.3f} | "
            f"{row.mean_support_recall_pm1:.3f} | {diagnostic} |"
        )

    stop_counts = ", ".join(
        f"`{name}`={count}"
        for name, count in health["full_somp_stop_reason_counts"].items()
    )
    lines.extend(
        [
            "",
            f"Full-SOMP stop reasons: {stop_counts}. The final residual and "
            "noise-normalized residual are stored for every greedy frame.",
        ]
    )

    primary = baseline_health[
        baseline_health["rho_gain"] == 0.95
    ].sort_values(["pilot_ratio", "snr_db"])
    lines.extend(
        [
            "",
            "## Full-SOMP primary summary (rho=0.95)",
            "",
            "| Pilot | SNR | CFR global | CFR median | CFR disaster | CIR global | "
            "CIR median | CIR disaster | Exact recall | +/-1 recall |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in primary.itertuples(index=False):
        lines.append(
            f"| {row.pilot_ratio:g} | {row.snr_db:g} | "
            f"{row.frequency_global_nmse_db:.3f} | "
            f"{row.frequency_median_frame_nmse_db:.3f} | "
            f"{100 * row.frequency_disaster_rate:.1f}% | "
            f"{row.cir_global_nmse_db:.3f} | {row.cir_median_frame_nmse_db:.3f} | "
            f"{100 * row.cir_disaster_rate:.1f}% | "
            f"{row.mean_support_recall_exact:.3f} | "
            f"{row.mean_support_recall_pm1:.3f} |"
        )

    lines.extend(
        [
            "",
            "## Online timing",
            "",
            "The frozen full run uses 100 warm-up and 1000 measured calls, one BLAS "
            "thread. Gram setup and memory are reported separately from online latency.",
            "",
            "| Implementation | Median (ms) | P95 (ms) |",
            "|---|---:|---:|",
        ]
    )
    for row in timing_summary.itertuples(index=False):
        lines.append(f"| {row.algorithm} | {row.median_ms:.4f} | {row.p95_ms:.4f} |")

    lines.extend(
        [
            "",
            "## Literature and baseline boundary",
            "",
            "- The exact Gram and incremental-QR implementations are engineering "
            "analogues inspired by low-complexity OMP. They are not presented as an "
            "official reproduction of Qiao et al.'s approximate delayed-LS update.",
            "- `Pilot-LS-linear` is a cheap active-band comparator: divide by pilots, "
            "then interpolate complex CFR on signed frequency. Under the frozen pilot "
            "spacing it is structurally undersampled, so improvements over it are named "
            "specifically and are not generalized to all LS estimators.",
            "- `DFT-LS-minnorm` is reported alongside linear interpolation as the stronger "
            "of the two current non-sparse comparators. Because Np<L, it remains an "
            "underdetermined minimum-norm solution, not a calibrated ridge/LMMSE baseline.",
            "- The noise residual multiplier is a frozen E0 engineering value, not a "
            "universal theoretical constant; measured-data use requires calibration-only "
            "noise estimation.",
            "- L=204 is the Blue-1 single-file preliminary value and remains provisional "
            "until the Blue 1-10 calibration split is complete. E0 does not claim that "
            "CP=204 was executed.",
            "- Oracle support means known support on this exact grid; it is not a "
            "universal off-grid accuracy bound.",
            "- E0 uses common, integer-grid support with no births. This is retained as "
            "an implementation sanity track; Stage 3 requires a separate off-grid truth "
            "track before scout/monitor claims are admissible.",
            "",
            "## Files",
            "",
            "Raw one-method/frame rows, seed and pooled aggregates, timing samples, "
            "manifest, logs, source data, and SVG/PDF/PNG figures are in this directory.",
        ]
    )
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")


def compose_gate_decision(
    *,
    hard_noiseless_pass: bool,
    paired_trend_expectations_pass: bool,
    frozen_condition_pairing_pass: bool,
    pilot_dictionary_health_pass: bool,
    absolute_baseline_health_pass: bool,
    timing_implementation_consistency_pass: bool,
    figure_qa_pass: bool,
) -> dict[str, Any]:
    """Compose the v6 gate while keeping full-grid trends report-only."""
    blocking_checks = {
        "hard_noiseless_pass": bool(hard_noiseless_pass),
        "frozen_condition_pairing_pass": bool(frozen_condition_pairing_pass),
        "pilot_dictionary_health_pass": bool(pilot_dictionary_health_pass),
        "absolute_baseline_health_pass": bool(absolute_baseline_health_pass),
        "timing_implementation_consistency_pass": bool(
            timing_implementation_consistency_pass
        ),
        "figure_qa_pass": bool(figure_qa_pass),
    }
    report_only_checks = {
        "paired_trend_expectations_pass": bool(
            paired_trend_expectations_pass
        )
    }
    passed = all(blocking_checks.values())
    return {
        "pass": passed,
        "status": "PASS_WITH_BOUNDARY" if passed else "FAIL",
        "blocking_checks": blocking_checks,
        "report_only_checks": report_only_checks,
    }


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run ten paired base channels and reduced timing in a smoke subdirectory.",
    )
    return parser.parse_args()


def run(args: argparse.Namespace) -> int:
    started_clock = time.perf_counter()
    started_utc = utc_now()
    run_id = "e0_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output_root = args.output_dir.resolve()
    if args.smoke and output_root == DEFAULT_OUTPUT.resolve():
        output_root = output_root / "smoke"
    output_dir = output_root / "runs" / run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    log = RunLog()
    log(f"Stage 2 E0 run_id={run_id}, mode={'smoke' if args.smoke else 'full'}")

    try:
        config, config_hash = load_and_validate_config(args.config.resolve())
        git = git_snapshot()
        shutil.copy2(args.config.resolve(), output_dir / "mvp_snapshot.yaml")
        shutil.copy2(Path(__file__).resolve(), output_dir / "run_e0_source_snapshot.py")
        if (WORKSPACE_ROOT / "requirements-lock.txt").is_file():
            shutil.copy2(
                WORKSPACE_ROOT / "requirements-lock.txt",
                output_dir / "requirements-lock.txt",
            )
        write_json(
            output_dir / "e0_config_resolved.json",
            {
                "schema_version": SCHEMA_VERSION,
                "config_sha256": config_hash,
                "mvp": config,
                "stage2_analysis": {
                    "bootstrap_seed": BOOTSTRAP_SEED,
                    "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                    "bootstrap_inner_block_length_frames": BOOTSTRAP_BLOCK_LENGTH,
                    "snr_reference": "measured_full_active_band",
                    "run_isolation": "output_root/runs/run_id",
                },
            },
        )
        runtime_sources = snapshot_runtime_sources(output_dir, args.config.resolve())
        log(f"[CONFIG] frozen protocol validated; SHA256={config_hash}")
        log(f"[GIT] commit={git['commit']}, dirty={git['dirty']}")
        log(
            f"[SOURCE] archived {runtime_sources['file_count']} files; "
            f"SHA256={runtime_sources['archive']['sha256']}"
        )

        active, symbols_all, bundles = build_dictionary_bundles(config, log)
        pilot_health, pilot_health_summary = evaluate_pilot_dictionary_health(
            config, bundles, log
        )
        pilot_health.to_csv(
            output_dir / "e0_pilot_dictionary_health.csv", index=False
        )
        noiseless_gate = run_noiseless_gate(config, active, symbols_all, bundles)
        for name, passed in noiseless_gate["checks"].items():
            log(f"[{'PASS' if passed else 'FAIL'}] {name}")
        noiseless_sweep, noiseless_sweep_summary = run_noiseless_support_sweep(
            config, bundles, log
        )
        noiseless_sweep.to_csv(output_dir / "e0_noiseless_support_sweep.csv", index=False)
        for name, passed in noiseless_sweep_summary["checks"].items():
            log(f"[{'PASS' if passed else 'FAIL'}] {name}")

        if args.smoke:
            seeds = [int(config["seed_list"][0])]
            frames_per_cell = 5
            warmup_runs = 5
            measured_runs = 20
        else:
            seeds = [int(item) for item in config["seed_list"]]
            frames_per_cell = int(config["synthetic"]["frames_per_cell_per_seed"])
            warmup_runs = int(config["timing"]["warmup_runs"])
            measured_runs = int(config["timing"]["measured_runs"])

        raw = run_monte_carlo(
            config,
            config_hash,
            git,
            run_id,
            active,
            bundles,
            frames_per_cell,
            seeds,
            log,
        )
        raw.to_csv(output_dir / "e0_frame_results.csv", index=False)
        pairing_audit, pairing_summary = build_pairing_audit(raw)
        pairing_audit.to_csv(output_dir / "e0_pairing_audit.csv", index=False)
        for name, passed in pairing_summary["checks"].items():
            log(f"[{'PASS' if passed else 'FAIL'}] {name}")
        seed_aggregate, aggregate = aggregate_results(raw)
        seed_aggregate.to_csv(output_dir / "e0_seed_aggregate.csv", index=False)
        aggregate.to_csv(output_dir / "e0_condition_aggregate.csv", index=False)
        baseline_health, baseline_health_by_path, baseline_health_summary = (
            evaluate_baseline_health(
                raw,
                config,
                allow_insufficient_skip=args.smoke,
            )
        )
        baseline_health.to_csv(
            output_dir / "e0_baseline_health.csv", index=False
        )
        baseline_health_by_path.to_csv(
            output_dir / "e0_baseline_health_by_path_count.csv",
            index=False,
        )
        log(
            "[BASELINE-HEALTH] "
            f"core_state={baseline_health_summary['hard_gate_state']}, "
            f"core_evaluated="
            f"{baseline_health_summary['evaluated_admissible_path_strata']}/"
            f"{baseline_health_summary['expected_admissible_path_strata']}, "
            f"core_failed="
            f"{baseline_health_summary['failed_admissible_path_strata']}, "
            f"boundary_evaluated="
            f"{baseline_health_summary['evaluated_boundary_path_strata']}, "
            f"boundary_failed_report_only="
            f"{baseline_health_summary['failed_boundary_path_strata_report_only']}"
        )
        bootstrap_summary = hierarchical_condition_bootstrap(raw)
        bootstrap_summary.to_csv(
            output_dir / "e0_hierarchical_bootstrap_summary.csv", index=False
        )
        log(
            f"[BOOTSTRAP] {BOOTSTRAP_REPLICATES} replicates, outer seed, inner "
            f"circular block length {BOOTSTRAP_BLOCK_LENGTH}, seed {BOOTSTRAP_SEED}"
        )

        expectations = evaluate_statistical_expectations(raw, aggregate)
        for name, passed in expectations["checks"].items():
            log(f"[{'PASS' if passed else 'FAIL'}] {name}")

        timing_samples, timing_summary, timing_metadata = run_timing_benchmark(
            config,
            bundles[0.25],
            warmup_runs,
            measured_runs,
            log,
        )
        timing_samples.to_csv(output_dir / "omp_timing_samples.csv", index=False)
        timing_summary.to_csv(output_dir / "omp_timing_summary.csv", index=False)

        figure, figure_source = render_stage2_figure(
            bootstrap_summary, timing_summary, output_dir
        )
        figure_source.to_csv(output_dir / "stage2_figure_source.csv", index=False)

        hard_pass = all(noiseless_gate["checks"].values()) and bool(
            noiseless_sweep_summary["all_pass"]
        )
        trend_pass = all(expectations["checks"].values())
        pairing_pass = bool(pairing_summary["all_pass"])
        pilot_health_pass = bool(pilot_health_summary["all_pass"])
        baseline_health_pass = bool(baseline_health_summary["all_pass"])
        timing_consistency_pass = all(
            item["support_equal"] and item["coefficient_allclose_1e_11"]
            for item in timing_metadata["consistency"].values()
        )
        figure_qa_pass = all(bool(value) for value in figure["qa"].values())
        gate_decision = compose_gate_decision(
            hard_noiseless_pass=hard_pass,
            paired_trend_expectations_pass=trend_pass,
            frozen_condition_pairing_pass=pairing_pass,
            pilot_dictionary_health_pass=pilot_health_pass,
            absolute_baseline_health_pass=baseline_health_pass,
            timing_implementation_consistency_pass=timing_consistency_pass,
            figure_qa_pass=figure_qa_pass,
        )
        gate_pass = bool(gate_decision["pass"])
        ofdm = config["ofdm"]
        dictionary = config["dictionary"]
        synthetic = config["synthetic"]
        frozen_parameters = {
            "protocol_version": config["protocol_version"],
            "seed_list": seeds,
            "nfft": int(ofdm["nfft"]),
            "active_subcarriers": int(ofdm["active_subcarriers"]),
            "temporal_blocks": int(ofdm["temporal_blocks"]),
            "pilot_pattern": ofdm["pilot_pattern"],
            "pilot_ratios": ofdm["pilot_ratios"],
            "effective_cir_length": int(dictionary["effective_cir_length"]),
            "effective_cir_length_status": dictionary[
                "effective_cir_length_status"
            ],
            "fractional_oversampling": int(dictionary["fractional_oversampling"]),
            "grid_size": int(dictionary["effective_cir_length"])
            * int(dictionary["fractional_oversampling"]),
            "snr_db": synthetic["snr_db"],
            "rho_gain": synthetic["rho_gain"],
            "path_count": [
                int(synthetic["path_count_min"]),
                int(synthetic["path_count_max"]),
            ],
            "birth_probability_configured_but_not_applicable_to_e0": synthetic[
                "birth_probability"
            ],
            "frames_per_cell_per_seed": frames_per_cell,
            "base_channel_frames": len(seeds)
            * len(synthetic["rho_gain"])
            * frames_per_cell,
            "hierarchical_bootstrap_seed": BOOTSTRAP_SEED,
            "hierarchical_bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "hierarchical_bootstrap_inner_block_length_frames": (
                BOOTSTRAP_BLOCK_LENGTH
            ),
            **greedy_controls(config),
        }
        gate_status = str(gate_decision["status"])
        summary = {
            "schema_version": SCHEMA_VERSION,
            "run_id": run_id,
            "mode": "smoke" if args.smoke else "full",
            "started_utc": started_utc,
            "completed_utc": utc_now(),
            "elapsed_seconds": time.perf_counter() - started_clock,
            "gate": {
                "name": "Gate E0 - Stage-2 baseline correctness",
                "status": gate_status,
                "hard_noiseless_pass": hard_pass,
                "paired_trend_expectations_pass": trend_pass,
                "paired_trend_expectations_role": "FULL_GRID_REPORT_ONLY",
                "frozen_condition_pairing_pass": pairing_pass,
                "pilot_dictionary_health_pass": pilot_health_pass,
                "absolute_baseline_health_pass": baseline_health_pass,
                "absolute_baseline_health_status": baseline_health_summary[
                    "hard_gate_state"
                ],
                "absolute_baseline_health_scope": (
                    "STAGE3_ADMISSIBILITY_CORE_K_STRATA_ONLY"
                ),
                "boundary_strata_role": "REPORT_ONLY",
                "blocking_checks": gate_decision["blocking_checks"],
                "report_only_checks": gate_decision["report_only_checks"],
                "timing_implementation_consistency_pass": timing_consistency_pass,
                "figure_qa_pass": figure_qa_pass,
            },
            "config": {
                "path": str(args.config.resolve()),
                "sha256": config_hash,
            },
            "git": git,
            "runtime_source_snapshot": runtime_sources,
            "frozen_parameters": frozen_parameters,
            "noiseless_gate": noiseless_gate,
            "noiseless_support_sweep": noiseless_sweep_summary,
            "pairing_audit": pairing_summary,
            "pilot_dictionary_health": pilot_health_summary,
            "baseline_health": baseline_health_summary,
            "hierarchical_bootstrap": {
                "method": (
                    "outer seed + inner circular moving-frame-block percentile"
                ),
                "seed": BOOTSTRAP_SEED,
                "replicates": BOOTSTRAP_REPLICATES,
                "inner_block_length_frames": BOOTSTRAP_BLOCK_LENGTH,
                "condition_summary_rows": int(bootstrap_summary.shape[0]),
            },
            "statistical_expectations": expectations,
            "timing": timing_metadata,
            "figure": figure,
            "environment": environment_manifest(),
            "data_accounting": {
                "raw_method_rows": int(raw.shape[0]),
                "condition_frames": int(
                    raw[["seed", "rho_gain", "frame_index", "pilot_ratio", "snr_db"]]
                    .drop_duplicates()
                    .shape[0]
                ),
                "methods": sorted(raw["method"].unique().tolist()),
                "pairing": (
                    "Within each base frame, every method shares channel, active-band "
                    "standard noise, the frozen one-quarter pilot sequence, and "
                    "target-SNR scale. The scale is computed once from the complete "
                    "active band before the pilot subset is selected."
                ),
            },
        }
        write_json(output_dir / "e0_summary.json", summary)
        write_json(output_dir / "environment_manifest.json", summary["environment"])
        write_stage2_report(
            output_dir / "stage2_e0_report.md",
            summary,
            aggregate,
            timing_summary,
            baseline_health,
            baseline_health_by_path,
            pilot_health,
        )
        log(f"GATE E0: {gate_status}")
        log.write(output_dir / "run_e0.log")
        if not gate_pass:
            write_json(
                output_dir / "e0_failure.json",
                {
                    "schema_version": SCHEMA_VERSION,
                    "run_id": run_id,
                    "status": "GATE_FAIL",
                    "gate": summary["gate"],
                    "completed_utc": utc_now(),
                    "preservation_note": (
                        "This isolated run and its partial/failed evidence are retained."
                    ),
                },
            )

        artifact_names = [
            "mvp_snapshot.yaml",
            "e0_config_resolved.json",
            "requirements-lock.txt",
            "run_e0_source_snapshot.py",
            "runtime_source_manifest.json",
            "runtime_source_snapshot.zip",
            "e0_frame_results.csv",
            "e0_noiseless_support_sweep.csv",
            "e0_pairing_audit.csv",
            "e0_pilot_dictionary_health.csv",
            "e0_baseline_health.csv",
            "e0_baseline_health_by_path_count.csv",
            "e0_hierarchical_bootstrap_summary.csv",
            "e0_seed_aggregate.csv",
            "e0_condition_aggregate.csv",
            "omp_timing_samples.csv",
            "omp_timing_summary.csv",
            "stage2_figure_source.csv",
            "stage2_e0_results.svg",
            "stage2_e0_results.pdf",
            "stage2_e0_results.png",
            "environment_manifest.json",
            "e0_summary.json",
            "stage2_e0_report.md",
            "run_e0.log",
            "e0_failure.json",
        ]
        write_json(
            output_dir / "artifact_inventory.json",
            artifact_inventory(output_dir, artifact_names),
        )
        pointer = {
            "schema_version": SCHEMA_VERSION,
            "run_id": run_id,
            "status": gate_status,
            "run_directory": str(output_dir),
            "summary": str(output_dir / "e0_summary.json"),
            "report": str(output_dir / "stage2_e0_report.md"),
            "updated_utc": utc_now(),
        }
        write_json_atomic(output_root / "latest_attempt.json", pointer)
        if gate_pass:
            write_json_atomic(output_root / "latest_run.json", pointer)
        return 0 if gate_pass else 1
    except Exception as exc:
        log(f"GATE E0: ERROR - {type(exc).__name__}: {exc}")
        log.write(output_dir / "run_e0.log")
        write_json(
            output_dir / "e0_failure.json",
            {
                "schema_version": SCHEMA_VERSION,
                "run_id": run_id,
                "status": "ERROR",
                "exception_type": type(exc).__name__,
                "message": str(exc),
                "completed_utc": utc_now(),
            },
        )
        write_json_atomic(
            output_root / "latest_attempt.json",
            {
                "schema_version": SCHEMA_VERSION,
                "run_id": run_id,
                "status": "ERROR",
                "run_directory": str(output_dir),
                "failure": str(output_dir / "e0_failure.json"),
                "updated_utc": utc_now(),
            },
        )
        return 1


def main() -> int:
    return run(parse_arguments())


if __name__ == "__main__":
    raise SystemExit(main())
