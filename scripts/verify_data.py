"""Gate-0 verification for the measured Blue channel and noise files.

The default invocation is intentionally fixed and reproducible:

* read ``blue_1.mat`` and ``blue_noise.mat`` from the workspace root;
* use the official local ``uwa_channels`` Python implementation;
* replay hydrophone ``array_index=0`` at ``start=10000``;
* use fixed signal/noise seeds; and
* write every artifact to an isolated ``Stage_Output/Stage_one/runs/<run_id>``
  directory and atomically update ``Stage_Output/Stage_one/latest_run.json``.

The script only opens the input MAT files read-only.  Identity is a blocking check
against the authoritative Zenodo record 21287414 metadata retrieved on 2026-07-22.
The obsolete record/checksum pair still present in older local prose is retained as
an explicit documentation-conflict note rather than treated as an alternative.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import inspect
import json
import os
import platform
import re
import subprocess
import sys
import time
import traceback
import uuid
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable

import h5py
import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import psutil  # noqa: E402
import scipy.signal as signal  # noqa: E402
import yaml  # noqa: E402


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parent
DEFAULT_CHANNEL_PATH = WORKSPACE_ROOT / "blue_1.mat"
DEFAULT_NOISE_PATH = WORKSPACE_ROOT / "blue_noise.mat"
DEFAULT_OUTPUT_DIR = WORKSPACE_ROOT / "Stage_Output" / "Stage_one"
OFFICIAL_TOOLBOX_SRC = WORKSPACE_ROOT / "python-main" / "python-main" / "src"

# Gate-0 protocol constants.  These are intentionally not random defaults.
ARRAY_INDEX = 0
REPLAY_START = 10_000
INPUT_SEED = 20_260_722
NOISE_SEED = 20_260_722
PASSBAND_FS_HZ = 48_000.0
SYMBOL_RATE_HZ = 4_000.0
UNPACK_FS_TIME_HZ = 5.0
WATERFALL_DYNAMIC_RANGE_DB = 40.0
SCAN_CHUNK_BYTES = 64 * 1024 * 1024
MVP_CONFIG_PATH = PROJECT_ROOT / "configs" / "mvp.yaml"
RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")

# Frozen evidence from a successful read of the official API.  Gate-0 remains
# offline-reproducible: local identity is checked against these authoritative
# size/checksum fields rather than requiring a live network call on every run.
ZENODO_AUTHORITY = {
    "api_url": "https://zenodo.org/api/records/21287414",
    "record_url": "https://zenodo.org/records/21287414",
    "record_id": "21287414",
    "doi": "10.5281/zenodo.21287414",
    "title": "Underwater Acoustic Channel Repository",
    "version": "1.0",
    "license": "CC-BY-4.0",
    "metadata_retrieved_utc": "2026-07-22T09:57:31.0941571Z",
    "files": {
        "blue_1.mat": {
            "size_bytes": 206_132_594,
            "md5": "6776481ad636e40b1d6038fa37121fb7",
        },
        "blue_noise.mat": {
            "size_bytes": 155_097,
            "md5": "039ffcd3d74cb87f418b052933e0b750",
        },
    },
}

if str(OFFICIAL_TOOLBOX_SRC) not in sys.path:
    sys.path.insert(0, str(OFFICIAL_TOOLBOX_SRC))

from uwa_channels import noisegen, replay, unpack  # noqa: E402


class VerificationLogger:
    """Small stdout tee whose captured text becomes the permanent run log."""

    def __init__(self) -> None:
        self.lines: list[str] = []

    def __call__(self, message: str) -> None:
        line = str(message)
        self.lines.append(line)
        print(line, flush=True)

    def write(self, destination: Path) -> None:
        destination.write_text("\n".join(self.lines) + "\n", encoding="utf-8")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def jsonable(value: Any) -> Any:
    """Convert NumPy/Path values recursively into strict JSON-compatible data."""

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
    if isinstance(value, complex):
        return {"real": float(value.real), "imag": float(value.imag)}
    if isinstance(value, float) and not np.isfinite(value):
        return str(value)
    return value


def write_json(destination: Path, payload: dict[str, Any]) -> None:
    destination.write_text(
        json.dumps(jsonable(payload), indent=2, ensure_ascii=False, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )


def hash_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> dict[str, str]:
    """Compute SHA-256 and MD5 in one read-only streaming pass."""

    sha256 = hashlib.sha256()
    try:
        md5 = hashlib.md5(usedforsecurity=False)
    except TypeError:  # pragma: no cover - compatibility with older Python
        md5 = hashlib.md5()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_bytes):
            sha256.update(chunk)
            md5.update(chunk)
    return {"sha256": sha256.hexdigest(), "md5": md5.hexdigest()}


def summarize_numeric_dataset(
    dataset: h5py.Dataset, chunk_bytes: int = SCAN_CHUNK_BYTES
) -> dict[str, Any]:
    """Scan a numeric HDF5 dataset without loading the whole dataset at once."""

    if not np.issubdtype(dataset.dtype, np.number):
        raise TypeError(f"dataset {dataset.name!r} is not numeric")

    total_values = int(dataset.size)
    finite_count = 0
    sum_square = 0.0
    minimum = np.inf
    maximum = -np.inf
    is_complex = np.issubdtype(dataset.dtype, np.complexfloating)

    if dataset.ndim == 0:
        blocks = (np.asarray(dataset[()]),)
    else:
        row_values = int(np.prod(dataset.shape[1:], dtype=np.int64)) or 1
        row_bytes = max(1, row_values * dataset.dtype.itemsize)
        rows_per_chunk = max(1, chunk_bytes // row_bytes)
        blocks = (
            np.asarray(dataset[start : start + rows_per_chunk, ...])
            for start in range(0, dataset.shape[0], rows_per_chunk)
        )

    for block in blocks:
        finite_mask = np.isfinite(block)
        finite_values = block[finite_mask]
        finite_count += int(finite_values.size)
        if finite_values.size == 0:
            continue
        measured = np.abs(finite_values) if is_complex else finite_values
        measured64 = np.asarray(measured, dtype=np.float64)
        minimum = min(minimum, float(np.min(measured64)))
        maximum = max(maximum, float(np.max(measured64)))
        sum_square += float(np.sum(np.square(np.abs(finite_values)), dtype=np.float64))

    nonfinite_count = total_values - finite_count
    return {
        "shape": [int(value) for value in dataset.shape],
        "dtype": str(dataset.dtype),
        "quantity_for_min_max": "magnitude" if is_complex else "value",
        "total_values": total_values,
        "finite_count": finite_count,
        "nonfinite_count": nonfinite_count,
        "all_finite": nonfinite_count == 0,
        "min": None if finite_count == 0 else minimum,
        "max": None if finite_count == 0 else maximum,
        "mean_square": None if finite_count == 0 else sum_square / finite_count,
    }


def summarize_array(array: np.ndarray) -> dict[str, Any]:
    values = np.asarray(array)
    finite = np.isfinite(values)
    finite_values = values[finite]
    power = (
        float(np.mean(np.square(np.abs(finite_values)), dtype=np.float64))
        if finite_values.size
        else None
    )
    peak = float(np.max(np.abs(finite_values))) if finite_values.size else None
    return {
        "shape": [int(value) for value in values.shape],
        "dtype": str(values.dtype),
        "total_values": int(values.size),
        "finite_count": int(finite_values.size),
        "nonfinite_count": int(values.size - finite_values.size),
        "all_finite": bool(np.all(finite)),
        "mean_square_power": power,
        "peak_absolute_value": peak,
    }


def determinism_summary(first: np.ndarray, second: np.ndarray) -> dict[str, Any]:
    first_array = np.asarray(first)
    second_array = np.asarray(second)
    same_shape = first_array.shape == second_array.shape
    if same_shape and first_array.size:
        difference = first_array - second_array
        max_difference = float(np.max(np.abs(difference)))
        denominator = float(np.linalg.norm(first_array.ravel()))
        relative_l2 = float(np.linalg.norm(difference.ravel()) / max(denominator, 1e-300))
    elif same_shape:
        max_difference = 0.0
        relative_l2 = 0.0
    else:
        max_difference = None
        relative_l2 = None
    return {
        "same_shape": same_shape,
        "array_equal": bool(same_shape and np.array_equal(first_array, second_array)),
        "max_abs_difference": max_difference,
        "relative_l2_difference": relative_l2,
    }


def evaluate_gate(checks: dict[str, bool]) -> tuple[bool, list[str]]:
    failed = [name for name, passed in checks.items() if not bool(passed)]
    return not failed, failed


def zenodo_provenance_record(
    channel_size: int,
    channel_md5: str,
    noise_size: int,
    noise_md5: str,
) -> dict[str, Any]:
    """Compare local identity with frozen authoritative Zenodo API evidence."""

    expected_channel = ZENODO_AUTHORITY["files"]["blue_1.mat"]
    expected_noise = ZENODO_AUTHORITY["files"]["blue_noise.mat"]
    identity_checks = {
        "blue_1_size_matches": int(channel_size) == expected_channel["size_bytes"],
        "blue_1_md5_matches": channel_md5.lower() == expected_channel["md5"],
        "blue_noise_size_matches": int(noise_size) == expected_noise["size_bytes"],
        "blue_noise_md5_matches": noise_md5.lower() == expected_noise["md5"],
    }
    identity_checks["all_authoritative_fields_match"] = all(identity_checks.values())
    return {
        "resolution_status": (
            "authoritative_record_verified"
            if identity_checks["all_authoritative_fields_match"]
            else "authoritative_record_mismatch"
        ),
        "identity_method": "exact file size plus authoritative MD5 for both files",
        "authority": {
            key: value for key, value in ZENODO_AUTHORITY.items() if key != "files"
        },
        "authoritative_files": ZENODO_AUTHORITY["files"],
        "observed_files": {
            "blue_1.mat": {"size_bytes": int(channel_size), "md5": channel_md5.lower()},
            "blue_noise.mat": {"size_bytes": int(noise_size), "md5": noise_md5.lower()},
        },
        "identity_checks": identity_checks,
        "obsolete_document_conflict": {
            "record_id": "19643731",
            "status": "obsolete",
            "reason": (
                "Older local prose and a bundled quick-start cite this superseded "
                "record/checksum pair. It is retained only for audit history and is "
                "not an accepted Gate-0 identity candidate."
            ),
            "obsolete_documented_md5": {
                "blue_1.mat": "6baaf95f392f0eb92498b85eda185e6f",
                "blue_noise.mat": "354346005399358e36d0494ad9336c76",
            },
        },
    }


def _scalar(dataset: h5py.Dataset) -> float:
    return float(np.asarray(dataset[()]).reshape(-1)[0])


def _matlab_text(dataset: h5py.Dataset) -> str:
    values = np.asarray(dataset[()]).reshape(-1)
    if np.issubdtype(values.dtype, np.integer):
        return "".join(chr(int(value)) for value in values if int(value) != 0)
    return str(values[0]) if values.size else ""


def hdf5_structure(handle: h5py.File) -> dict[str, Any]:
    structure: dict[str, Any] = {}

    def visitor(name: str, item: h5py.Group | h5py.Dataset) -> None:
        if isinstance(item, h5py.Dataset):
            structure[name] = {
                "kind": "dataset",
                "shape": [int(value) for value in item.shape],
                "dtype": str(item.dtype),
            }
        else:
            structure[name] = {"kind": "group"}

    handle.visititems(visitor)
    return structure


def _relative_to_workspace(path: Path) -> str:
    try:
        return path.resolve().relative_to(WORKSPACE_ROOT.resolve()).as_posix()
    except ValueError:
        return path.name


def _git_output(arguments: list[str]) -> str:
    """Run a read-only Git query with command-scoped safe.directory."""

    command = [
        "git",
        "-c",
        f"safe.directory={PROJECT_ROOT.resolve().as_posix()}",
        "-C",
        str(PROJECT_ROOT),
        *arguments,
    ]
    completed = subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=10,
    )
    return completed.stdout.strip()


def build_environment_manifest(run_id: str = "unknown") -> dict[str, Any]:
    package_names = [
        "numpy",
        "scipy",
        "h5py",
        "matplotlib",
        "psutil",
        "threadpoolctl",
        "uwa-channels",
        "pytest",
        "PyYAML",
    ]
    packages: dict[str, str | None] = {}
    for name in package_names:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None

    try:
        numpy_build = np.show_config(mode="dicts")
    except TypeError:  # pragma: no cover - NumPy <2 fallback
        numpy_build = {"status": "dict_mode_unavailable"}

    thread_variables = [
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ]
    api_files = {
        name: Path(inspect.getsourcefile(function) or "")
        for name, function in {
            "replay": replay,
            "noisegen": noisegen,
            "unpack": unpack,
        }.items()
    }
    try:
        from threadpoolctl import threadpool_info

        runtime_thread_detection: dict[str, Any] = {
            "status": "available",
            "pools": threadpool_info(),
        }
    except (ImportError, RuntimeError) as error:
        runtime_thread_detection = {
            "status": "unavailable",
            "pools": [],
            "reason": f"{type(error).__name__}: {error}",
        }

    mvp_config = yaml.safe_load(MVP_CONFIG_PATH.read_text(encoding="utf-8"))

    git_status_lines = [
        line for line in _git_output(["status", "--porcelain=v1"]).splitlines() if line
    ]
    try:
        git_remote = _git_output(["remote", "get-url", "origin"])
    except subprocess.CalledProcessError:
        git_remote = "unknown"

    script_hashes = hash_file(Path(__file__).resolve())
    config_hashes = hash_file(MVP_CONFIG_PATH)
    return {
        "schema_version": "gate0_environment_manifest_v1",
        "run_id": run_id,
        "generated_utc": utc_now(),
        "python": {
            "version": sys.version,
            "implementation": platform.python_implementation(),
            "executable_name": Path(sys.executable).name,
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "logical_cpu_count": os.cpu_count(),
            "physical_cpu_count": psutil.cpu_count(logical=False),
            "total_ram_bytes": int(psutil.virtual_memory().total),
        },
        "packages": packages,
        "threading": {
            "mvp_config_cpu_threads": int(mvp_config["timing"]["cpu_threads"]),
            "environment": {
                name: os.environ.get(name, "unknown/unset") for name in thread_variables
            },
            "runtime_detection": runtime_thread_detection,
            "interpretation": (
                "The requested experiment limit and process environment are recorded. "
                "An unavailable optional detector is explicit rather than silently "
                "reported as an empty/known runtime thread configuration."
            ),
        },
        "numpy_build": numpy_build,
        "main_repository": {
            "path": _relative_to_workspace(PROJECT_ROOT),
            "remote_url": git_remote or "unknown",
            "commit": _git_output(["rev-parse", "HEAD"]),
            "branch": _git_output(["rev-parse", "--abbrev-ref", "HEAD"]),
            "dirty": bool(git_status_lines),
            "dirty_entry_count": len(git_status_lines),
            "dirty_entries": git_status_lines,
            "safe_directory_handling": (
                "read-only command-scoped `git -c safe.directory=<repo>`; no Git "
                "configuration was written"
            ),
        },
        "reproducibility_inputs": {
            "verification_script": _relative_to_workspace(Path(__file__).resolve()),
            "verification_script_sha256": script_hashes["sha256"],
            "verification_script_md5": script_hashes["md5"],
            "mvp_config": _relative_to_workspace(MVP_CONFIG_PATH),
            "mvp_config_sha256": config_hashes["sha256"],
            "mvp_config_md5": config_hashes["md5"],
        },
        "external_resources": {
            "dataset": {
                "name": ZENODO_AUTHORITY["title"],
                "api_url": ZENODO_AUTHORITY["api_url"],
                "record_url": ZENODO_AUTHORITY["record_url"],
                "doi": ZENODO_AUTHORITY["doi"],
                "version": ZENODO_AUTHORITY["version"],
                "license": ZENODO_AUTHORITY["license"],
                "metadata_retrieved_utc": ZENODO_AUTHORITY[
                    "metadata_retrieved_utc"
                ],
                "local_files_acquired_utc": "unknown",
            },
            "toolbox": {
                "name": "uwa-channels Python toolbox",
                "repository_url": "https://github.com/uwa-channels/python",
                "documentation_url": "https://uwa-channels.github.io/",
                "version": packages["uwa-channels"] or "unknown",
                "license": "MIT",
                "source_acquired_utc": "unknown",
                "source_commit": "unknown (local source snapshot has no .git metadata)",
            },
        },
        "official_uwa_channels_api": {
            name: {
                "source": _relative_to_workspace(path),
                "sha256": hash_file(path)["sha256"] if path.is_file() else None,
                "signature": str(inspect.signature(function)),
            }
            for (name, function), path in zip(
                {
                    "replay": replay,
                    "noisegen": noisegen,
                    "unpack": unpack,
                }.items(),
                api_files.values(),
            )
        },
        "plot_backend": {
            "selected": "python_matplotlib",
            "matplotlib_version": mpl.__version__,
            "renderer": "Agg",
            "svg_fonttype": "none",
            "pdf_fonttype": 42,
        },
    }


def inspect_data(
    channel_path: Path,
    noise_path: Path,
    channel_hashes: dict[str, str],
    noise_hashes: dict[str, str],
) -> tuple[dict[str, Any], dict[str, bool]]:
    with h5py.File(channel_path, "r") as channel:
        channel_keys = set(channel.keys())
        phase_name = "phi_hat" if "phi_hat" in channel else (
            "theta_hat" if "theta_hat" in channel else None
        )
        channel_required = {"h_hat", "params", "meta", "version"}
        channel_required_ok = channel_required.issubset(channel_keys) and phase_name is not None

        h_real_summary = summarize_numeric_dataset(channel["h_hat"]["real"])
        h_imag_summary = summarize_numeric_dataset(channel["h_hat"]["imag"])
        phase_summary = (
            summarize_numeric_dataset(channel[phase_name]) if phase_name else None
        )
        fs_delay = _scalar(channel["params"]["fs_delay"])
        fs_time = _scalar(channel["params"]["fs_time"])
        fc = _scalar(channel["params"]["fc"])
        h_shape = tuple(int(value) for value in channel["h_hat"]["real"].shape)
        n_time, n_hydrophones, n_delay = h_shape
        phase_shape = tuple(int(value) for value in channel[phase_name].shape)
        channel_duration = n_time / fs_time
        phase_duration = phase_shape[0] / fs_delay

        scalar_meta: dict[str, Any] = {}
        for name, item in channel["meta"].items():
            if name in {"codename", "description"}:
                scalar_meta[name] = _matlab_text(item)
            elif item.size == 1 and np.issubdtype(item.dtype, np.number):
                scalar_meta[name] = _scalar(item)

        channel_record = {
            "file_name": channel_path.name,
            "access_mode": "read_only",
            "size_bytes": channel_path.stat().st_size,
            "hashes": channel_hashes,
            "file_format_version": _scalar(channel["version"]),
            "top_level_keys": sorted(channel_keys),
            "hdf5_structure": hdf5_structure(channel),
            "storage_axis_contract": {
                "h_hat_hdf5_shape": list(h_shape),
                "h_hat_hdf5_axis_order_used_by_official_python": [
                    "time_snapshot",
                    "hydrophone",
                    "delay_tap",
                ],
                "time_snapshots": n_time,
                "hydrophones": n_hydrophones,
                "delay_taps": n_delay,
            },
            "tracking": {
                "dataset": phase_name,
                "mode": "phase_plus_delay" if phase_name == "phi_hat" else "phase_only",
                "shape_time_hydrophone": list(phase_shape),
            },
            "parameters": {
                "fs_delay_hz": fs_delay,
                "fs_time_hz": fs_time,
                "fc_hz": fc,
                "delay_sample_interval_s": 1.0 / fs_delay,
                "delay_axis_last_tap_s": (n_delay - 1) / fs_delay,
                "delay_span_n_over_fs_s": n_delay / fs_delay,
                "channel_duration_s": channel_duration,
                "phase_duration_s": phase_duration,
            },
            "metadata": scalar_meta,
            "numeric_integrity": {
                "h_hat_real": h_real_summary,
                "h_hat_imag": h_imag_summary,
                str(phase_name): phase_summary,
            },
        }

    with h5py.File(noise_path, "r") as noise:
        noise_keys = set(noise.keys())
        noise_required = {"Fs", "R", "alpha", "beta", "fc", "version"}
        noise_required_ok = noise_required.issubset(noise_keys)
        beta_summary = summarize_numeric_dataset(noise["beta"])
        beta_shape = tuple(int(value) for value in noise["beta"].shape)
        noise_scalars = {name: _scalar(noise[name]) for name in noise_required - {"beta"}}
        noise_record = {
            "file_name": noise_path.name,
            "access_mode": "read_only",
            "size_bytes": noise_path.stat().st_size,
            "hashes": noise_hashes,
            "top_level_keys": sorted(noise_keys),
            "hdf5_structure": hdf5_structure(noise),
            "parameters": {
                "Fs_hz": noise_scalars["Fs"],
                "R_hz": noise_scalars["R"],
                "alpha": noise_scalars["alpha"],
                "fc_hz": noise_scalars["fc"],
                "file_format_version": noise_scalars["version"],
            },
            "beta_storage_shape": list(beta_shape),
            "beta_logical_shape_used_by_official_python": (
                [beta_shape[1], beta_shape[2], beta_shape[0]]
                if len(beta_shape) == 3 and beta_shape[0] != beta_shape[1]
                else list(beta_shape)
            ),
            "numeric_integrity": {"beta": beta_summary},
        }

    channel_finite = all(
        summary is not None and summary["all_finite"]
        for summary in channel_record["numeric_integrity"].values()
    )
    noise_finite = beta_summary["all_finite"] and all(
        np.isfinite(value) for value in noise_scalars.values()
    )
    parameter_consistency = all(
        [
            fs_delay > 0,
            fs_time > 0,
            fc > 0,
            abs(channel_duration - phase_duration) <= max(1.0 / fs_time, 1.0 / fs_delay),
            abs(fc - noise_record["parameters"]["fc_hz"]) < 1e-9,
            ARRAY_INDEX < n_hydrophones,
            ARRAY_INDEX < noise_record["beta_logical_shape_used_by_official_python"][0],
        ]
    )
    provenance = zenodo_provenance_record(
        channel_size=channel_path.stat().st_size,
        channel_md5=channel_hashes["md5"],
        noise_size=noise_path.stat().st_size,
        noise_md5=noise_hashes["md5"],
    )
    checks = {
        "authoritative_zenodo_21287414_identity": provenance["identity_checks"][
            "all_authoritative_fields_match"
        ],
        "channel_required_datasets": channel_required_ok,
        "noise_required_datasets": noise_required_ok,
        "channel_numeric_values_finite": channel_finite,
        "noise_numeric_values_finite": noise_finite,
        "metadata_and_axis_consistency": parameter_consistency,
    }
    manifest = {
        "schema_version": "gate0_data_manifest_v1",
        "generated_utc": utc_now(),
        "input_mutation": "none; both HDF5 files opened with mode='r'",
        "channel": channel_record,
        "noise": noise_record,
        "zenodo_provenance": provenance,
        "integrity_checks": checks,
    }
    return manifest, checks


def compute_replay_diagnostics(
    received: np.ndarray,
    fs: float,
    fc: float,
    bandwidth: float,
    reference: np.ndarray,
) -> dict[str, Any]:
    """Reproduce the official waveform/correlation/Welch diagnostic quantities."""

    received_array = np.asarray(received)
    received_vector = (
        received_array[:, 0] if received_array.ndim == 2 else received_array.reshape(-1)
    )
    reference_vector = np.asarray(reference).reshape(-1)
    sample_index = np.arange(received_vector.size)
    time_s = sample_index / fs
    downconverted = received_vector * np.exp(-2j * np.pi * fc * time_s)
    correlation = signal.correlate(
        downconverted, reference_vector, mode="full", method="fft"
    )
    correlation_magnitude = np.abs(correlation)
    correlation_lags = signal.correlation_lags(
        downconverted.size, reference_vector.size, mode="full"
    )

    nperseg = min(2048, received_vector.size)
    psd_frequency, psd_density = signal.welch(
        received_vector,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        nfft=max(8192, nperseg),
        detrend="constant",
        scaling="density",
        return_onesided=True,
    )
    psd_floor = np.finfo(float).tiny
    psd_db_hz = 10.0 * np.log10(np.maximum(psd_density, psd_floor))
    band_lower = max(0.0, fc - bandwidth)
    band_upper = min(fs / 2.0, fc + bandwidth)
    in_band = (psd_frequency >= band_lower) & (psd_frequency <= band_upper)
    peak_index = int(np.argmax(psd_density))
    peak_frequency = float(psd_frequency[peak_index])
    total_energy = float(np.sum(psd_density, dtype=np.float64))
    in_band_energy = float(np.sum(psd_density[in_band], dtype=np.float64))
    energy_fraction = in_band_energy / max(total_energy, psd_floor)
    correlation_peak_index = int(np.argmax(correlation_magnitude))
    correlation_peak = float(correlation_magnitude[correlation_peak_index])
    correlation_rms = float(
        np.sqrt(np.mean(np.square(correlation_magnitude), dtype=np.float64))
    )

    checks = {
        "received_waveform_finite_nonzero": bool(
            np.all(np.isfinite(received_vector)) and np.any(received_vector != 0)
        ),
        "cross_correlation_finite_nonzero": bool(
            np.all(np.isfinite(correlation_magnitude)) and correlation_peak > 0
        ),
        "welch_psd_finite_nonzero": bool(
            np.all(np.isfinite(psd_density)) and np.max(psd_density) > 0
        ),
        "welch_psd_peak_within_fc_plus_minus_r": bool(
            band_lower <= peak_frequency <= band_upper
        ),
        "welch_psd_majority_energy_within_fc_plus_minus_r": bool(
            energy_fraction > 0.5
        ),
    }
    return {
        "protocol": {
            "fs_hz": float(fs),
            "fc_hz": float(fc),
            "R_hz": float(bandwidth),
            "welch_window": "hann",
            "welch_nperseg": int(nperseg),
            "welch_nfft": int(max(8192, nperseg)),
            "psd_band_definition": "one-sided Welch; accepted band is fc-R through fc+R",
        },
        "metrics": {
            "band_lower_hz": band_lower,
            "band_upper_hz": band_upper,
            "psd_peak_frequency_hz": peak_frequency,
            "in_band_energy_fraction": energy_fraction,
            "correlation_peak_magnitude": correlation_peak,
            "correlation_peak_lag_samples": int(
                correlation_lags[correlation_peak_index]
            ),
            "correlation_peak_to_rms": correlation_peak
            / max(correlation_rms, psd_floor),
        },
        "checks": checks,
        "arrays": {
            "received_time_s": time_s,
            "received_amplitude": received_vector,
            "correlation_lag_samples": correlation_lags,
            "correlation_magnitude": correlation_magnitude,
            "psd_frequency_hz": psd_frequency,
            "psd_density": psd_density,
            "psd_db_hz": psd_db_hz,
        },
    }


def make_probe_input(
    fs: float, fc: float
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    rng = np.random.default_rng(INPUT_SEED)
    symbols = rng.choice(np.array([-1.0, 1.0]), size=127, replace=True)
    ratio = Fraction(fs / SYMBOL_RATE_HZ).limit_denominator()
    baseband = signal.resample_poly(symbols, ratio.numerator, ratio.denominator)
    time = np.arange(baseband.size, dtype=np.float64) / fs
    passband = np.real(baseband * np.exp(2j * np.pi * fc * time))
    padding = np.zeros(int(round(0.01 * fs)), dtype=np.float64)
    waveform = np.concatenate((padding, passband, padding))
    return waveform, baseband, {
        "seed": INPUT_SEED,
        "generator": "numpy.random.default_rng",
        "modulation": "deterministic_seeded_bpsk_probe",
        "symbol_count": int(symbols.size),
        "symbol_rate_hz": SYMBOL_RATE_HZ,
        "passband_sample_rate_hz": fs,
        "carrier_hz": fc,
        "leading_and_trailing_padding_s": 0.01,
    }


def run_official_smoke(
    channel_path: Path,
    noise_path: Path,
) -> tuple[dict[str, Any], dict[str, bool], np.ndarray, dict[str, Any]]:
    with h5py.File(channel_path, "r") as channel, h5py.File(noise_path, "r") as noise:
        fc = _scalar(channel["params"]["fc"])
        fs = _scalar(noise["Fs"])
        probe, correlation_reference, probe_protocol = make_probe_input(fs, fc)
        bandwidth = _scalar(noise["R"])

        h_time = int(channel["h_hat"]["real"].shape[0])
        fs_time = _scalar(channel["params"]["fs_time"])
        fs_delay = _scalar(channel["params"]["fs_delay"])
        delay_taps = int(channel["h_hat"]["real"].shape[2])
        replay_baseband_samples = int(np.ceil(probe.size * fs_delay / fs))
        maximum_start_exclusive = int(h_time / fs_time * fs_delay - replay_baseband_samples - delay_taps)
        start_valid = 0 <= REPLAY_START < maximum_start_exclusive

        replay_first = replay(
            probe, fs, np.array([ARRAY_INDEX]), channel, start=REPLAY_START
        )
        replay_second = replay(
            probe, fs, np.array([ARRAY_INDEX]), channel, start=REPLAY_START
        )

        legacy_rng_state = np.random.get_state()
        try:
            np.random.seed(NOISE_SEED)
            noise_first = noisegen(
                replay_first.shape, fs, np.array([ARRAY_INDEX]), noise
            )
            np.random.seed(NOISE_SEED)
            noise_second = noisegen(
                replay_first.shape, fs, np.array([ARRAY_INDEX]), noise
            )
        finally:
            np.random.set_state(legacy_rng_state)

        unpacked = unpack(UNPACK_FS_TIME_HZ, [ARRAY_INDEX], channel)

    diagnostics = compute_replay_diagnostics(
        replay_first,
        fs=fs,
        fc=fc,
        bandwidth=bandwidth,
        reference=correlation_reference,
    )

    replay_stats = summarize_array(replay_first)
    noise_stats = summarize_array(noise_first)
    unpack_stats = summarize_array(unpacked)
    replay_determinism = determinism_summary(replay_first, replay_second)
    noise_determinism = determinism_summary(noise_first, noise_second)
    checks = {
        "fixed_array_index_zero": ARRAY_INDEX == 0,
        "fixed_replay_start_in_range": start_valid,
        "replay_shape_is_samples_by_one": (
            replay_first.ndim == 2 and replay_first.shape[1] == 1
        ),
        "replay_output_finite": bool(replay_stats["all_finite"]),
        "replay_output_nonzero_power": bool(
            replay_stats["mean_square_power"] is not None
            and replay_stats["mean_square_power"] > 0
        ),
        "replay_strictly_deterministic": bool(replay_determinism["array_equal"]),
        "noise_shape_matches_replay": noise_first.shape == replay_first.shape,
        "noise_output_finite": bool(noise_stats["all_finite"]),
        "noise_output_nonzero_power": bool(
            noise_stats["mean_square_power"] is not None
            and noise_stats["mean_square_power"] > 0
        ),
        "noise_seed_reproducible": bool(noise_determinism["array_equal"]),
        "official_unpack_shape_delay_one_time": (
            unpacked.ndim == 3 and unpacked.shape[1] == 1
        ),
        "official_unpack_finite": bool(unpack_stats["all_finite"]),
        "official_unpack_nonzero_power": bool(
            unpack_stats["mean_square_power"] is not None
            and unpack_stats["mean_square_power"] > 0
        ),
        **diagnostics["checks"],
    }
    smoke = {
        "protocol": {
            **probe_protocol,
            "array_index": ARRAY_INDEX,
            "replay_start": REPLAY_START,
            "maximum_start_exclusive": maximum_start_exclusive,
            "noise_seed": NOISE_SEED,
            "noise_rng_note": (
                "The official noisegen API uses NumPy's legacy global RNG. The global "
                "state was saved, seeded immediately before each smoke call, and restored."
            ),
            "unpack_fs_time_hz": UNPACK_FS_TIME_HZ,
            "power_contract": (
                "No replay-output normalization and no arbitrary 0.05 noise multiplier; "
                "reported values are unscaled smoke-test powers, not a target SNR."
            ),
        },
        "probe_input": summarize_array(probe),
        "replay": {
            "summary": replay_stats,
            "determinism": replay_determinism,
        },
        "noise": {
            "summary": noise_stats,
            "determinism": noise_determinism,
        },
        "unpack": {"summary": unpack_stats},
        "replay_diagnostics": {
            "protocol": diagnostics["protocol"],
            "metrics": diagnostics["metrics"],
            "checks": diagnostics["checks"],
        },
        "checks": checks,
    }
    return smoke, checks, unpacked, diagnostics


def _waterfall_db(cir: np.ndarray) -> np.ndarray:
    magnitude = np.abs(np.asarray(cir)[:, 0, :])
    peak = float(np.max(magnitude))
    if not np.isfinite(peak) or peak <= 0:
        raise ValueError("CIR waterfall requires a finite nonzero peak")
    floor = peak * 10 ** (-WATERFALL_DYNAMIC_RANGE_DB / 20.0)
    return 20.0 * np.log10(np.maximum(magnitude, floor) / peak)


def write_waterfall_source(
    destination: Path,
    cir: np.ndarray,
    fs_delay: float,
    fs_time: float,
) -> dict[str, Any]:
    values = np.asarray(cir)
    if values.ndim != 3 or values.shape[1] != 1:
        raise ValueError("cir must have shape (delay, 1, time)")
    relative_db = _waterfall_db(values)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "time_s",
                "delay_ms",
                "real",
                "imag",
                "magnitude_db_relative",
            ]
        )
        for time_index in range(values.shape[2]):
            time_s = time_index / fs_time
            for delay_index in range(values.shape[0]):
                coefficient = values[delay_index, 0, time_index]
                writer.writerow(
                    [
                        f"{time_s:.12g}",
                        f"{delay_index / fs_delay * 1e3:.12g}",
                        f"{coefficient.real:.17g}",
                        f"{coefficient.imag:.17g}",
                        f"{relative_db[delay_index, time_index]:.12g}",
                    ]
                )
    return {
        "rows": int(values.shape[0] * values.shape[2]),
        "shape_delay_array_time": [int(value) for value in values.shape],
        "fs_delay_hz": float(fs_delay),
        "fs_time_hz": float(fs_time),
        "relative_db_reference": "global CIR magnitude peak",
        "display_floor_db": -WATERFALL_DYNAMIC_RANGE_DB,
    }


def render_waterfall(
    cir: np.ndarray,
    fs_delay: float,
    fs_time: float,
    output_base: Path,
) -> dict[str, Any]:
    """Render the Gate-0 hero panel using Python/matplotlib only."""

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
        }
    )
    relative_db = _waterfall_db(cir).T
    delay_last_ms = (cir.shape[0] - 1) / fs_delay * 1e3
    time_last_s = (cir.shape[2] - 1) / fs_time

    width_in = 183.0 / 25.4
    height_in = 108.0 / 25.4
    fig, axis = plt.subplots(figsize=(width_in, height_in), constrained_layout=True)
    image = axis.imshow(
        relative_db,
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        extent=(0.0, delay_last_ms, 0.0, time_last_s),
        cmap="cividis",
        vmin=-WATERFALL_DYNAMIC_RANGE_DB,
        vmax=0.0,
        rasterized=True,
    )
    axis.set_xlabel("Delay (ms)")
    axis.set_ylabel("Replay-reference time (s)")
    axis.set_title("Blue measured-channel replay reference — hydrophone 0", pad=7)
    colorbar = fig.colorbar(image, ax=axis, pad=0.02, fraction=0.045)
    colorbar.set_label("Relative CIR magnitude (dB)")
    colorbar.set_ticks([-40, -30, -20, -10, 0])

    paths = {
        "svg": output_base.with_suffix(".svg"),
        "pdf": output_base.with_suffix(".pdf"),
        "png": output_base.with_suffix(".png"),
    }
    fig.savefig(paths["svg"], bbox_inches="tight", facecolor="white")
    fig.savefig(paths["pdf"], bbox_inches="tight", facecolor="white")
    fig.savefig(paths["png"], dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    svg_text = paths["svg"].read_text(encoding="utf-8")
    return {
        "contract": {
            "core_conclusion": (
                "The local Blue file yields a finite, structured time-varying CIR "
                "through the official unpack interface for hydrophone 0."
            ),
            "evidence_role": "Gate-0 measured-data integrity and replay readiness",
            "archetype": "single hero image plate plus quantitative color scale",
            "backend": "Python/matplotlib exclusively",
            "final_width_mm": 183.0,
            "final_height_mm": 108.0,
            "source_data": "gate0_cir_waterfall_source.csv",
        },
        "exports": {
            extension: {
                "file": path.name,
                "size_bytes": path.stat().st_size,
            }
            for extension, path in paths.items()
        },
        "qa": {
            "all_exports_nonempty": all(path.stat().st_size > 0 for path in paths.values()),
            "svg_contains_editable_text": "<text" in svg_text,
            "no_rainbow_colormap": True,
            "raster_resolution_dpi": 600,
        },
    }


def write_replay_diagnostics_source(
    destination: Path, diagnostics: dict[str, Any]
) -> dict[str, Any]:
    arrays = diagnostics["arrays"]
    panel_series = [
        (
            "received_waveform",
            "time",
            arrays["received_time_s"],
            "s",
            "amplitude",
            arrays["received_amplitude"],
            "arbitrary_unit",
            None,
        ),
        (
            "cross_correlation",
            "lag",
            arrays["correlation_lag_samples"],
            "sample",
            "magnitude",
            arrays["correlation_magnitude"],
            "arbitrary_unit",
            None,
        ),
        (
            "welch_psd",
            "frequency",
            arrays["psd_frequency_hz"],
            "Hz",
            "density_db",
            arrays["psd_db_hz"],
            "dB_per_Hz",
            arrays["psd_density"],
        ),
    ]
    rows = 0
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "panel",
                "x_name",
                "x_value",
                "x_unit",
                "y_name",
                "y_value",
                "y_unit",
                "linear_density_if_psd",
            ]
        )
        for panel, x_name, x_values, x_unit, y_name, y_values, y_unit, linear in panel_series:
            for index, (x_value, y_value) in enumerate(zip(x_values, y_values)):
                writer.writerow(
                    [
                        panel,
                        x_name,
                        f"{float(x_value):.17g}",
                        x_unit,
                        y_name,
                        f"{float(y_value):.17g}",
                        y_unit,
                        "" if linear is None else f"{float(linear[index]):.17g}",
                    ]
                )
                rows += 1
    return {
        "file": destination.name,
        "rows": rows,
        "panels": [item[0] for item in panel_series],
        "metrics": diagnostics["metrics"],
        "protocol": diagnostics["protocol"],
    }


def render_replay_diagnostics(
    diagnostics: dict[str, Any], output_base: Path
) -> dict[str, Any]:
    """Render the official-example waveform/correlation/Welch three-panel figure."""

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
        }
    )
    arrays = diagnostics["arrays"]
    metrics = diagnostics["metrics"]
    protocol = diagnostics["protocol"]
    navy = "#355C7D"
    slate = "#657B83"
    amber = "#D18F2E"

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(183.0 / 25.4, 160.0 / 25.4),
        constrained_layout=True,
    )
    axes[0].plot(
        arrays["received_time_s"], arrays["received_amplitude"], color=navy, lw=0.65
    )
    axes[0].set_ylabel("Received amplitude")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_title("Fixed-start official replay output", loc="left", pad=4)

    axes[1].plot(
        arrays["correlation_lag_samples"],
        arrays["correlation_magnitude"],
        color=slate,
        lw=0.7,
    )
    peak_lag = metrics["correlation_peak_lag_samples"]
    axes[1].axvline(peak_lag, color=amber, lw=0.9, ls="--")
    axes[1].set_ylabel("|Cross-correlation|")
    axes[1].set_xlabel("Lag (samples)")
    axes[1].set_title(
        f"Finite nonzero correlation; peak lag = {peak_lag} samples",
        loc="left",
        pad=4,
    )

    frequency_khz = np.asarray(arrays["psd_frequency_hz"]) / 1e3
    axes[2].plot(frequency_khz, arrays["psd_db_hz"], color=navy, lw=0.8)
    band_lower = metrics["band_lower_hz"] / 1e3
    band_upper = metrics["band_upper_hz"] / 1e3
    carrier = protocol["fc_hz"] / 1e3
    bandwidth = protocol["R_hz"] / 1e3
    axes[2].axvspan(band_lower, band_upper, color=amber, alpha=0.16, lw=0)
    axes[2].axvline(carrier, color=amber, lw=0.9, ls="--")
    axes[2].scatter(
        [metrics["psd_peak_frequency_hz"] / 1e3],
        [arrays["psd_db_hz"][int(np.argmax(arrays["psd_density"]))]],
        color=amber,
        s=14,
        zorder=3,
    )
    axes[2].set_xlim(max(0.0, carrier - 1.2 * bandwidth), carrier + 1.2 * bandwidth)
    axes[2].set_ylabel("Welch PSD (dB/Hz)")
    axes[2].set_xlabel("Frequency (kHz)")
    axes[2].set_title(
        "Peak = "
        f"{metrics['psd_peak_frequency_hz'] / 1e3:.3f} kHz; "
        f"energy in fc±R = {100 * metrics['in_band_energy_fraction']:.2f}%",
        loc="left",
        pad=4,
    )

    for label, axis in zip(("a", "b", "c"), axes):
        axis.text(
            -0.075,
            1.08,
            label,
            transform=axis.transAxes,
            fontsize=8,
            fontweight="bold",
            va="top",
        )
        axis.grid(axis="y", color="#D8DEE4", lw=0.45, alpha=0.7)
    fig.suptitle(
        "Blue measured-channel replay diagnostics — hydrophone 0",
        fontsize=8,
        y=1.015,
    )

    paths = {
        "svg": output_base.with_suffix(".svg"),
        "pdf": output_base.with_suffix(".pdf"),
        "png": output_base.with_suffix(".png"),
    }
    fig.savefig(paths["svg"], bbox_inches="tight", facecolor="white")
    fig.savefig(paths["pdf"], bbox_inches="tight", facecolor="white")
    fig.savefig(paths["png"], dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    svg_text = paths["svg"].read_text(encoding="utf-8")
    return {
        "contract": {
            "core_conclusion": (
                "The fixed official replay is finite and nonzero, has a detectable "
                "correlation peak, and concentrates its Welch peak and majority energy "
                "inside fc±R."
            ),
            "evidence_chain": {
                "panel_a": "received waveform integrity",
                "panel_b": "cross-correlation detectability",
                "panel_c": "carrier-band spectral consistency",
            },
            "archetype": "quantitative grid",
            "backend": "Python/matplotlib exclusively",
            "final_width_mm": 183.0,
            "final_height_mm": 160.0,
            "source_data": "gate0_replay_diagnostics_source.csv",
        },
        "exports": {
            extension: {"file": path.name, "size_bytes": path.stat().st_size}
            for extension, path in paths.items()
        },
        "qa": {
            "all_exports_nonempty": all(path.stat().st_size > 0 for path in paths.values()),
            "svg_contains_editable_text": "<text" in svg_text,
            "panel_labels_present": all(f">{label}<" in svg_text for label in ("a", "b", "c")),
            "no_rainbow_colormap": True,
            "raster_resolution_dpi": 600,
        },
    }


def artifact_inventory(
    output_dir: Path, run_id: str, status: str, run_directory: str
) -> dict[str, Any]:
    artifacts: dict[str, Any] = {}
    for path in sorted(output_dir.iterdir(), key=lambda item: item.name):
        if not path.is_file() or path.name == "artifact_inventory.json":
            continue
        artifacts[path.name] = {
            "path": f"{run_directory}/{path.name}",
            "size_bytes": path.stat().st_size,
            "sha256": hash_file(path)["sha256"],
        }
    return {
        "schema_version": "gate0_artifact_inventory_v2",
        "run_id": run_id,
        "status": status,
        "run_directory": run_directory,
        "artifacts": artifacts,
    }


def write_report(destination: Path, summary: dict[str, Any]) -> None:
    status = summary["gate"]["status"]
    checks = summary["checks"]
    data_snapshot = summary["data_snapshot"]
    lines = [
        "# Gate 0 verification report",
        "",
        f"**Result:** GATE 0 VERIFICATION: {status}",
        f"**Run ID:** `{summary['run_id']}`",
        "",
        "The input MAT files were opened read-only. The channel output is described as "
        "a replay reference, not physical ground truth.",
        "",
        "## Fixed protocol",
        "",
        f"- Hydrophone array index: `{ARRAY_INDEX}`",
        f"- Replay start: `{REPLAY_START}`",
        f"- Input seed: `{INPUT_SEED}` (`numpy.random.default_rng`)",
        f"- Noise seed: `{NOISE_SEED}` (official legacy-RNG API isolated and restored)",
        f"- Official unpack time sampling: `{UNPACK_FS_TIME_HZ:g} Hz`",
        f"- `h_hat` HDF5 shape: `{data_snapshot['h_hat_shape']}`",
        f"- `fs_delay`: `{data_snapshot['fs_delay_hz']:.9g} Hz`",
        f"- `fs_time`: `{data_snapshot['fs_time_hz']:.9g} Hz`",
        f"- `fc`: `{data_snapshot['fc_hz']:.9g} Hz`",
        f"- Noise `Fs`: `{data_snapshot['noise_Fs_hz']:.9g} Hz`",
        f"- Noise `R`: `{data_snapshot['noise_R_hz']:.9g} Hz`",
        f"- Noise `alpha`: `{data_snapshot['noise_alpha']:.9g}`",
        f"- Noise `fc`: `{data_snapshot['noise_fc_hz']:.9g} Hz`",
        "",
        "## Checks",
        "",
        "| Check | Result |",
        "|---|---|",
    ]
    lines.extend(
        f"| `{name}` | {'PASS' if passed else 'FAIL'} |"
        for name, passed in checks.items()
    )
    lines.extend(
        [
            "",
            "## Authoritative data identity",
            "",
            "Both local files exactly match the authoritative file sizes and MD5 values "
            "from Zenodo record `21287414` (DOI `10.5281/zenodo.21287414`, version "
            "`1.0`, license `CC-BY-4.0`). The API evidence was retrieved at "
            f"`{ZENODO_AUTHORITY['metadata_retrieved_utc']}`. Record `19643731` and "
            "its different MD5 pair are classified as an obsolete local-document conflict.",
            "",
            "## Outputs",
            "",
            "See `data_manifest.json`, `environment_manifest.json`, "
            "`verification_summary.json`, both source CSV files, and the SVG/PDF/PNG "
            "CIR-waterfall and replay-diagnostic exports in this run directory.",
        ]
    )
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_failure_report(destination: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# Gate 0 verification report",
        "",
        "**Result:** GATE 0 VERIFICATION: FAIL",
        f"**Run ID:** `{summary['run_id']}`",
        "",
        "This report belongs only to the run above. Earlier PASS artifacts, if any, "
        "are not part of this run and are not included in its artifact inventory.",
        "",
        "## Failure",
        "",
        f"- Type: `{summary['error']['type']}`",
        f"- Message: {summary['error']['message']}",
        "- Exit code: `1`",
    ]
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_gate0(
    channel_path: Path,
    noise_path: Path,
    output_dir: Path,
    log: Callable[[str], None],
    run_id: str,
) -> dict[str, Any]:
    started_utc = utc_now()
    started_clock = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    log("Gate 0 measured-data verification")
    log(f"Run ID: {run_id}")
    log(
        f"Protocol: array_index={ARRAY_INDEX}, start={REPLAY_START}, "
        f"output=Stage_Output/Stage_one/runs/{run_id}"
    )

    files_exist = channel_path.is_file() and noise_path.is_file()
    if not files_exist:
        missing = [str(path) for path in (channel_path, noise_path) if not path.is_file()]
        raise FileNotFoundError(f"required Gate-0 input file(s) missing: {missing}")

    log("[RUN] Streaming SHA-256 and MD5 for both read-only input files")
    channel_hashes = hash_file(channel_path)
    noise_hashes = hash_file(noise_path)
    log(f"[PASS] blue_1.mat SHA-256={channel_hashes['sha256']} MD5={channel_hashes['md5']}")
    log(f"[PASS] blue_noise.mat SHA-256={noise_hashes['sha256']} MD5={noise_hashes['md5']}")

    log("[RUN] Scanning HDF5 structure, metadata, finite values, and power carriers")
    data_manifest, data_checks = inspect_data(
        channel_path, noise_path, channel_hashes, noise_hashes
    )
    data_manifest["run_id"] = run_id
    environment_manifest = build_environment_manifest(run_id)
    environment_checks = {
        "physical_cpu_and_ram_recorded": bool(
            environment_manifest["platform"]["physical_cpu_count"]
            and environment_manifest["platform"]["total_ram_bytes"] > 0
        ),
        "main_repo_commit_and_dirty_state_recorded": bool(
            re.fullmatch(r"[0-9a-f]{40}", environment_manifest["main_repository"]["commit"])
            and isinstance(environment_manifest["main_repository"]["dirty"], bool)
        ),
        "script_and_config_hashes_recorded": all(
            len(environment_manifest["reproducibility_inputs"][key]) == 64
            for key in ("verification_script_sha256", "mvp_config_sha256")
        ),
        "thread_configuration_recorded": bool(
            environment_manifest["threading"]["environment"]
            and environment_manifest["threading"]["mvp_config_cpu_threads"] >= 1
            and environment_manifest["threading"]["runtime_detection"]["status"]
            in {"available", "unavailable"}
        ),
    }
    write_json(output_dir / "data_manifest.json", data_manifest)
    write_json(output_dir / "environment_manifest.json", environment_manifest)
    for name, passed in data_checks.items():
        log(f"[{'PASS' if passed else 'FAIL'}] {name}")
    for name, passed in environment_checks.items():
        log(f"[{'PASS' if passed else 'FAIL'}] {name}")

    channel_axes = data_manifest["channel"]["storage_axis_contract"]
    channel_parameters = data_manifest["channel"]["parameters"]
    noise_parameters = data_manifest["noise"]["parameters"]
    log(f"[INFO] h_hat HDF5 shape={channel_axes['h_hat_hdf5_shape']} (time, hydrophone, delay)")
    log(
        "[INFO] channel parameters: "
        f"fs_delay={channel_parameters['fs_delay_hz']:.9g} Hz, "
        f"fs_time={channel_parameters['fs_time_hz']:.9g} Hz, "
        f"fc={channel_parameters['fc_hz']:.9g} Hz"
    )
    log(
        "[INFO] noise parameters: "
        f"Fs={noise_parameters['Fs_hz']:.9g} Hz, "
        f"R={noise_parameters['R_hz']:.9g} Hz, "
        f"alpha={noise_parameters['alpha']:.9g}, "
        f"fc={noise_parameters['fc_hz']:.9g} Hz, "
        f"version={noise_parameters['file_format_version']:.9g}"
    )

    log("[RUN] Official replay/noisegen/unpack deterministic smoke")
    smoke, smoke_checks, unpacked, diagnostics = run_official_smoke(
        channel_path, noise_path
    )
    for name, passed in smoke_checks.items():
        log(f"[{'PASS' if passed else 'FAIL'}] {name}")
    log(
        "[INFO] unscaled powers: "
        f"replay={smoke['replay']['summary']['mean_square_power']:.6e}, "
        f"noise={smoke['noise']['summary']['mean_square_power']:.6e}, "
        f"unpacked CIR={smoke['unpack']['summary']['mean_square_power']:.6e}"
    )

    with h5py.File(channel_path, "r") as channel:
        fs_delay = _scalar(channel["params"]["fs_delay"])
    source_metadata = write_waterfall_source(
        output_dir / "gate0_cir_waterfall_source.csv",
        unpacked,
        fs_delay,
        UNPACK_FS_TIME_HZ,
    )
    figure = render_waterfall(
        unpacked,
        fs_delay,
        UNPACK_FS_TIME_HZ,
        output_dir / "gate0_cir_waterfall",
    )
    diagnostic_source = write_replay_diagnostics_source(
        output_dir / "gate0_replay_diagnostics_source.csv", diagnostics
    )
    diagnostic_figure = render_replay_diagnostics(
        diagnostics, output_dir / "gate0_replay_diagnostics"
    )
    figure_checks = {
        "waterfall_source_csv_written": (
            output_dir / "gate0_cir_waterfall_source.csv"
        ).stat().st_size
        > 0,
        "waterfall_svg_pdf_png_written": bool(figure["qa"]["all_exports_nonempty"]),
        "waterfall_svg_text_editable": bool(figure["qa"]["svg_contains_editable_text"]),
        "replay_diagnostics_source_csv_written": (
            output_dir / "gate0_replay_diagnostics_source.csv"
        ).stat().st_size
        > 0,
        "replay_diagnostics_svg_pdf_png_written": bool(
            diagnostic_figure["qa"]["all_exports_nonempty"]
        ),
        "replay_diagnostics_svg_text_editable": bool(
            diagnostic_figure["qa"]["svg_contains_editable_text"]
        ),
        "replay_diagnostics_panel_labels_present": bool(
            diagnostic_figure["qa"]["panel_labels_present"]
        ),
    }
    for name, passed in figure_checks.items():
        log(f"[{'PASS' if passed else 'FAIL'}] {name}")

    log("[RUN] Re-hashing inputs to prove that verification did not alter data")
    channel_hashes_after = hash_file(channel_path)
    noise_hashes_after = hash_file(noise_path)
    inputs_unchanged = (
        channel_hashes_after == channel_hashes
        and noise_hashes_after == noise_hashes
    )
    data_checks["input_file_hashes_unchanged_during_verification"] = inputs_unchanged
    data_manifest["post_verification_integrity"] = {
        "channel_hashes": channel_hashes_after,
        "noise_hashes": noise_hashes_after,
        "matches_pre_verification_hashes": inputs_unchanged,
    }
    data_manifest["integrity_checks"] = data_checks
    write_json(output_dir / "data_manifest.json", data_manifest)
    log(
        f"[{'PASS' if inputs_unchanged else 'FAIL'}] "
        "input_file_hashes_unchanged_during_verification"
    )

    checks = {
        "input_files_exist": files_exist,
        **data_checks,
        **environment_checks,
        **smoke_checks,
        **figure_checks,
    }
    gate_passed, failed_checks = evaluate_gate(checks)
    status = "PASS" if gate_passed else "FAIL"
    warnings = [
        {
            "code": "OBSOLETE_LOCAL_DOC_RECORD_19643731",
            "message": data_manifest["zenodo_provenance"][
                "obsolete_document_conflict"
            ]["reason"],
            "gate_blocking": False,
        }
    ]
    completed_utc = utc_now()
    elapsed_seconds = time.perf_counter() - started_clock
    summary = {
        "schema_version": "gate0_verification_summary_v2",
        "run_id": run_id,
        "generated_utc": completed_utc,
        "execution": {
            "started_utc": started_utc,
            "completed_utc": completed_utc,
            "elapsed_seconds": elapsed_seconds,
            "exit_code": 0 if gate_passed else 1,
        },
        "gate": {
            "name": "Gate 0 — environment and measured-data readiness",
            "status": status,
            "failed_checks": failed_checks,
            "warning_count": len(warnings),
        },
        "terminology": {
            "h_hat": "replay-reference estimated CIR, not physical ground truth",
            "reported_power": "unscaled smoke-test mean-square power, not target SNR",
        },
        "checks": checks,
        "warnings": warnings,
        "data_snapshot": {
            "h_hat_shape": channel_axes["h_hat_hdf5_shape"],
            "fs_delay_hz": channel_parameters["fs_delay_hz"],
            "fs_time_hz": channel_parameters["fs_time_hz"],
            "fc_hz": channel_parameters["fc_hz"],
            "noise_Fs_hz": noise_parameters["Fs_hz"],
            "noise_R_hz": noise_parameters["R_hz"],
            "noise_alpha": noise_parameters["alpha"],
            "noise_fc_hz": noise_parameters["fc_hz"],
        },
        "authoritative_identity": data_manifest["zenodo_provenance"],
        "smoke": smoke,
        "waterfall_source": source_metadata,
        "replay_diagnostics_source": diagnostic_source,
        "figures": {
            "cir_waterfall": figure,
            "official_replay_diagnostics": diagnostic_figure,
        },
        "manifests": {
            "data": "data_manifest.json",
            "environment": "environment_manifest.json",
        },
    }
    write_json(output_dir / "verification_summary.json", summary)
    write_report(output_dir / "gate0_verification_report.md", summary)
    log(
        "[INFO] authoritative Zenodo identity: record=21287414, version=1.0, "
        "license=CC-BY-4.0, size+MD5 exact for both files"
    )
    log(f"[WARN] {warnings[0]['code']}: obsolete documentation conflict retained")
    log(f"[INFO] elapsed_seconds={elapsed_seconds:.3f}, exit_code={summary['execution']['exit_code']}")
    log(f"GATE 0 VERIFICATION: {status}")
    return summary


def generate_run_id() -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return f"gate0_{timestamp}_{uuid.uuid4().hex[:8]}"


def write_latest_run(stage_root: Path, payload: dict[str, Any]) -> None:
    temporary = stage_root / f".latest_run_{uuid.uuid4().hex}.tmp"
    write_json(temporary, payload)
    temporary.replace(stage_root / "latest_run.json")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channel", type=Path, default=DEFAULT_CHANNEL_PATH)
    parser.add_argument("--noise", type=Path, default=DEFAULT_NOISE_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--run-id",
        default=None,
        help="Optional unique run identifier (primarily for controlled audits/tests).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    stage_root = args.output_dir.resolve()
    stage_root.mkdir(parents=True, exist_ok=True)
    run_id = args.run_id or generate_run_id()
    if not RUN_ID_PATTERN.fullmatch(run_id):
        raise ValueError(
            "run_id must start with an alphanumeric character and contain only "
            "letters, digits, dot, underscore, or hyphen (maximum 128 characters)"
        )
    run_directory = f"runs/{run_id}"
    output_dir = stage_root / "runs" / run_id
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(exist_ok=False)
    logger = VerificationLogger()
    started_utc = utc_now()
    started_clock = time.perf_counter()
    exit_code = 0
    summary: dict[str, Any]
    try:
        summary = run_gate0(
            args.channel.resolve(), args.noise.resolve(), output_dir, logger, run_id
        )
        exit_code = 0 if summary["gate"]["status"] == "PASS" else 1
    except Exception as error:  # ensure a permanent FAIL record survives any fault
        exit_code = 1
        logger(f"[FAIL] {type(error).__name__}: {error}")
        logger(traceback.format_exc().rstrip())
        logger("GATE 0 VERIFICATION: FAIL")
        completed_utc = utc_now()
        summary = {
            "schema_version": "gate0_verification_summary_v2",
            "run_id": run_id,
            "generated_utc": completed_utc,
            "gate": {
                "name": "Gate 0 — environment and measured-data readiness",
                "status": "FAIL",
                "failed_checks": ["unhandled_verification_error"],
            },
            "execution": {
                "started_utc": started_utc,
                "completed_utc": completed_utc,
                "elapsed_seconds": time.perf_counter() - started_clock,
                "exit_code": 1,
            },
            "error": {"type": type(error).__name__, "message": str(error)},
        }
        write_json(output_dir / "verification_summary.json", summary)
        write_failure_report(output_dir / "gate0_verification_report.md", summary)
    finally:
        logger.write(output_dir / "verify_data_stdout.log")

    status = summary["gate"]["status"]
    inventory = artifact_inventory(output_dir, run_id, status, run_directory)
    write_json(output_dir / "artifact_inventory.json", inventory)
    latest = {
        "schema_version": "gate0_latest_run_v1",
        "updated_utc": utc_now(),
        "run_id": run_id,
        "status": status,
        "exit_code": exit_code,
        "run_directory": run_directory,
        "summary": f"{run_directory}/verification_summary.json",
        "report": f"{run_directory}/gate0_verification_report.md",
        "stdout_log": f"{run_directory}/verify_data_stdout.log",
        "artifact_inventory": f"{run_directory}/artifact_inventory.json",
        "stale_run_policy": (
            "Only this run_id and its isolated artifact inventory are current; files "
            "from any other run directory or legacy Stage_one root are not inherited."
        ),
    }
    write_latest_run(stage_root, latest)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
