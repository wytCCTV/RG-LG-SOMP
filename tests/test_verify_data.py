"""Unit tests for the reproducible Gate-0 data-verification script."""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import h5py
import numpy as np


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "verify_data.py"
SPEC = importlib.util.spec_from_file_location("verify_data", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
VERIFY_DATA = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(VERIFY_DATA)


def test_default_paths_target_workspace_stage_one() -> None:
    workspace = Path(__file__).resolve().parents[2]
    assert VERIFY_DATA.WORKSPACE_ROOT == workspace
    assert VERIFY_DATA.DEFAULT_CHANNEL_PATH == workspace / "blue_1.mat"
    assert VERIFY_DATA.DEFAULT_NOISE_PATH == workspace / "blue_noise.mat"
    assert VERIFY_DATA.DEFAULT_OUTPUT_DIR == workspace / "Stage_Output" / "Stage_one"


def test_hash_file_reports_sha256_and_md5(tmp_path: Path) -> None:
    sample = tmp_path / "sample.bin"
    sample.write_bytes(b"abc")

    hashes = VERIFY_DATA.hash_file(sample, chunk_bytes=2)

    assert hashes == {
        "sha256": "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        "md5": "900150983cd24fb0d6963f7d28e17f72",
    }


def test_dataset_summary_detects_nonfinite_values(tmp_path: Path) -> None:
    path = tmp_path / "sample.h5"
    with h5py.File(path, "w") as handle:
        handle.create_dataset(
            "finite", data=np.array([[1.0, -2.0], [3.0, 4.0]])
        )
        handle.create_dataset("bad", data=np.array([1.0, np.nan, np.inf]))

    with h5py.File(path, "r") as handle:
        finite = VERIFY_DATA.summarize_numeric_dataset(handle["finite"], 8)
        bad = VERIFY_DATA.summarize_numeric_dataset(handle["bad"], 8)

    assert finite["all_finite"] is True
    assert finite["finite_count"] == 4
    assert finite["min"] == -2.0
    assert finite["max"] == 4.0
    assert finite["mean_square"] == 7.5
    assert bad["all_finite"] is False
    assert bad["nonfinite_count"] == 2


def test_determinism_summary_is_strict() -> None:
    reference = np.array([[1.0, 2.0], [3.0, 4.0]])
    same = reference.copy()
    changed = reference.copy()
    changed[1, 1] += np.finfo(float).eps * 4

    equal = VERIFY_DATA.determinism_summary(reference, same)
    unequal = VERIFY_DATA.determinism_summary(reference, changed)

    assert equal["array_equal"] is True
    assert equal["max_abs_difference"] == 0.0
    assert unequal["array_equal"] is False
    assert unequal["max_abs_difference"] > 0.0


def test_zenodo_authoritative_identity_is_blocking_and_old_record_is_obsolete() -> None:
    record = VERIFY_DATA.zenodo_provenance_record(
        channel_size=206_132_594,
        channel_md5="6776481ad636e40b1d6038fa37121fb7",
        noise_size=155_097,
        noise_md5="039ffcd3d74cb87f418b052933e0b750",
    )

    assert record["resolution_status"] == "authoritative_record_verified"
    assert record["identity_checks"]["all_authoritative_fields_match"] is True
    assert record["authority"]["record_id"] == "21287414"
    assert record["authority"]["version"] == "1.0"
    assert record["authority"]["license"] == "CC-BY-4.0"
    assert record["obsolete_document_conflict"]["record_id"] == "19643731"
    assert record["obsolete_document_conflict"]["status"] == "obsolete"

    mismatch = VERIFY_DATA.zenodo_provenance_record(
        channel_size=1,
        channel_md5="deadbeef",
        noise_size=2,
        noise_md5="feedface",
    )
    assert mismatch["resolution_status"] == "authoritative_record_mismatch"
    assert mismatch["identity_checks"]["all_authoritative_fields_match"] is False


def test_waterfall_source_is_traceable_csv(tmp_path: Path) -> None:
    cir = np.array(
        [
            [[1.0 + 0.0j, 0.5 + 0.5j]],
            [[0.0 + 1.0j, 0.25 - 0.25j]],
        ]
    )
    destination = tmp_path / "source.csv"

    metadata = VERIFY_DATA.write_waterfall_source(
        destination, cir, fs_delay=1000.0, fs_time=2.0
    )

    with destination.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert metadata["rows"] == 4
    assert metadata["shape_delay_array_time"] == [2, 1, 2]
    assert len(rows) == 4
    assert set(rows[0]) == {
        "time_s",
        "delay_ms",
        "real",
        "imag",
        "magnitude_db_relative",
    }


def test_gate_requires_every_named_check() -> None:
    checks = {"files_exist": True, "finite": True, "power": True}
    passed, failed = VERIFY_DATA.evaluate_gate(checks)
    assert passed is True
    assert failed == []

    checks["power"] = False
    passed, failed = VERIFY_DATA.evaluate_gate(checks)
    assert passed is False
    assert failed == ["power"]


def test_replay_diagnostic_metrics_enforce_physical_band() -> None:
    fs = 48_000.0
    fc = 13_000.0
    bandwidth = 4_000.0
    time = np.arange(4096) / fs
    received = np.cos(2 * np.pi * fc * time)[:, None]
    reference = np.ones(64)

    diagnostics = VERIFY_DATA.compute_replay_diagnostics(
        received, fs=fs, fc=fc, bandwidth=bandwidth, reference=reference
    )

    assert diagnostics["checks"]["received_waveform_finite_nonzero"] is True
    assert diagnostics["checks"]["cross_correlation_finite_nonzero"] is True
    assert diagnostics["checks"]["welch_psd_peak_within_fc_plus_minus_r"] is True
    assert diagnostics["checks"]["welch_psd_majority_energy_within_fc_plus_minus_r"] is True
    assert diagnostics["metrics"]["in_band_energy_fraction"] > 0.99


def test_missing_inputs_use_new_run_and_cannot_inherit_stale_pass(tmp_path: Path) -> None:
    output = tmp_path / "output"
    stale_run = output / "runs" / "stale-pass"
    stale_run.mkdir(parents=True)
    (stale_run / "verification_summary.json").write_text(
        '{"run_id":"stale-pass","gate":{"status":"PASS"}}', encoding="utf-8"
    )
    (stale_run / "gate0_replay_diagnostics.png").write_bytes(b"stale")
    (output / "latest_run.json").write_text(
        '{"run_id":"stale-pass","status":"PASS",'
        '"run_directory":"runs/stale-pass"}',
        encoding="utf-8",
    )

    exit_code = VERIFY_DATA.main(
        [
            "--channel",
            str(tmp_path / "missing_channel.mat"),
            "--noise",
            str(tmp_path / "missing_noise.mat"),
            "--output-dir",
            str(output),
            "--run-id",
            "failure-current",
        ]
    )

    latest = json.loads((output / "latest_run.json").read_text(encoding="utf-8"))
    current = output / latest["run_directory"]
    summary = json.loads(
        (current / "verification_summary.json").read_text(encoding="utf-8")
    )
    inventory = json.loads(
        (current / "artifact_inventory.json").read_text(encoding="utf-8")
    )
    report = (current / "gate0_verification_report.md").read_text(encoding="utf-8")
    log = (current / "verify_data_stdout.log").read_text(encoding="utf-8")
    assert exit_code == 1
    assert latest["run_id"] == "failure-current"
    assert latest["status"] == "FAIL"
    assert latest["run_directory"] == "runs/failure-current"
    assert summary["gate"]["status"] == "FAIL"
    assert summary["run_id"] == "failure-current"
    assert summary["execution"]["exit_code"] == 1
    assert inventory["run_id"] == "failure-current"
    assert inventory["status"] == "FAIL"
    assert "gate0_replay_diagnostics.png" not in inventory["artifacts"]
    assert "GATE 0 VERIFICATION: FAIL" in report
    assert log.rstrip().endswith("GATE 0 VERIFICATION: FAIL")


def test_environment_manifest_contains_hardware_repo_and_input_hashes() -> None:
    manifest = VERIFY_DATA.build_environment_manifest()

    assert manifest["platform"]["physical_cpu_count"] >= 1
    assert manifest["platform"]["total_ram_bytes"] >= 1
    assert len(manifest["main_repository"]["commit"]) == 40
    assert isinstance(manifest["main_repository"]["dirty"], bool)
    assert len(manifest["reproducibility_inputs"]["verification_script_sha256"]) == 64
    assert len(manifest["reproducibility_inputs"]["mvp_config_sha256"]) == 64
    assert manifest["external_resources"]["dataset"]["license"] == "CC-BY-4.0"
    assert manifest["external_resources"]["toolbox"]["license"] == "MIT"
