"""Tests for the v6 Stage-3 admissibility-core health semantics."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "run_e0.py"
SPEC = importlib.util.spec_from_file_location("run_e0_v6_health", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
RUN_E0 = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = RUN_E0
SPEC.loader.exec_module(RUN_E0)


def _config() -> dict:
    return yaml.safe_load((REPO_ROOT / "configs" / "mvp.yaml").read_text("utf-8"))


def _method_row(
    *,
    method: str,
    rho: float,
    pilot: float,
    snr: float,
    path_count: int,
    frame_index: int,
    frequency_nmse_db: float,
    recall_pm1: float,
) -> dict:
    nmse_linear = 10.0 ** (frequency_nmse_db / 10.0)
    return {
        "method": method,
        "seed": 13,
        "rho_gain": rho,
        "frame_index": frame_index,
        "pilot_ratio": pilot,
        "snr_db": snr,
        "path_count": path_count,
        "frequency_nmse_db": frequency_nmse_db,
        "frequency_error_energy": nmse_linear,
        "frequency_truth_energy": 1.0,
        "cir_nmse_db": frequency_nmse_db,
        "cir_error_energy": nmse_linear,
        "cir_truth_energy": 1.0,
        "support_recall_exact": recall_pm1,
        "support_recall_pm1": recall_pm1,
        "iterations": float(path_count),
        "stop_reason": "noise_floor",
        "noise_normalized_residual": 1.0,
        "minimum_path_power_fraction": 0.1,
        "path_dynamic_range_db": 6.0,
    }


def _stratum_rows(
    *,
    rho: float,
    pilot: float,
    snr: float,
    path_count: int,
    frames: int,
    full_gap_db: float = 1.0,
    recall_pm1: float = 0.95,
    p90_tail: bool = False,
) -> list[dict]:
    rows: list[dict] = []
    for frame_index in range(frames):
        oracle_nmse_db = -20.0
        gap_db = 3.0 if p90_tail and frame_index >= frames - 3 else full_gap_db
        rows.append(
            _method_row(
                method="Full-SOMP",
                rho=rho,
                pilot=pilot,
                snr=snr,
                path_count=path_count,
                frame_index=frame_index,
                frequency_nmse_db=oracle_nmse_db + gap_db,
                recall_pm1=recall_pm1,
            )
        )
        rows.append(
            _method_row(
                method="Oracle-support-LS",
                rho=rho,
                pilot=pilot,
                snr=snr,
                path_count=path_count,
                frame_index=frame_index,
                frequency_nmse_db=oracle_nmse_db,
                recall_pm1=1.0,
            )
        )
    return rows


def _complete_core_rows(frames: int = 20) -> list[dict]:
    rows: list[dict] = []
    for rho in (0.80, 0.95):
        rows.extend(
            _stratum_rows(
                rho=rho,
                pilot=0.25,
                snr=15.0,
                path_count=4,
                frames=frames,
            )
        )
    return rows


def test_v6_core_passes_while_failed_boundary_is_report_only():
    rows = _complete_core_rows()
    rows.extend(
        _stratum_rows(
            rho=0.80,
            pilot=0.25,
            snr=0.0,
            path_count=8,
            frames=20,
            full_gap_db=18.0,
            recall_pm1=0.2,
        )
    )

    cell, by_path, summary = RUN_E0.evaluate_baseline_health(
        pd.DataFrame.from_records(rows), _config()
    )

    assert summary["all_pass"] is True
    assert summary["hard_gate_state"] == "PASS"
    assert summary["expected_admissible_path_strata"] == 2
    assert summary["evaluated_admissible_path_strata"] == 2
    assert summary["failed_admissible_path_strata"] == 0
    assert summary["failed_boundary_path_strata_report_only"] == 1
    assert by_path.loc[
        by_path["admissible_stage3_core"], "criteria_pass"
    ].all()
    boundary = by_path[by_path["reporting_role"] == "BOUNDARY_REPORT_ONLY"]
    assert (~boundary["criteria_pass"]).all()
    assert "frequency_p90_oracle_gap_db" in cell
    assert not cell["admissible_stage3_core"].any()
    decision = RUN_E0.compose_gate_decision(
        hard_noiseless_pass=True,
        paired_trend_expectations_pass=False,
        frozen_condition_pairing_pass=True,
        pilot_dictionary_health_pass=True,
        absolute_baseline_health_pass=summary["all_pass"],
        timing_implementation_consistency_pass=True,
        figure_qa_pass=True,
    )
    assert decision["status"] == "PASS_WITH_BOUNDARY"
    assert decision["pass"] is True


def test_v6_uses_p90_gap_instead_of_median_gap():
    rows = _complete_core_rows()
    replacement = _stratum_rows(
        rho=0.80,
        pilot=0.25,
        snr=15.0,
        path_count=4,
        frames=20,
        p90_tail=True,
    )
    rows = [
        row
        for row in rows
        if not (row["rho_gain"] == 0.80 and row["snr_db"] == 15.0)
    ]
    rows.extend(replacement)

    _cell, by_path, summary = RUN_E0.evaluate_baseline_health(
        pd.DataFrame.from_records(rows), _config()
    )

    failed = by_path[
        (by_path["rho_gain"] == 0.80)
        & (by_path["pilot_ratio"] == 0.25)
        & (by_path["snr_db"] == 15.0)
        & (by_path["path_count"] == 4)
    ].iloc[0]
    assert failed["frequency_median_oracle_gap_db"] == pytest.approx(1.0)
    assert failed["frequency_p90_oracle_gap_db"] == pytest.approx(3.0)
    assert not bool(failed["frequency_oracle_gap_pass"])
    assert summary["all_pass"] is False
    assert summary["hard_gate_state"] == "FAIL"


def test_v6_core_support_recall_is_a_hard_condition():
    rows = _complete_core_rows()
    for row in rows:
        if (
            row["method"] == "Full-SOMP"
            and row["rho_gain"] == 0.95
            and row["snr_db"] == 15.0
        ):
            row["support_recall_pm1"] = 0.80

    _cell, by_path, summary = RUN_E0.evaluate_baseline_health(
        pd.DataFrame.from_records(rows), _config()
    )

    failed = by_path[
        (by_path["rho_gain"] == 0.95)
        & (by_path["snr_db"] == 15.0)
        & (by_path["path_count"] == 4)
    ].iloc[0]
    assert not bool(failed["support_recall_pm1_pass"])
    assert bool(failed["frequency_disaster_pass"])
    assert bool(failed["frequency_oracle_gap_pass"])
    assert summary["all_pass"] is False


def test_v6_health_thresholds_are_inclusive():
    rows: list[dict] = []
    for rho in (0.80, 0.95):
        rows.extend(
            _stratum_rows(
                rho=rho,
                pilot=0.25,
                snr=15.0,
                path_count=4,
                frames=20,
                full_gap_db=1.5,
                recall_pm1=0.90,
            )
        )
    target = [
        row
        for row in rows
        if row["rho_gain"] == 0.80
        and row["snr_db"] == 15.0
        and row["frame_index"] == 0
    ]
    for row in target:
        nmse_db = -4.0 if row["method"] == "Full-SOMP" else -5.5
        row["frequency_nmse_db"] = nmse_db
        row["frequency_error_energy"] = 10.0 ** (nmse_db / 10.0)
        row["cir_nmse_db"] = nmse_db
        row["cir_error_energy"] = 10.0 ** (nmse_db / 10.0)

    _cell, by_path, summary = RUN_E0.evaluate_baseline_health(
        pd.DataFrame.from_records(rows), _config()
    )

    target_stratum = by_path[
        (by_path["rho_gain"] == 0.80)
        & (by_path["snr_db"] == 15.0)
    ].iloc[0]
    assert target_stratum["frequency_disaster_rate"] == pytest.approx(0.05)
    assert target_stratum["frequency_p90_oracle_gap_db"] == pytest.approx(1.5)
    assert target_stratum["mean_support_recall_pm1"] == pytest.approx(0.90)
    assert bool(target_stratum["criteria_pass"])
    assert summary["all_pass"] is True


def test_v6_smoke_sized_core_is_explicitly_skipped():
    rows = _complete_core_rows(frames=5)

    _cell, _by_path, summary = RUN_E0.evaluate_baseline_health(
        pd.DataFrame.from_records(rows),
        _config(),
        allow_insufficient_skip=True,
    )

    assert summary["statistical_evaluation_available"] is False
    assert summary["hard_gate_state"] == "SKIPPED_INSUFFICIENT_SAMPLE"
    assert summary["evaluated_admissible_path_strata"] == 0
    assert summary["all_pass"] is True


def test_v6_full_mode_never_vacuously_passes_a_missing_core():
    rows = _stratum_rows(
        rho=0.80,
        pilot=0.25,
        snr=0.0,
        path_count=8,
        frames=20,
    )

    _cell, _by_path, summary = RUN_E0.evaluate_baseline_health(
        pd.DataFrame.from_records(rows), _config()
    )

    assert summary["all_pass"] is False
    assert summary["hard_gate_state"] == "FAIL_INCOMPLETE_CORE"
    assert len(summary["missing_evaluated_admissible_path_strata"]) == 2


def test_v6_core_completeness_compares_exact_condition_tuples():
    rows: list[dict] = []
    for rho in (0.70, 0.80):
        rows.extend(
            _stratum_rows(
                rho=rho,
                pilot=0.25,
                snr=15.0,
                path_count=4,
                frames=20,
            )
        )

    _cell, _by_path, summary = RUN_E0.evaluate_baseline_health(
        pd.DataFrame.from_records(rows), _config()
    )

    assert summary["evaluated_admissible_path_strata"] == 2
    assert summary["all_pass"] is False
    assert summary["hard_gate_state"] == "FAIL_INCOMPLETE_CORE"
    missing = summary["missing_evaluated_admissible_path_strata"]
    assert {item["rho_gain"] for item in missing} == {0.95}


def test_v6_rejects_unpaired_full_and_oracle_rows():
    rows = _complete_core_rows()
    rows.pop()

    with pytest.raises(ValueError, match="pairing keys differ"):
        RUN_E0.evaluate_baseline_health(
            pd.DataFrame.from_records(rows), _config()
        )


def test_v6_reports_all_40_configured_path_strata():
    config = _config()
    rows: list[dict] = []
    for rho in config["synthetic"]["rho_gain"]:
        for pilot in config["ofdm"]["pilot_ratios"]:
            for snr in config["synthetic"]["snr_db"]:
                for path_count in range(
                    config["synthetic"]["path_count_min"],
                    config["synthetic"]["path_count_max"] + 1,
                ):
                    rows.extend(
                        _stratum_rows(
                            rho=float(rho),
                            pilot=float(pilot),
                            snr=float(snr),
                            path_count=path_count,
                            frames=20,
                        )
                    )

    _cell, _by_path, complete = RUN_E0.evaluate_baseline_health(
        pd.DataFrame.from_records(rows), config
    )
    assert complete["configured_path_strata"] == 40
    assert complete["observed_configured_path_strata"] == 40
    assert complete["expected_admissible_path_strata"] == 2
    assert complete["observed_admissible_path_strata"] == 2
    assert complete["expected_boundary_path_strata"] == 38
    assert complete["observed_boundary_path_strata"] == 38
    assert complete["missing_configured_path_strata_report_only"] == 0

    missing_boundary = [
        row
        for row in rows
        if not (
            row["rho_gain"] == 0.80
            and row["pilot_ratio"] == 0.25
            and row["snr_db"] == 0.0
            and row["path_count"] == 8
        )
    ]
    _cell, _by_path, incomplete = RUN_E0.evaluate_baseline_health(
        pd.DataFrame.from_records(missing_boundary), config
    )
    assert incomplete["all_pass"] is True
    assert incomplete["observed_configured_path_strata"] == 39
    assert incomplete["missing_configured_path_strata_report_only"] == 1


def test_v6_far_coherence_remains_hard_but_trends_are_report_only():
    trend_failure = RUN_E0.compose_gate_decision(
        hard_noiseless_pass=True,
        paired_trend_expectations_pass=False,
        frozen_condition_pairing_pass=True,
        pilot_dictionary_health_pass=True,
        absolute_baseline_health_pass=True,
        timing_implementation_consistency_pass=True,
        figure_qa_pass=True,
    )
    assert trend_failure["status"] == "PASS_WITH_BOUNDARY"

    far_coherence_failure = RUN_E0.compose_gate_decision(
        hard_noiseless_pass=True,
        paired_trend_expectations_pass=True,
        frozen_condition_pairing_pass=True,
        pilot_dictionary_health_pass=False,
        absolute_baseline_health_pass=True,
        timing_implementation_consistency_pass=True,
        figure_qa_pass=True,
    )
    assert far_coherence_failure["status"] == "FAIL"
    assert far_coherence_failure["pass"] is False
