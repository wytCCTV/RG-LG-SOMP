"""Tests for the preliminary Blue-1 CIR-window calibration."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest


SCRIPT_PATH = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "calibrate_blue_cir_window.py"
)
SPEC = importlib.util.spec_from_file_location(
    "calibrate_blue_cir_window",
    SCRIPT_PATH,
)
assert SPEC is not None and SPEC.loader is not None
CALIBRATE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CALIBRATE)


def test_required_tap_counts_uses_prefix_energy_and_array_pooling() -> None:
    cir = np.zeros((5, 2, 3), dtype=complex)
    cir[0, 0, 0] = 1.0
    cir[1, 0, 1] = 1.0
    cir[2, 0, 2] = 1.0
    cir[3, 1, 0] = 1.0
    cir[1, 1, 1] = 1.0
    cir[4, 1, 2] = 1.0

    counts = CALIBRATE.required_tap_counts(cir, energy_fraction=0.99)

    np.testing.assert_array_equal(
        counts["individual"],
        np.array([[1, 2, 3], [4, 2, 5]]),
    )
    np.testing.assert_array_equal(counts["pooled"], np.array([4, 2, 5]))


def test_required_tap_counts_rejects_zero_energy_or_wrong_axis_count() -> None:
    with pytest.raises(ValueError, match="axis order"):
        CALIBRATE.required_tap_counts(np.ones((2, 3)))
    with pytest.raises(ValueError, match="positive energy"):
        CALIBRATE.required_tap_counts(np.zeros((2, 1, 1), dtype=complex))


def test_length_summary_uses_higher_p95_and_coverage_safe_ceiling() -> None:
    values = np.arange(1, 101)
    summary = CALIBRATE.length_summary(
        values,
        fs_delay_hz=10_000.0,
        baseband_fs_hz=8_000.0,
        coverage=0.95,
    )

    assert summary["selected_native_taps"] == 96
    assert summary["selected_duration_ms"] == pytest.approx(9.6)
    assert summary["selected_baseband_sample_equivalent"] == pytest.approx(
        76.8
    )
    assert summary["selected_coverage_safe_baseband_samples"] == 77
    assert summary["native_tap_quantiles"]["max"] == 100


def test_cp_coverage_is_computed_after_safe_rate_conversion() -> None:
    coverage = CALIBRATE.cp_coverage(
        np.array([100, 200, 300]),
        fs_delay_hz=10_000.0,
        baseband_fs_hz=8_000.0,
        candidates=(80, 160, 240),
    )

    assert coverage == {"80": 1 / 3, "160": 2 / 3, "240": 1.0}


def test_defaults_are_isolated_from_gate0_runs_and_stage2() -> None:
    workspace = Path(__file__).resolve().parents[2]
    assert CALIBRATE.DEFAULT_CHANNEL_PATH == workspace / "blue_1.mat"
    assert CALIBRATE.DEFAULT_OUTPUT_ROOT == (
        workspace / "Stage_Output" / "Stage_one" / "calibration"
    )
    assert "Stage_two" not in str(CALIBRATE.DEFAULT_OUTPUT_ROOT)
