"""Human-readable Step-1 verification for the frozen MVP configuration."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rglg.signal.dictionary import (  # noqa: E402
    assert_delay_grid_identifiable,
    build_delay_dictionary,
    delay_grid,
    delay_grid_alias_period,
    restore_physical_coefficients,
)
from rglg.signal.monitor import normalized_monitor_residual  # noqa: E402
from rglg.signal.operators import forward_ofdm  # noqa: E402
from rglg.signal.pilots import (  # noqa: E402
    fft_bins_to_signed,
    make_active_indices,
    make_pilot_indices,
    split_fit_monitor_positions,
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def _time_domain_ofdm(frequency_symbols: np.ndarray, taps: np.ndarray) -> np.ndarray:
    nfft = frequency_symbols.size
    cp_length = taps.size - 1
    time_symbol = np.fft.ifft(frequency_symbols, norm="ortho")
    transmit = np.concatenate((time_symbol[-cp_length:], time_symbol))
    received = np.convolve(transmit, taps, mode="full")
    useful = received[cp_length : cp_length + nfft]
    return np.fft.fft(useful, norm="ortho")


def _relative_error(actual: np.ndarray, expected: np.ndarray) -> float:
    return float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))


def main() -> None:
    config = yaml.safe_load((PROJECT_ROOT / "configs" / "mvp.yaml").read_text("utf-8"))
    ofdm = config["ofdm"]
    dictionary = config["dictionary"]
    nfft = int(ofdm["nfft"])
    n_active = int(ofdm["active_subcarriers"])
    oversampling = int(dictionary["fractional_oversampling"])
    length = int(dictionary["effective_cir_length"])
    pattern = ofdm["pilot_pattern"]
    pattern_seed = ofdm.get("pilot_pattern_seed")
    monitor_fraction = float(ofdm["monitor_fraction_of_pilots"])
    pilot_ratios = [float(item) for item in ofdm["pilot_ratios"]]

    _require(
        config["protocol_version"] == "rg_lg_somp_mvp_v6",
        "Step-1 verification requires the v6 protocol",
    )
    _require(pattern == "comb", "v6 requires the literature-aligned comb pilots")
    _require(pilot_ratios == [0.25], "v6 requires only pilot ratio 1/4")
    _require(length == 204, "v6 requires the Blue-1 preliminary L=204 window")

    active = make_active_indices(nfft, n_active)
    signed_active = fft_bins_to_signed(active, nfft)
    expected_active = np.arange(-(n_active // 2), n_active - n_active // 2)
    _require(np.array_equal(signed_active, expected_active), "active band is not DC-centred")
    print(
        f"active band: {signed_active[0]}..{signed_active[-1]} signed bins "
        f"({signed_active.size} total) [PASS]"
    )

    pilot_sets: dict[float, np.ndarray] = {}
    expected_comb_periods = {0.25: (1024, 256.0)}
    for ratio in pilot_ratios:
        pilots = make_pilot_indices(
            active, ratio, kind=pattern, seed=pattern_seed
        )
        signed_pilots = fft_bins_to_signed(pilots, nfft)
        _require(pilots.size == 128, "v6 quarter-rate comb must contain 128 pilots")
        _require(
            np.all(np.diff(signed_pilots) == 4),
            "v6 quarter-rate comb must use four-subcarrier spacing",
        )
        fit_pos, monitor_pos = split_fit_monitor_positions(
            pilots.size, monitor_fraction
        )
        periods = []
        for subset in (pilots, pilots[fit_pos], pilots[monitor_pos]):
            periods.append(
                assert_delay_grid_identifiable(
                    subset, nfft, oversampling, length
                )
            )
        comb_grid, comb_delay = delay_grid_alias_period(
            pilots, nfft, oversampling
        )
        _require(
            (comb_grid, comb_delay) == expected_comb_periods[ratio],
            "comb theoretical alias period changed",
        )
        _require(
            comb_grid >= oversampling * length,
            "comb alias period falls inside the v6 delay window",
        )
        print(
            f"pilot ratio {ratio:g}: pilots/fit/monitor="
            f"{pilots.size}/{fit_pos.size}/{monitor_pos.size}; "
            f"spacing=4 subcarriers; safe alias periods={periods}; comb alias="
            f"{comb_grid} grid ({comb_delay:g} samples; outside L={length}) [PASS]"
        )
        pilot_sets[ratio] = pilots

    # Physical-chain verification uses the sole frozen v6 pilot ratio and fixed QPSK.
    ratio = pilot_ratios[0]
    pilots = pilot_sets[ratio]
    rng = np.random.default_rng(20260720)
    bits = rng.integers(0, 2, size=(pilots.size, 2))
    symbols = ((2 * bits[:, 0] - 1) + 1j * (2 * bits[:, 1] - 1)) / np.sqrt(2)
    taps = np.zeros(16, dtype=complex)
    taps[[0, 5, 15]] = [0.8 + 0.1j, -0.25 + 0.35j, 0.12 - 0.08j]

    frequency_symbols = np.zeros(nfft, dtype=complex)
    frequency_symbols[pilots] = symbols
    expected = _time_domain_ofdm(frequency_symbols, taps)[pilots]
    via_forward = forward_ofdm(taps, nfft, pilots, symbols)

    tau = delay_grid(length, oversampling)
    raw_matrix, _delays, raw_scales = build_delay_dictionary(
        pilots, nfft, tau, symbols, normalize_columns=False
    )
    grid_taps = np.zeros(tau.size, dtype=complex)
    grid_taps[np.arange(taps.size) * oversampling] = taps
    via_dictionary = raw_matrix @ grid_taps
    forward_error = _relative_error(via_forward, expected)
    dictionary_error = _relative_error(via_dictionary, expected)
    _require(forward_error < 1e-10, "forward_ofdm failed the physical-chain check")
    _require(dictionary_error < 1e-10, "dictionary failed the physical-chain check")
    _require(np.all(raw_scales == 1.0), "raw dictionary returned non-unit scales")
    print(f"time-domain OFDM vs forward_ofdm relerr={forward_error:.3e} [PASS]")
    print(f"time-domain OFDM vs raw dictionary relerr={dictionary_error:.3e} [PASS]")

    impulse_error = float(
        np.max(np.abs(forward_ofdm(np.array([1.0]), nfft, pilots, symbols) - symbols))
    )
    _require(impulse_error < 1e-12, "unit impulse does not have unit response")
    print(f"unit-impulse max error={impulse_error:.3e} [PASS]")

    normalized, _delays, scales = build_delay_dictionary(
        pilots, nfft, tau, symbols, normalize_columns=True
    )
    normalized_coefficients = scales * grid_taps
    restored = restore_physical_coefficients(normalized_coefficients, scales)
    scale_error = _relative_error(restored, grid_taps)
    prediction_error = _relative_error(
        normalized @ normalized_coefficients, raw_matrix @ grid_taps
    )
    _require(scale_error < 1e-12, "physical coefficient restoration failed")
    _require(prediction_error < 1e-12, "normalized dictionary scale identity failed")
    print(
        f"coefficient restore relerr={scale_error:.3e}; "
        f"prediction relerr={prediction_error:.3e} [PASS]"
    )

    variance = 2.5
    residual = np.full((7, int(ofdm["temporal_blocks"])), np.sqrt(variance))
    monitor_ratio = normalized_monitor_residual(
        residual, np.zeros_like(residual), variance
    )
    _require(abs(monitor_ratio - 1.0) < 1e-12, "MMV monitor normalization failed")
    print(f"MMV monitor residual={monitor_ratio:.12f} (expected 1) [PASS]")
    print("STEP 1 VERIFICATION: PASS")


if __name__ == "__main__":
    main()
