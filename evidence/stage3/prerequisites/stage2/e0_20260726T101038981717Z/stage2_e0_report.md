# Stage 2 / Gate E0 verification report

**Result: PASS_WITH_BOUNDARY**

`PASS_WITH_BOUNDARY` means every implementation/coherence hard check passed and every statistically evaluated Stage-3 admissibility-core K-stratum passed. In smoke mode the core is explicitly marked `SKIPPED_INSUFFICIENT_SAMPLE`, so this status validates the pipeline, not statistical Stage-3 admission. The complete frozen grid is generated; non-core strata are boundary evidence and never enter the hard decision.

This run implements Stage 2 only. It does not contain reduced-dictionary, scout, monitor-gate, expansion, or reset logic from Stage 3.

## Frozen protocol

- Protocol: `rg_lg_somp_mvp_v6`
- Seeds: `[17, 31, 53, 73, 107]`
- OFDM: NFFT `1024`, active `512`, QPSK, T `4`
- Pilot ratio: `[0.25]`; pattern `comb`
- Dictionary: L `204`, q `4`, G `816`; L status `blue1_single_file_preliminary_pending_blue1_to10`
- SNR: `[0, 5, 10, 15]` dB; rho `[0.8, 0.95]`; K `[4, 8]`
- Greedy controls: Kmax `8`; noise floor `||R||_F^2 <= 1.1 * Np * T * sigma_hat^2`; fixed relative residual `None`; improvement `0.0001` twice; condition `100000000.0`
- Monte Carlo: `25` frames/cell/seed; `250` paired base channels

## Hard noiseless and implementation checks

| Check | Result |
|---|---|
| `identity_channel_demodulation_numerical` | PASS |
| `full_pilot_short_cir_ls_recovery` | PASS |
| `sparse_pilot_omp_exact_support` | PASS |
| `sparse_pilot_omp_physical_coefficient_recovery` | PASS |
| `four_block_somp_exact_support` | PASS |
| `full_somp_equals_explicit_all_candidates` | PASS |
| `precomputed_omp_equals_reference` | PASS |
| `incremental_qr_omp_equals_reference` | PASS |
| `precomputed_somp_equals_reference` | PASS |
| `incremental_qr_somp_equals_reference` | PASS |
| `crossfield_fixed_k_fixture_support_matches` | PASS |
| `crossfield_fixed_k_fixture_coefficients_match` | PASS |

### 100-frame controlled noiseless sweep

The sweep contains `100` base channels and `500` recovery cases.

| Check | Result |
|---|---|
| `100_controlled_on_grid_frames_present` | PASS |
| `full_somp_exact_support_all_100_frames_at_pilot_quarter` | PASS |
| `block_omp_exact_support_all_blocks_at_pilot_quarter` | PASS |
| `all_noiseless_coefficients_accurate` | PASS |
| `all_noiseless_residuals_accurate` | PASS |

## Pilot dictionary health

The blocking coherence metric excludes the local fractional-delay neighbourhood. Global mutual coherence is still reported because adjacent 0.25-sample atoms are intentionally similar.

| Pilot | Subset | Rows | Global mu | Global lag (samples) | Far mu | Far lag (samples) | Result |
|---:|---|---:|---:|---:|---:|---:|---|
| 0.25 | all | 128 | 0.9745 | 0.25 | 0.1274 | 5.00 | PASS |
| 0.25 | fit | 102 | 0.9745 | 0.25 | 0.2431 | 52.25 | PASS |

Pilot-health status: **PASS**; maximum allowed far coherence `0.4`.

## Paired noisy expectations

These are finite-sample full-grid diagnostics, not mathematical identities. In v6 they are report-only because they mix the Stage-3 core with explicit applicability-boundary strata.

| Check | Result |
|---|---|
| `all_method_outputs_finite` | PASS |
| `full_somp_15db_better_than_0db_paired_mean` | PASS |
| `full_somp_not_worse_than_block_omp_paired_mean` | PASS |
| `block_omp_better_than_linear_pilot_ls_paired_mean` | PASS |
| `block_omp_better_than_dft_ls_minnorm_paired_mean` | PASS |

Paired effects use a 95% percentile interval from the frozen outer-seed + inner circular moving-frame-block hierarchical bootstrap.

| Effect (left - right) | Mean (dB) | 95% CI (dB) |
|---|---:|---:|
| `full_somp_15db_minus_0db` | -18.950 | [-19.322, -18.535] |
| `full_somp_minus_block_omp` | -1.952 | [-2.084, -1.819] |
| `block_omp_minus_pilot_ls_linear` | -15.211 | [-15.444, -14.977] |
| `block_omp_minus_dft_ls_minnorm` | -11.381 | [-11.754, -11.047] |

## Frozen-condition pairing audit

The target SNR is defined from the measured full active-band noiseless response and one full active-band standard-noise realization. The frozen one-quarter pilot set slices that realization with one auditable scale. Its realized pilot-only SNR may differ from the target because the subset has finite-sample signal/noise power variation.

| Check | Result |
|---|---|
| `one_frozen_pilot_ratio_per_base_frame_snr` | PASS |
| `all_methods_per_base_frame_snr` | PASS |
| `single_noise_scale_per_base_frame_snr` | PASS |
| `active_band_scale_matches_snr_formula` | PASS |
| `single_active_band_reference_per_base_frame_snr` | PASS |

## Absolute Full-SOMP baseline health

The hard decision is made only on path-count-resolved Stage-3 core strata. Each such stratum must simultaneously have CFR disaster rate (`NMSE > -5.0 dB`) at most `5.0%`, P90 paired Full-SOMP-minus-oracle CFR gap at most `1.5 dB`, and mean fine-grid +/-1 support recall at least `0.90`.

Frozen core: pilot `0.25`, SNR >= `15` dB, K <= `4`, all configured rho values.

Configured full-grid K-strata: `40`; observed: `40`.

Core hard-gate state: **`PASS`**. Core K-strata expected/observed/evaluated: `2/2/2`; failed: `0`.

Boundary K-strata are report-only; expected/observed/evaluated: `38/38/38`; diagnostic failures `25`. These failures remain in the CSV/report and do not veto `PASS_WITH_BOUNDARY`.

### Stage-3 admissibility-core K-strata (hard)

| rho | Pilot | SNR | K | Frames | CFR median | CFR disaster | Gap median | Gap P90 | Recall +/-1 | Result |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0.80 | 0.25 | 15 | 4 | 25 | -30.117 | 0.0% | 0.000 | 0.000 | 1.000 | PASS |
| 0.95 | 0.25 | 15 | 4 | 27 | -29.867 | 0.0% | 0.000 | 0.000 | 1.000 | PASS |

### Boundary diagnostic failures (report-only)

The complete stratified table is in `e0_baseline_health_by_path_count.csv`.

| rho | Pilot | SNR | K | Frames | CFR median | CFR disaster | Gap median | Gap P90 | Recall +/-1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.80 | 0.25 | 0 | 4 | 25 | -9.792 | 0.0% | 5.995 | 7.557 | 0.780 |
| 0.80 | 0.25 | 0 | 5 | 22 | -9.459 | 0.0% | 4.738 | 7.111 | 0.764 |
| 0.80 | 0.25 | 0 | 6 | 27 | -8.944 | 0.0% | 4.109 | 6.623 | 0.753 |
| 0.80 | 0.25 | 0 | 7 | 30 | -8.132 | 0.0% | 4.433 | 6.102 | 0.719 |
| 0.80 | 0.25 | 0 | 8 | 21 | -7.100 | 0.0% | 4.166 | 6.202 | 0.667 |
| 0.80 | 0.25 | 5 | 5 | 22 | -18.455 | 0.0% | 1.208 | 5.628 | 0.945 |
| 0.80 | 0.25 | 5 | 6 | 27 | -17.325 | 0.0% | 0.951 | 4.340 | 0.957 |
| 0.80 | 0.25 | 5 | 7 | 30 | -14.431 | 0.0% | 3.241 | 5.459 | 0.910 |
| 0.80 | 0.25 | 5 | 8 | 21 | -13.392 | 0.0% | 3.730 | 5.122 | 0.881 |
| 0.80 | 0.25 | 10 | 7 | 30 | -22.526 | 0.0% | 0.000 | 2.472 | 0.986 |
| 0.80 | 0.25 | 10 | 8 | 21 | -21.735 | 0.0% | 0.000 | 3.749 | 0.988 |
| 0.95 | 0.25 | 0 | 4 | 27 | -10.295 | 0.0% | 3.885 | 8.134 | 0.722 |
| 0.95 | 0.25 | 0 | 5 | 29 | -9.501 | 0.0% | 4.907 | 6.641 | 0.710 |
| 0.95 | 0.25 | 0 | 6 | 22 | -9.482 | 0.0% | 4.016 | 5.187 | 0.712 |
| 0.95 | 0.25 | 0 | 7 | 28 | -8.817 | 0.0% | 3.953 | 5.397 | 0.663 |
| 0.95 | 0.25 | 0 | 8 | 19 | -7.517 | 0.0% | 4.018 | 5.792 | 0.605 |
| 0.95 | 0.25 | 5 | 4 | 27 | -18.854 | 0.0% | 0.000 | 4.630 | 0.944 |
| 0.95 | 0.25 | 5 | 5 | 29 | -17.654 | 0.0% | 2.129 | 7.203 | 0.897 |
| 0.95 | 0.25 | 5 | 6 | 22 | -16.181 | 0.0% | 2.350 | 4.924 | 0.894 |
| 0.95 | 0.25 | 5 | 7 | 28 | -13.611 | 0.0% | 3.984 | 5.553 | 0.842 |
| 0.95 | 0.25 | 5 | 8 | 19 | -13.265 | 0.0% | 3.855 | 5.982 | 0.822 |
| 0.95 | 0.25 | 10 | 7 | 28 | -21.683 | 0.0% | 0.429 | 4.158 | 0.949 |
| 0.95 | 0.25 | 10 | 8 | 19 | -19.185 | 0.0% | 3.215 | 5.420 | 0.934 |
| 0.95 | 0.25 | 15 | 7 | 28 | -27.420 | 0.0% | 0.000 | 4.364 | 0.985 |
| 0.95 | 0.25 | 15 | 8 | 19 | -27.004 | 0.0% | 0.000 | 6.483 | 0.993 |

### Mixed-K cell aggregates (report-only)

These rows preserve the original rho x pilot x SNR view, but they mix core and boundary K values and therefore never enter the v6 hard gate.

| rho | Pilot | SNR | CFR global | CFR median | CFR disaster | Gap median | Gap P90 | Recall +/-1 | Diagnostic |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0.80 | 0.25 | 0 | -8.617 | -8.657 | 0.0% | 4.556 | 6.871 | 0.738 | FAIL |
| 0.80 | 0.25 | 5 | -15.479 | -16.926 | 0.0% | 0.954 | 5.162 | 0.939 | FAIL |
| 0.80 | 0.25 | 10 | -22.500 | -23.101 | 0.0% | 0.000 | 1.628 | 0.993 | FAIL |
| 0.80 | 0.25 | 15 | -27.712 | -28.138 | 0.0% | 0.000 | 0.000 | 1.000 | PASS |
| 0.95 | 0.25 | 0 | -9.027 | -9.066 | 0.0% | 4.114 | 6.354 | 0.687 | FAIL |
| 0.95 | 0.25 | 5 | -14.819 | -15.427 | 0.0% | 2.484 | 6.190 | 0.883 | FAIL |
| 0.95 | 0.25 | 10 | -21.624 | -23.208 | 0.0% | 0.000 | 4.075 | 0.972 | FAIL |
| 0.95 | 0.25 | 15 | -27.010 | -28.449 | 0.0% | 0.000 | 0.000 | 0.996 | PASS |

Full-SOMP stop reasons: `noise_floor`=995, `kmax`=5. The final residual and noise-normalized residual are stored for every greedy frame.

## Full-SOMP primary summary (rho=0.95)

| Pilot | SNR | CFR global | CFR median | CFR disaster | CIR global | CIR median | CIR disaster | Exact recall | +/-1 recall |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.25 | 0 | -9.027 | -9.066 | 0.0% | -4.593 | -7.004 | 35.2% | 0.580 | 0.687 |
| 0.25 | 5 | -14.819 | -15.427 | 0.0% | -10.594 | -13.871 | 4.8% | 0.842 | 0.883 |
| 0.25 | 10 | -21.624 | -23.208 | 0.0% | -14.466 | -23.137 | 2.4% | 0.948 | 0.972 |
| 0.25 | 15 | -27.010 | -28.449 | 0.0% | -15.543 | -28.508 | 3.2% | 0.985 | 0.996 |

## Online timing

The frozen full run uses 100 warm-up and 1000 measured calls, one BLAS thread. Gram setup and memory are reported separately from online latency.

| Implementation | Median (ms) | P95 (ms) |
|---|---:|---:|
| Reference OMP | 6.7206 | 10.4592 |
| Precomputed Gram OMP | 2.0968 | 4.2548 |
| Incremental QR OMP | 7.6258 | 11.3713 |

## Literature and baseline boundary

- The exact Gram and incremental-QR implementations are engineering analogues inspired by low-complexity OMP. They are not presented as an official reproduction of Qiao et al.'s approximate delayed-LS update.
- `Pilot-LS-linear` is a cheap active-band comparator: divide by pilots, then interpolate complex CFR on signed frequency. Under the frozen pilot spacing it is structurally undersampled, so improvements over it are named specifically and are not generalized to all LS estimators.
- `DFT-LS-minnorm` is reported alongside linear interpolation as the stronger of the two current non-sparse comparators. Because Np<L, it remains an underdetermined minimum-norm solution, not a calibrated ridge/LMMSE baseline.
- The noise residual multiplier is a frozen E0 engineering value, not a universal theoretical constant; measured-data use requires calibration-only noise estimation.
- L=204 is the Blue-1 single-file preliminary value and remains provisional until the Blue 1-10 calibration split is complete. E0 does not claim that CP=204 was executed.
- Oracle support means known support on this exact grid; it is not a universal off-grid accuracy bound.
- E0 uses common, integer-grid support with no births. This is retained as an implementation sanity track; Stage 3 requires a separate off-grid truth track before scout/monitor claims are admissible.

## Files

Raw one-method/frame rows, seed and pooled aggregates, timing samples, manifest, logs, source data, and SVG/PDF/PNG figures are in this directory.
