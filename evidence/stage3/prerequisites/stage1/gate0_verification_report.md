# Gate 0 verification report

**Result:** GATE 0 VERIFICATION: PASS
**Run ID:** `gate0_20260722T100816765573Z_33f05f16`

The input MAT files were opened read-only. The channel output is described as a replay reference, not physical ground truth.

## Fixed protocol

- Hydrophone array index: `0`
- Replay start: `10000`
- Input seed: `20260722` (`numpy.random.default_rng`)
- Noise seed: `20260722` (official legacy-RNG API isolated and restored)
- Official unpack time sampling: `5 Hz`
- `h_hat` HDF5 shape: `[2553, 12, 320]`
- `fs_delay`: `9765.625 Hz`
- `fs_time`: `48.828125 Hz`
- `fc`: `13000 Hz`
- Noise `Fs`: `48000 Hz`
- Noise `R`: `4882.8125 Hz`
- Noise `alpha`: `2`
- Noise `fc`: `13000 Hz`

## Checks

| Check | Result |
|---|---|
| `input_files_exist` | PASS |
| `authoritative_zenodo_21287414_identity` | PASS |
| `channel_required_datasets` | PASS |
| `noise_required_datasets` | PASS |
| `channel_numeric_values_finite` | PASS |
| `noise_numeric_values_finite` | PASS |
| `metadata_and_axis_consistency` | PASS |
| `input_file_hashes_unchanged_during_verification` | PASS |
| `physical_cpu_and_ram_recorded` | PASS |
| `main_repo_commit_and_dirty_state_recorded` | PASS |
| `script_and_config_hashes_recorded` | PASS |
| `thread_configuration_recorded` | PASS |
| `fixed_array_index_zero` | PASS |
| `fixed_replay_start_in_range` | PASS |
| `replay_shape_is_samples_by_one` | PASS |
| `replay_output_finite` | PASS |
| `replay_output_nonzero_power` | PASS |
| `replay_strictly_deterministic` | PASS |
| `noise_shape_matches_replay` | PASS |
| `noise_output_finite` | PASS |
| `noise_output_nonzero_power` | PASS |
| `noise_seed_reproducible` | PASS |
| `official_unpack_shape_delay_one_time` | PASS |
| `official_unpack_finite` | PASS |
| `official_unpack_nonzero_power` | PASS |
| `received_waveform_finite_nonzero` | PASS |
| `cross_correlation_finite_nonzero` | PASS |
| `welch_psd_finite_nonzero` | PASS |
| `welch_psd_peak_within_fc_plus_minus_r` | PASS |
| `welch_psd_majority_energy_within_fc_plus_minus_r` | PASS |
| `waterfall_source_csv_written` | PASS |
| `waterfall_svg_pdf_png_written` | PASS |
| `waterfall_svg_text_editable` | PASS |
| `replay_diagnostics_source_csv_written` | PASS |
| `replay_diagnostics_svg_pdf_png_written` | PASS |
| `replay_diagnostics_svg_text_editable` | PASS |
| `replay_diagnostics_panel_labels_present` | PASS |

## Authoritative data identity

Both local files exactly match the authoritative file sizes and MD5 values from Zenodo record `21287414` (DOI `10.5281/zenodo.21287414`, version `1.0`, license `CC-BY-4.0`). The API evidence was retrieved at `2026-07-22T09:57:31.0941571Z`. Record `19643731` and its different MD5 pair are classified as an obsolete local-document conflict.

## Outputs

See `data_manifest.json`, `environment_manifest.json`, `verification_summary.json`, both source CSV files, and the SVG/PDF/PNG CIR-waterfall and replay-diagnostic exports in this run directory.
