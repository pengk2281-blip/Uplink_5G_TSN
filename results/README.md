# Results Index

This directory contains reproducible simulation outputs and historical probes.
The source of truth is the command plus code version, not a result file alone.

## Current Evidence Files

- `path_loss_eta_scan_120sf_2runs.json`
  - Current eta sensitivity scan for Fig. 6/7.
  - Result: best scanned eta was `1.0`, but it still did not align all four
    target scenarios, especially Beta heavy peak.
- `path_loss_eta_scan_80sf.json`, `path_loss_eta_scan_smoke.json`
  - Earlier eta scan probes.
- `5g_sensitivity_smoke.json`
  - Smoke output for the GB capacity and flow-mix scanner.
- `5g_sensitivity_scan_80sf.json`
  - Seed-controlled eta + GB capacity + flow-mix sensitivity scan.
- `5g_sensitivity_scan_120sf_eta1.json`
  - Larger seed-controlled sensitivity shard for eta=1.0.
- `5g_sensitivity_scan_120sf_eta2.json`
  - Larger seed-controlled sensitivity shard for eta=2.0.
- `5g_sensitivity_scan_120sf_eta4.json`
  - Larger seed-controlled sensitivity shard for eta=4.0.
- `5g_sensitivity_scan_120sf.json`
  - Intended larger output for a later eta + GB capacity + flow-mix
    sensitivity scan.
- `agent_fig67_probe_80sf.json`
  - Trained-agent diagnostic for Fig. 6/7 using the existing `models/cmappo_*`
    checkpoints. This is not the paper-public default path.
- `static_fig67_probe_80sf_default.json`
  - Static default comparison point using the same seed-controlled scan helper.
- `beta_peak_window_scan_120sf_2runs_default.json`
  - Beta Fig. 6/7 peak-window diagnostic under public-information defaults.
  - Result: Beta light can match the paper target under a normal actual-peak
    window, but Beta heavy still cannot.
- `beta_peak_window_scan_120sf_2runs_eta1_beststatic.json`
  - Beta peak-window diagnostic for the best previous static sensitivity row.
- `beta_peak_window_scan_120sf_2runs_eta2_gb3.json`
  - Beta peak-window diagnostic for the strongest Beta-heavy candidate:
    `eta=2`, effective GB polling CTUs=3. This is a sensitivity candidate, not
    a paper-public default.
- `fig67_beta_peak_candidate_smoke.json`
  - Smoke metadata produced by `generate_paper_figures_v2.py` with
    `--fig67-assumption-profile beta_peak_candidate`.
  - Confirms the optional Fig.6/Beta diagnostic profile is recorded as
    `paper_public_default=false` with its unpublished assumptions listed.
- `fig67_paper_public_smoke.json`
  - Smoke metadata proving the default Fig.6 path remains `paper_public`.
- `5g_sensitivity_fig67_public_default_peak_120sf_2runs.json`
  - Unified four-target score for the paper-public Fig.6/7 path with the
    simulator default peak window.
- `5g_sensitivity_fig67_beta_peak_candidate_actual_peak_120sf_2runs.json`
  - Unified four-target score for the strongest Beta-heavy candidate with
    actual-peak scoring. Result: improves Beta heavy but over-shoots Poisson
    heavy, so it is not a global Fig.6/7 default.

## Historical Figure Packages

- `paper_figures_results.*`
  - Older all-figures result package.
- `paper_fig67_probe.*`, `paper_fig67_metric_restore_probe.*`
  - Fig. 6/7 probes around metric restoration and 5G-side counting.
- `paper_fig910_*`, `partial_metering_*`, `util_modes_*`
  - Fig. 9/10 probes around AoS distribution and utilization denominator
    assumptions.
- `paper_assumption_smoke.*`
  - Small smoke package used while validating assumption helpers.

## Notes

- `.pkl` files are generated binary packages and are ignored by git.
- `results/*.json` files are also ignored by git as regeneratable outputs, but
  important JSON summaries should be named in docs when used as evidence.
- Do not infer that the latest timestamp is the best result; use the relevant
  audit document and command metadata.
