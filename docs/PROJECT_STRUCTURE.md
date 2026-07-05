# Project Structure

This project is a paper-reproduction workspace for:

> A Joint Flow Scheduling Scheme for the Uplink of 5G-TSN in Industrial Internet
> of Things Systems

The repository currently contains stable reproduction code, shared orchestration
helpers, and historical research probes. This map separates those roles so
future changes do not mix paper-backed implementation with diagnostic
assumptions.

## Core Reproduction Code

- `system_model_v3.py`
  - System parameters, flow types, channel model, frame structure, and SIC
    decoder primitives.
  - Parameters explicitly marked as assumptions should not be treated as paper
    values unless the paper text gives the value.
- `mcg_gf_noma_v3.py`
  - MCG-GF-NOMA, GB retransmission, SCG baselines, CTU assignment, and
    transmission result accounting.
- `simulation_v4.py`
  - End-to-end simulator orchestration, Fig. 6/7 5G-side comparisons, TSN
    network model, AoS/CQF scheduling, and CMA-PPO evaluation hooks.
- `cmappo_v3.py`
  - CMA-PPO and related multi-agent training code.
- `generate_paper_figures_v2.py`
  - Main CLI entrypoint for paper figures, reusable result packages, plotting,
    and compatibility exports for older diagnostic scripts.
  - Fig. 9/10 scheduler mechanics now live in `reproduction/fig910.py`; keep
    this file focused on entrypoint and plotting orchestration.

## Shared Reproduction Helpers

- `reproduction/`
  - Lightweight package for experiment-layer helpers shared by figure
    generation, scans, and tests.
  - `assumptions.py`: Fig. 6/7 paper targets and explicit assumption profiles,
    including `paper_public` and non-public diagnostic profiles.
  - `grids.py`: shared parsers for eta grids, GB capacity grids, flow mixes,
    injection counts, and peak-window half-widths.
  - `scoring.py`: normalized errors, GB-vs-MCG improvement metrics, peak-window
    selection, and unified Fig. 6/7 scoring.
  - `fig67.py`: profile-driven Fig. 6/7 simulator construction and target
    comparison orchestration.
  - `fig910.py`: Fig. 9/10 TSN arrivals, gateway AoS assumptions, CQF/AoS-CQF
    scheduler logic, and utilization denominator modes.
  - `diagnostics.py`: pure parser, aggregation, and ranking helpers shared by
    diagnostic CLIs and tests. Keep long-running simulator calls out of this
    module.
  - `results.py`: shared JSON metadata helpers that mark whether a profile is
    paper-public or a non-public sensitivity candidate.
  - This package should not duplicate core simulator mechanics; it orchestrates
    core simulators and records assumptions.

## Sensitivity And Audit Tools

- Fig. 6/7 parameter scans:
  - Root entrypoints: `scan_path_loss_eta.py`, `scan_5g_sensitivity.py`,
    `scan_beta_peak_window.py`, `scan_ceiling.py`, `compare_fig67_profiles.py`,
    `plot_ceiling_response.py`.
  - Archived/diagnostic CLIs: `tools/diagnostics/scan_eta_flowmix.py`,
    `tools/diagnostics/sweep_fig67_static_matrix.py`.
- Fig. 9/10 diagnostics:
  - Historical one-off probes are archived under
    `scratch/2026-07-04-fig10-diagnostics/`. They are not default entrypoints.
- Agent and RL diagnostics:
  - Root entrypoints: `compare_fig67_agent.py`, `probe_agent_fig67.py`.
  - Archived/diagnostic CLIs:
    `tools/diagnostics/diagnose_cmappo_dynamic_constraints.py`.
- Runtime or temporary helpers:
  - `monitor_claude_code.py`, `simple_monitor.py`, `quick_test_1000sf.py`,
    `param_sweep_1000sf.py`.

These tools may remain in the root as audit evidence, but they should not be
treated as paper-public default entrypoints. New scans should reuse
`reproduction/*` helpers rather than copying scoring, grid, or profile logic.

## Tests

- `tests/test_paper_assumptions.py`
  - Regression tests for explicit paper-assumption helpers, scan parser
    behavior, metadata consistency, and compatibility aliases.
- `tests/test_scan_ceiling.py`
  - Ceiling and diagnostic-scan tests. Mechanism hypotheses not accepted into
    the main reproduction track should remain marked as `expectedFailure`.
- Root-level `test_*.py`
  - Avoid adding new root-level diagnostic tests. Historical probes should live
    under `scratch/<date>-<topic>/` unless they are part of the tracked
    `tests/` suite.

## Documentation

- `docs/reproduction_quality_audit_2026-06-11.md`
  - Earlier audit of public paper mechanisms and gaps.
- `docs/path_loss_eta_audit_2026-06-11.md`
  - Eta-specific audit and interpretation.
- `docs/reproducibility_ceiling_assessment_2026-06-12.md`
  - Current estimate of the reproducibility ceiling using public paper
    information.
- `docs/reproduction_workflow_2026-06-12.md`
  - Current recommended workflow for reproducing, scanning, and updating the
    audit trail.
- `docs/PROJECT_STRUCTURE.md`
  - This source map. Update it when moving a script between mainline,
    diagnostic, and scratch roles.

## Paper And Historical Notes

- `A_Joint_Flow_Scheduling_Scheme_for_the_Uplink_of_5G-TSN_in_Industrial_Internet_of_Things_Systems.pdf`
  - Source paper PDF. It is ignored by `.gitignore` as a large binary.
- `paper.md`, `paper_v6.md`, `paper_analysis.md`, `paper_analysis_source.md`,
  `uplink_paper_converted.md`
  - Converted paper text and historical analysis snapshots.
- `README.md`
  - Large historical reproduction report. It currently has encoding-display
    issues in this environment, so new audit notes should go under `docs/`
    instead of extending this file.
- `Uplink_5G_TSN_复现报告.md`
  - Historical Chinese reproduction report.
- `UPSTREAM_FIG5_7_AUDIT_GPT.md`, `SPLIT_SIMULATION_PLOT_WORKFLOW.md`
  - Historical workflow and audit notes.

## Generated Outputs

- `results/`
  - Simulation packages, smoke outputs, and sensitivity-scan JSON/CSV files.
  - Result metadata may contain both simulation config and plot config; when
    they differ, the plot config records the actual figure-rendering choice.
- `figures/`, `figures_*`
  - Generated plot directories from different probes. These are reproducible
    outputs, not source-of-truth implementation.
- `models/`
  - Trained model artifacts.
- `__pycache__/`
  - Python bytecode cache.

## Current Source Of Truth

For new reproduction work:

1. Put paper-public parameters and unpublished assumption records in
   `reproduction/assumptions.py`.
2. Put shared scan, scoring, and assumption helpers in `reproduction/` rather
   than duplicating them across scripts.
3. Keep Fig. 9/10 scheduler behavior in `reproduction/fig910.py`; keep
   `generate_paper_figures_v2.py` as the CLI, result-package, plotting, and
   compatibility layer.
4. Put new reasoning under `docs/`, not in the large historical `README.md`.
5. Keep generated figures/results reproducible and indexed, but do not treat a
   fitted scan result as a paper parameter unless the paper text supports it.
6. Before deleting or moving a root diagnostic script, confirm it is not still
   imported by tests, docs, or another diagnostic tool.
