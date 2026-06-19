# Project Structure

This project is a paper-reproduction workspace for:

> A Joint Flow Scheduling Scheme for the Uplink of 5G-TSN in Industrial Internet
> of Things Systems

The repository currently contains both stable reproduction code and historical
research probes. This map separates those roles so future changes do not mix
paper-backed implementation with fitted assumptions.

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
  - Main simulation/plot entrypoint for paper figures.

## Shared Experiment Helpers

- `reproduction/`
  - Lightweight package for experiment-layer helpers shared by figure
    generation, scans, and tests.
  - `assumptions.py`: Fig. 6/7 paper targets and explicit assumption profiles,
    including `paper_public` and non-public `ceiling_candidate`.
  - `grids.py`: shared parsers for eta grids, GB capacity grids, flow mixes,
    injection counts, and peak-window half-widths.
  - `scoring.py`: normalized errors, GB-vs-MCG improvement metrics, peak-window
    selection, and unified Fig. 6/7 scoring.
  - `fig67.py`: profile-driven Fig. 6/7 simulator construction and target
    comparison orchestration.
  - `results.py`: shared JSON metadata helpers that mark whether a profile is
    paper-public or a non-public sensitivity candidate.
  - This package should not duplicate core simulator mechanics; it orchestrates
    `FullSimulationV4` and records assumptions.

## Sensitivity And Audit Tools

- `compare_fig67_profiles.py`
  - Side-by-side Fig. 6/7 profile comparison for `paper_public` and
    `ceiling_candidate`. Use this before interpreting isolated parameter scans.
- `scan_path_loss_eta.py`
  - Scans the unpublished path-loss exponent assumption against Fig. 6/7
    targets.
- `scan_5g_sensitivity.py`
  - Scans Fig. 6/7 sensitivity to eta, effective GB polling capacity, and
    flow-type mix assumptions.
- `extract_figures.py`
  - Utility for extracting figures from the source paper PDF.

## Tests

- `tests/test_paper_assumptions.py`
  - Regression tests for explicit paper-assumption helpers and scan parser
    behavior.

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
  - Simulation packages, smoke outputs, and sensitivity-scan JSON files. See
    `results/README.md` for the current index.
- `figures/`, `figures_*`
  - Generated plot directories from different probes. These are reproducible
    outputs, not source-of-truth implementation.
- `models/`
  - Trained model artifacts.
- `__pycache__/`
  - Python bytecode cache.

## Current Source Of Truth

For new reproduction work:

1. Prefer code changes in the five core Python files only when a paper-backed
   mechanism or clearly documented assumption needs implementation.
2. Put shared scan, scoring, and assumption helpers in `reproduction/` rather
   than duplicating them across scripts.
3. Put scans and one-off diagnostics in standalone `scan_*.py` scripts.
4. Put new reasoning under `docs/`, not in the large historical `README.md`.
5. Keep generated figures/results reproducible and indexed, but do not treat a
   fitted scan result as a paper parameter unless the paper text supports it.
