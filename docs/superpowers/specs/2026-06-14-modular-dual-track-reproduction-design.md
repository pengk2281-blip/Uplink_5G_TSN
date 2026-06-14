# Modular Dual-Track Reproduction Design

## Goal

Improve the reproduction workspace in two steps:

1. Modularize repeated experiment, scoring, and assumption logic so scans and
   figure generation share one source of truth.
2. Add a dual-track reproduction workflow that keeps the paper-public default
   clean while also exposing a documented ceiling-candidate track for
   under-specified paper details.

The design must improve maintainability and evidence quality without silently
fitting hidden parameters into the default simulator.

## Current Context

The repository already has strong core simulators and audit artifacts, but the
project is hard to evolve because important experiment-layer helpers are spread
across large scripts:

- `simulation_v4.py` is about 1550 lines and mixes TSN network logic,
  flow generation, CMA environment logic, Fig. 6/7 metrics, and orchestration.
- `generate_paper_figures_v2.py` is about 1400 lines and mixes profile
  metadata, paper constants, figure execution, plotting, result packaging, and
  TSN helper functions.
- `scan_5g_sensitivity.py`, `scan_beta_peak_window.py`, and
  `scan_path_loss_eta.py` duplicate related grid parsing, scoring, target, and
  peak-window logic.

The latest audit shows the current paper-public path is mechanism-complete but
still numerically limited by unpublished details such as eta, effective GB
polling capacity, flow-type probabilities, and Beta peak extraction.

## Scope

This design covers conservative modularization and Fig. 6/7 dual-track
reproduction improvement. It does not perform a broad rewrite of the 5G access
or TSN simulators.

In scope:

- Extract shared experiment-layer helpers into a small `reproduction` package.
- Keep existing command-line entrypoints compatible.
- Preserve existing `paper_public` behavior unless a test-proven bug is found.
- Add a named `ceiling_candidate` track for explicit non-public assumptions.
- Add tests that prove moved helpers preserve behavior.
- Update docs and result metadata so every non-public choice is visible.

Out of scope:

- Rewriting `GBEnhancedMCGGFNOMA`, `TSNNetwork`, or CMA-PPO internals.
- Changing the default profile only to improve numeric alignment.
- Claiming hidden parameters as paper values.
- Large-scale package migration of all historical scripts.

## Architecture

Create a new lightweight package:

```text
reproduction/
  __init__.py
  assumptions.py
  grids.py
  scoring.py
  fig67.py
  results.py
```

### `reproduction.assumptions`

Responsibilities:

- Define Fig. 6/7 paper targets.
- Define assumption profile metadata.
- Validate profile usage against selected figures.
- Keep `paper_public` and `ceiling_candidate` separate.

Profiles:

- `paper_public`
  - `paper_public_default = true`.
  - Uses the current conservative defaults:
    - `path_loss_exponent = 4.0`.
    - `gb_polling_ctus_per_reserved_slot = 1`.
    - `flow_type_probabilities = (0.3, 0.6, 0.1)`.
    - default theoretical Beta peak window.
  - May only change if evidence shows a code bug or a paper-backed mechanism.

- `ceiling_candidate`
  - `paper_public_default = false`.
  - Encodes the best documented explanation of the current Fig. 6 Beta-heavy
    gap, initially aligned with the existing diagnostic candidate:
    - `path_loss_exponent = 2.0`.
    - `gb_polling_ctus_per_reserved_slot = 3`.
    - `flow_type_probabilities = (0.3, 0.6, 0.1)`.
    - actual-flow-peak scoring for Beta diagnostics.
  - Metadata must list all unpublished assumptions.
  - Must not be allowed to replace the global paper-public Fig. 6/7 default.

The existing `beta_peak_candidate` name can remain as a backward-compatible
alias for `ceiling_candidate` during migration.

### `reproduction.grids`

Responsibilities:

- Parse float grids, integer grids, flow-mix grids, injection counts, and peak
  window half-widths.
- Provide one implementation used by scan scripts and tests.

This removes duplicated parsing logic from `scan_path_loss_eta.py`,
`scan_5g_sensitivity.py`, `scan_beta_peak_window.py`, and
`generate_paper_figures_v2.py`.

### `reproduction.scoring`

Responsibilities:

- Compute normalized absolute error.
- Compute overall GB-vs-MCG improvement.
- Compute peak-window GB-vs-MCG improvement.
- Select peak windows using explicit modes:
  - `default`.
  - `actual_peak`.
  - `oracle_improvement` for diagnostics only.
- Score the four Fig. 6/7 target cases with absolute and normalized L1.

This becomes the single scoring path for scans and summary JSON files.

### `reproduction.fig67`

Responsibilities:

- Build `FullSimulationV4` instances from assumption profiles.
- Run one Fig. 6/7 case.
- Run four-target comparisons for a named profile.
- Return both raw metric values and metadata needed for result JSON.

This module should orchestrate `simulation_v4.FullSimulationV4`, not duplicate
the simulator.

### `reproduction.results`

Responsibilities:

- Write JSON result summaries.
- Build consistent metadata blocks:
  - code path.
  - profile.
  - paper-public status.
  - seed and run count.
  - selected peak-window mode.
  - unpublished assumptions.
- Keep `.pkl` packaging in `generate_paper_figures_v2.py` for now, because the
  plotting package format is historical and broad.

## Data Flow

### Paper-Public Track

```text
CLI script
  -> reproduction.assumptions.profile("paper_public")
  -> reproduction.fig67.make_sim_from_profile(...)
  -> FullSimulationV4.run_5g_side_comparison(...)
  -> reproduction.scoring.score_fig67_case(...)
  -> reproduction.results.write_json(...)
```

### Ceiling-Candidate Track

```text
CLI script
  -> reproduction.assumptions.profile("ceiling_candidate")
  -> reproduction.fig67.make_sim_from_profile(...)
  -> FullSimulationV4.run_5g_side_comparison(...)
  -> reproduction.scoring.score_fig67_case(..., peak_window_mode="actual_peak")
  -> reproduction.results.write_json(..., paper_public_default=false)
```

The two tracks may be compared side by side, but they must remain distinct in
metadata and documentation.

## Backward Compatibility

Existing entrypoints stay valid:

- `python generate_paper_figures_v2.py ...`
- `python scan_path_loss_eta.py ...`
- `python scan_5g_sensitivity.py ...`
- `python scan_beta_peak_window.py ...`
- `python probe_agent_fig67.py ...`

Existing tests importing helpers from old modules should continue to pass
initially. The old modules may re-export moved helpers during migration so
historical scripts and tests do not break.

## Testing Strategy

Use test-first changes for each behavior-preserving extraction.

Required tests:

- Existing tests in `tests/test_paper_assumptions.py` keep passing.
- New tests confirm `reproduction.grids` returns the same values as the old
  helper functions.
- New tests confirm `reproduction.assumptions` returns the same `paper_public`
  metadata as the current figure generator.
- New tests confirm `beta_peak_candidate` aliases to `ceiling_candidate` while
  retaining backward compatibility.
- New tests confirm profile validation rejects using the ceiling candidate as a
  global Fig. 7 profile.
- New tests confirm scoring uses the same normalized L1 and peak-window values
  as the current scan scripts.

Verification commands:

```powershell
python -m unittest tests.test_paper_assumptions
python -m py_compile generate_paper_figures_v2.py simulation_v4.py mcg_gf_noma_v3.py system_model_v3.py scan_path_loss_eta.py scan_5g_sensitivity.py scan_beta_peak_window.py probe_agent_fig67.py tests/test_paper_assumptions.py
```

After migration, run a small smoke comparison:

```powershell
python scan_5g_sensitivity.py --etas 4.0 --gb-polling-ctus 1 --flow-mixes "0.3/0.6/0.1" --num-subframes 40 --eval-runs 1 --seed 42 --output results/5g_sensitivity_modular_smoke.json
```

## Implementation Order

1. Add tests for the new package interfaces before production code.
2. Add `reproduction.assumptions`, `reproduction.grids`, and
   `reproduction.scoring`.
3. Re-export or delegate old helper functions to the new modules.
4. Add `reproduction.fig67` for shared Fig. 6/7 orchestration.
5. Move scan scripts to the new package helpers while keeping CLI behavior.
6. Add `ceiling_candidate` support and alias `beta_peak_candidate`.
7. Add side-by-side summary output for paper-public and ceiling-candidate runs.
8. Update docs with the new module map and dual-track interpretation.

## Risks And Controls

- Risk: behavior changes during extraction.
  - Control: tests must first lock current behavior, then verify the extracted
    helper path matches it.

- Risk: ceiling candidate is mistaken for a paper-public default.
  - Control: metadata must set `paper_public_default=false`; validation must
    reject invalid figure/profile combinations.

- Risk: large-file refactor grows beyond the immediate goal.
  - Control: do not split core simulator classes in this phase.

- Risk: old result files become hard to compare.
  - Control: preserve existing result schema fields and add new metadata fields
    rather than renaming existing ones.

## Acceptance Criteria

- All existing tests pass.
- Core scripts compile.
- Existing CLI commands still parse and run.
- `paper_public` behavior is unchanged unless backed by a failing test and a
  root-cause fix.
- `ceiling_candidate` is available as a named non-public track.
- Result JSON distinguishes both tracks clearly.
- Documentation explains that the ceiling candidate is an explanation of
  under-specified paper details, not a claimed paper default.
