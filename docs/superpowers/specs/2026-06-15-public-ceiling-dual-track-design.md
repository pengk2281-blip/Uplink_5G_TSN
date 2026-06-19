# Public Ceiling Dual-Track Reproduction Design

## Goal

Improve the reproduction quality for the current paper results by making the
two reproduction tracks explicit, comparable, and evidence-based:

- `paper_public` remains the clean default that uses only paper-public
  assumptions.
- `ceiling_candidate` remains a marked diagnostic track for plausible but
  under-specified assumptions that may explain the visible paper figures.

The work must improve confidence and traceability without silently fitting
hidden parameters into the default reproduction path.

## Context

The repository already has a `reproduction` package that centralizes paper
targets, assumption profiles, grid parsing, scoring, Fig. 6/7 orchestration, and
JSON metadata. Existing audits show that result mismatch is concentrated around
Fig. 6/7 Beta-heavy and light-scenario values, where the paper does not publish
all necessary details:

- path-loss exponent `eta` in Eq. (8);
- effective GB polling capacity after signaling/control overhead;
- flow-type probability mix;
- exact Beta peak extraction rule;
- author seeds and averaging policy;
- whether a hidden optimized policy was used for some plotted curves.

The current code already keeps `paper_public` conservative and provides a
`ceiling_candidate` profile. The remaining improvement is to make comparison,
reruns, and reporting easier and harder to misinterpret.

## Scope

In scope:

- Add a side-by-side Fig. 6/7 profile comparison command.
- Reuse existing `reproduction.assumptions`, `reproduction.fig67`,
  `reproduction.scoring`, and `reproduction.results` APIs.
- Ensure output metadata identifies every non-public assumption.
- Add tests for profile comparison structure and metadata behavior.
- Update workflow and ceiling-assessment docs with the new command and
  interpretation rules.

Out of scope:

- Changing the `paper_public` defaults for numerical fit.
- Replacing the simulator or retraining CMA-PPO.
- Claiming `ceiling_candidate` as the paper's true parameter set.
- Large restructuring of `simulation_v4.py` or plotting internals.

## Design

Create one small command-line script:

```text
compare_fig67_profiles.py
```

Responsibilities:

- Accept a list of profile names, defaulting to `paper_public` and
  `ceiling_candidate`.
- Run the four Fig. 6/7 target cases through `reproduction.fig67.compare_targets`.
- Support seed, subframe count, eval run count, and output path arguments.
- Use the same base seed for each profile so profile ranking reflects
  assumptions rather than different random samples.
- Use the documented diagnostic peak-window setting for non-public candidates:
  `actual_peak` with half-width `6`.
- Provide an optional paired-framework-randomness diagnostic without changing
  the default paper-public Monte Carlo path.
- Write a JSON report that contains:
  - command metadata;
  - run configuration;
  - profile metadata;
  - per-case simulated values and paper targets;
  - secondary GB-vs-SCG diagnostics when the paper publishes those comparison
    values;
  - aggregate normalized L1 score;
  - a sorted ranking of profiles by score;
  - per-profile run configuration, including peak-window mode and half-width;
  - whether paired-framework randomness was enabled;
  - an interpretation block that clearly separates public defaults from
    diagnostic candidates.

The command is intentionally diagnostic. It must not modify the figure
generator defaults.

## Data Flow

```text
compare_fig67_profiles.py
  -> parse profile list and run settings
  -> validate each profile through reproduction.assumptions
  -> reproduction.fig67.compare_targets(..., seed=base_seed, profile_name, ...)
  -> aggregate profile scores and metadata
  -> reproduction.results.write_json(...)
```

## Error Handling

- Unknown profile names should fail with a clear message from
  `get_assumption_profile`.
- Invalid profile/figure combinations remain blocked by
  `validate_profile_for_figures`.
- Output directories are created through `write_json`.
- The report should not hide partial assumptions; if a profile has
  `paper_public_default=false`, its unpublished assumptions must appear in the
  report.

## Testing

Add focused unittest coverage in `tests/test_paper_assumptions.py`:

- `compare_profile_results` returns two profile summaries when given
  `paper_public` and `ceiling_candidate`.
- Ranking sorts profiles by ascending normalized L1 score.
- The interpretation block marks `paper_public` as the default and
  `ceiling_candidate` as diagnostic.
- `ceiling_candidate` output retains non-empty unpublished assumptions.

Keep smoke simulation runs outside unit tests to avoid slow test execution.

## Documentation

Update:

- `docs/reproduction_workflow_2026-06-12.md`
  - add the side-by-side comparison command;
  - explain that it is the preferred first diagnostic for Fig. 6/7.
- `docs/reproducibility_ceiling_assessment_2026-06-12.md`
  - add a note that future ceiling claims should be based on side-by-side
    profile reports, not isolated parameter scans.
- `docs/PROJECT_STRUCTURE.md`
  - list the new comparison script.

## Acceptance Criteria

- `paper_public` remains the default in `generate_paper_figures_v2.py`.
- A user can run one command to compare `paper_public` and
  `ceiling_candidate` side by side.
- JSON output makes diagnostic assumptions explicit.
- Unit tests and compile checks pass.
- Docs explain that better numerical alignment in `ceiling_candidate` is
  evidence about under-specified paper details, not a paper-public default.
