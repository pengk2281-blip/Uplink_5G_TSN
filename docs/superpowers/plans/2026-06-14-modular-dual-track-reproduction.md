# Modular Dual-Track Reproduction Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Extract shared reproduction helpers into a small `reproduction` package and add a documented dual-track Fig. 6/7 workflow without changing the paper-public default behavior.

**Architecture:** Keep core simulators in `system_model_v3.py`, `mcg_gf_noma_v3.py`, and `simulation_v4.py`. Move experiment-layer constants, grids, scoring, Fig. 6/7 orchestration, and JSON helpers into focused modules under `reproduction/`, then delegate existing CLI scripts to those modules.

**Tech Stack:** Python 3, `unittest`, NumPy, existing simulation scripts, JSON result files.

---

## File Structure

- Create `reproduction/__init__.py`: package marker and exported module list.
- Create `reproduction/assumptions.py`: Fig. 6/7 paper targets and assumption profile metadata.
- Create `reproduction/grids.py`: grid and selection parsers.
- Create `reproduction/scoring.py`: error metrics, peak-window selection, Fig. 6/7 case scoring.
- Create `reproduction/fig67.py`: profile-driven Fig. 6/7 simulator construction and four-target comparison.
- Create `reproduction/results.py`: JSON metadata and write helper.
- Modify `tests/test_paper_assumptions.py`: add behavior locks for the new package.
- Modify `generate_paper_figures_v2.py`: delegate Fig. 6/7 profile helpers and simulator construction to `reproduction`.
- Modify `scan_path_loss_eta.py`: import shared targets, grid parser, and scoring helper.
- Modify `scan_5g_sensitivity.py`: import shared grid and scoring helpers.
- Modify `scan_beta_peak_window.py`: import shared grid and scoring helpers.
- Modify `docs/PROJECT_STRUCTURE.md` and `docs/reproduction_workflow_2026-06-12.md`: document the new package and dual-track workflow.

## Task 1: Behavior-Locking Tests For New Package Interfaces

**Files:**
- Modify: `tests/test_paper_assumptions.py`
- Later create: `reproduction/assumptions.py`, `reproduction/grids.py`, `reproduction/scoring.py`

- [ ] **Step 1: Write failing tests**

Append these tests to `PaperAssumptionTests`:

```python
    def test_reproduction_package_exposes_fig67_profiles_and_aliases(self):
        from reproduction.assumptions import (
            PAPER_TARGETS,
            fig67_profile_metadata as shared_metadata,
            validate_fig67_profile_for_figures as shared_validate,
        )

        self.assertEqual(PAPER_TARGETS[("poisson", "heavy")]["target"], 40.13)
        self.assertEqual(shared_metadata("paper_public"), fig67_profile_metadata("paper_public"))
        self.assertEqual(
            shared_metadata("beta_peak_candidate"),
            shared_metadata("ceiling_candidate"),
        )
        self.assertFalse(shared_metadata("ceiling_candidate")["paper_public_default"])
        shared_validate("ceiling_candidate", {6})
        with self.assertRaises(ValueError):
            shared_validate("ceiling_candidate", {7})

    def test_reproduction_grid_helpers_match_existing_helpers(self):
        from reproduction.grids import (
            parse_float_grid as shared_float_grid,
            parse_flow_mix_grid as shared_flow_mix_grid,
            parse_injection_counts as shared_injection_counts,
            parse_int_grid as shared_int_grid,
            parse_window_half_widths as shared_window_half_widths,
        )

        self.assertEqual(shared_float_grid("1.0-2.0:0.5"), parse_float_grid("1.0-2.0:0.5"))
        self.assertEqual(shared_int_grid("1,3-5:1"), parse_int_grid("1,3-5:1"))
        self.assertEqual(
            shared_flow_mix_grid("0.3/0.6/0.1;0.2/0.7/0.1"),
            parse_flow_mix_grid("0.3/0.6/0.1;0.2/0.7/0.1"),
        )
        self.assertEqual(shared_window_half_widths("0,2-4:1"), parse_window_half_widths("0,2-4:1"))
        self.assertEqual(shared_injection_counts("5000-15000:5000"), [5000, 10000, 15000])

    def test_reproduction_scoring_matches_existing_peak_helpers(self):
        from reproduction.scoring import (
            improvement_metrics,
            normalized_abs_error as shared_normalized_abs_error,
            score_cases,
            select_peak_window as shared_select_peak_window,
        )

        results = {
            "flow_counts_avg": [1, 5, 9, 5, 1],
            "gb_enhanced_avg": [1, 2, 3, 10, 1],
            "mcg_no_gb_avg": [1, 2, 3, 5, 1],
            "peak_window": (0, 1),
        }
        self.assertAlmostEqual(shared_normalized_abs_error(80.0, 100.0), 0.2)
        self.assertEqual(shared_select_peak_window(results, "actual_peak", 1), (1, 4))
        self.assertEqual(improvement_metrics(results)["overall"], 100.0)
        scored = score_cases({
            "a": {"value": 80.0, "target": 100.0},
            "b": {"value": 10.0, "target": 20.0},
        })
        self.assertAlmostEqual(scored["absolute_l1"], 30.0)
        self.assertAlmostEqual(scored["normalized_l1"], 0.7)
```

- [ ] **Step 2: Run test to verify RED**

Run:

```powershell
python -m unittest tests.test_paper_assumptions
```

Expected: FAIL with `ModuleNotFoundError: No module named 'reproduction'`.

## Task 2: Add Core `reproduction` Helpers

**Files:**
- Create: `reproduction/__init__.py`
- Create: `reproduction/assumptions.py`
- Create: `reproduction/grids.py`
- Create: `reproduction/scoring.py`
- Test: `tests/test_paper_assumptions.py`

- [ ] **Step 1: Implement `reproduction/__init__.py`**

```python
"""Shared reproduction helpers for experiment orchestration."""

__all__ = [
    "assumptions",
    "grids",
    "scoring",
    "fig67",
    "results",
]
```

- [ ] **Step 2: Implement `reproduction/assumptions.py`**

Define `PAPER_TARGETS`, `fig67_profile_metadata(profile)`, and
`validate_fig67_profile_for_figures(profile, selected_figures)`. Include the
profiles `paper_public`, `ceiling_candidate`, and alias `beta_peak_candidate`.

- [ ] **Step 3: Implement `reproduction/grids.py`**

Define `parse_float_grid`, `parse_int_grid`, `parse_flow_mix_grid`,
`parse_injection_counts`, and `parse_window_half_widths`. Match existing parser
semantics exactly, including range reversal and validation errors.

- [ ] **Step 4: Implement `reproduction/scoring.py`**

Define:

```python
PEAK_WINDOW_MODES = ("default", "actual_peak", "oracle_improvement")
normalized_abs_error(value, target)
peak_window_indices(num_subframes, center, half_width)
window_improvement(results, lo, hi)
select_peak_window(results, peak_window_mode="default", peak_window_half_width=5)
improvement_metrics(results, peak_window_mode="default", peak_window_half_width=5)
score_cases(cases)
```

- [ ] **Step 5: Run test to verify GREEN**

Run:

```powershell
python -m unittest tests.test_paper_assumptions
```

Expected: PASS.

## Task 3: Delegate Existing Helper Functions To Shared Modules

**Files:**
- Modify: `generate_paper_figures_v2.py`
- Modify: `scan_path_loss_eta.py`
- Modify: `scan_5g_sensitivity.py`
- Modify: `scan_beta_peak_window.py`
- Test: `tests/test_paper_assumptions.py`

- [ ] **Step 1: Replace duplicated imports**

In `generate_paper_figures_v2.py`, import:

```python
from reproduction.assumptions import (
    DEFAULT_FIG67_ASSUMPTION_PROFILE,
    FIG67_ASSUMPTION_PROFILES,
    fig67_profile_metadata,
    validate_fig67_profile_for_figures,
)
from reproduction.grids import parse_injection_counts
```

Remove local duplicate definitions for those imported names.

- [ ] **Step 2: Delegate scan helpers**

In `scan_path_loss_eta.py`, import:

```python
from reproduction.assumptions import PAPER_TARGETS
from reproduction.grids import parse_float_grid
from reproduction.scoring import improvement_metrics as _improvement_metrics
from reproduction.scoring import normalized_abs_error
```

In `scan_5g_sensitivity.py`, import:

```python
from reproduction.grids import parse_flow_mix_grid, parse_int_grid
from reproduction.scoring import (
    PEAK_WINDOW_MODES,
    improvement_metrics as _improvement_metrics,
    score_cases,
    select_peak_window,
)
```

In `scan_beta_peak_window.py`, import:

```python
from reproduction.grids import parse_flow_mix_grid, parse_int_grid, parse_window_half_widths
from reproduction.scoring import normalized_abs_error, peak_window_indices
```

Remove duplicate local implementations only after tests are green.

- [ ] **Step 3: Run behavior tests**

Run:

```powershell
python -m unittest tests.test_paper_assumptions
```

Expected: PASS.

## Task 4: Add Profile-Driven Fig. 6/7 Orchestration

**Files:**
- Create: `reproduction/fig67.py`
- Modify: `generate_paper_figures_v2.py`
- Test: `tests/test_paper_assumptions.py`

- [ ] **Step 1: Add failing test for shared simulator construction**

Add:

```python
    def test_reproduction_fig67_make_sim_from_profile_matches_existing_make_sim(self):
        from reproduction.fig67 import make_sim_from_profile

        shared = make_sim_from_profile(10000, 5, "beta", "light", 1000, "paper_public")
        existing = make_sim(10000, 5, "beta", "light", 1000, "paper_public")
        self.assertEqual(shared.params.path_loss_exponent, existing.params.path_loss_exponent)
        self.assertEqual(
            shared.params.gb_polling_ctus_per_reserved_slot,
            existing.params.gb_polling_ctus_per_reserved_slot,
        )
        self.assertEqual(shared.params.flow_type_probabilities, existing.params.flow_type_probabilities)
```

Run `python -m unittest tests.test_paper_assumptions`.

Expected: FAIL with missing `reproduction.fig67`.

- [ ] **Step 2: Implement `reproduction/fig67.py`**

Define `scenario_devices`, `paper_t_sub`, and `make_sim_from_profile` using
`FullSimulationV4` and `fig67_profile_metadata`.

- [ ] **Step 3: Delegate `generate_paper_figures_v2.make_sim`**

Change local `make_sim(...)` to return `make_sim_from_profile(...)`.

- [ ] **Step 4: Run tests**

Run:

```powershell
python -m unittest tests.test_paper_assumptions
```

Expected: PASS.

## Task 5: Add Consistent Result Metadata And Dual-Track Summary Support

**Files:**
- Create: `reproduction/results.py`
- Modify: `scan_5g_sensitivity.py`
- Test: `tests/test_paper_assumptions.py`

- [ ] **Step 1: Add failing metadata test**

Add:

```python
    def test_reproduction_results_metadata_marks_non_public_profiles(self):
        from reproduction.results import build_result_metadata

        metadata = build_result_metadata(
            profile="ceiling_candidate",
            num_subframes=120,
            eval_runs=2,
            seed=42,
            peak_window_mode="actual_peak",
            peak_window_half_width=6,
        )
        self.assertEqual(metadata["profile"], "ceiling_candidate")
        self.assertFalse(metadata["paper_public_default"])
        self.assertIn("eta", metadata["unpublished_assumptions"])
```

Run `python -m unittest tests.test_paper_assumptions`.

Expected: FAIL with missing `reproduction.results`.

- [ ] **Step 2: Implement `reproduction/results.py`**

Define `build_result_metadata(...)` and `write_json(path, payload)`.

- [ ] **Step 3: Update `scan_5g_sensitivity.py` output**

Add metadata fields to scan output:

```python
"metadata": build_result_metadata(
    profile="paper_public",
    num_subframes=num_subframes,
    eval_runs=eval_runs,
    seed=base_seed,
    peak_window_mode=peak_window_mode,
    peak_window_half_width=peak_window_half_width,
)
```

Keep the existing top-level fields intact.

- [ ] **Step 4: Run tests**

Run:

```powershell
python -m unittest tests.test_paper_assumptions
```

Expected: PASS.

## Task 6: Documentation And Verification

**Files:**
- Modify: `docs/PROJECT_STRUCTURE.md`
- Modify: `docs/reproduction_workflow_2026-06-12.md`

- [ ] **Step 1: Document `reproduction/` package**

Add a section under project structure explaining the new package modules and
that core simulator files remain source-of-truth for model mechanics.

- [ ] **Step 2: Document dual-track workflow**

Add commands for:

```powershell
python scan_5g_sensitivity.py --etas 4.0 --gb-polling-ctus 1 --flow-mixes "0.3/0.6/0.1" --num-subframes 40 --eval-runs 1 --seed 42 --output results/5g_sensitivity_modular_public_smoke.json
python generate_paper_figures_v2.py --mode all --figures 6 --skip-training --num-subframes 200 --eval-runs 2 --fig67-assumption-profile ceiling_candidate --results-dir results --results-file paper_fig6_ceiling_candidate.pkl --output-dir figures_fig6_ceiling_candidate
```

- [ ] **Step 3: Run final verification**

Run:

```powershell
python -m unittest tests.test_paper_assumptions
python -m py_compile generate_paper_figures_v2.py simulation_v4.py mcg_gf_noma_v3.py system_model_v3.py scan_path_loss_eta.py scan_5g_sensitivity.py scan_beta_peak_window.py probe_agent_fig67.py tests/test_paper_assumptions.py reproduction/__init__.py reproduction/assumptions.py reproduction/grids.py reproduction/scoring.py reproduction/fig67.py reproduction/results.py
```

Expected: tests PASS and py_compile exits 0.

- [ ] **Step 4: Run smoke scan**

Run:

```powershell
python scan_5g_sensitivity.py --etas 4.0 --gb-polling-ctus 1 --flow-mixes "0.3/0.6/0.1" --num-subframes 40 --eval-runs 1 --seed 42 --output results/5g_sensitivity_modular_smoke.json
```

Expected: exit 0 and output JSON contains `metadata.profile = "paper_public"`.
