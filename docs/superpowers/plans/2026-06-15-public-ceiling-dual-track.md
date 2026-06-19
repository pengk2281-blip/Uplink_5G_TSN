# Public Ceiling Dual-Track Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a side-by-side Fig. 6/7 comparison workflow that preserves the `paper_public` default while exposing `ceiling_candidate` as a clearly marked diagnostic track.

**Architecture:** Keep simulator behavior unchanged. Add a thin experiment/reporting layer that calls existing `reproduction.fig67.compare_targets`, ranks profile summaries, and writes JSON with explicit interpretation metadata.

The report should also preserve secondary GB-vs-SCG diagnostics from the paper
text when available. These diagnostics are not part of the primary score, but
they help identify whether residual mismatch comes from GB behavior, SCG
baseline behavior, or MCG no-GB baseline behavior.

Add paired-framework randomness only as an explicit diagnostic switch. The
default report must preserve the paper-public Monte Carlo path because the
paired diagnostic does not improve current alignment with the visible paper
targets.

**Tech Stack:** Python standard library, existing `reproduction` package, `unittest`, PowerShell verification commands.

---

### Task 1: Add Profile Comparison Tests

**Files:**
- Modify: `tests/test_paper_assumptions.py`

- [ ] **Step 1: Write tests for pure aggregation behavior**

Add tests that use synthetic profile summaries instead of running the simulator:

```python
from compare_fig67_profiles import build_profile_report


def test_profile_report_ranks_by_normalized_l1(self):
    summaries = [
        {
            "profile": "paper_public",
            "profile_metadata": {
                "paper_public_default": True,
                "unpublished_assumptions": [],
            },
            "score": {"normalized_l1": 1.25},
            "cases": [],
        },
        {
            "profile": "ceiling_candidate",
            "profile_metadata": {
                "paper_public_default": False,
                "unpublished_assumptions": ["eta"],
            },
            "score": {"normalized_l1": 0.75},
            "cases": [],
        },
    ]

    report = build_profile_report(
        summaries,
        profiles=["paper_public", "ceiling_candidate"],
        num_subframes=40,
        eval_runs=1,
        seed=42,
    )

    self.assertEqual(
        [entry["profile"] for entry in report["ranking"]],
        ["ceiling_candidate", "paper_public"],
    )
    self.assertFalse(report["profiles"]["ceiling_candidate"]["paper_public_default"])
    self.assertEqual(report["profiles"]["paper_public"]["track"], "paper_public")
    self.assertEqual(report["profiles"]["ceiling_candidate"]["track"], "diagnostic")
```

- [ ] **Step 2: Run test to verify it fails before implementation**

Run:

```powershell
python -m unittest tests.test_paper_assumptions
```

Expected: FAIL because `compare_fig67_profiles` does not exist yet.

### Task 2: Add Profile Comparison Script

**Files:**
- Create: `compare_fig67_profiles.py`

- [ ] **Step 1: Implement the pure report builder**

Create `compare_fig67_profiles.py` with:

```python
"""Compare Fig. 6/7 reproduction profiles side by side."""

from __future__ import annotations

import argparse
from typing import Any

from reproduction.assumptions import get_assumption_profile, validate_profile_for_figures
from reproduction.fig67 import compare_targets
from reproduction.results import build_result_metadata, write_json


DEFAULT_PROFILES = ("paper_public", "ceiling_candidate")


def _track_name(profile_metadata: dict[str, Any]) -> str:
    return "paper_public" if profile_metadata.get("paper_public_default") else "diagnostic"


def build_profile_report(
    summaries: list[dict[str, Any]],
    *,
    profiles: list[str],
    num_subframes: int,
    eval_runs: int,
    seed: int,
) -> dict[str, Any]:
    profile_blocks: dict[str, Any] = {}
    ranking: list[dict[str, Any]] = []

    for summary in summaries:
        profile_name = summary["profile"]
        profile_metadata = dict(summary.get("profile_metadata", {}))
        normalized_l1 = float(summary["score"]["normalized_l1"])
        profile_blocks[profile_name] = {
            "track": _track_name(profile_metadata),
            "paper_public_default": bool(profile_metadata.get("paper_public_default", False)),
            "unpublished_assumptions": list(profile_metadata.get("unpublished_assumptions", [])),
            "metadata": profile_metadata,
            "score": summary["score"],
            "cases": summary["cases"],
        }
        ranking.append(
            {
                "profile": profile_name,
                "track": profile_blocks[profile_name]["track"],
                "normalized_l1": normalized_l1,
            }
        )

    ranking.sort(key=lambda item: item["normalized_l1"])

    return {
        "metadata": build_result_metadata(
            script="compare_fig67_profiles.py",
            num_subframes=num_subframes,
            eval_runs=eval_runs,
            seed=seed,
        ),
        "config": {
            "profiles": list(profiles),
            "num_subframes": num_subframes,
            "eval_runs": eval_runs,
            "seed": seed,
        },
        "interpretation": {
            "paper_public": (
                "Clean default track using paper-public assumptions. This remains "
                "the default for figure generation."
            ),
            "diagnostic": (
                "Non-default track for plausible under-specified assumptions. "
                "Better numerical alignment here is evidence about the public "
                "reproduction ceiling, not a claimed paper parameter set."
            ),
        },
        "ranking": ranking,
        "profiles": profile_blocks,
    }
```

- [ ] **Step 2: Implement CLI execution**

Append:

```python

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare Fig. 6/7 paper-public and ceiling-candidate profiles."
    )
    parser.add_argument(
        "--profiles",
        default=",".join(DEFAULT_PROFILES),
        help="Comma-separated assumption profiles to compare.",
    )
    parser.add_argument("--num-subframes", type=int, default=120)
    parser.add_argument("--eval-runs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        default="results/fig67_profile_comparison.json",
        help="JSON output path.",
    )
    return parser.parse_args()


def run_profiles(
    profiles: list[str],
    *,
    num_subframes: int,
    eval_runs: int,
    seed: int,
) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for profile_name in profiles:
        profile = get_assumption_profile(profile_name)
        validate_profile_for_figures(profile.name, ["6"])
        summary = compare_targets(
            profile.name,
            num_subframes=num_subframes,
            eval_runs=eval_runs,
            seed=seed,
            peak_window_mode="actual_peak" if not profile.paper_public_default else "default",
            peak_window_half_width=6 if not profile.paper_public_default else 5,
        )
        summaries.append(summary)
    return summaries


def main() -> None:
    args = parse_args()
    profiles = [item.strip() for item in args.profiles.split(",") if item.strip()]
    summaries = run_profiles(
        profiles,
        num_subframes=args.num_subframes,
        eval_runs=args.eval_runs,
        seed=args.seed,
    )
    report = build_profile_report(
        summaries,
        profiles=profiles,
        num_subframes=args.num_subframes,
        eval_runs=args.eval_runs,
        seed=args.seed,
    )
    write_json(args.output, report)
    print(f"Wrote profile comparison to {args.output}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Run unit tests**

Run:

```powershell
python -m unittest tests.test_paper_assumptions
```

Expected: PASS.

### Task 3: Update Documentation

**Files:**
- Modify: `docs/reproduction_workflow_2026-06-12.md`
- Modify: `docs/reproducibility_ceiling_assessment_2026-06-12.md`
- Modify: `docs/PROJECT_STRUCTURE.md`

- [ ] **Step 1: Add workflow command**

Add this command to the Fig. 6/7 workflow section:

```powershell
python compare_fig67_profiles.py --profiles paper_public,ceiling_candidate --num-subframes 120 --eval-runs 2 --seed 42 --output results/fig67_profile_comparison.json
```

Explain that this is the preferred diagnostic before interpreting isolated
parameter scans.

- [ ] **Step 2: Add ceiling-assessment note**

Add a note that ceiling claims should reference side-by-side profile comparison
reports, because isolated Beta-heavy improvements can worsen other Fig. 6/7
targets.

- [ ] **Step 3: Add project-structure entry**

Add `compare_fig67_profiles.py` as the side-by-side Fig. 6/7 profile comparison
entrypoint.

### Task 4: Verify And Commit

**Files:**
- Test: `tests/test_paper_assumptions.py`
- Test: `compare_fig67_profiles.py`

- [ ] **Step 1: Run tests**

Run:

```powershell
python -m unittest tests.test_paper_assumptions
```

Expected: all tests pass.

- [ ] **Step 2: Run compile checks**

Run:

```powershell
python -m py_compile compare_fig67_profiles.py generate_paper_figures_v2.py simulation_v4.py mcg_gf_noma_v3.py system_model_v3.py scan_path_loss_eta.py scan_5g_sensitivity.py scan_beta_peak_window.py probe_agent_fig67.py tests\test_paper_assumptions.py reproduction\__init__.py reproduction\assumptions.py reproduction\grids.py reproduction\scoring.py reproduction\fig67.py reproduction\results.py
```

Expected: no output and exit code 0.

- [ ] **Step 3: Run a small smoke comparison**

Run:

```powershell
python compare_fig67_profiles.py --profiles paper_public,ceiling_candidate --num-subframes 20 --eval-runs 1 --seed 42 --output results/fig67_profile_comparison_smoke.json
```

Expected: JSON file written under `results/`.

- [ ] **Step 4: Inspect git status**

Run:

```powershell
git status --short
```

Expected: source, test, and docs files modified; generated `results/*.json`
ignored.

- [ ] **Step 5: Commit**

Run:

```powershell
git add compare_fig67_profiles.py tests/test_paper_assumptions.py docs/PROJECT_STRUCTURE.md docs/reproduction_workflow_2026-06-12.md docs/reproducibility_ceiling_assessment_2026-06-12.md docs/superpowers/specs/2026-06-15-public-ceiling-dual-track-design.md docs/superpowers/plans/2026-06-15-public-ceiling-dual-track.md
git commit -m "feat: compare fig67 reproduction profiles"
```
