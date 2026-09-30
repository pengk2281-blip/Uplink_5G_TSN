"""Constrained dynamic CG/GB diagnostic for Fig. 6/7.

This script does not train CMA-PPO.  It evaluates a small set of legal
paper-action candidates through the existing agent evaluation path so we can
separate "dynamic configuration may matter" from "static parameter fitting".
"""

from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[4]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path

import argparse
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from reproduction.assumptions import PAPER_TARGETS
from reproduction.diagnostics import rank_action_candidates
from reproduction.fig67 import compare_targets, make_sim_from_profile, paper_t_sub, scenario_devices
from reproduction.results import write_json
from reproduction.scoring import improvement_metrics, score_cases


ActionSet = List[Dict[str, int]]


class FixedActionAgent:
    """Minimal agent facade for the simulator's CMA-PPO evaluation path."""

    def __init__(self, action_set: ActionSet):
        self.action_set = action_set

    def select_actions(self, observations, deterministic: bool = True):
        # P5-1 fix: 3D action space {N_CTU, N_r, N_GB} (offset_head removed,
        # start_offset fixed to CG index i per Fig.3).
        return [np.zeros(3, dtype=int) for _ in self.action_set], [], 0.0

    def decode_actions(self, actions):
        return [dict(action) for action in self.action_set]


def candidate_action_sets() -> Dict[str, ActionSet]:
    """Small paper-action candidates; none replaces the paper-public default.

    P5-1 fix: action dicts use 3D space {N_CTU, N_r, N_GB}. The ``offset``
    key is omitted because start_offset is fixed to CG index i per Fig.3
    (project_cg_action_configs ignores any ``offset`` key).
    """
    return {
        "fig3_static_shape": [
            {"ctu": 4, "repetition": 4, "gb": 0},
            {"ctu": 3, "repetition": 3, "gb": 1},
            {"ctu": 2, "repetition": 2, "gb": 2},
            {"ctu": 1, "repetition": 1, "gb": 3},
        ],
        "balanced_ctu_fig3_gb": [
            {"ctu": 1, "repetition": 4, "gb": 0},
            {"ctu": 1, "repetition": 3, "gb": 1},
            {"ctu": 1, "repetition": 2, "gb": 2},
            {"ctu": 1, "repetition": 1, "gb": 3},
        ],
        "gb_shift_to_late_cgs": [
            {"ctu": 4, "repetition": 4, "gb": 0},
            {"ctu": 3, "repetition": 3, "gb": 2},
            {"ctu": 2, "repetition": 2, "gb": 3},
            {"ctu": 1, "repetition": 1, "gb": 4},
        ],
    }


def run_action_candidate(
    name: str,
    action_set: ActionSet,
    *,
    num_subframes: int,
    eval_runs: int,
    seed: int,
    profile: str,
    projection_mode: str,
    peak_window_mode: str,
    peak_window_half_width: int,
    quiet: bool = True,
) -> Dict[str, Any]:
    """Evaluate one fixed action set against the four Fig. 6/7 targets."""
    agent = FixedActionAgent(action_set)
    cases: Dict[str, Dict[str, Any]] = {}
    for case_index, ((distribution, scenario), spec) in enumerate(PAPER_TARGETS.items()):
        np.random.seed(seed + case_index)
        sim = make_sim_from_profile(
            scenario_devices(scenario),
            num_subframes,
            distribution,
            scenario,
            paper_t_sub(distribution, scenario),
            profile,
        )
        sim.params.cmappo_action_projection_mode = projection_mode
        if quiet:
            import contextlib
            import io

            with contextlib.redirect_stdout(io.StringIO()):
                results = sim.run_5g_side_comparison_with_agent(agent, num_runs=eval_runs)
        else:
            results = sim.run_5g_side_comparison_with_agent(agent, num_runs=eval_runs)
        metrics = improvement_metrics(results, peak_window_mode, peak_window_half_width)
        metric_name = str(spec["metric"])
        target = float(spec["target"])
        value = float(metrics[metric_name])
        cases[f"{distribution}_{scenario}"] = {
            "metric": metric_name,
            "value": value,
            "target": target,
            "abs_error": abs(value - target),
            "normalized_abs_error": abs(value - target) / abs(target) if target else abs(value),
        }
    return {
        "name": name,
        "track": "diagnostic_dynamic_action",
        "action_set": action_set,
        "cases": cases,
    }


def run_diagnostic(
    *,
    num_subframes: int,
    eval_runs: int,
    seed: int,
    profile: str = "paper_public",
    projection_mode: str = "paper_dynamic_repetition",
    peak_window_mode: str = "default",
    peak_window_half_width: int = 5,
    quiet: bool = True,
) -> Dict[str, Any]:
    """Run static baseline and constrained dynamic action candidates."""
    baseline = compare_targets(
        num_subframes=num_subframes,
        eval_runs=eval_runs,
        seed=seed,
        fig67_assumption_profile=profile,
        peak_window_mode=peak_window_mode,
        peak_window_half_width=peak_window_half_width,
        quiet=quiet,
        track="static",
    )
    candidates = [
        {
            "name": "static_paper_public",
            "track": "paper_public_static",
            "cases": baseline["cases"],
        }
    ]
    for name, action_set in candidate_action_sets().items():
        candidates.append(run_action_candidate(
            name,
            action_set,
            num_subframes=num_subframes,
            eval_runs=eval_runs,
            seed=seed,
            profile=profile,
            projection_mode=projection_mode,
            peak_window_mode=peak_window_mode,
            peak_window_half_width=peak_window_half_width,
            quiet=quiet,
        ))
    ranked = rank_action_candidates(candidates)
    return {
        "metadata": {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "script": "diagnose_cmappo_dynamic_constraints.py",
            "purpose": "constrained_dynamic_action_diagnostic",
            "interpretation": (
                "Diagnostic only. Uses legal CMA-PPO-style action sets to test "
                "whether paper-constrained dynamic configuration is a plausible "
                "next reproduction axis."
            ),
        },
        "config": {
            "profile": profile,
            "projection_mode": projection_mode,
            "peak_window_mode": peak_window_mode,
            "peak_window_half_width": peak_window_half_width,
            "num_subframes": num_subframes,
            "eval_runs": eval_runs,
            "seed": seed,
        },
        "ranking": [
            {
                "rank": index + 1,
                "name": row["name"],
                "track": row["track"],
                "normalized_l1": row["score"]["normalized_l1"],
            }
            for index, row in enumerate(ranked)
        ],
        "candidates": ranked,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run constrained dynamic CMA-PPO action diagnostics."
    )
    parser.add_argument("--num-subframes", type=int, default=80)
    parser.add_argument("--eval-runs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--profile", default="paper_public")
    parser.add_argument("--projection-mode", default="paper_dynamic_repetition")
    parser.add_argument("--peak-window-mode", default="default")
    parser.add_argument("--peak-window-half-width", type=int, default=5)
    parser.add_argument(
        "--output",
        default="artifacts/legacy_5g/results/cmappo_dynamic_constraint_diagnostic.json",
    )
    parser.add_argument("--quiet", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = run_diagnostic(
        num_subframes=args.num_subframes,
        eval_runs=args.eval_runs,
        seed=args.seed,
        profile=args.profile,
        projection_mode=args.projection_mode,
        peak_window_mode=args.peak_window_mode,
        peak_window_half_width=args.peak_window_half_width,
        quiet=args.quiet,
    )
    write_json(Path(args.output), report)
    print(f"Wrote constrained dynamic diagnostic to {args.output}")
    for row in report["ranking"][:5]:
        print(f"  #{row['rank']} {row['name']}: normalized_l1={row['normalized_l1']:.4f}")


if __name__ == "__main__":
    main()
