"""Compare Fig. 6/7 reproduction profiles side by side."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from reproduction.assumptions import fig67_profile_metadata, validate_fig67_profile_for_figures
from reproduction.fig67 import compare_targets
from reproduction.results import write_json


DEFAULT_PROFILES = ("paper_public", "ceiling_candidate")
PUBLIC_PEAK_WINDOW_HALF_WIDTH = 5
DIAGNOSTIC_PEAK_WINDOW_HALF_WIDTH = 6


def _track_name(profile_metadata: Dict[str, Any]) -> str:
    return "paper_public" if profile_metadata.get("paper_public_default") else "diagnostic"


def _metadata_for_summary(summary: Dict[str, Any]) -> Dict[str, Any]:
    profile_name = str(summary["profile"])
    metadata = dict(summary.get("profile_metadata") or fig67_profile_metadata(profile_name))
    return metadata


def build_profile_report(
    summaries: List[Dict[str, Any]],
    *,
    profiles: List[str],
    num_subframes: int,
    eval_runs: int,
    seed: int,
    paired_framework_randomness: bool = False,
) -> Dict[str, Any]:
    """Build a side-by-side report for already-computed profile summaries."""
    profile_blocks: Dict[str, Any] = {}
    ranking: List[Dict[str, Any]] = []

    for summary in summaries:
        profile_name = str(summary["profile"])
        profile_metadata = _metadata_for_summary(summary)
        normalized_l1 = float(summary["score"]["normalized_l1"])
        track = _track_name(profile_metadata)
        profile_blocks[profile_name] = {
            "track": track,
            "paper_public_default": bool(profile_metadata.get("paper_public_default", False)),
            "unpublished_assumptions": list(profile_metadata.get("unpublished_assumptions", [])),
            "metadata": profile_metadata,
            "run_config": dict(summary.get("run_config", {})),
            "score": summary["score"],
            "cases": summary["cases"],
        }
        ranking.append(
            {
                "profile": profile_name,
                "track": track,
                "normalized_l1": normalized_l1,
            }
        )

    ranking.sort(key=lambda item: item["normalized_l1"])

    return {
        "metadata": {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "script": "compare_fig67_profiles.py",
            "purpose": "side_by_side_fig67_profile_comparison",
        },
        "config": {
            "profiles": list(profiles),
            "num_subframes": num_subframes,
            "eval_runs": eval_runs,
            "seed": seed,
            "paired_framework_randomness": paired_framework_randomness,
            "seed_policy": (
                "Profiles use the same base seed; compare_targets applies "
                "per-case seed offsets internally."
            ),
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
        default="artifacts/legacy_5g/results/fig67_profile_comparison.json",
        help="JSON output path.",
    )
    parser.add_argument(
        "--quiet",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Suppress simulator progress output.",
    )
    parser.add_argument(
        "--paired-framework-randomness",
        action="store_true",
        help=(
            "Diagnostic mode: start each framework from the same access/channel "
            "RNG state within a subframe. Disabled by default to preserve the "
            "paper-public Monte Carlo path."
        ),
    )
    return parser.parse_args()


def parse_profiles(profile_spec: str) -> List[str]:
    profiles = [item.strip() for item in profile_spec.split(",") if item.strip()]
    if not profiles:
        raise ValueError("At least one profile must be supplied.")
    return profiles


def profile_scoring_config(profile_metadata: Dict[str, Any]) -> Dict[str, Any]:
    """Return explicit scoring settings for a profile comparison run."""
    if profile_metadata.get("paper_public_default"):
        return {
            "peak_window_mode": "default",
            "peak_window_half_width": PUBLIC_PEAK_WINDOW_HALF_WIDTH,
        }
    return {
        "peak_window_mode": "actual_peak",
        "peak_window_half_width": DIAGNOSTIC_PEAK_WINDOW_HALF_WIDTH,
    }


def run_profiles(
    profiles: List[str],
    *,
    num_subframes: int,
    eval_runs: int,
    seed: int,
    paired_framework_randomness: bool = False,
    quiet: bool = True,
) -> List[Dict[str, Any]]:
    """Run profile comparisons against the same per-case random samples."""
    summaries: List[Dict[str, Any]] = []
    for profile_name in profiles:
        metadata = fig67_profile_metadata(profile_name)
        scoring_config = profile_scoring_config(metadata)
        validate_fig67_profile_for_figures(profile_name, {6})
        summary = compare_targets(
            num_subframes=num_subframes,
            eval_runs=eval_runs,
            seed=seed,
            fig67_assumption_profile=profile_name,
            peak_window_mode=scoring_config["peak_window_mode"],
            peak_window_half_width=scoring_config["peak_window_half_width"],
            paired_framework_randomness=paired_framework_randomness,
            quiet=quiet,
            track="static",
        )
        summary["profile_metadata"] = metadata
        summary["run_config"] = {
            "seed": seed,
            "num_subframes": num_subframes,
            "eval_runs": eval_runs,
            "paired_framework_randomness": paired_framework_randomness,
            **scoring_config,
        }
        summaries.append(summary)
    return summaries


def main() -> None:
    args = parse_args()
    profiles = parse_profiles(args.profiles)
    summaries = run_profiles(
        profiles,
        num_subframes=args.num_subframes,
        eval_runs=args.eval_runs,
        seed=args.seed,
        paired_framework_randomness=args.paired_framework_randomness,
        quiet=args.quiet,
    )
    report = build_profile_report(
        summaries,
        profiles=profiles,
        num_subframes=args.num_subframes,
        eval_runs=args.eval_runs,
        seed=args.seed,
        paired_framework_randomness=args.paired_framework_randomness,
    )
    write_json(Path(args.output), report)
    print(f"Wrote profile comparison to {args.output}")


if __name__ == "__main__":
    main()
