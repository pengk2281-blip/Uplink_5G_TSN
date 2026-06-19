"""Compare Fig. 6/7 static vs CMA-PPO agent side by side."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from reproduction.fig67 import compare_targets
from reproduction.fig67_agent import compare_agent_targets


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare Fig. 6/7 static vs CMA-PPO agent."
    )
    parser.add_argument("--num-subframes", type=int, default=120)
    parser.add_argument("--eval-runs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--profile", default="paper_public")
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument(
        "--output",
        default="results/fig67_agent_comparison.json",
        help="JSON output path.",
    )
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    quiet = not args.verbose

    # Static comparison
    print("Running static comparison...")
    static = compare_targets(
        num_subframes=args.num_subframes,
        eval_runs=args.eval_runs,
        seed=args.seed,
        fig67_assumption_profile=args.profile,
        peak_window_mode="default",
        peak_window_half_width=5,
        quiet=quiet,
    )

    # Agent comparison
    print("Running agent comparison...")
    agent = compare_agent_targets(
        num_subframes=args.num_subframes,
        eval_runs=args.eval_runs,
        seed=args.seed,
        fig67_assumption_profile=args.profile,
        peak_window_mode="default",
        peak_window_half_width=5,
        models_dir=args.models_dir,
        quiet=quiet,
    )

    report = {
        "metadata": {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "script": "compare_fig67_agent.py",
            "purpose": "static_vs_agent_fig67_comparison",
        },
        "config": {
            "profile": args.profile,
            "num_subframes": args.num_subframes,
            "eval_runs": args.eval_runs,
            "seed": args.seed,
            "models_dir": str(args.models_dir),
        },
        "ranking": [
            {"track": "static", "normalized_l1": static["score"]["normalized_l1"]},
            {"track": "agent", "normalized_l1": agent["score"]["normalized_l1"]},
        ],
        "tracks": {
            "static": {
                "score": static["score"],
                "cases": static["cases"],
            },
            "agent": {
                "score": agent["score"],
                "cases": agent["cases"],
            },
        },
    }
    report["ranking"].sort(key=lambda item: item["normalized_l1"])

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\nStatic  normalized_l1={static['score']['normalized_l1']:.4f}")
    print(f"Agent   normalized_l1={agent['score']['normalized_l1']:.4f}")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
