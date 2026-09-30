"""Diagnostic Fig. 6/7 probe using trained CMA-PPO agents.

This is intentionally separate from the paper figure generator. The paper text
does not clearly state that Fig. 6/7 used a trained policy, so this probe tests
whether existing trained agents can explain the remaining mismatch without
changing the public-information default path.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

from reproduction.core.cmappo_v3 import CMAPPOAgent, PPOConfig
from scan_path_loss_eta import PAPER_TARGETS, normalized_abs_error
from reproduction.core.simulation_v4 import FullSimulationV4


def agent_model_path(scenario: str, distribution: str, models_dir: Path = Path("artifacts/legacy_5g/models")) -> Path:
    return models_dir / f"cmappo_{scenario}_{distribution}.pt"


def improvement_metrics(results: Dict) -> Dict[str, float]:
    gb = np.asarray(results["gb_enhanced_avg"], dtype=float)
    mcg = np.asarray(results["mcg_no_gb_avg"], dtype=float)
    overall = float((gb.sum() - mcg.sum()) / mcg.sum() * 100.0) if mcg.sum() > 0 else 0.0

    lo, hi = results.get("peak_window", (0, len(gb)))
    gb_peak = gb[lo:hi].mean()
    mcg_peak = mcg[lo:hi].mean()
    peak = float((gb_peak - mcg_peak) / mcg_peak * 100.0) if mcg_peak > 0 else 0.0
    return {"overall": overall, "peak": peak}


def load_agent(model_path: Path) -> CMAPPOAgent:
    config = PPOConfig()
    agent = CMAPPOAgent(config)
    agent.load(str(model_path))
    return agent


def run_agent_case(
    distribution: str,
    scenario: str,
    num_subframes: int,
    eval_runs: int,
    seed: int,
    models_dir: Path,
    quiet: bool = True,
) -> Dict:
    model_path = agent_model_path(scenario, distribution, models_dir)
    if not model_path.exists():
        raise FileNotFoundError(f"Missing trained agent model: {model_path}")

    np.random.seed(seed)
    num_devices = 10000 if scenario == "light" else 50000
    sim = FullSimulationV4(
        num_devices=num_devices,
        num_subframes=num_subframes,
        distribution=distribution,
        scenario=scenario,
        t_sub=1000,
    )
    agent = load_agent(model_path)

    if quiet:
        with contextlib.redirect_stdout(io.StringIO()):
            results = sim.run_5g_side_comparison_with_agent(agent, num_runs=eval_runs)
    else:
        results = sim.run_5g_side_comparison_with_agent(agent, num_runs=eval_runs)
    return results


def score_case(value: float, target: float) -> Dict[str, float]:
    return {
        "value": value,
        "target": target,
        "abs_error": abs(value - target),
        "normalized_abs_error": normalized_abs_error(value, target),
    }


def run_probe(
    num_subframes: int,
    eval_runs: int,
    seed: int,
    models_dir: Path,
    quiet: bool = True,
) -> Dict:
    cases = {}
    absolute_l1 = 0.0
    normalized_l1 = 0.0
    for case_index, ((distribution, scenario), spec) in enumerate(PAPER_TARGETS.items()):
        results = run_agent_case(
            distribution,
            scenario,
            num_subframes,
            eval_runs,
            seed + case_index,
            models_dir,
            quiet,
        )
        metrics = improvement_metrics(results)
        metric_name = str(spec["metric"])
        target = float(spec["target"])
        value = float(metrics[metric_name])
        scored = {
            "metric": metric_name,
            **score_case(value, target),
            "model_path": str(agent_model_path(scenario, distribution, models_dir)),
        }
        absolute_l1 += scored["abs_error"]
        normalized_l1 += scored["normalized_abs_error"]
        cases[f"{distribution}_{scenario}"] = scored

    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "probe_type": "trained_agent_diagnostic_not_paper_default",
        "num_subframes": num_subframes,
        "eval_runs": eval_runs,
        "seed": seed,
        "models_dir": str(models_dir),
        "absolute_l1": absolute_l1,
        "normalized_l1": normalized_l1,
        "targets": {f"{d}_{s}": spec for (d, s), spec in PAPER_TARGETS.items()},
        "cases": cases,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Probe Fig. 6/7 with trained CMA-PPO agents.")
    parser.add_argument("--num-subframes", type=int, default=80)
    parser.add_argument("--eval-runs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--models-dir", type=Path, default=Path("artifacts/legacy_5g/models"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/legacy_5g/results/agent_fig67_probe.json"))
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_probe(
        args.num_subframes,
        args.eval_runs,
        args.seed,
        args.models_dir,
        quiet=not args.verbose,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(
        f"Agent diagnostic normalized_l1={result['normalized_l1']:.4f} "
        f"absolute_l1={result['absolute_l1']:.2f}"
    )
    print(f"Wrote {args.output.resolve()}")


if __name__ == "__main__":
    main()
