"""Agent-based Fig. 6/7 comparison using trained CMA-PPO agents."""

from __future__ import annotations

import contextlib
import io
from pathlib import Path
from typing import Dict

import numpy as np

from cmappo_v3 import CMAPPOAgent, PPOConfig
from reproduction.assumptions import PAPER_TARGETS, PAPER_SCG_TARGETS
from reproduction.fig67 import make_sim_from_profile, paper_t_sub, scenario_devices
from reproduction.scoring import improvement_metrics, score_cases


def _agent_model_path(scenario: str, distribution: str, models_dir: Path) -> Path:
    return models_dir / f"cmappo_{scenario}_{distribution}.pt"


def run_agent_case(
    distribution: str,
    scenario: str,
    num_subframes: int,
    eval_runs: int,
    seed: int,
    fig67_assumption_profile: str = "paper_public",
    peak_window_mode: str = "default",
    peak_window_half_width: int = 5,
    models_dir: Path = Path("models"),
    quiet: bool = True,
) -> Dict[str, float]:
    """Run one Fig. 6/7 target case with a trained CMA-PPO agent."""
    model_path = _agent_model_path(scenario, distribution, models_dir)
    if not model_path.exists():
        raise FileNotFoundError(f"Missing trained agent: {model_path}")

    np.random.seed(seed)
    sim = make_sim_from_profile(
        scenario_devices(scenario),
        num_subframes,
        distribution,
        scenario,
        paper_t_sub(distribution, scenario),
        fig67_assumption_profile,
    )

    config = PPOConfig()
    agent = CMAPPOAgent(config)
    agent.load(str(model_path))

    if quiet:
        with contextlib.redirect_stdout(io.StringIO()):
            results = sim.run_5g_side_comparison_with_agent(
                agent, num_runs=eval_runs
            )
    else:
        results = sim.run_5g_side_comparison_with_agent(
            agent, num_runs=eval_runs
        )
    return improvement_metrics(results, peak_window_mode, peak_window_half_width)


def compare_agent_targets(
    num_subframes: int,
    eval_runs: int,
    seed: int,
    fig67_assumption_profile: str = "paper_public",
    peak_window_mode: str = "default",
    peak_window_half_width: int = 5,
    models_dir: Path = Path("models"),
    quiet: bool = True,
) -> Dict:
    """Run the four public Fig. 6/7 targets with trained CMA-PPO agents."""
    cases = {}
    for case_index, ((distribution, scenario), spec) in enumerate(PAPER_TARGETS.items()):
        metrics = run_agent_case(
            distribution,
            scenario,
            num_subframes,
            eval_runs,
            seed + case_index,
            fig67_assumption_profile,
            peak_window_mode,
            peak_window_half_width,
            models_dir,
            quiet,
        )
        metric_name = str(spec["metric"])
        target = float(spec["target"])
        value = float(metrics[metric_name])
        cases[f"{distribution}_{scenario}"] = {
            "metric": metric_name,
            "value": value,
            "target": target,
            "abs_error": abs(value - target),
            "normalized_abs_error": abs(value - target) / abs(target) if target else abs(value),
            "peak_window": (
                [int(metrics["peak_window_lo"]), int(metrics["peak_window_hi"])]
                if metric_name == "peak"
                else None
            ),
            "model_path": str(_agent_model_path(scenario, distribution, models_dir)),
        }
        scg_spec = PAPER_SCG_TARGETS.get((distribution, scenario))
        if scg_spec:
            scg_metric_name = str(scg_spec["metric"])
            scg_target = float(scg_spec["target"])
            scg_value = float(metrics[scg_metric_name])
            baseline_value = (
                (1.0 + scg_value / 100.0) / (1.0 + value / 100.0)
                if (1.0 + value / 100.0) != 0.0
                else None
            )
            baseline_expected = (
                (1.0 + scg_target / 100.0) / (1.0 + target / 100.0)
                if (1.0 + target / 100.0) != 0.0
                else None
            )
            cases[f"{distribution}_{scenario}"].update({
                "secondary_scg_metric": scg_metric_name,
                "secondary_scg_value": scg_value,
                "secondary_scg_target": scg_target,
                "secondary_scg_abs_error": abs(scg_value - scg_target),
                "secondary_scg_normalized_abs_error": (
                    abs(scg_value - scg_target) / abs(scg_target)
                    if scg_target
                    else abs(scg_value)
                ),
                "secondary_scg_target_approximate": bool(
                    scg_spec.get("approximate", False)
                ),
                "baseline_mcg_over_scg_value": baseline_value,
                "baseline_mcg_over_scg_expected": baseline_expected,
            })
            if "evidence" in scg_spec:
                cases[f"{distribution}_{scenario}"]["secondary_scg_evidence"] = str(
                    scg_spec["evidence"]
                )

    return {
        "profile": fig67_assumption_profile,
        "track": "agent",
        "cases": cases,
        "score": score_cases(cases),
    }
