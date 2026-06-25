"""Shared Fig. 6/7 simulation orchestration."""

from __future__ import annotations

from typing import Dict

import contextlib
import io
import numpy as np

from reproduction.assumptions import (
    DEFAULT_FIG67_ASSUMPTION_PROFILE,
    PAPER_SCG_TARGETS,
    PAPER_TARGETS,
    fig67_profile_metadata,
)
from reproduction.scoring import improvement_metrics, score_cases
from simulation_v4 import FullSimulationV4


def paper_t_sub(distribution: str, scenario: str) -> int:
    """Paper Fig. 5 uses M/T_sub with T_sub=1000 for light and heavy loads."""
    return 1000


def scenario_devices(scenario: str) -> int:
    """Return the paper's light/heavy device count."""
    return 10000 if scenario == "light" else 50000


def make_sim_from_profile(
    num_devices: int,
    num_subframes: int,
    distribution: str,
    scenario: str,
    t_sub: int,
    fig67_assumption_profile: str = DEFAULT_FIG67_ASSUMPTION_PROFILE,
) -> FullSimulationV4:
    """Build a Fig. 6/7 simulator using an explicit assumption profile."""
    profile = fig67_profile_metadata(fig67_assumption_profile)
    effective_devices = profile.get("num_devices_override") or num_devices
    sim = FullSimulationV4(
        num_devices=effective_devices,
        num_subframes=num_subframes,
        distribution=distribution,
        scenario=scenario,
        t_sub=t_sub,
        e2e_tsn_model="paper_theoretical",
        path_loss_model="paper_eta",
        path_loss_exponent=float(profile["path_loss_exponent"]),
        gb_eligibility_model="paper_algorithm",
    )
    sim.params.gb_polling_ctus_per_reserved_slot = float(
        profile["gb_polling_ctus_per_reserved_slot"]
    )
    sim.params.flow_type_probabilities = tuple(profile["flow_type_probabilities"])
    sim.params.ctu_allocation_mode = "shared"
    return sim


def run_case(
    distribution: str,
    scenario: str,
    num_subframes: int,
    eval_runs: int,
    seed: int,
    fig67_assumption_profile: str = DEFAULT_FIG67_ASSUMPTION_PROFILE,
    peak_window_mode: str = "default",
    peak_window_half_width: int = 5,
    paired_framework_randomness: bool = False,
    quiet: bool = True,
) -> Dict[str, float]:
    """Run one Fig. 6/7 target case and return improvement metrics."""
    np.random.seed(seed)
    sim = make_sim_from_profile(
        scenario_devices(scenario),
        num_subframes,
        distribution,
        scenario,
        paper_t_sub(distribution, scenario),
        fig67_assumption_profile,
    )
    if quiet:
        with contextlib.redirect_stdout(io.StringIO()):
            results = sim.run_5g_side_comparison(
                num_runs=eval_runs,
                paired_framework_randomness=paired_framework_randomness,
            )
    else:
        results = sim.run_5g_side_comparison(
            num_runs=eval_runs,
            paired_framework_randomness=paired_framework_randomness,
        )
    return improvement_metrics(results, peak_window_mode, peak_window_half_width)


def compare_targets(
    num_subframes: int,
    eval_runs: int,
    seed: int,
    fig67_assumption_profile: str = DEFAULT_FIG67_ASSUMPTION_PROFILE,
    peak_window_mode: str = "default",
    peak_window_half_width: int = 5,
    paired_framework_randomness: bool = False,
    quiet: bool = True,
) -> Dict:
    """Run the four public Fig. 6/7 targets for one assumption profile."""
    cases = {}
    for case_index, ((distribution, scenario), spec) in enumerate(PAPER_TARGETS.items()):
        metrics = run_case(
            distribution,
            scenario,
            num_subframes,
            eval_runs,
            seed + case_index,
            fig67_assumption_profile,
            peak_window_mode,
            peak_window_half_width,
            paired_framework_randomness,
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
        "cases": cases,
        "score": score_cases(cases),
    }
