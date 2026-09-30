"""Shared Fig. 6/7 simulation orchestration.

Default track is "agent" (CMA-PPO with 3D action space {N_CTU, N_r, N_GB}, paper_dynamic_repetition).
This is the paper-faithful choice: the paper's "proposed scheme" = GB-enhanced MCG
framework + AoS-CQF + CMA-PPO (Abstract L36-40, Contribution 2 L190-201, Contribution 3
L203-209). The 24.02% core result (L2148-2150) comes from Fig.8 which extends Fig.6/7
with TSN side — all these use CMA-PPO-configured MCG. Fig.11/12 additionally compare
CMA-PPO vs CMA-DDQN convergence.

The "static" track (fixed MCG config, no agent) is retained as a fallback baseline
showing "fixed-config results without RL optimisation" and for diagnostics where
no trained agent model is available.
"""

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
from reproduction.core.simulation_v4 import FullSimulationV4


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


def _agent_model_path(scenario: str, distribution: str, models_dir) -> str:
    """Return the trained agent model path for a (scenario, distribution) pair."""
    from pathlib import Path
    models_dir = Path(models_dir)
    return str(models_dir / f"cmappo_{scenario}_{distribution}.pt")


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
    track: str = "agent",
    models_dir: str = "artifacts/legacy_5g/models",
    success_metric: str = "deadline_satisfied",
) -> Dict[str, float]:
    """Run one Fig. 6/7 target case and return improvement metrics.

    Round 30 revert (2026-07-19): default track reverted to "agent" based on
    empirical NormL1 comparison (1000sf, 3 runs):
      - R27 (agent + per-flow RTT): NormL1=0.2785 (BEST)
      - R30 (static + T_RTT=4):     NormL1=0.3968
      - R30 (agent + T_RTT=4):      NormL1=0.4188
    Static track gives PoH=16.33% (vs paper 40.13%) — GB capacity (6 CTU/sf
    with polling=1.0) is insufficient to reach paper targets without CMA-PPO
    dynamic N^GB_i configuration. Agent track gives PoH=36.67% (closest to
    paper 40.13%). The paper's L2079-2105 attribution to "GB retransmission
    mechanism" is technically correct — but the GB mechanism itself relies on
    CMA-PPO-configured N^GB_i to provide sufficient GB capacity. The paper's
    wording describes the mechanism (GB retransmission) not the configuration
    method (CMA-PPO), but both are needed for the +40.13% result. Therefore
    agent track is the paper-faithful choice for Fig.6/7.

    track="agent" (default): load trained CMA-PPO agent, use paper_dynamic_repetition
        (3D action space {N_CTU, N_r, N_GB}; P5-1 fix removed offset_head since
        start_offset is fixed to CG index i per Fig.3). Paper-faithful: the
        paper's GB retransmission mechanism requires CMA-PPO-configured N^GB_i
        to provide sufficient GB capacity (PoH 36.67% vs static 16.33%).
    track="static": fixed MCG config, no agent. Diagnostic baseline only.

    success_metric defaults to "deadline_satisfied" to match Eq.17 N_suc
        (decoded AND deadline-satisfied). Use "bs_decoded" for the legacy
        5G-side-only counting without deadline constraint.
    """
    np.random.seed(seed)
    sim = make_sim_from_profile(
        scenario_devices(scenario),
        num_subframes,
        distribution,
        scenario,
        paper_t_sub(distribution, scenario),
        fig67_assumption_profile,
    )

    if track == "agent":
        # Lazy import to keep fig67.py lightweight for static-only callers.
        from reproduction.core.cmappo_v3 import CMAPPOAgent, PPOConfig
        model_path = _agent_model_path(scenario, distribution, models_dir)
        from pathlib import Path
        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"track='agent' requires trained model at {model_path}. "
                f"Run reproduction/entrypoints/train_cmappo_aligned.py first, or use track='static'."
            )
        # Match training mode (3D action space per P5-1 fix).
        sim.params.cmappo_action_projection_mode = "paper_dynamic_repetition"
        config = PPOConfig()
        agent = CMAPPOAgent(config)
        agent.load(model_path)
        if quiet:
            with contextlib.redirect_stdout(io.StringIO()):
                results = sim.run_5g_side_comparison_with_agent(
                    agent, num_runs=eval_runs, success_metric=success_metric
                )
        else:
            results = sim.run_5g_side_comparison_with_agent(
                agent, num_runs=eval_runs, success_metric=success_metric
            )
    elif track == "static":
        if quiet:
            with contextlib.redirect_stdout(io.StringIO()):
                results = sim.run_5g_side_comparison(
                    num_runs=eval_runs,
                    success_metric=success_metric,
                    paired_framework_randomness=paired_framework_randomness,
                )
        else:
            results = sim.run_5g_side_comparison(
                num_runs=eval_runs,
                success_metric=success_metric,
                paired_framework_randomness=paired_framework_randomness,
            )
    else:
        raise ValueError(f"Unknown track={track!r}; expected 'agent' or 'static'.")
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
    track: str = "agent",
    models_dir: str = "artifacts/legacy_5g/models",
    success_metric: str = "deadline_satisfied",
) -> Dict:
    """Run the four public Fig. 6/7 targets for one assumption profile.

    Round 30 revert (2026-07-19): default track = "agent" (see run_case
    docstring for empirical NormL1 evidence: agent 0.2785 vs static 0.3968).
    """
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
            track=track,
            models_dir=models_dir,
            success_metric=success_metric,
        )
        metric_name = str(spec["metric"])
        target = float(spec["target"])
        value = float(metrics[metric_name])
        case_entry: Dict[str, float | str | None] = {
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
        if track == "agent":
            case_entry["model_path"] = _agent_model_path(scenario, distribution, models_dir)
        if spec.get("qualitative"):
            case_entry["qualitative"] = True
            if "paper_wording" in spec:
                case_entry["paper_wording"] = str(spec["paper_wording"])
        cases[f"{distribution}_{scenario}"] = case_entry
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
        "track": track,
        "cases": cases,
        "score": score_cases(cases),
    }
