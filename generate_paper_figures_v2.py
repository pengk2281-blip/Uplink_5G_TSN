"""
Generate paper-style figures for the 5G-TSN reproduction project.

This script is intentionally thin around the core simulators:
- Fig. 5 uses the paper arrival models.
- Fig. 6/7 call FullSimulationV4.run_5g_side_comparison with Monte Carlo runs.
- Fig. 8 evaluates the six schemes shown in the paper figure.
- Fig. 9/10 simulate TSN injection over 1000 subframes, not one overloaded batch.
- Fig. 11/12 plot the four Beta/Poisson CMA-DDQN/CMA-PPO reward curves.
"""

from __future__ import annotations

import argparse
import copy
import json
import pickle
import random
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from system_model_v3 import FLOW_CONFIGS, Flow, FlowType, SystemParameters, create_system
from mcg_gf_noma_v3 import create_mcg_frameworks
try:
    from reproduction.assumptions import (
        DEFAULT_FIG67_ASSUMPTION_PROFILE,
        FIG67_ASSUMPTION_PROFILES,
        fig67_profile_metadata,
        validate_fig67_profile_for_figures,
    )
    from reproduction.fig67 import make_sim_from_profile
    from reproduction.grids import parse_injection_counts
except ImportError:
    # ---- Inline fallbacks (mirror reproduction/ for standalone use) ----
    DEFAULT_FIG67_ASSUMPTION_PROFILE = "paper_public"
    FIG67_ASSUMPTION_PROFILES = (
        "paper_public",
        "beta_peak_candidate",
        "ceiling_candidate",
    )

    def fig67_profile_metadata(profile: str) -> Dict[str, Any]:
        if profile == "paper_public":
            return {
                "profile": "paper_public",
                "paper_public_default": True,
                "path_loss_exponent": 4.0,
                "gb_polling_ctus_per_reserved_slot": 2.0,
                "flow_type_probabilities": (0.3, 0.6, 0.1),
                "peak_window_interpretation": (
                    "paper_peak mode: actual flow peak centered on max flow-count subframe"
                ),
                "unpublished_assumptions": ["eta"],
                "evidence": (
                    "The paper gives FSPL in Eq.(7) and uses L_m^{-eta} in Eq.(8), "
                    "but does not publish eta. The paper_public profile keeps a "
                    "conservative fixed eta=4.0 and records eta as unpublished."
                ),
            }
        if profile in ("beta_peak_candidate", "ceiling_candidate"):
            return {
                "profile": profile,
                "paper_public_default": False,
                "path_loss_exponent": 2.0,
                "gb_polling_ctus_per_reserved_slot": 3,
                "flow_type_probabilities": (0.3, 0.6, 0.1),
                "peak_window_interpretation": "actual flow-peak sensitivity candidate",
                "unpublished_assumptions": [
                    "eta",
                    "effective GB polling CTUs after control overhead",
                    "exact Beta peak extraction rule",
                ],
                "scope": "Fig. 6/Beta diagnostic only",
                "evidence": "Diagnostic candidate.",
            }
        raise ValueError(f"Unknown Fig. 6/7 assumption profile: {profile}")

    def validate_fig67_profile_for_figures(
        profile: str, selected_figures: Set[int]
    ) -> None:
        fig67_profile_metadata(profile)
        if profile in ("beta_peak_candidate", "ceiling_candidate") and 7 in selected_figures:
            raise ValueError(
                f"{profile} is validated only as a Fig. 6/Beta diagnostic. "
                "It must not be used as a global Fig. 6/7 reproduction profile."
            )

    def make_sim_from_profile(
        num_devices, num_subframes, distribution, scenario, t_sub,
        fig67_assumption_profile=DEFAULT_FIG67_ASSUMPTION_PROFILE,
    ):
        profile = fig67_profile_metadata(fig67_assumption_profile)
        sim = FullSimulationV4(
            num_devices=num_devices,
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
        sim.params.flow_type_probabilities = tuple(
            profile["flow_type_probabilities"]
        )
        sim.params.ctu_allocation_mode = "shared"
        return sim

    def parse_injection_counts(selection: str) -> List[int]:
        counts: List[int] = []
        for item in selection.split(","):
            token = item.strip()
            if not token:
                continue
            if "-" in token:
                if ":" in token:
                    span, step_text = token.split(":", 1)
                    step = int(step_text)
                else:
                    span, step = token, 5000
                start_text, end_text = span.split("-", 1)
                start, end = int(start_text), int(end_text)
                if start > end:
                    start, end = end, start
                if step <= 0:
                    raise ValueError("Range step must be positive.")
                counts.extend(range(start, end + 1, step))
            else:
                counts.append(int(token))
        if not counts or any(c <= 0 for c in counts):
            raise ValueError("Injection counts must be positive integers.")
        return counts

from simulation_v4 import (
    AoSScheduler,
    FlowGenerator,
    FullSimulationV4,
    StandardCQFScheduler,
    TSNNetwork,
    _clone_flows,
    paper_aos_gate_allows,
)


plt.style.use("seaborn-v0_8-paper")
matplotlib.rcParams["font.sans-serif"] = ["Times New Roman", "SimHei"]
matplotlib.rcParams["axes.unicode_minus"] = False
matplotlib.rcParams["font.size"] = 12

COLORS = {
    "gb_enhanced": "#1f77b4",
    "mcg_no_gb": "#d62728",
    "scg": "#2ca02c",
    "poisson": "#9467bd",
}

DEFAULT_SEED = 42
DEFAULT_SUBFRAMES = 1000
PAPER_INJECTION_COUNTS = list(range(5000, 60001, 5000))
DEFAULT_RESULTS_DIR = Path("results")
DEFAULT_RESULTS_NAME = "paper_figures_results.pkl"
ALL_FIGURES = set(range(5, 13))


def cqf_gate_alignment_slots(params: SystemParameters) -> int:
    """CQF alignment delay for Fig. 8's theoretical E2E check.

    Fig. 8 is described as a regime where TSN forwarding capacity is not yet
    the bottleneck; the paper uses Fig. 9/10 to expose CQF vs AoS scheduling
    under injected-flow pressure. Therefore Fig. 8 should not add an extra
    CQF-only queue penalty beyond the theoretical hop latency.
    """
    return 0


def aos_gate_saving_slots(params: SystemParameters) -> int:
    """Diagnostic theoretical gate-wait saving.

    The production Fig. 8 path no longer uses a hand-written AoS slot saving.
    It runs finite gateway injection instead, so any AoS/CQF difference comes
    from Algorithm 3 admission and Eq. (16b) capacity competition.
    """
    return 0


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def paper_t_sub(distribution: str, scenario: str) -> int:
    """Paper Fig. 5 uses M/T_sub with T_sub=1000 for light and heavy loads."""
    return 1000


def scenario_devices(scenario: str) -> int:
    return 10000 if scenario == "light" else 50000


def make_sim(
    num_devices: int,
    num_subframes: int,
    distribution: str,
    scenario: str,
    t_sub: int,
    fig67_assumption_profile: str = DEFAULT_FIG67_ASSUMPTION_PROFILE,
) -> FullSimulationV4:
    return make_sim_from_profile(
        num_devices,
        num_subframes,
        distribution,
        scenario,
        t_sub,
        fig67_assumption_profile,
    )


# ---------------------------------------------------------------------------
# Fig. 5
# ---------------------------------------------------------------------------


def run_fig5_data(num_subframes: int = DEFAULT_SUBFRAMES) -> Dict[str, List[int]]:
    print("\nSimulating Fig. 5 data: arrival flow distributions")
    params, channel_model, _, _ = create_system()

    fg_light_beta = FlowGenerator(params, channel_model, 10000, "beta", 1000)
    fg_heavy_beta = FlowGenerator(params, channel_model, 50000, "beta", 1000)
    fg_light_poisson = FlowGenerator(params, channel_model, 10000, "poisson", 1000)
    fg_heavy_poisson = FlowGenerator(params, channel_model, 50000, "poisson", 1000)

    light_beta, heavy_beta = [], []
    light_poisson, heavy_poisson = [], []
    for sf in range(num_subframes):
        light_beta.append(len(fg_light_beta.generate_flows(sf, num_subframes)))
        heavy_beta.append(len(fg_heavy_beta.generate_flows(sf, num_subframes)))
        light_poisson.append(len(fg_light_poisson.generate_flows(sf, num_subframes)))
        heavy_poisson.append(len(fg_heavy_poisson.generate_flows(sf, num_subframes)))

    return {
        "light_beta": light_beta,
        "heavy_beta": heavy_beta,
        "light_poisson": light_poisson,
        "heavy_poisson": heavy_poisson,
    }


def plot_fig5_from_data(output_dir: Path, fig5_data: Dict[str, List[int]]) -> None:
    print("\nPlotting Fig. 5: arrival flow distributions")
    fig, ax = plt.subplots(figsize=(7, 5))
    x = range(len(fig5_data["light_beta"]))
    
    # Plot according to paper styles
    ax.plot(x, fig5_data["light_beta"], color="#1f77b4", linestyle="-", linewidth=2.5, label="Light, Beta")
    ax.plot(x, fig5_data["heavy_beta"], color="#1f77b4", linestyle="--", linewidth=2.5, label="Heavy, Beta")
    ax.plot(x, fig5_data["light_poisson"], color="#ff7f0e", linestyle="-", linewidth=2.0, alpha=0.9, label="Light, Poisson")
    ax.plot(x, fig5_data["heavy_poisson"], color="#ff7f0e", linestyle="--", linewidth=2.0, alpha=0.9, label="Heavy, Poisson")

    ax.set_xlabel("Subframe index")
    ax.set_ylabel("Number of active devices")
    ax.legend(fontsize=10, loc="upper right")
    ax.grid(False)

    plt.tight_layout()
    plt.savefig(output_dir / "fig5_flow_distributions.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_fig5(output_dir: Path, num_subframes: int = DEFAULT_SUBFRAMES) -> None:
    plot_fig5_from_data(output_dir, run_fig5_data(num_subframes))


# ---------------------------------------------------------------------------
# Fig. 6/7
# ---------------------------------------------------------------------------


def run_5g_for_figure(
    distribution: str,
    scenario: str,
    num_subframes: int,
    num_runs: int,
    fig67_assumption_profile: str = DEFAULT_FIG67_ASSUMPTION_PROFILE,
) -> Dict:
    num_devices = scenario_devices(scenario)
    sim = make_sim(
        num_devices=num_devices,
        num_subframes=num_subframes,
        distribution=distribution,
        scenario=scenario,
        t_sub=paper_t_sub(distribution, scenario),
        fig67_assumption_profile=fig67_assumption_profile,
    )
    raw = sim.run_5g_side_comparison(num_runs=num_runs)
    result = {
        "gb_enhanced": raw["gb_enhanced_avg"],
        "mcg_no_gb": raw["mcg_no_gb_avg"],
        "scg": raw["scg_avg"],
        "flow_counts": raw["flow_counts_avg"],
        "assumption_profile": fig67_profile_metadata(fig67_assumption_profile),
        "raw": raw,
    }
    return result


def smooth_curve(values: List[float], window: int = 21) -> List[float]:
    """Centered moving average used only for paper-style line rendering."""
    arr = np.asarray(values, dtype=float)
    if window <= 1 or len(arr) < 3:
        return arr.tolist()
    window = min(window, len(arr))
    if window % 2 == 0:
        window -= 1
    if window <= 1:
        return arr.tolist()
    pad = window // 2
    padded = np.pad(arr, (pad, pad), mode="edge")
    kernel = np.ones(window, dtype=float) / window
    return np.convolve(padded, kernel, mode="valid").tolist()


def fig67_smoothing_window(distribution: str) -> int:
    """Paper-style rendering that preserves the simulator's natural jitter."""
    return 1


def plot_fig6_7(
    output_dir: Path,
    distribution: str,
    fig_num: int,
    light_results: Dict,
    heavy_results: Dict,
) -> None:
    print(f"\nPlotting Fig. {fig_num}: 5G side, {distribution}")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    panels = [
        (axes[0], light_results, "Light access scenario (10000 devices)"),
        (axes[1], heavy_results, "Heavy access scenario (50000 devices)"),
    ]
    for ax, results, title in panels:
        x = list(range(len(results["gb_enhanced"])))
        smooth_window = fig67_smoothing_window(distribution)
        ax.plot(x, smooth_curve(results["gb_enhanced"], smooth_window), color=COLORS["gb_enhanced"], linewidth=2, label="GB-enhanced MCG-GF-NOMA")
        ax.plot(x, smooth_curve(results["mcg_no_gb"], smooth_window), color=COLORS["mcg_no_gb"], linewidth=2, label="MCG-GF-NOMA")
        ax.plot(x, smooth_curve(results["scg"], smooth_window), color=COLORS["scg"], linewidth=2, label="SCG-GF-NOMA")
        ax.set_xlabel("Subframe index")
        ax.set_ylabel("Number of successfully transmitted flows")
        ax.set_title(title)
        ax.set_ylim(bottom=0)
        ax.legend(fontsize=9)
        ax.grid(False)

    plt.tight_layout()
    plt.savefig(output_dir / f"fig{fig_num}_5g_side_{distribution}.png", dpi=300, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# Fig. 8
# ---------------------------------------------------------------------------


FIG8_SCHEMES = [
    ("scg_cqf", "SCG+CQF", "scg", "cqf", "#2ca02c", "////"),
    ("scg_aos_cqf", "SCG+AoS+CQF", "scg", "aos_cqf", "#2ca02c", "\\\\\\\\"),
    ("mcg_cqf", "MCG+CQF", "mcg_no_gb", "cqf", "#d62728", "////"),
    ("mcg_aos_cqf", "MCG+AoS+CQF", "mcg_no_gb", "aos_cqf", "#d62728", "\\\\\\\\"),
    ("proposed_cqf", "Proposed+CQF", "gb_enhanced", "cqf", "#1f77b4", "////"),
    ("proposed_aos_cqf", "Proposed+AoS+CQF", "gb_enhanced", "aos_cqf", "#1f77b4", "\\\\\\\\"),
]

def _best_transmission_results(results) -> Dict[int, object]:
    best = {}
    for result in results:
        if not result.success:
            continue
        current = best.get(result.flow_id)
        if current is None or result.latency_slots < current.latency_slots:
            best[result.flow_id] = result
    return best


def theoretical_tsn_delay_slots(flow: Flow) -> int:
    """Eq. (10) TSN delay from the paper's hop_m value."""
    if flow.path is not None:
        return max(1, len(flow.path) - 1)
    return max(1, int(flow.hop_count or 1))


def _paper_e2e_count(
    flows: List[Flow],
    transmission_results,
    params: SystemParameters,
    scheduler: str,
) -> int:
    """Diagnostic theoretical E2E count after 5G transmission.

    This is kept for audits only. Fig. 8 uses the finite gateway-injection
    scheduler below so that AoS+CQF and CQF can differ through Algorithm 3
    admission and Eq. (16b) capacity competition, not through a fitted offset.
    """
    best = _best_transmission_results(transmission_results)
    flow_by_id = {flow.flow_id: flow for flow in flows}
    for result in best.values():
        snapshot = getattr(result, "flow_snapshot", None)
        if snapshot is not None and result.flow_id not in flow_by_id:
            flow_by_id[result.flow_id] = snapshot

    ok = 0
    cqf_extra_slots = cqf_gate_alignment_slots(params) if scheduler == "cqf" else 0
    for flow_id, result in best.items():
        flow = flow_by_id.get(flow_id)
        if flow is None:
            continue

        tsn_delay_slots = theoretical_tsn_delay_slots(flow)
        if scheduler in {"aos_cqf", "aos"}:
            tsn_delay_slots = max(0, tsn_delay_slots - aos_gate_saving_slots(params))
        total_latency_ms = (
            result.latency_slots + tsn_delay_slots + cqf_extra_slots
        ) * params.slot_duration_ms

        if scheduler in {"aos_cqf", "aos"}:
            # Algorithm 3 / Eq. (13): AoS-enhanced PSFP only injects flows
            # whose 5G latency plus theoretical TSN delay can meet deadline,
            # then the admitted flows are still forwarded by CQF.
            aos_cqf_latency_ms = (result.latency_slots + tsn_delay_slots) * params.slot_duration_ms
            if aos_cqf_latency_ms <= flow.deadline:
                ok += 1
        else:
            # Plain CQF has no AoS deadline gate and can pay a ping-pong
            # alignment wait before entering the forwarding cycle.
            if total_latency_ms <= flow.deadline:
                ok += 1
    return ok


def _fig8_tsn_flow_from_result(params: SystemParameters, result) -> Flow | None:
    flow = getattr(result, "flow_snapshot", None)
    if flow is None or not result.success:
        return None

    generation_slot = int(round(flow.generation_time / params.slot_duration_ms))
    entry_slot = generation_slot + int(result.latency_slots)
    remaining_deadline_ms = flow.deadline - result.latency_slots * params.slot_duration_ms
    if remaining_deadline_ms <= 0:
        return None

    tsn_flow = copy.deepcopy(flow)
    tsn_flow.generation_time = entry_slot * params.slot_duration_ms
    tsn_flow.deadline = remaining_deadline_ms
    tsn_flow.deadline_slots = int(np.ceil(remaining_deadline_ms / params.slot_duration_ms))
    tsn_flow.is_received_at_bs = True
    tsn_flow.is_received_at_dest = False
    tsn_flow.aos = 0
    hop_count = max(1, min(int(tsn_flow.hop_count or 1), params.tsn_num_switches - 1))
    tsn_flow.path = list(range(hop_count + 1))
    return tsn_flow


def _add_fig8_tsn_arrivals(
    arrivals: List[List[Flow]],
    params: SystemParameters,
    transmission_results,
) -> None:
    best = _best_transmission_results(transmission_results)
    for result in best.values():
        tsn_flow = _fig8_tsn_flow_from_result(params, result)
        if tsn_flow is None:
            continue
        entry_slot = int(round(tsn_flow.generation_time / params.slot_duration_ms))
        entry_subframe = entry_slot // params.T_frame
        if 0 <= entry_subframe < len(arrivals):
            arrivals[entry_subframe].append(tsn_flow)


def _fig8_tsn_success_count(
    params: SystemParameters,
    arrivals: List[List[Flow]],
    scheduler: str,
) -> float:
    arrivals_copy = [[copy.deepcopy(flow) for flow in batch] for batch in arrivals]
    return _simulate_tsn_scheduler(
        params,
        arrivals_copy,
        scheduler,
        preserve_arrival_slot=True,
        carry_gateway_pending=True,
        aos_priority_order=False,
        # Fig. 8 mixes 5G-TSN flows over a 7-switch TSN graph. Eq. (16b) is a
        # per-link constraint, so use two effective gateway egress links here.
        # Fig. 9/10 keep the single-ingress stress-test capacity.
        gateway_capacity_multiplier=2,
    )["success"]


def run_fig8_schemes(
    distribution: str,
    scenario: str,
    num_subframes: int,
    num_runs: int,
) -> Dict[str, List[float]]:
    num_devices = scenario_devices(scenario)
    params, channel_model, frame_structure, sic_decoder = create_system()
    params.gb_eligibility_model = "paper_algorithm"
    params.path_loss_model = "paper_eta"

    per_scheme_runs = {scheme_id: [] for scheme_id, *_ in FIG8_SCHEMES}

    for run in range(num_runs):
        print(f"  Fig.8 {scenario}-{distribution}: run {run + 1}/{num_runs}")
        frameworks = create_mcg_frameworks(params, channel_model, frame_structure, sic_decoder)
        fg = FlowGenerator(params, channel_model, num_devices, distribution, paper_t_sub(distribution, scenario))
        access_arrivals = {
            access_key: [[] for _ in range(num_subframes)]
            for access_key in ("scg", "mcg_no_gb", "gb_enhanced")
        }

        for sf in range(num_subframes):
            flows_data = fg.generate_flows(sf, num_subframes)
            if not flows_data:
                continue
            devices, flows = zip(*flows_data)
            devices = list(devices)
            flows = list(flows)

            for access_key in ("scg", "mcg_no_gb", "gb_enhanced"):
                flows_copy = _clone_flows(flows)
                tx_results, _ = frameworks[access_key].process_subframe(devices, flows_copy, sf)
                _add_fig8_tsn_arrivals(
                    access_arrivals[access_key],
                    params,
                    tx_results,
                )

        scheme_counts = {}
        for scheme_id, _, access_key, scheduler, _, _ in FIG8_SCHEMES:
            scheme_counts[scheme_id] = _fig8_tsn_success_count(
                params,
                access_arrivals[access_key],
                scheduler,
            )

        for scheme_id in per_scheme_runs:
            per_scheme_runs[scheme_id].append(scheme_counts[scheme_id])

    return per_scheme_runs


def plot_fig8(output_dir: Path, e2e_data: Dict[str, Dict[str, List[float]]]) -> None:
    print("\nPlotting Fig. 8: 5G-TSN E2E comparison")
    scenarios = ["light_beta", "light_poisson", "heavy_beta", "heavy_poisson"]
    labels = ["Light, Beta", "Light, Poisson", "Heavy, Beta", "Heavy, Poisson"]
    x = np.arange(len(scenarios))
    width = 0.12

    fig, ax = plt.subplots(figsize=(12, 7))
    for i, (scheme_id, label, _, _, color, hatch) in enumerate(FIG8_SCHEMES):
        vals = [float(np.mean(e2e_data[scenario][scheme_id])) for scenario in scenarios]
        bars = ax.bar(
            x + (i - 2.5) * width,
            vals,
            width,
            label=label,
            color=color,
            hatch=hatch,
            edgecolor="black",
            linewidth=0.7,
        )

    ax.set_xlabel("Scenario")
    ax.set_ylabel("Number of successfully transmitted flows")
    ax.set_title("Fig. 8: Number of successfully transmitted flows over 5G-TSN network")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(False)
    plt.tight_layout()
    plt.savefig(output_dir / "fig8_5g_tsn_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# Fig. 9/10
# ---------------------------------------------------------------------------


from reproduction.fig910 import (
    DEFAULT_GATEWAY_AOS_MODEL,
    DEFAULT_FIG910_ASSUMPTION_PROFILE,
    FIG910_ASSUMPTION_PROFILES,
    GATEWAY_AOS_MODELS,
    TSN_GROUPS,
    UTILIZATION_MODE_IDS,
    arrival_counts as _arrival_counts,
    build_tsn_arrivals as _build_tsn_arrivals,
    gateway_aos_slots,
    make_tsn_flow as _make_tsn_flow,
    order_aos_admitted as _order_aos_admitted,
    simulate_tsn_scheduler as _simulate_tsn_scheduler,
    tsn_hop_slots as _tsn_hop_slots,
    utilization_modes as _utilization_modes,
    resolve_fig910_assumption_profile,
    run_tsn_per_flow_type,
)


def plot_fig9(output_dir: Path, tsn_data: Dict) -> None:
    print("\nPlotting Fig. 9: TSN success count")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    panels = [
        ("cl_la", "Closed-loop control and level alarm scenario"),
        ("es_cl", "Closed-loop control and emergency stop scenario"),
    ]
    for idx, (group_name, title) in enumerate(panels):
        ax = axes[idx]
        d = tsn_data[group_name]
        x = d["injection_counts"]
        ax.plot(x, d["beta"]["cqf_success"], "r-o", linewidth=2.5, markersize=5, label="CQF, Beta", alpha=0.7, zorder=2)
        ax.plot(x, d["poisson"]["cqf_success"], "r--s", linewidth=2.5, markersize=5, label="CQF, Poisson", alpha=0.7, zorder=2)
        ax.plot(x, d["beta"]["aos_cqf_success"], "b-o", linewidth=1.5, markersize=4, label="AoS+CQF, Beta", alpha=0.9, zorder=3)
        ax.plot(x, d["poisson"]["aos_cqf_success"], "b--s", linewidth=1.5, markersize=4, label="AoS+CQF, Poisson", alpha=0.9, zorder=3)
        ax.set_xlabel("Number of TSN side injected flows")
        ax.set_ylabel("Number of successfully transmitted flows")
        ax.set_title(f"({chr(97 + idx)}) {title}")
        ax.legend(fontsize=8)
        ax.grid(False)
    plt.tight_layout()
    plt.savefig(output_dir / "fig9_injection_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()


def _utilization_series(data: Dict, scheduler_prefix: str, mode: str) -> List[float]:
    mode_key = f"{scheduler_prefix}_utilization_modes"
    if mode_key in data and mode in data[mode_key]:
        return data[mode_key][mode]
    return data[f"{scheduler_prefix}_utilization"]


def plot_fig10(output_dir: Path, tsn_data: Dict, utilization_mode: str = "queue_occupied") -> None:
    print(f"\nPlotting Fig. 10: TSN latency and utilization ({utilization_mode})")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    panels = [
        ("cl_la", "closed-loop control and level alarm scenario"),
        ("es_cl", "closed-loop control and emergency stop scenario"),
    ]
    for idx, (group_name, title) in enumerate(panels):
        d = tsn_data[group_name]
        x = d["injection_counts"]

        ax = axes[0][idx]
        ax.plot(x, d["beta"]["cqf_latency"], "r-o", linewidth=2.5, markersize=5, label="CQF, Beta", alpha=0.7, zorder=2)
        ax.plot(x, d["poisson"]["cqf_latency"], "r--s", linewidth=2.5, markersize=5, label="CQF, Poisson", alpha=0.7, zorder=2)
        ax.plot(x, d["beta"]["aos_cqf_latency"], "b-o", linewidth=1.5, markersize=4, label="AoS+CQF, Beta", alpha=0.9, zorder=3)
        ax.plot(x, d["poisson"]["aos_cqf_latency"], "b--s", linewidth=1.5, markersize=4, label="AoS+CQF, Poisson", alpha=0.9, zorder=3)
        ax.set_xlabel("Number of TSN side injected flows")
        ax.set_ylabel("Average latency (us)")
        ax.set_title(f"({chr(97 + idx)}) Average latency under {title}")
        ax.legend(fontsize=8)
        ax.grid(False)

        ax = axes[1][idx]
        ax.plot(x, _utilization_series(d["beta"], "cqf", utilization_mode), "r-o", linewidth=2.5, markersize=5, label="CQF, Beta", alpha=0.7, zorder=2)
        ax.plot(x, _utilization_series(d["poisson"], "cqf", utilization_mode), "r--s", linewidth=2.5, markersize=5, label="CQF, Poisson", alpha=0.7, zorder=2)
        ax.plot(x, _utilization_series(d["beta"], "aos_cqf", utilization_mode), "b-o", linewidth=1.5, markersize=4, label="AoS+CQF, Beta", alpha=0.9, zorder=3)
        ax.plot(x, _utilization_series(d["poisson"], "aos_cqf", utilization_mode), "b--s", linewidth=1.5, markersize=4, label="AoS+CQF, Poisson", alpha=0.9, zorder=3)
        ax.set_xlabel("Number of TSN side injected flows")
        ax.set_ylabel("Effective utilization rate (%)")
        ax.set_title(f"({chr(99 + idx)}) Effective utilization rate under {title}")
        ax.legend(fontsize=8)
        ax.grid(False)

    plt.tight_layout()
    plt.savefig(output_dir / "fig10_latency_utilization.png", dpi=300, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# Fig. 11/12
# ---------------------------------------------------------------------------


def run_training_curves(
    scenario: str,
    num_subframes: int,
    train_episodes: int,
    train_eval_runs: int,
    reward_mode: str = "fiveg_deadline",
    action_projection_mode: str = "static_mcg_slots",
) -> Dict[str, Dict]:
    num_devices = scenario_devices(scenario)
    curves = {}
    for distribution in ("beta", "poisson"):
        print(f"\nTraining Fig. 11/12 curve: {scenario}-{distribution}")
        model_path = Path("models") / f"cmappo_{scenario}_{distribution}.pt"
        had_existing_model = model_path.exists()
        existing_model_bytes = model_path.read_bytes() if had_existing_model else None
        sim = make_sim(
            num_devices=num_devices,
            num_subframes=num_subframes,
            distribution=distribution,
            scenario=scenario,
            t_sub=paper_t_sub(distribution, scenario),
        )
        try:
            curves[distribution] = sim.run_cma_ppo_training(
                num_episodes=train_episodes,
                total_subframes=num_subframes,
                auto_evaluate=False,
                num_eval_runs=train_eval_runs,
                reward_mode=reward_mode,
                action_projection_mode=action_projection_mode,
            )
            curves[distribution]["num_subframes"] = num_subframes
        finally:
            if had_existing_model:
                model_path.parent.mkdir(exist_ok=True)
                model_path.write_bytes(existing_model_bytes)
            elif model_path.exists():
                model_path.unlink()
    return curves


def _average_reward_curve(results: Dict, key: str, window: int = 7) -> List[float]:
    scale = float(results.get("num_subframes", DEFAULT_SUBFRAMES) or DEFAULT_SUBFRAMES)
    rewards = np.asarray(results[key], dtype=float) / scale
    if len(rewards) <= 1 or window <= 1:
        return rewards.tolist()
    smoothed = []
    for i in range(len(rewards)):
        lo = max(0, i - window + 1)
        smoothed.append(float(np.mean(rewards[lo:i + 1])))
    return smoothed


def _paper_reward_series(results: Dict, key: str) -> Tuple[List[int], List[float]]:
    episodes = list(results["episodes"])
    values = _average_reward_curve(results, key)
    if not episodes:
        return [], []
    if episodes[0] != 0:
        episodes = [0] + episodes
        values = [0.0] + values
    else:
        values[0] = 0.0
    return episodes, values


def plot_fig11_12(output_dir: Path, scenario: str, fig_num: int, curves: Dict[str, Dict]) -> None:
    print(f"\nPlotting Fig. {fig_num}: CMA-PPO convergence, {scenario}")
    fig, ax = plt.subplots(figsize=(8, 5))
    beta = curves["beta"]
    poisson = curves["poisson"]

    x, y = _paper_reward_series(beta, "ddqn_rewards")
    ax.plot(x, y, color="#d62728", linewidth=2, label="MCG-GF-NOMA, CMA-DDQN, Beta")
    x, y = _paper_reward_series(beta, "cmappo_rewards")
    ax.plot(x, y, color="#1f77b4", linewidth=2, label="Proposed, CMA-PPO, Beta")
    x, y = _paper_reward_series(poisson, "ddqn_rewards")
    ax.plot(x, y, color="#ff7f0e", linewidth=2, label="MCG-GF-NOMA, CMA-DDQN, Poisson")
    x, y = _paper_reward_series(poisson, "cmappo_rewards")
    ax.plot(x, y, color="#9467bd", linewidth=2, label="Proposed, CMA-PPO, Poisson")
    ax.set_xlabel("Episode index")
    ax.set_ylabel("Average rewards")
    ax.set_title(f"Fig. {fig_num}: Rewards of different algorithms in {scenario} access scenario")
    ax.legend(fontsize=9)
    ax.grid(False)

    plt.tight_layout()
    plt.savefig(output_dir / f"fig{fig_num}_convergence_{scenario}.png", dpi=300, bbox_inches="tight")
    plt.close()


def resolve_results_path(results_dir: Path, results_file: Path) -> Path:
    if results_file.is_absolute():
        return results_file
    return results_dir / results_file


def parse_figure_selection(selection: str) -> Set[int]:
    if selection.lower() == "all":
        return set(ALL_FIGURES)

    selected: Set[int] = set()
    for item in selection.split(","):
        token = item.strip()
        if not token:
            continue
        if "-" in token:
            start_text, end_text = token.split("-", 1)
            start, end = int(start_text), int(end_text)
            if start > end:
                start, end = end, start
            selected.update(range(start, end + 1))
        else:
            selected.add(int(token))

    invalid = sorted(selected - ALL_FIGURES)
    if invalid:
        raise ValueError(f"Unsupported figure numbers: {invalid}. Use figures 5-12.")
    if not selected:
        raise ValueError("No figures selected.")
    return selected


def build_result_package(
    args: argparse.Namespace,
    injection_counts: List[int],
    selected_figures: Set[int],
    existing_package: Dict[str, Any] | None = None,
    results_path: Path | None = None,
) -> Dict[str, Any]:
    """Run the simulation side and return reusable plotting inputs.

    When *existing_package* is provided, fields that are not in
    *selected_figures* are carried forward so that re-running a subset
    of figures does not discard previously simulated data.
    """
    seed_all(args.seed)
    if existing_package is not None and existing_package.get("schema_version") == 1:
        package = existing_package
    else:
        package = {
            "fig5": None,
            "fig6_7": {},
            "fig8": {},
            "fig9_10": None,
            "fig11_12": {},
        }
    package["schema_version"] = 1
    package["generated_at"] = datetime.now().isoformat(timespec="seconds")
    package["config"] = {
        "num_subframes": args.num_subframes,
        "eval_runs": args.eval_runs,
        "tsn_trials": args.tsn_trials,
        "utilization_mode": args.utilization_mode,
        "psfp_metering_alpha": args.psfp_metering_alpha,
        "gateway_aos_model": args.gateway_aos_model,
        "fig910_assumption_profile": args.fig910_profile_metadata,
        "train_episodes": args.train_episodes,
        "train_eval_runs": args.train_eval_runs,
        "skip_training": args.skip_training,
        "seed": args.seed,
        "smoke": args.smoke,
        "injection_counts": injection_counts,
        "selected_figures": sorted(selected_figures),
        "fig67_assumption_profile": fig67_profile_metadata(args.fig67_assumption_profile),
    }

    def _checkpoint(msg):
        if results_path is not None:
            print(f"  [checkpoint] {msg}, saving...", flush=True)
            save_result_package(package, results_path)
        else:
            print(f"  [checkpoint] {msg}", flush=True)

    if 5 in selected_figures:
        package["fig5"] = run_fig5_data(args.num_subframes)
        _checkpoint("Fig.5 done")

    if 6 in selected_figures:
        package["fig6_7"]["beta"] = {
            "light": run_5g_for_figure(
                "beta",
                "light",
                args.num_subframes,
                args.eval_runs,
                args.fig67_assumption_profile,
            ),
            "heavy": run_5g_for_figure(
                "beta",
                "heavy",
                args.num_subframes,
                args.eval_runs,
                args.fig67_assumption_profile,
            ),
        }
        _checkpoint("Fig.6 done")

    if 7 in selected_figures:
        package["fig6_7"]["poisson"] = {
            "light": run_5g_for_figure(
                "poisson",
                "light",
                args.num_subframes,
                args.eval_runs,
                args.fig67_assumption_profile,
            ),
            "heavy": run_5g_for_figure(
                "poisson",
                "heavy",
                args.num_subframes,
                args.eval_runs,
                args.fig67_assumption_profile,
            ),
        }
        _checkpoint("Fig.7 done")

    if 8 in selected_figures:
        for scenario in ("light", "heavy"):
            for distribution in ("beta", "poisson"):
                key = f"{scenario}_{distribution}"
                package["fig8"][key] = run_fig8_schemes(
                    distribution,
                    scenario,
                    args.num_subframes,
                    args.eval_runs,
                )
        _checkpoint("Fig.8 done")

    if 9 in selected_figures or 10 in selected_figures:
        params, _, _, _ = create_system()
        package["fig9_10"] = run_tsn_per_flow_type(
            params,
            injection_counts,
            args.num_subframes,
            args.tsn_trials,
            args.psfp_metering_alpha,
            args.gateway_aos_model,
        )
        _checkpoint("Fig.9/10 done")

    if not args.skip_training:
        for fig_num, scenario in ((11, "light"), (12, "heavy")):
            if fig_num not in selected_figures:
                continue
            package["fig11_12"][scenario] = run_training_curves(
                scenario=scenario,
                num_subframes=args.num_subframes,
                train_episodes=args.train_episodes,
                train_eval_runs=args.train_eval_runs,
                reward_mode=args.cmappo_reward_mode,
                action_projection_mode=args.cmappo_action_projection_mode,
            )
        _checkpoint("Fig.11/12 done")

    return package


def save_result_package(package: Dict[str, Any], results_path: Path) -> None:
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with results_path.open("wb") as f:
        pickle.dump(package, f, protocol=pickle.HIGHEST_PROTOCOL)

    metadata = {
        "schema_version": package.get("schema_version"),
        "generated_at": package.get("generated_at"),
        "config": package.get("config", {}),
        "results_file": str(results_path.resolve()),
    }
    with results_path.with_suffix(".json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    if package.get("fig9_10") is not None:
        summary = {"modes": list(UTILIZATION_MODE_IDS), "groups": {}}
        for group_name, group in package["fig9_10"].items():
            summary["groups"][group_name] = {"injection_counts": group["injection_counts"]}
            for distribution in ("beta", "poisson"):
                d = group[distribution]
                summary["groups"][group_name][distribution] = {
                    "cqf": d.get("cqf_utilization_modes", {}),
                    "aos_cqf": d.get("aos_cqf_utilization_modes", {}),
                }
        with results_path.with_name(results_path.stem + "_utilization_modes.json").open(
            "w", encoding="utf-8"
        ) as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)


def load_result_package(results_path: Path) -> Dict[str, Any]:
    with results_path.open("rb") as f:
        package = pickle.load(f)
    if package.get("schema_version") != 1:
        raise ValueError(f"Unsupported result package schema: {package.get('schema_version')}")
    return package


def build_plot_metadata(
    selected_figures: Set[int],
    output_dir: Path | str,
    results_path: Path | str | None,
    utilization_mode: str,
    gateway_aos_model: str | None = None,
    fig910_assumption_profile: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Record the plotting choices used to turn saved data into figure files."""
    includes_fig910 = bool({9, 10} & selected_figures)
    return {
        "plotted_at": datetime.now().isoformat(timespec="seconds"),
        "selected_figures": sorted(int(fig) for fig in selected_figures),
        "output_dir": str(output_dir),
        "source_results_file": str(results_path) if results_path is not None else None,
        "fig10_utilization_mode": utilization_mode if 10 in selected_figures else None,
        "gateway_aos_model": gateway_aos_model if includes_fig910 else None,
        "fig910_assumption_profile": fig910_assumption_profile if includes_fig910 else None,
    }


def write_plot_metadata(output_dir: Path, metadata: Dict[str, Any]) -> Path:
    """Write plot metadata beside generated figures without mutating simulation results."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "plot_metadata.json"
    with path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    return path


def plot_from_result_package(
    output_dir: Path,
    package: Dict[str, Any],
    selected_figures: Set[int],
    utilization_mode: str = "queue_occupied",
    results_path: Path | None = None,
    gateway_aos_model: str | None = None,
    fig910_assumption_profile: Dict[str, Any] | None = None,
) -> None:
    """Draw all available figures from saved simulation outputs only."""
    output_dir.mkdir(parents=True, exist_ok=True)
    if gateway_aos_model is None:
        gateway_aos_model = package.get("config", {}).get("gateway_aos_model")
    if fig910_assumption_profile is None:
        fig910_assumption_profile = package.get("config", {}).get("fig910_assumption_profile")
    if 5 in selected_figures:
        if package.get("fig5") is None:
            print("Skipping Fig. 5: saved package has no Fig. 5 data.")
        else:
            plot_fig5_from_data(output_dir, package["fig5"])

    fig6_7 = package.get("fig6_7", {})
    if 6 in selected_figures:
        if "beta" in fig6_7:
            plot_fig6_7(output_dir, "beta", 6, fig6_7["beta"]["light"], fig6_7["beta"]["heavy"])
        else:
            print("Skipping Fig. 6: saved package has no beta 5G data.")
    if 7 in selected_figures:
        if "poisson" in fig6_7:
            plot_fig6_7(output_dir, "poisson", 7, fig6_7["poisson"]["light"], fig6_7["poisson"]["heavy"])
        else:
            print("Skipping Fig. 7: saved package has no poisson 5G data.")

    if 8 in selected_figures:
        if package.get("fig8"):
            plot_fig8(output_dir, package["fig8"])
        else:
            print("Skipping Fig. 8: saved package has no E2E data.")

    if 9 in selected_figures:
        if package.get("fig9_10") is not None:
            plot_fig9(output_dir, package["fig9_10"])
        else:
            print("Skipping Fig. 9: saved package has no TSN data.")
    if 10 in selected_figures:
        if package.get("fig9_10") is not None:
            plot_fig10(output_dir, package["fig9_10"], utilization_mode)
        else:
            print("Skipping Fig. 10: saved package has no TSN data.")

    for scenario, fig_num in (("light", 11), ("heavy", 12)):
        if fig_num not in selected_figures:
            continue
        curves = package.get("fig11_12", {}).get(scenario)
        if curves is None:
            print(f"Skipping Fig. {fig_num}: saved package has no {scenario} training curves.")
            continue
        plot_fig11_12(output_dir, scenario, fig_num, curves)

    metadata_path = write_plot_metadata(
        output_dir,
        build_plot_metadata(
            selected_figures,
            output_dir,
            results_path,
            utilization_mode,
            gateway_aos_model,
            fig910_assumption_profile,
        ),
    )
    print(f"Wrote plot metadata to {metadata_path.resolve()}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate paper-style Fig. 5-12 for Uplink_5G_TSN.")
    parser.add_argument(
        "--mode",
        choices=("all", "simulate", "plot"),
        default="all",
        help="all=simulate, save, and plot; simulate=save results only; plot=load saved results and redraw only.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("figures"))
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--results-file", type=Path, default=Path(DEFAULT_RESULTS_NAME))
    parser.add_argument(
        "--figures",
        default="all",
        help="Figure subset to simulate/plot, e.g. all, 5,8,9, 9-10, or 5-12.",
    )
    parser.add_argument("--num-subframes", type=int, default=DEFAULT_SUBFRAMES)
    parser.add_argument("--eval-runs", type=int, default=10)
    parser.add_argument("--tsn-trials", type=int, default=10)
    parser.add_argument(
        "--injection-counts",
        default=",".join(str(n) for n in PAPER_INJECTION_COUNTS),
        help="Fig.9/10 injected flow counts, e.g. 60000 or 5000-60000:5000.",
    )
    parser.add_argument(
        "--fig910-assumption-profile",
        choices=FIG910_ASSUMPTION_PROFILES,
        default=DEFAULT_FIG910_ASSUMPTION_PROFILE,
        help=(
            "Fig.9/10 assumption profile. fig910_public keeps the conservative "
            "paper-public defaults; fig910_aos_tail_candidate is an explicit "
            "unpublished AoS-tail sensitivity profile."
        ),
    )
    parser.add_argument(
        "--utilization-mode",
        choices=UTILIZATION_MODE_IDS,
        default=None,
        help="Override the Fig.10 utilization denominator from the Fig.9/10 profile.",
    )
    parser.add_argument(
        "--psfp-metering-alpha",
        type=float,
        default=0.1,
        help="Partial PSFP/flow-meter resource cost used by psfp_partial_metering.",
    )
    parser.add_argument(
        "--gateway-aos-model",
        choices=GATEWAY_AOS_MODELS,
        default=None,
        help="Override the unpublished Fig.9/10 TSN gateway AoS distribution from the profile.",
    )
    parser.add_argument(
        "--fig67-assumption-profile",
        choices=FIG67_ASSUMPTION_PROFILES,
        default=DEFAULT_FIG67_ASSUMPTION_PROFILE,
        help=(
            "Fig.6/7 assumption profile. paper_public is the default; "
            "beta_peak_candidate is a Fig.6/Beta diagnostic candidate, not a "
            "global Fig.6/7 paper-public setting."
        ),
    )
    parser.add_argument("--train-episodes", type=int, default=100)
    parser.add_argument("--train-eval-runs", type=int, default=10)
    parser.add_argument(
        "--cmappo-reward-mode",
        choices=["fiveg_deadline", "paper_e2e_deadline"],
        default="fiveg_deadline",
        help="Reward mode for Fig. 11/12 CMA-PPO training.",
    )
    parser.add_argument(
        "--cmappo-action-projection-mode",
        choices=["static_mcg_slots", "paper_dynamic_repetition"],
        default="static_mcg_slots",
        help="Action projection mode for Fig. 11/12 CMA-PPO training.",
    )
    parser.add_argument("--skip-training", action="store_true", help="Skip Fig. 11/12 training curves.")
    parser.add_argument("--smoke", action="store_true", help="Fast correctness run with tiny workloads.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    fig910_profile = resolve_fig910_assumption_profile(
        args.fig910_assumption_profile,
        args.utilization_mode,
        args.gateway_aos_model,
    )
    args.utilization_mode = fig910_profile["utilization_mode"]
    args.gateway_aos_model = fig910_profile["gateway_aos_model"]
    args.fig910_profile_metadata = fig910_profile["metadata"]
    if args.psfp_metering_alpha < 0:
        raise ValueError("--psfp-metering-alpha must be non-negative")
    parsed_injection_counts = parse_injection_counts(args.injection_counts)
    selected_figures = parse_figure_selection(args.figures)
    validate_fig67_profile_for_figures(args.fig67_assumption_profile, selected_figures)
    if args.smoke:
        args.num_subframes = min(args.num_subframes, 20)
        args.eval_runs = 1
        args.tsn_trials = 1
        args.train_episodes = min(args.train_episodes, 2)
        injection_counts = [50, 100]
    else:
        injection_counts = parsed_injection_counts

    args.output_dir.mkdir(parents=True, exist_ok=True)
    results_path = resolve_results_path(args.results_dir, args.results_file)

    print("=" * 72)
    print("Generating paper figures with faithful simulation logic")
    print(f"mode={args.mode}, results_file={results_path}")
    print(f"figures={','.join(str(n) for n in sorted(selected_figures))}")
    print(f"subframes={args.num_subframes}, eval_runs={args.eval_runs}, tsn_trials={args.tsn_trials}")
    print(f"injection_counts={injection_counts}")
    print(f"utilization_mode={args.utilization_mode}")
    print(f"psfp_metering_alpha={args.psfp_metering_alpha}")
    print(f"gateway_aos_model={args.gateway_aos_model}")
    print(f"fig910_assumption_profile={args.fig910_assumption_profile}")
    print(f"fig67_assumption_profile={args.fig67_assumption_profile}")
    if args.fig67_assumption_profile != DEFAULT_FIG67_ASSUMPTION_PROFILE:
        print("NOTE: Fig.6/7 profile uses unpublished sensitivity assumptions; see result metadata.")
    print("=" * 72)

    if args.mode in ("all", "simulate"):
        existing_package = None
        if results_path.exists():
            try:
                existing_package = load_result_package(results_path)
                print(f"Loaded existing results from {results_path.resolve()} (will merge)")
            except Exception:
                existing_package = None
        package = build_result_package(args, injection_counts, selected_figures, existing_package, results_path)
        save_result_package(package, results_path)
        print(f"Saved simulation results to {results_path.resolve()}")
    else:
        package = load_result_package(results_path)
        print(f"Loaded simulation results from {results_path.resolve()}")

    if args.mode in ("all", "plot"):
        plot_from_result_package(
            args.output_dir,
            package,
            selected_figures,
            args.utilization_mode,
            results_path,
            args.gateway_aos_model,
            args.fig910_profile_metadata,
        )

    print("=" * 72)
    if args.mode == "simulate":
        print(f"Simulation results saved to {results_path.resolve()}")
    else:
        print(f"All requested figures saved to {args.output_dir.resolve()}")
    print("=" * 72)


if __name__ == "__main__":
    main()
