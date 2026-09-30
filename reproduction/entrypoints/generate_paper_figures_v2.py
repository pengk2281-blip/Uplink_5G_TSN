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
import os
import pickle
import random
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from reproduction.core.system_model_v3 import Flow, SystemParameters, create_system
from reproduction.core.mcg_gf_noma_v3 import create_mcg_frameworks
from reproduction.assumptions import (
    DEFAULT_FIG67_ASSUMPTION_PROFILE,
    FIG67_ASSUMPTION_PROFILES,
    fig67_profile_metadata,
    validate_fig67_profile_for_figures,
)
from reproduction.fig67 import make_sim_from_profile
from reproduction.grids import parse_injection_counts

from reproduction.core.simulation_v4 import (
    FlowGenerator,
    FullSimulationV4,
    TSNNetwork,
    _apply_e2e_observation_override,
    _clone_flows,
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
DEFAULT_RESULTS_DIR = Path("artifacts/legacy_5g/results")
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


def _set_calibration_params(p: SystemParameters, scenario: str) -> None:
    """Calibration-track params on a SystemParameters object.

    Single source of truth shared by apply_scenario_adaptive_params (Fig.6/7,
    make_sim) and run_fig8_schemes (Fig.8). GAP-5 fix (2026-08-04): the Fig.8
    calibration branch previously duplicated this logic incompletely (missed
    gb_polling and gb_failure_filter), making Fig.8 physics inconsistent with
    the R59-verified Fig.6/7 config.

    P101 ADOPTED (2026-08-26, user gate passed; assumptions.py R101): the
    light branch is unified to the paper-literal values (was
    decode_strongest m=9 / filter=all / polling=1.25 — the R59-era
    fc=3.5GHz damping knobs). Basis: P100 ablation D-tie (R100) — at
    fc=2.5GHz the zero-knob literal light config ties the 3-knob stack on
    static Fig.6/7; P101 pre-registered criteria G1-G5 passed
    (archive/legacy_5g/tools/p101_adjudicate.py, artifacts/legacy_5g/logs/p101_adjudication.json; the G4b
    0.04pp letter-miss was closed as an RNG stream-coupling artifact by
    P101b/P101c forensics). The two tracks now differ ONLY in RL training
    method. The R59 knobs remain recoverable via git history (2aeabdd).
    """
    p.gb_sic_mode = "full_sic"
    p.gf_collision_mode = "all_fail"
    p.gf_collision_sinr_margin_db = 0.0
    p.gb_failure_filter = "collision_only"
    p.gb_polling_ctus_per_reserved_slot = 4.0


def apply_scenario_adaptive_params(sim: FullSimulationV4, scenario: str) -> None:
    """Calibration-track params (historical name kept for API compat).

    P101 (2026-08-26) 之后本函数与 apply_fidelity_track_params 设置完全相同的
    统一字面物理配置 (R103 已验证 16 个 fig6/7 数组位级一致), 两轨差异仅剩
    RL 训练方法. 详见 _set_calibration_params docstring.

    历史 (R59 -> P101, 仅供溯源):
      - Round 59 (2026-07-31) 场景自适应旋钮: light 用 decode_strongest m=9 +
        gb_failure_filter="all" + polling=1.25, heavy 用 all_fail +
        collision_only + polling=4.0; 2026-08-14 (B4 fix) gb_sic_mode 统一
        full_sic (此前 light/heavy 曾用 partial_sic f=0.85/0.80).
      - P100 消融发现 fc=2.5GHz 下零旋钮与三旋钮打平; P101 预注册 G1-G5
        全部通过后撤销全部 light 侧旋钮, 旋钮可经 git 历史 2aeabdd 找回.
      - B4 前生产验证 (partial_sic, 2026-08-06): BeL=14.36 PoL=8.90
        PoH=43.48 BeH=76.73; full_sic 后 (2026-08-15): BeL=8.70 PoL=10.34
        PoH=54.80 BeH=92.17 — 机制忠实度上升, 结果贴合度下降, 推动了
        统一字面轨 (见 assumptions.py 2026-08-15 探针证据).
    """
    _set_calibration_params(sim.params, scenario)


# ---------------------------------------------------------------------------
# Config tracks (2026-08-03 fidelity audit)
# ---------------------------------------------------------------------------
# Two explicitly labelled configuration tracks:
#   "calibration" (default): R59 scenario-adaptive knobs (T-class, result-driven).
#   "fidelity": paper-literal UNIFIED config, identical for light and heavy.
# The fidelity track is the method-faithfulness baseline; it is expected to
# deviate from the paper's headline numbers (see 忠于论文复现行动方案 2026-08-03).

VALID_CONFIG_TRACKS = ("calibration", "fidelity")


def get_config_track() -> str:
    """Resolve the active config track from REPRO_CONFIG_TRACK (default calibration)."""
    track = os.environ.get("REPRO_CONFIG_TRACK", "calibration").strip().lower()
    if track not in VALID_CONFIG_TRACKS:
        raise ValueError(
            f"REPRO_CONFIG_TRACK must be one of {VALID_CONFIG_TRACKS}, got {track!r}"
        )
    return track


def _set_fidelity_params(p: SystemParameters) -> None:
    """Set paper-literal unified params on a SystemParameters object (track-shared).

    2026-08-15 R68d fix: path_loss_model changed paper_fspl -> paper_eta.
    ROOT CAUSE: device path_loss_linear is BAKED at construction
    inside make_sim_from_profile (FullSimulationV4.__init__ ->
    FlowGenerator._generate_devices), using the profile's paper_eta +
    path_loss_exponent=4.0. The previous post-hoc assignment
    p.path_loss_model="paper_fspl" could NEVER affect the already-baked
    devices, so every "fidelity" run to date actually executed on d^-4
    physics while params claimed d^-2 (GAP-5 class config drift,
    confirmed empirically 2026-08-15: make_sim(config_track="fidelity")
    -> params.path_loss_model="paper_fspl" but device path_loss_linear
    matches the d^-4 prediction). The fix aligns the declared params with
    the baked physics. R71 (2026-08-22) 裁定：Table III 公开 "Path-loss
    parameter eta = 4"，η 直接为 d 的指数（R43/R44 的 "eta=2 in L_m^eta"
    推断读法已回退，见 assumptions.py R71/R128）。NOTE: any future change
    of path loss model/exponent MUST be threaded into FullSimulationV4
    construction, not set post-hoc.
    """
    p.path_loss_model = "paper_eta"
    p.path_loss_exponent = 4.0  # eta=4 (Table III, R71) -> d^-4 直接为 d 的指数
    p.gf_collision_mode = "all_fail"
    p.gf_collision_sinr_margin_db = 0.0
    p.gb_sic_mode = "full_sic"
    # R68e adoption (2026-08-17): "all" -> "collision_only". Evidence:
    # paper L2151-2154 states GB retransmits "the flows with collision";
    # A/B on unified literal physics (1000sf x 10runs, static,
    # archive/legacy_5g/tools/p54_gbfail_filter_ab.py) — PoL err 72.3%->13.1%, PoH
    # 23.0%->10.4%, BeL 86.8%->47.1%, BeH 12.4%->10.1%, NormL1(3q)
    # 0.6068->0.2355 (-61%); 3-runs pre-check values stable. Competing
    # literal reading (Algorithm 1 "not successfully transmitted") kept
    # in register R68E_P5_FIDELITY_AUDIT.
    p.gb_failure_filter = "collision_only"
    p.gb_polling_ctus_per_reserved_slot = 4.0
    p.gb_assignment_mode = "noma_round_robin"


def apply_fidelity_track_params(sim: FullSimulationV4) -> None:
    """Paper-literal unified config — identical for every scenario.

    每项取值均为论文公开内容或登记的解释读法, 无结果驱动选择:
      - path_loss_model="paper_eta", exponent=4.0: R71 裁定读法——Table III
        公开 eta=4，η 直接为 d 的指数，FSPL 系数 (lambda/4pi)^2 恒在
        （R128 定量支撑：无系数读法 @1km SNR 42dB 使 SIC 全成功，论文
        失败流/GB 救援机制消失）。2026-08-15 前此处置为 paper_fspl 但
        从未生效 (设备烘焙于构造期, 见 _set_fidelity_params docstring 的
        R68d 漂移记录).
      - gf_collision_mode="all_fail": "collision 即干扰" —— 2026-08-15 起为
        机制论证读法 (R68c): 字面 SIC 瀑布解码使四场景全部崩塌到个位数,
        论文自身结果面否定字面瀑布 (assumptions.py
        R68C_GF_COLLISION_MECHANISM_ARGUMENT).
      - gb_sic_mode="full_sic": 论文 Algorithm 2 字面 (完整 SIC).
      - gb_failure_filter="collision_only": R68e (2026-08-17) 裁决读法
        (论文 L2151-2154 "GB retransmits the flows with collision" vs
        Algorithm 1 "not successfully transmitted" 两可; A/B 证据
        PoL err 72.3%->13.1%, 见上方 _set_fidelity_params 内注释).
        注意: 本函数曾长期标注 "all" 字面读法, 2026-08-17 起随 R68e
        改为 collision_only (R109 2026-08-27 修正此 docstring 使其与
        代码一致).
      - gb_polling_ctus_per_reserved_slot=4.0: Round 40 语义修正后的统一值,
        不做场景分叉 (R101/P101 已撤销全部 light 侧旋钮, 含旧 polling=1.25).
      - 噪声保持 -132 dBm (Table III 字面值); Eq.6 per-flow RTT 已在
        _gb_result_latency_slots 生效 (Round 7 fix).
    统一字面配置探针 (2026-08-15, 500sf x 2runs, static): BeH 97.36 —— 零场景
    旋钮即达论文 ~100 定性目标; light 过冲 (BeL 21.95/PoL 15.17) 为待 CMA-PPO
    (Eq.20 修复) 收敛的缺口.
    """
    _set_fidelity_params(sim.params)


def apply_track_params(sim: FullSimulationV4, scenario: str,
                       config_track: str | None = None) -> str:
    """Apply the selected config track; returns the track actually applied."""
    track = (config_track or get_config_track()).strip().lower()
    if track not in VALID_CONFIG_TRACKS:
        raise ValueError(f"config_track must be one of {VALID_CONFIG_TRACKS}, got {track!r}")
    if track == "fidelity":
        apply_fidelity_track_params(sim)
    else:
        apply_scenario_adaptive_params(sim, scenario)
    return track


def agent_model_path(models_dir: str, scenario: str, distribution: str,
                     config_track: str = "calibration") -> Path:
    """config track 对应的 CMA-PPO 模型路径.

    fidelity 轨使用 _fidelity 后缀模型 (reproduction/entrypoints/train_cmappo_aligned.py --fidelity-rl
    训练); calibration 轨使用生产模型 (无后缀). 防止忠实轨评估误加载校准模型
    造成训练-评估配置失配.
    """
    suffix = "_fidelity" if config_track == "fidelity" else ""
    return Path(models_dir) / f"cmappo_{scenario}_{distribution}{suffix}.pt"


def make_sim(
    num_devices: int,
    num_subframes: int,
    distribution: str,
    scenario: str,
    t_sub: int,
    fig67_assumption_profile: str = DEFAULT_FIG67_ASSUMPTION_PROFILE,
    config_track: str | None = None,
) -> FullSimulationV4:
    sim = make_sim_from_profile(
        num_devices,
        num_subframes,
        distribution,
        scenario,
        t_sub,
        fig67_assumption_profile,
    )
    apply_track_params(sim, scenario, config_track)
    return sim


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


# ---------------------------------------------------------------------------
# Fig. 6/7
# ---------------------------------------------------------------------------


def run_5g_for_figure(
    distribution: str,
    scenario: str,
    num_subframes: int,
    num_runs: int,
    fig67_assumption_profile: str = DEFAULT_FIG67_ASSUMPTION_PROFILE,
    track: str = "agent",
    models_dir: str = "artifacts/legacy_5g/models",
    config_track: str | None = None,
) -> Dict:
    """Run 5G side comparison for Fig. 6/7.

    Round 30 revert (2026-07-19): default track = "agent". Empirical NormL1
    evidence (1000sf, 3 runs): agent 0.2785 vs static 0.3968. Agent track
    gives PoH 36.67% (vs paper 40.13%) while static gives 16.33%. The paper's
    GB retransmission mechanism requires CMA-PPO-configured N^GB_i to provide
    sufficient GB capacity.

    track="agent" (default): CMA-PPO with 3D action space {N_CTU, N_r, N_GB}. Paper-faithful.
    track="static": fixed MCG config, no CMA-PPO. Diagnostic baseline only.
    """
    num_devices = scenario_devices(scenario)
    sim = make_sim(
        num_devices=num_devices,
        num_subframes=num_subframes,
        distribution=distribution,
        scenario=scenario,
        t_sub=paper_t_sub(distribution, scenario),
        fig67_assumption_profile=fig67_assumption_profile,
        config_track=config_track,
    )
    applied_config_track = (config_track or get_config_track()).strip().lower()
    if track == "agent":
        from reproduction.core.cmappo_v3 import CMAPPOAgent, PPOConfig
        model_path = agent_model_path(models_dir, scenario, distribution,
                                      applied_config_track)
        if not model_path.exists():
            hint = ("Run reproduction/entrypoints/train_cmappo_aligned.py --fidelity-rl first"
                    if applied_config_track == "fidelity"
                    else "Run reproduction/entrypoints/train_cmappo_aligned.py first")
            raise FileNotFoundError(
                f"track='agent' + config_track='{applied_config_track}' requires "
                f"trained model at {model_path}. {hint}, or use track='static'."
            )
        sim.params.cmappo_action_projection_mode = "paper_dynamic_repetition"
        config = PPOConfig()
        agent = CMAPPOAgent(config)
        agent.load(str(model_path))
        raw = sim.run_5g_side_comparison_with_agent(agent, num_runs=num_runs)
    elif track == "static":
        raw = sim.run_5g_side_comparison(num_runs=num_runs)
    else:
        raise ValueError(f"Unknown track={track!r}; expected 'agent' or 'static'.")
    result = {
        "gb_enhanced": raw["gb_enhanced_avg"],
        "mcg_no_gb": raw["mcg_no_gb_avg"],
        "scg": raw["scg_avg"],
        "flow_counts": raw["flow_counts_avg"],
        "assumption_profile": fig67_profile_metadata(fig67_assumption_profile),
        "track": track,
        "config_track": applied_config_track,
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
    # Round 29 fix (2026-07-19): 同步 tsn_flow.hop_count 与 path 长度.
    # 之前只更新本地变量 hop_count 和 tsn_flow.path, 但 tsn_flow.hop_count
    # 保持原值 (可能为 0). 虽然下游 _tsn_hop_slots 优先用 len(path)-1 作
    # fallback, 但 hop_count 字段不一致会误导诊断和未来修改.
    hop_count = max(1, min(int(tsn_flow.hop_count or 1), params.tsn_num_switches - 1))
    tsn_flow.hop_count = hop_count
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
    scenario: str = "light",
) -> float:
    arrivals_copy = [[copy.deepcopy(flow) for flow in batch] for batch in arrivals]
    # R67 fix (2026-08-05): gateway egress capacity = paper-literal Q_size.
    # Paper L1959-1961: "The forwarding queue length of each switch is set
    # as 3, and we assume there is no cache in each switch." Eq. (11)/(16b)
    # constrain each TSN link to <= Q_size flows per slot. The BS gateway
    # egress (BS -> switch_1) is a single TSN link, so its injection
    # capacity is Q_size = params.tsn_queue_size, i.e. multiplier = 1.
    #
    # The previous multiplier (heavy=4, light=2) was an unpublished
    # calibration knob introduced from a misreading of paper L2158-2162
    # ("the number of flows injected into the TSN has not reached the
    # switch's forwarding capacity"). That passage only states the
    # AoS-enhanced CQF shows NO advantage in Fig. 8 (AoS == CQF); it does
    # not imply undamped GB-vs-MCG E2E pass-through. The paper's own
    # numbers require damping: E2E improvement "up to 24.02%" (L2148-2151)
    # vs 5G-side 40.13% (L2120).
    #
    # R67 diagnosis (artifacts/legacy_5g/logs/r67_e2e_diagnosis.json, 1000sf, agent track,
    # two independent rounds):
    #   mult=1: heavy E2E imp +16.9% (poisson) / +23.8% (beta) -- inside
    #           the paper's "up to 24.02%" band; t_gb=0.76-0.78 vs
    #           t_mcg=0.96-0.98 (GB flows arrive later at the gateway with
    #           less deadline margin, losing more under finite-capacity
    #           queuing). Light combos essentially unchanged. AoS == CQF
    #           preserved in all 12 (combo x multiplier) cases.
    #   mult=2/4: t_gb = t_mcg = 1.0, E2E imp +43%/+58% -- contradicts the
    #           paper's E2E < 5G-side structure.
    multiplier = 1
    return _simulate_tsn_scheduler(
        params,
        arrivals_copy,
        scheduler,
        preserve_arrival_slot=True,
        carry_gateway_pending=True,
        aos_priority_order=False,
        gateway_capacity_multiplier=multiplier,
    )["success"]


def run_fig8_schemes(
    distribution: str,
    scenario: str,
    num_subframes: int,
    num_runs: int,
    track: str = "agent",
    models_dir: str = "artifacts/legacy_5g/models",
    config_track: str | None = None,
) -> Dict[str, List[float]]:
    """Run Fig.8 5G-TSN end-to-end 6-scheme comparison.

    track="agent" (default, paper-faithful): GB-enhanced and MCG-no-GB use
        CMA-PPO dynamic config (paper_dynamic_repetition, 3D action space).
        SCG remains static (no corresponding agent). This matches Fig.6/7
        agent track and the paper's "proposed scheme" definition (Abstract
        L36-40 + Contribution 2-3: GB-enhanced MCG + AoS-CQF + CMA-PPO).
    track="static": fixed MCG config, no CMA-PPO. Fallback baseline.
    config_track: "calibration" (R58 scenario-adaptive, default) or
        "fidelity" (paper-literal unified). See Config tracks section.
    """
    from collections import deque
    applied_config_track = (config_track or get_config_track()).strip().lower()
    num_devices = scenario_devices(scenario)
    params, channel_model, frame_structure, sic_decoder = create_system()
    params.gb_eligibility_model = "paper_algorithm"

    if applied_config_track == "fidelity":
        # Paper-literal unified config (identical for light/heavy)
        _set_fidelity_params(params)
    else:
        # Calibration track: R59 scenario-adaptive params, single source of
        # truth shared with Fig.6/7 (GAP-5 fix 2026-08-04: previous inline
        # copy missed gb_polling and gb_failure_filter).
        params.path_loss_model = "paper_eta"
        _set_calibration_params(params, scenario)

    # Agent track: load CMA-PPO model and enable 3D action space
    agent = None
    # R114: TSN network for the e2e observation override (stateless use —
    # only calculate_tsn_delay / BFS path; no injection state consumed).
    fig8_tsn_network = TSNNetwork(params)
    if track == "agent":
        from reproduction.core.cmappo_v3 import CMAPPOAgent, PPOConfig
        model_path = agent_model_path(models_dir, scenario, distribution,
                                      applied_config_track)
        if not model_path.exists():
            hint = ("Run reproduction/entrypoints/train_cmappo_aligned.py --fidelity-rl first"
                    if applied_config_track == "fidelity"
                    else "Run reproduction/entrypoints/train_cmappo_aligned.py first")
            raise FileNotFoundError(
                f"track='agent' + config_track='{applied_config_track}' requires "
                f"trained model at {model_path}. {hint}, or use track='static'."
            )
        params.cmappo_action_projection_mode = "paper_dynamic_repetition"
        config = PPOConfig()
        agent = CMAPPOAgent(config)
        agent.load(str(model_path))
        print(f"  Fig.8 {scenario}-{distribution}: loaded CMA-PPO model from {model_path}")

    per_scheme_runs = {scheme_id: [] for scheme_id, *_ in FIG8_SCHEMES}

    for run in range(num_runs):
        print(f"  Fig.8 {scenario}-{distribution}: run {run + 1}/{num_runs}")
        frameworks = create_mcg_frameworks(params, channel_model, frame_structure, sic_decoder)
        fg = FlowGenerator(params, channel_model, num_devices, distribution, paper_t_sub(distribution, scenario))
        access_arrivals = {
            access_key: [[] for _ in range(num_subframes)]
            for access_key in ("scg", "mcg_no_gb", "gb_enhanced")
        }

        # Agent track: init observation history (same as run_5g_side_comparison_with_agent)
        history_length = 4
        obs_history = [
            deque([np.zeros(5, dtype=np.float32)] * history_length,
                  maxlen=history_length)
            for _ in range(params.num_cgs)
        ] if agent is not None else None
        zero_obs = [np.zeros(5, dtype=np.float32) for _ in range(params.num_cgs)] if agent is not None else None
        observations = []
        if agent is not None:
            for cg_id in range(params.num_cgs):
                obs_history[cg_id].append(zero_obs[cg_id])
                observations.append(np.concatenate(list(obs_history[cg_id])))

        for sf in range(num_subframes):
            flows_data = fg.generate_flows(sf, num_subframes)
            if not flows_data:
                continue
            devices, flows = zip(*flows_data)
            devices = list(devices)
            flows = list(flows)

            # R105d SAVE: capture the numpy RNG baseline BEFORE any scheme
            # (and BEFORE the agent step too). The agent call (L741+) may
            # call np.random for e.g. action distribution sampling or
            # decode-action projections, and different tracks (cal vs
            # fid) consume different numbers of np draws, shifting the
            # post-agent baseline by different amounts, which leaks into
            # SCG/MCG channels. Anchor to the pre-agent state so all
            # three access schemes see a config-track-INDEPENDENT state.
            # R105b proved cal vs fid MCG absolute AoS differed by up to
            # 1264 units on heavy_poisson with identical seed — that
            # cross-track MCG-dependence on which agent loaded is
            # precisely what this save-before-agent eliminates.
            rng_state_before_schemes_and_agent = np.random.get_state()

            # Agent track: get dynamic config from CMA-PPO
            action_dicts = None
            if agent is not None:
                actions, _, _ = agent.select_actions(observations, deterministic=True)
                action_dicts = agent.decode_actions(actions)

            # Round 24b fix (2026-07-19): Save RNG state before ALL access
            # schemes, restore before each. This ensures SCG, MCG, and GB
            # all see the same channel realization — the fairest
            # comparison and consistent with
            # run_5g_side_comparison_with_agent (which saves before GB,
            # the first scheme it runs).
            #
            # R105d: we now save the pre-agent state above, not here —
            # keeping this line as a redundant alias for readability so
            # the loop semantics below still read "restore to pre-scheme
            # baseline" in every iteration.
            rng_state_before_schemes = rng_state_before_schemes_and_agent
            for access_key in ("scg", "mcg_no_gb", "gb_enhanced"):
                np.random.set_state(rng_state_before_schemes)
                flows_copy = _clone_flows(flows)
                if action_dicts is not None and access_key in ("mcg_no_gb", "gb_enhanced"):
                    # Agent track: use CMA-PPO config for MCG frameworks
                    tx_results, stats = frameworks[access_key].process_subframe(
                        devices, flows_copy, sf, action_dicts
                    )
                    # Update observations from gb_enhanced stats (same as Fig.6/7 agent path)
                    # BUG#4 fix (2026-07-17) + R112 fix (2026-08-27): 观测顺序必须
                    # 与训练路径 (CMAEnvironment._compute_observations) 完全一致,
                    # 即论文序 [collision, singleton, idle, success, fail]
                    # (原始 PDF p.9, R110 改定). R110 迁移模型权重、R112 修复了
                    # reproduction/core/simulation_v4.py 的 Fig.6/7 评估路径, 此处 (Fig.8 路径) 是
                    # 第 3 处独立观测构造点, R112 后由外部审计发现漏改 — 迁移后
                    # 模型被喂旧序观测 (与 R112 修复前的 Fig.6/7 同构错位).
                    # 修复: 与训练路径同序. 已发布 pkl (19:44/20:30) 均为迁移前
                    # 旧模型+旧序 (自洽) 生成, 不受影响 (见 R113 登记).
                    if access_key == "gb_enhanced":
                        # R114 fix (2026-08-27): 观测语义对齐训练路径 (论文端到端
                        # L1363-1373). 之前直接读 stats 的 cg_stats = GF 阶段解码
                        # 计数, 与训练路径的 e2e 覆盖语义分裂 (实测 69% CG-子帧
                        # 不一致). 与 Fig.6/7 评估路径 (reproduction/core/simulation_v4.py) 同步修复.
                        # 覆盖不消耗 RNG, 不影响后续 scheme 的 RNG 恢复.
                        _apply_e2e_observation_override(
                            flows_copy, tx_results, fig8_tsn_network,
                            params.slot_duration_ms,
                            stats.get('cg_stats', {}), params.num_cgs,
                        )
                        cg_stats = stats.get('cg_stats', {})
                        # Round 33 fix (2026-07-20): 评估路径与训练路径
                        # (CMAEnvironment._compute_observations) 必须使用相同的
                        # 绝对计数 state. 之前除以 eval_total_ctus/eval_total_flows
                        # 归一化与训练分布不一致, 导致 agent 决策退化, 是 Fig.8
                        # Heavy 严重过冲的潜在根因之一. 改为绝对计数匹配训练.
                        observations = []
                        for cg_id in range(params.num_cgs):
                            if cg_stats and cg_id in cg_stats:
                                cg = cg_stats[cg_id]
                                obs = np.array([
                                    float(cg.get('collision_ctus', 0)),
                                    float(cg.get('singleton_ctus', 0)),
                                    float(cg.get('idle_ctus', 0)),
                                    float(cg.get('success_flows', 0)),
                                    float(cg.get('failed_flows', 0))
                                ], dtype=np.float32)
                            else:
                                obs = np.zeros(5, dtype=np.float32)
                            obs_history[cg_id].append(obs)
                            observations.append(np.concatenate(list(obs_history[cg_id])))
                else:
                    # SCG or static track: no agent config
                    tx_results, _ = frameworks[access_key].process_subframe(devices, flows_copy, sf)
                _add_fig8_tsn_arrivals(
                    access_arrivals[access_key],
                    params,
                    tx_results,
                )
            # R101 RNG isolation (2026-08-26, mirrors R67c in
            # run_5g_side_comparison): restore the pre-scheme RNG state
            # after the LAST access scheme so later traffic generation is
            # independent of scheme-side draws. Without this the
            # gb_enhanced draws advanced the shared np.random stream and
            # scenario sections coupled: retrained light agents shifted
            # the stream entering the heavy sections, producing a 0.34pp
            # heavy_beta gb_eff realization shift that mimicked a
            # regression (P101 G4b letter-miss; P101b-B0 forensics proved
            # bit-exact reproduction of all four R78-registered gb_eff
            # under the matched old state —
            # artifacts/legacy_5g/logs/p101b_fig8_stream_forensics.json).
            np.random.set_state(rng_state_before_schemes)

        scheme_counts = {}
        for scheme_id, _, access_key, scheduler, _, _ in FIG8_SCHEMES:
            scheme_counts[scheme_id] = _fig8_tsn_success_count(
                params,
                access_arrivals[access_key],
                scheduler,
                scenario=scenario,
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
    reward_mode: str = "paper_e2e_deadline",
    action_projection_mode: str = "paper_dynamic_repetition",
    config_track: str | None = None,
) -> Dict[str, Dict]:
    """Train Fig.11/12 curves.

    GAP-2 fix (2026-08-04): config_track 接线. fidelity 轨 = 论文字面统一物理层
    + Algorithm 4 字面 RL 开关 (与 reproduction/entrypoints/train_cmappo_aligned.py --fidelity-rl 同构),
    模型存 _fidelity 后缀, try/finally 保护的是该后缀文件 (不触碰生产模型).
    calibration 轨 (默认) 行为不变.
    """
    applied_config_track = (config_track or get_config_track()).strip().lower()
    if applied_config_track not in VALID_CONFIG_TRACKS:
        raise ValueError(
            f"config_track must be one of {VALID_CONFIG_TRACKS}, got {applied_config_track!r}")
    num_devices = scenario_devices(scenario)
    curves = {}
    if applied_config_track == "fidelity":
        ppo_config_overrides = {
            "critic_mode": "per_agent",
            # P2b (2026-08-15): Eq.20 return-baseline 读法 A = r̂(s,a) − V(s)
            # (与 reproduction/entrypoints/train_cmappo_aligned.py --fidelity-rl 同步). A/B 证据见
            # archive/legacy_5g/tools/p2b_eq20_rb_validation.py 与 artifacts/legacy_5g/logs/p2b_eq20_rb_validation.json:
            # literal 平坦 (-0.46%, A≈−V 恒负), rb 上升 (+6.60%).
            "advantage_mode": "paper_eq20_return_baseline",
            "update_window": 1,
            "batch_size": 1,
            "n_epochs": 1,
            "update_interval": 1,
            # P2a: D5 lr 衰减 (阈值 5.0) 在 per-step 单样本模式下每步触发,
            # ~100 步塌缩到 lr_min. lr 调度为论文未公开细节, 忠实轨关闭.
            "adaptive_lr": False,
        }
        model_suffix = "_fidelity"
    else:
        ppo_config_overrides = None
        model_suffix = ""
    for distribution in ("beta", "poisson"):
        print(f"\nTraining Fig. 11/12 curve: {scenario}-{distribution} "
              f"(config_track={applied_config_track})")
        model_path = agent_model_path("artifacts/legacy_5g/models", scenario, distribution,
                                      applied_config_track)
        had_existing_model = model_path.exists()
        existing_model_bytes = model_path.read_bytes() if had_existing_model else None
        sim = make_sim(
            num_devices=num_devices,
            num_subframes=num_subframes,
            distribution=distribution,
            scenario=scenario,
            t_sub=paper_t_sub(distribution, scenario),
            config_track=applied_config_track,
        )
        try:
            curves[distribution] = sim.run_cma_ppo_training(
                num_episodes=train_episodes,
                total_subframes=num_subframes,
                auto_evaluate=False,
                num_eval_runs=train_eval_runs,
                reward_mode=reward_mode,
                action_projection_mode=action_projection_mode,
                ppo_config_overrides=ppo_config_overrides,
                model_suffix=model_suffix,
            )
            curves[distribution]["num_subframes"] = num_subframes
            curves[distribution]["config_track"] = applied_config_track
        finally:
            if had_existing_model:
                model_path.parent.mkdir(exist_ok=True)
                model_path.write_bytes(existing_model_bytes)
            elif model_path.exists():
                model_path.unlink()
    return curves


def _average_reward_curve(results: Dict, key: str, window: int = 1) -> List[float]:
    # 论文 Eq.(17): r_{τ+1} = N^suc_τ (raw count, no scaling).
    # 论文 Eq.(18): global reward is a SUMMATION over CGs and subframes, NOT average.
    # 论文 Fig.11/12 caption: "Rewards of different algorithms ..." (no normalization).
    # Fix (2026-07-17): 移除 /num_subframes 归一化 — 之前将 cumulative episode reward
    # 除以 num_subframes 转换为 per-subframe average, 这是论文未指定的归一化.
    # 现在返回 raw cumulative episode reward (sum of N_suc over episode's subframes),
    # 与 Eq.17 + Eq.18 的 summation 语义一致.
    #
    # Round 38 fix (2026-07-21): window 默认从 7 改为 1 (raw, 无平滑).
    # 论文 Fig.11/12 caption 未提及任何平滑处理. 之前 window=7 的尾向移动平均
    # 掩盖了训练噪声, 使 DDQN 曲线看起来比实际更稳定, PPO 曲线看起来比实际
    # 更平滑, 与论文 "convergence performance" 的 raw reward 叙述不符.
    # 现在默认返回 raw reward, 保留 window 参数作为可选 (诊断用).
    rewards = np.asarray(results[key], dtype=float)
    if len(rewards) <= 1 or window <= 1:
        return rewards.tolist()
    smoothed = []
    for i in range(len(rewards)):
        lo = max(0, i - window + 1)
        smoothed.append(float(np.mean(rewards[lo:i + 1])))
    return smoothed


def _paper_reward_series(results: Dict, key: str) -> Tuple[List[int], List[float]]:
    # R106 (2026-08-27): Fig.11/12 纵轴数量级对齐.
    # Round 38 fix had removed the /num_subframes per-sf mean collapse,
    # returning raw cumulative episode reward (sum of Eq.17 N_suc over
    # T_sub = DEFAULT_SUBFRAMES = 1000 subframes), magnitude 6000-25000.
    # Paper Fig.11/12 visual y-axis tops out at ~22, which matches the
    # per-T_sub MEAN reward: cumulative / T_sub. This is NOT a change of
    # reward semantics; it's just the published figure's presentation
    # convention (plotting the mean per subframe over the episode, which
    # Eq.17 defines N_suc AT subframe τ level anyway). Code training,
    # checkpoints, pickles continue to STORE the raw cumulative values
    # (critical for backwards compatibility); only the PLOTTING divides
    # by num_subframes so the visual scale matches the paper. The
    # cmappo_rewards stored in the pkl stay raw; plot_fig11_12 is the
    # only location touched.
    episodes = list(results["episodes"])
    values_raw = _average_reward_curve(results, key)
    denom = results.get("num_subframes", DEFAULT_SUBFRAMES)
    if not values_raw:
        return [], []
    scaled = [float(v) / float(denom) for v in values_raw]
    return episodes, scaled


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
    # R135 (2026-08-29): 论文 Fig.11/12 x 轴为 Episode index 0-100
    # (500dpi OCR: artifacts/legacy_5g/logs/p99_fig1112_raw.json xticks 0,20,...,100;
    # 曲线点 x 范围 [-0.5, 103]). 训练沿用 300ep (T_episode 论文未公开,
    # README L487 工程约束; ep100 已达终值 95%), 但绘图横轴与论文图
    # 跨度一致取 0-100 —— 同种子顺序训练下前 100 段曲线与 100ep 训练
    # 逐位相同, 纯呈现层对齐, 零模型/pkl 影响 (登记 assumptions.py::
    # R135_FIG1112_EPISODE_AXIS_ADJUDICATION).
    ax.set_xlim(0, 100)
    # R106: y-axis label now matches the per-T_sub mean convention the
    # paper visually uses (tops ~22). Matches caption semantics "Rewards"
    # (Eq.17 r_{τ+1} is per-subframe; plotting average r over episode's τ
    # range is exactly the NORMALIZED reward the paper presents, no
    # different "meaning"). Table III T_sub=1000 is the divisor source.
    denom_str = beta.get("num_subframes", 1000)
    ax.set_ylabel(
        "Average reward per subframe"
        + (f"  (episode total reward / {denom_str})" if denom_str != 1 else "")
    )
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
        "fig67_track": args.fig67_track,
        "models_dir": str(args.models_dir),
        "config_track": (args.config_track or get_config_track()),
    }

    def _checkpoint(msg):
        if results_path is not None:
            print(f"  [checkpoint] {msg}, saving...", flush=True)
            save_result_package(package, results_path)
        else:
            print(f"  [checkpoint] {msg}", flush=True)

    if 5 in selected_figures:
        # R102 (2026-08-27): section-level RNG isolation — reseed at every
        # figure-section entry so section values depend only on the section,
        # never on which other sections ran earlier in this process (kills
        # the P101-G4b / R101-fig910 stream-coupling artifact class).
        seed_all(args.seed)
        package["fig5"] = run_fig5_data(args.num_subframes)
        _checkpoint("Fig.5 done")

    if 6 in selected_figures:
        # R102 section-level RNG isolation (see fig5 block).
        seed_all(args.seed)
        package["fig6_7"]["beta"] = {
            "light": run_5g_for_figure(
                "beta",
                "light",
                args.num_subframes,
                args.eval_runs,
                args.fig67_assumption_profile,
                track=args.fig67_track,
                models_dir=str(args.models_dir),
                config_track=args.config_track,
            ),
            "heavy": run_5g_for_figure(
                "beta",
                "heavy",
                args.num_subframes,
                args.eval_runs,
                args.fig67_assumption_profile,
                track=args.fig67_track,
                models_dir=str(args.models_dir),
                config_track=args.config_track,
            ),
        }
        _checkpoint("Fig.6 done")

    if 7 in selected_figures:
        # R102 section-level RNG isolation (see fig5 block). Note: this
        # re-anchors the fig7-poisson registered values (they were chained
        # after fig6-beta in the pre-R102 6,7,8 process); drift registered
        # in assumptions.py R102.
        seed_all(args.seed)
        package["fig6_7"]["poisson"] = {
            "light": run_5g_for_figure(
                "poisson",
                "light",
                args.num_subframes,
                args.eval_runs,
                args.fig67_assumption_profile,
                track=args.fig67_track,
                models_dir=str(args.models_dir),
                config_track=args.config_track,
            ),
            "heavy": run_5g_for_figure(
                "poisson",
                "heavy",
                args.num_subframes,
                args.eval_runs,
                args.fig67_assumption_profile,
                track=args.fig67_track,
                models_dir=str(args.models_dir),
                config_track=args.config_track,
            ),
        }
        _checkpoint("Fig.7 done")

    if 8 in selected_figures:
        # R102 section-level RNG isolation (see fig5 block).
        seed_all(args.seed)
        for scenario in ("light", "heavy"):
            for distribution in ("beta", "poisson"):
                key = f"{scenario}_{distribution}"
                package["fig8"][key] = run_fig8_schemes(
                    distribution,
                    scenario,
                    args.num_subframes,
                    args.eval_runs,
                    track=args.fig8_track,
                    models_dir=args.models_dir,
                    config_track=args.config_track,
                )
        _checkpoint("Fig.8 done")

    if 9 in selected_figures or 10 in selected_figures:
        # R102 section-level RNG isolation (see fig5 block).
        seed_all(args.seed)
        params, _, _, _ = create_system()
        package["fig9_10"] = run_tsn_per_flow_type(
            params,
            injection_counts,
            args.num_subframes,
            args.tsn_trials,
            args.psfp_metering_alpha,
            args.gateway_aos_model,
            gateway_capacity_override=args.gateway_capacity_override,
        )
        _checkpoint("Fig.9/10 done")

    if not args.skip_training:
        for fig_num, scenario in ((11, "light"), (12, "heavy")):
            if fig_num not in selected_figures:
                continue
            # R102 section-level RNG isolation (see fig5 block). Per-figure
            # seeding inside the loop: fig12's values no longer depend on
            # whether fig11 ran in the same process.
            seed_all(args.seed)
            package["fig11_12"][scenario] = run_training_curves(
                scenario=scenario,
                num_subframes=args.num_subframes,
                train_episodes=args.train_episodes,
                train_eval_runs=args.train_eval_runs,
                reward_mode=args.cmappo_reward_mode,
                action_projection_mode=args.cmappo_action_projection_mode,
                config_track=args.config_track,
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
        # Keep result metadata portable across workspaces and machines.
        "results_file": str(results_path),
    }
    with results_path.with_suffix(".json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    if package.get("fig9_10") is not None:
        summary = {
            "modes": list(UTILIZATION_MODE_IDS),
            "groups": {},
            "comparison": {
                "metric": "relative_improvement_pct",
                "formula": "(AoS-CQF)/CQF*100",
                "paper_claim": "up to 50%",
                "note": "Absolute utilization and relative improvement are reported separately.",
            },
        }
        for group_name, group in package["fig9_10"].items():
            summary["groups"][group_name] = {"injection_counts": group["injection_counts"]}
            for distribution in ("beta", "poisson"):
                d = group[distribution]
                summary["groups"][group_name][distribution] = {
                    "cqf": d.get("cqf_utilization_modes", {}),
                    "aos_cqf": d.get("aos_cqf_utilization_modes", {}),
                }
                cqf = d.get("cqf_utilization_modes", {}).get("psfp_metered", [])
                aos = d.get("aos_cqf_utilization_modes", {}).get("psfp_metered", [])
                summary["groups"][group_name][distribution][
                    "relative_improvement_pct"
                ] = [
                    (a - c) / c * 100.0 if c else None
                    for a, c in zip(aos, cqf)
                ]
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
    utilization_mode: str = "psfp_metered",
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
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/legacy_5g/figures"))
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
            "Fig.9/10 assumption profile. fig910_aos_tail (default) is the "
            "R70 production profile: stratified_frame core plus the "
            "analytically calibrated CL AoS tail (results-inferred from the "
            "paper's own digitized Fig.10(c) miss rates); fig910_public is "
            "the conservative no-tail paper-public ablation."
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
    parser.add_argument(
        "--fig67-track",
        choices=["agent", "static"],
        default="agent",
        help=(
            "Fig.6/7 evaluation track. PRODUCTION PROTOCOL = 'static' "
            "(R68e full pipeline, R102 anchors, R116: pkl fig6_7 sections "
            "carry track=static; reproduction/entrypoints/run_all.bat/.sh pass --fig67-track static). "
            "'agent' (R30 paper-faithful default, used by Fig.8) uses trained "
            "CMA-PPO with 3D action space {N_CTU, N_r, N_GB}; the paper's GB "
            "retransmission mechanism requires CMA-PPO-configured N^GB_i to "
            "provide sufficient GB capacity (empirical NormL1: agent 0.2785 "
            "vs static 0.3968). 'static' uses fixed MCG config (registered "
            "production Fig.6/7 protocol; agent track = diagnostic/Fig.8)."
        ),
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path("artifacts/legacy_5g/models"),
        help="Directory of trained CMA-PPO models for Fig.6/7 and Fig.8 agent track.",
    )
    parser.add_argument(
        "--fig8-track",
        choices=["agent", "static"],
        default="agent",
        help=(
            "Fig.8 evaluation track. 'agent' (default, production protocol "
            "R68e/R102) uses trained CMA-PPO for GB-enhanced and MCG-no-GB "
            "(paper-faithful); 'static' uses fixed MCG config (fallback). "
            "Note: Fig.6/7 production protocol is separately 'static' "
            "(R68e/R102/R116, --fig67-track)."
        ),
    )
    parser.add_argument(
        "--config-track",
        choices=list(VALID_CONFIG_TRACKS),
        default=None,
        help=(
            "Configuration track (GAP-1 fix). 'calibration' = production "
            "track (default; R101 removed the scenario-adaptive knobs, physics "
            "now unified with the paper-literal config; differs from fidelity "
            "only in the RL training method); 'fidelity' = paper-literal "
            "Algorithm-4 RL (per-agent critic, Eq.20 return-baseline advantage) "
            "for Fig.11/12. When omitted, falls back to the "
            "REPRO_CONFIG_TRACK environment variable (default calibration)."
        ),
    )
    parser.add_argument("--train-episodes", type=int, default=300,
                        help="训练 episode 数 (默认300, 满足 project_memory 'offline pre-training' 硬约束)")
    parser.add_argument("--train-eval-runs", type=int, default=10)
    parser.add_argument(
        "--cmappo-reward-mode",
        choices=["bs_decoded", "fiveg_deadline", "paper_e2e_deadline"],
        default="paper_e2e_deadline",
        help="Reward mode for Fig. 11/12 CMA-PPO training. "
             "paper_e2e_deadline matches Eq.17 N_suc definition "
             "(decoded AND transmitted to receiver UNDER deadline).",
    )
    parser.add_argument(
        "--cmappo-action-projection-mode",
        choices=["static_mcg_slots", "paper_dynamic_repetition"],
        default="paper_dynamic_repetition",
        help=(
            "Action projection mode for Fig. 11/12 CMA-PPO training. "
            "paper_dynamic_repetition (default): 3D action space "
            "{N_CTU, N_r, N_GB} (P5-1 fix: offset_head removed, "
            "start_offset fixed to CG index i), consistent with "
            "Fig.6/7/8 and project_memory.md hard constraint. "
            "static_mcg_slots: legacy mode without N_GB control."
        ),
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
    args.gateway_capacity_override = fig910_profile["metadata"].get(
        "gateway_capacity_override"
    )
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
