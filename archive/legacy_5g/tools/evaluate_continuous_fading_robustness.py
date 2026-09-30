"""
Continuous Fading & Imperfect SIC End-to-End Robustness Evaluation Tool
(链路层连续衰落与非理想 SIC 端到端鲁棒性评估验证探针)

Objective:
- 闭环验证 Pillar 4: 将物理层真实多径瑞利衰落 (Rayleigh Fading |h|^2 ~ Exp(1))、
  开环功控误差 (PCE log-normal fluctuation sigma_pce in [0, 3.0] dB) 与
  串行干扰消除残余系数 (Imperfect SIC residual factor chi in [0, 0.10])
  注入 5G-TSN 全流程多子帧端到端仿真闭环中。
- 对比基线 (Aligned Phase, slot0_r155) 与 提出的确定性到达均衡 (ABP, balance4)。
- 输出格式化指标与 JSON 报告至 artifacts/legacy_5g/logs/continuous_fading_e2e_results.json。
"""

from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path

import argparse
import copy
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Any

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np

# Load internal tools
def _load_tool(name: str, filename: str):
    p = tool_path(filename)
    spec = importlib.util.spec_from_file_location(name, p)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod

_r170 = _load_tool("perturb_load_phase_control_probe", "perturb_load_phase_control.py")
r142 = _load_tool("r142_probe", "r142_fig8_e2e_decomposition.py")

from reproduction.core import simulation_v4
from reproduction.entrypoints import generate_paper_figures_v2 as gp
from reproduction import fig67

LoadPhaseFlowGenerator = _r170.LoadPhaseFlowGenerator
audit_generator = _r170.audit_generator


def run_e2e_fading_simulation_cell(
    scenario: str = "heavy",
    distribution: str = "beta",
    num_subframes: int = 100,
    phi: float = 0.75,
    phase_mode: str = "balance4",
    enable_continuous_fading: bool = True,
    pce_sigma_db: float = 1.5,
    sic_residual_chi: float = 0.05,
    seed: int = 42,
    num_devices: int = 10000,
) -> Dict[str, Any]:
    """Execute a single end-to-end multi-subframe simulation under continuous fading."""
    gp.seed_all(seed)
    np.random.seed(seed)

    t_sub = fig67.paper_t_sub(distribution, scenario)
    sim = fig67.make_sim_from_profile(
        num_devices, num_subframes, distribution, scenario, t_sub, "paper_public"
    )

    # Configure physical layer continuous fading & SIC imperfections
    sim.params.enable_continuous_fading = enable_continuous_fading
    sim.params.pce_sigma_db = pce_sigma_db
    sim.params.sic_residual_chi = sic_residual_chi

    # Configure traffic arrival phase generator
    gen = LoadPhaseFlowGenerator.from_generator(
        sim.flow_generator, phi,
        load_mode="budget_constant",
        phase_mode=phase_mode,
        phase_seed=seed,
    )
    sim.flow_generator = gen
    audit = audit_generator(gen, num_subframes)

    # Instantiate frameworks under modified params
    frameworks = simulation_v4.create_mcg_frameworks(
        sim.params, sim.channel_model, sim.frame_structure, sim.sic_decoder
    )
    inner = frameworks["gb_enhanced"]

    arrivals: List[List[Any]] = [[] for _ in range(num_subframes)]
    zero_margin_drops = 0
    gb_total_5g = 0

    t0 = time.time()
    for sf_idx in range(num_subframes):
        flows_data = gen.generate_flows(sf_idx, num_subframes)
        if not flows_data:
            continue
        devices, flows_list = zip(*flows_data)
        access_rng_state = np.random.get_state()
        flows_gb = simulation_v4._clone_flows(list(flows_list))
        np.random.set_state(access_rng_state)

        res, _ = inner.process_subframe(list(devices), flows_gb, sf_idx)
        gb_total_5g += simulation_v4.fig67_success_count(
            flows_gb, res, sim.params.slot_duration_ms, "bs_decoded"
        )

        best = gp._best_transmission_results(res)
        for result in best.values():
            tsn_flow = gp._fig8_tsn_flow_from_result(sim.params, result)
            if tsn_flow is None:
                zero_margin_drops += 1
                continue
            entry_slot = int(round(tsn_flow.generation_time / sim.params.slot_duration_ms))
            entry_subframe = entry_slot // sim.params.T_frame
            if 0 <= entry_subframe < num_subframes:
                arrivals[entry_subframe].append(tsn_flow)
            else:
                zero_margin_drops += 1

        np.random.set_state(access_rng_state)

    elapsed = time.time() - t0

    # Run TSN Gateway CQF + AoS replay
    e2e_res = r142.e2e_replay(sim.params, arrivals, "aos_cqf")

    offered = int(audit.get("total", 0))
    tsn_in = int(sum(len(b) for b in arrivals))
    e2e_succ = int(e2e_res.get("success", 0))
    tsn_stale = int(e2e_res.get("stale_drops", 0))

    rate_5g = (gb_total_5g / offered * 100.0) if offered > 0 else 0.0
    rate_e2e = (e2e_succ / offered * 100.0) if offered > 0 else 0.0

    return {
        "scenario": scenario,
        "distribution": distribution,
        "phase_mode": phase_mode,
        "enable_continuous_fading": enable_continuous_fading,
        "pce_sigma_db": pce_sigma_db,
        "sic_residual_chi": sic_residual_chi,
        "offered_flows": offered,
        "gb_5g_decoded": int(gb_total_5g),
        "rate_5g_pct": round(rate_5g, 2),
        "tsn_arrivals": tsn_in,
        "zero_margin_drops": int(zero_margin_drops),
        "tsn_stale_drops": tsn_stale,
        "e2e_success": e2e_succ,
        "rate_e2e_pct": round(rate_e2e, 2),
        "wall_time_s": round(elapsed, 2),
    }


def evaluate_grid(
    scenarios: List[Tuple[str, str]] = [("heavy", "beta"), ("heavy", "poisson")],
    pce_grid: List[float] = [0.0, 1.5, 3.0],
    chi_grid: List[float] = [0.0, 0.05, 0.10],
    subframes: int = 100,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate end-to-end grid across PCE and SIC residual parameters."""
    print("=" * 80)
    print("5G-TSN 端到端连续瑞利衰落 + PCE + 非理想 SIC 闭环鲁棒性仿真")
    print(f"参数配置: Subframes={subframes}, Seed={seed}, Phi=0.75 (混合流)")
    print(f"扫描维度: PCE sigma in {pce_grid} dB, SIC chi in {chi_grid}")
    print("=" * 80)

    all_comparisons = []

    for scen, dist in scenarios:
        print(f"\n>>> 场景: {scen.upper()} ({dist.upper()}) <<<")
        header = f"{'PCE(dB)':<8} | {'chi':<6} | {'5G Aligned':<12} | {'5G ABP':<12} | {'5G Gain':<10} | {'E2E Aligned':<13} | {'E2E ABP':<13} | {'E2E Gain':<10}"
        print("-" * len(header))
        print(header)
        print("-" * len(header))

        for pce in pce_grid:
            for chi in chi_grid:
                # 1. Aligned Phase
                res_align = run_e2e_fading_simulation_cell(
                    scenario=scen,
                    distribution=dist,
                    num_subframes=subframes,
                    phi=0.75,
                    phase_mode="slot0_r155",
                    enable_continuous_fading=True,
                    pce_sigma_db=pce,
                    sic_residual_chi=chi,
                    seed=seed,
                )

                # 2. ABP Balanced Phase
                res_abp = run_e2e_fading_simulation_cell(
                    scenario=scen,
                    distribution=dist,
                    num_subframes=subframes,
                    phi=0.75,
                    phase_mode="balance4",
                    enable_continuous_fading=True,
                    pce_sigma_db=pce,
                    sic_residual_chi=chi,
                    seed=seed,
                )

                gain_5g_pp = round(res_abp["rate_5g_pct"] - res_align["rate_5g_pct"], 2)
                gain_e2e_pp = round(res_abp["rate_e2e_pct"] - res_align["rate_e2e_pct"], 2)
                gain_e2e_rel = round(
                    ((res_abp["e2e_success"] - res_align["e2e_success"]) / res_align["e2e_success"] * 100.0)
                    if res_align["e2e_success"] > 0 else 0.0,
                    2
                )

                str_5g_align = f"{res_align['gb_5g_decoded']} ({res_align['rate_5g_pct']}%)"
                str_5g_abp = f"{res_abp['gb_5g_decoded']} ({res_abp['rate_5g_pct']}%)"
                str_5g_gain = f"+{gain_5g_pp:.2f}pp"

                str_e2e_align = f"{res_align['e2e_success']} ({res_align['rate_e2e_pct']}%)"
                str_e2e_abp = f"{res_abp['e2e_success']} ({res_abp['rate_e2e_pct']}%)"
                str_e2e_gain = f"+{gain_e2e_pp:.2f}pp"

                print(f"{pce:<8.1f} | {chi:<6.2f} | {str_5g_align:<12} | {str_5g_abp:<12} | {str_5g_gain:<10} | {str_e2e_align:<13} | {str_e2e_abp:<13} | {str_e2e_gain:<10}")

                all_comparisons.append({
                    "scenario": scen,
                    "distribution": dist,
                    "pce_sigma_db": pce,
                    "sic_residual_chi": chi,
                    "aligned": res_align,
                    "abp": res_abp,
                    "gain_5g_pp": gain_5g_pp,
                    "gain_e2e_pp": gain_e2e_pp,
                    "gain_e2e_rel_pct": gain_e2e_rel,
                })

    output_data = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "subframes": subframes,
        "seed": seed,
        "phi": 0.75,
        "summary": {
            "total_cells_evaluated": len(all_comparisons),
            "all_abp_positive": all(c["gain_e2e_pp"] > 0 for c in all_comparisons),
            "min_e2e_gain_pp": min(c["gain_e2e_pp"] for c in all_comparisons),
            "max_e2e_gain_pp": max(c["gain_e2e_pp"] for c in all_comparisons),
            "mean_e2e_gain_pp": round(float(np.mean([c["gain_e2e_pp"] for c in all_comparisons])), 2),
        },
        "comparisons": all_comparisons,
    }

    out_path = ROOT / "artifacts/legacy_5g/logs" / "continuous_fading_e2e_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 80)
    print(f"评估完成! 结果已保存至: {out_path}")
    print(f"全网格验证结论: ABP 全正率 (All-Positive) = {output_data['summary']['all_abp_positive']}")
    print(f"端到端增益跨度: [{output_data['summary']['min_e2e_gain_pp']:+.2f}pp, {output_data['summary']['max_e2e_gain_pp']:+.2f}pp], 均值 = {output_data['summary']['mean_e2e_gain_pp']:+.2f}pp")
    print("=" * 80)

    return output_data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Continuous Fading Robustness")
    parser.add_argument("--subframes", type=int, default=100, help="Number of subframes per cell (default: 100)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    args = parser.parse_args()

    evaluate_grid(subframes=args.subframes, seed=args.seed)
