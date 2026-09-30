# -*- coding: utf-8 -*-
"""R143 (2026-08-31): SCG 时延记账语义 A/B (只读).

待决策项 (R67c v1_verdict 遗留, 用户决策): _scg_latency_slots 二选一
  - prod   (Round 15 slot_index 公式, 当前生产): wait + slot_index + 1
  - offset0 (单偏移语义, 偏移=slot 0):            wait + 0 + 1
  - offset3 (单偏移语义, 偏移=slot 3):            wait + 3 + 1

对 light (beta/poisson) + heavy_poisson 对照, 同一 seed 下只改 SCG 时延记账,
量化三个指标:
  1) 5G 层 SCG/MCG (arrivals_in_window 口径, 论文隐含 0.96/0.96/0.745)
  2) E2E 层 SCG/MCG (论文数字化 0.558/0.549/0.400)
  3) Fig.8 scg_ratio (论文数字化 97.6%/93.6%/209.7%)

性质: 只读诊断, 不修改任何生产配置/代码/结果; 5G 阶段语义与 R142 一致
(R125+ 生产, calibration agent, R105d RNG 隔离, R114 观测覆盖), 插桩 TSN
调度器经逐位自检与生产 simulate_tsn_scheduler 一致 (e2e_replay 内建).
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
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from reproduction.entrypoints import generate_paper_figures_v2 as gp
from reproduction.core.cmappo_v3 import CMAPPOAgent, PPOConfig
from reproduction.core.simulation_v4 import TSNNetwork

# 复用 R142 已自检的辅助 (e2e_replay 内建逐位自检 vs 生产 simulate_tsn_scheduler)
_spec = importlib.util.spec_from_file_location(
    "r142_fig8_e2e_decomposition", tool_path("r142_fig8_e2e_decomposition.py"))
r142 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(r142)

ACCESS_KEYS = r142.ACCESS_KEYS
e2e_replay = r142.e2e_replay
pct = r142.pct

# 论文锚
PAPER_5G_IMPLIED_SCG_MCG = {   # (1+GB_vs_MCG)/(1+GB_vs_SCG), 论文自述 5G 层
    "beta_light": (1 + 0.1371) / (1 + 0.1829),
    "poisson_light": (1 + 0.0868) / (1 + 0.1297),
    "poisson_heavy": (1 + 0.4013) / (1 + 0.8806),
}
PAPER_E2E_SCG_MCG = {          # P99 500dpi 数字化 Fig.8 (SCG_AoS / MCG_AoS)
    "beta_light": 3239.0 / 5800.4,
    "poisson_light": 3555.0 / 6472.9,
    "poisson_heavy": 4482.6 / 11193.1,
}
PAPER_E2E_SCG_RATIO = {        # P99: (Prop-SCG)/SCG, %
    "beta_light": 97.576,
    "poisson_light": 93.632,
    "poisson_heavy": 209.662,
}

MODES = ("prod", "offset0", "offset3")


def _scg_mode_latency(params, flow, mode: str) -> int:
    """按模式计算 SCG 时延 (wait 到下一子帧 + 固定/随机 slot 记账)."""
    generation_slot = int(flow.generation_time / params.slot_duration_ms)
    slot_in_subframe = generation_slot % params.T_frame
    wait_slots = params.T_frame - slot_in_subframe
    if mode == "prod":
        raise ValueError("prod mode must use production _scg_latency_slots")
    if mode == "offset0":
        return wait_slots + 0 + 1
    if mode == "offset3":
        return wait_slots + 3 + 1
    raise ValueError(f"unknown mode {mode}")


def run_5g_stage_ab(distribution: str, scenario: str, num_subframes: int,
                    models_dir: str, mode: str) -> dict:
    """R142 run_5g_stage 同语义副本; mode!=prod 时对 scg 结果做 latency 覆盖.

    seed 由调用方在每次 (combo, mode) 前固定, 保证 A/B 同流量 (MCG/GB 逐位一致).
    """
    from reproduction.core.simulation_v4 import FlowGenerator, _apply_e2e_observation_override, _clone_flows
    from reproduction.fig910 import _tsn_hop_slots

    params, channel_model, frame_structure, sic_decoder = gp.create_system()
    params.gb_eligibility_model = "paper_algorithm"
    params.path_loss_model = "paper_eta"
    gp._set_calibration_params(params, scenario)

    model_path = gp.agent_model_path(models_dir, scenario, distribution,
                                     "calibration")
    if not model_path.exists():
        raise FileNotFoundError(f"missing calibration model: {model_path}")
    params.cmappo_action_projection_mode = "paper_dynamic_repetition"
    agent = CMAPPOAgent(PPOConfig())
    agent.load(str(model_path))

    frameworks = gp.create_mcg_frameworks(
        params, channel_model, frame_structure, sic_decoder)
    fg = FlowGenerator(params, channel_model, gp.scenario_devices(scenario),
                       distribution, gp.paper_t_sub(distribution, scenario))

    arrivals = {k: [[] for _ in range(num_subframes)] for k in ACCESS_KEYS}
    flow_meta = {k: {} for k in ACCESS_KEYS}
    n5g = {k: 0 for k in ACCESS_KEYS}
    zero_margin = {k: 0 for k in ACCESS_KEYS}
    out_of_window = {k: 0 for k in ACCESS_KEYS}

    history_length = 4
    obs_history = [
        deque([np.zeros(5, dtype=np.float32)] * history_length,
              maxlen=history_length)
        for _ in range(params.num_cgs)
    ]
    zero_obs = [np.zeros(5, dtype=np.float32) for _ in range(params.num_cgs)]
    observations = []
    for cg_id in range(params.num_cgs):
        obs_history[cg_id].append(zero_obs[cg_id])
        observations.append(np.concatenate(list(obs_history[cg_id])))

    t0 = time.time()
    for sf in range(num_subframes):
        flows_data = fg.generate_flows(sf, num_subframes)
        if not flows_data:
            continue
        devices, flows = zip(*flows_data)
        devices, flows = list(devices), list(flows)

        rng_state_before = np.random.get_state()
        actions, _, _ = agent.select_actions(observations, deterministic=True)
        action_dicts = agent.decode_actions(actions)

        for access_key in ACCESS_KEYS:
            np.random.set_state(rng_state_before)
            flows_copy = _clone_flows(flows)
            if access_key in ("mcg_no_gb", "gb_enhanced"):
                tx_results, stats = frameworks[access_key].process_subframe(
                    devices, flows_copy, sf, action_dicts)
                if access_key == "gb_enhanced":
                    _apply_e2e_observation_override(
                        flows_copy, tx_results, TSNNetwork(params),
                        params.slot_duration_ms,
                        stats.get('cg_stats', {}), params.num_cgs,
                    )
                    cg_stats = stats.get('cg_stats', {})
                    observations = []
                    for cg_id in range(params.num_cgs):
                        if cg_stats and cg_id in cg_stats:
                            cg = cg_stats[cg_id]
                            obs = np.array([
                                float(cg.get('collision_ctus', 0)),
                                float(cg.get('singleton_ctus', 0)),
                                float(cg.get('idle_ctus', 0)),
                                float(cg.get('success_flows', 0)),
                                float(cg.get('failed_flows', 0)),
                            ], dtype=np.float32)
                        else:
                            obs = np.zeros(5, dtype=np.float32)
                        obs_history[cg_id].append(obs)
                        observations.append(
                            np.concatenate(list(obs_history[cg_id])))
            else:
                tx_results, stats = frameworks[access_key].process_subframe(
                    devices, flows_copy, sf)

            best = gp._best_transmission_results(tx_results)
            n5g[access_key] += len(best)
            for result in best.values():
                snap = getattr(result, "flow_snapshot", None)
                if access_key == "scg" and mode != "prod":
                    # 只读覆盖: 浅拷贝 result, 仅改 latency 记账 (不动生产对象)
                    result = copy.copy(result)
                    result.latency_slots = _scg_mode_latency(
                        params, snap, mode)
                meta = {
                    "stage": result.stage,
                    "latency_slots": int(result.latency_slots),
                    "flow_type": snap.flow_type.value if snap is not None else "unknown",
                    "deadline": float(snap.deadline) if snap is not None else -1.0,
                    "hop": int(_tsn_hop_slots(snap)) if snap is not None else 1,
                    "deadline_satisfied": bool(
                        result.latency_slots * params.slot_duration_ms
                        <= (snap.deadline if snap is not None else -1.0)),
                }
                tsn_flow = gp._fig8_tsn_flow_from_result(params, result)
                if tsn_flow is None:
                    zero_margin[access_key] += 1
                    continue
                entry_slot = int(round(
                    tsn_flow.generation_time / params.slot_duration_ms))
                entry_subframe = entry_slot // params.T_frame
                if 0 <= entry_subframe < num_subframes:
                    tsn_flow._5g_meta = meta
                    arrivals[access_key][entry_subframe].append(tsn_flow)
                    flow_meta[access_key][result.flow_id] = meta
                else:
                    out_of_window[access_key] += 1

        if (sf + 1) % 250 == 0:
            print(f"    sf {sf + 1}/{num_subframes} "
                  f"({time.time() - t0:.0f}s)", flush=True)

    return {
        "params": params,
        "arrivals": arrivals,
        "flow_meta": flow_meta,
        "n5g": n5g,
        "zero_margin": zero_margin,
        "out_of_window": out_of_window,
        "arrivals_in_window": {k: sum(len(b) for b in arrivals[k])
                               for k in ACCESS_KEYS},
        "elapsed_s": time.time() - t0,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--subframes", type=int, default=1000)
    ap.add_argument("--combos",
                    default="beta_light,poisson_light,poisson_heavy")
    ap.add_argument("--modes", default="prod,offset0,offset3")
    ap.add_argument("--models-dir", default=str(ROOT / "artifacts/legacy_5g/models"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(ROOT / "artifacts/legacy_5g/logs" / "r143_scg_latency_ab.json"))
    args = ap.parse_args()

    combos = [c.strip() for c in args.combos.split(",")]
    modes = [m.strip() for m in args.modes.split(",")]
    for m in modes:
        assert m in MODES, m

    results = {}
    for combo in combos:
        distribution, scenario = combo.strip().split("_", 1)
        combo_rows = {}
        mcg_ref = gb_ref = None
        for mode in modes:
            print(f"\n=== {combo} mode={mode} ({args.subframes}sf, "
                  f"seed={args.seed}, calibration agent) ===", flush=True)
            np.random.seed(args.seed)   # A/B 同流量: MCG/GB 应逐位一致
            stage = run_5g_stage_ab(distribution, scenario, args.subframes,
                                    args.models_dir, mode)
            params = stage["params"]
            n5g = stage["n5g"]
            if mcg_ref is None:
                mcg_ref, gb_ref = n5g["mcg_no_gb"], n5g["gb_enhanced"]
            else:
                # A/B 自检: 同 seed 下 MCG/GB 必须逐位一致 (只动 SCG)
                assert n5g["mcg_no_gb"] == mcg_ref and n5g["gb_enhanced"] == gb_ref, (
                    f"A/B seed check failed {combo} {mode}: "
                    f"{n5g['mcg_no_gb']}/{n5g['gb_enhanced']} vs "
                    f"{mcg_ref}/{gb_ref}")

            row = {
                "mode": mode,
                "n5g": n5g,
                "arrivals_in_window": stage["arrivals_in_window"],
                "zero_margin": stage["zero_margin"],
                "out_of_window": stage["out_of_window"],
                "e2e": {},
            }
            for scheduler in ("cqf", "aos_cqf"):
                inst = {k: e2e_replay(params, stage["arrivals"][k], scheduler)
                        for k in ACCESS_KEYS}
                scg_succ = inst["scg"]["success"]
                mcg_succ = inst["mcg_no_gb"]["success"]
                gb_succ = inst["gb_enhanced"]["success"]
                row["e2e"][scheduler] = {
                    "success": {k: inst[k]["success"] for k in ACCESS_KEYS},
                    "arrived": {k: inst[k]["arrived"] for k in ACCESS_KEYS},
                    "scg_buckets": inst["scg"]["buckets"],
                    "t_scg": scg_succ / max(1, n5g["scg"]),
                    "scg_over_mcg": scg_succ / max(1, mcg_succ),
                    "scg_ratio_pct": 100.0 * (gb_succ - scg_succ) / max(1, scg_succ),
                }
            a5g = stage["arrivals_in_window"]
            row["fiveg_scg_over_mcg"] = a5g["scg"] / max(1, a5g["mcg_no_gb"])
            combo_rows[mode] = row
            print(f"    5G SCG/MCG={row['fiveg_scg_over_mcg']:.3f} "
                  f"(paper {PAPER_5G_IMPLIED_SCG_MCG[combo]:.3f}) | "
                  f"E2E SCG/MCG={row['e2e']['cqf']['scg_over_mcg']:.3f} "
                  f"(paper {PAPER_E2E_SCG_MCG[combo]:.3f}) | "
                  f"scg_ratio={row['e2e']['cqf']['scg_ratio_pct']:.1f}% "
                  f"(paper {PAPER_E2E_SCG_RATIO[combo]:.1f}%) | "
                  f"t_scg={row['e2e']['cqf']['t_scg']:.3f}", flush=True)
        results[combo] = combo_rows

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "subframes": args.subframes,
        "seed": args.seed,
        "note": ("R143 read-only A/B: SCG latency accounting semantics; "
                 "same-seed flows, only SCG latency formula varies; "
                 "production config/code unchanged"),
        "paper_anchors": {
            "fiveg_implied_scg_over_mcg": {
                k: round(v, 4) for k, v in PAPER_5G_IMPLIED_SCG_MCG.items()},
            "e2e_digitized_scg_over_mcg": {
                k: round(v, 4) for k, v in PAPER_E2E_SCG_MCG.items()},
            "e2e_digitized_scg_ratio_pct": PAPER_E2E_SCG_RATIO,
        },
        'results': results,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                        encoding="utf-8")
    print(f"\n结果已保存: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
