"""R67 diagnosis: Fig.8 E2E transmittance decomposition + gateway capacity sensitivity.

背景 (R66 诊断): Fig.8 heavy 端到端改进 +58.5/+43.5% 远超论文 "up to 24.02%",
而我方 5G 侧改进 (~43%) 与论文 (40.13%) 接近 => E2E 阶段对 5G 增益的透过率
过高 (t_gb/t_mcg ≈ 1.0), 论文 E2E 阶段对 GB 增益有明显衰减 (t_gb/t_mcg ≤ 0.885)。

本脚本在 calibration 轨 (agent) 下分解 E2E 链路:
  5G 解码成功 -> deadline 余量为正 -> 落入 TSN 到达窗口 -> E2E 成功
逐阶段测量 gb_enhanced / mcg_no_gb 的数量与透过率, 并对网关入口容量乘数
(heavy 生产值=4, light=2) 做单变量敏感性 (1/2/4)。

性质: 诊断性测量, 不修改任何生产配置; 敏感性扫描用于定位"论文 Table III
缺失的交换机/网关容量"旋钮的行为方向, 不是拟合。

运行 (1000sf, 约 10 分钟, 需独立进程): run_r67_diagnosis.bat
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
import json
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from reproduction.entrypoints import generate_paper_figures_v2 as gp  # noqa: E402
from reproduction.core.simulation_v4 import (  # noqa: E402
    FlowGenerator, TSNNetwork, _apply_e2e_observation_override, _clone_flows,
)
from reproduction.fig910 import simulate_tsn_scheduler  # noqa: E402

ACCESS_KEYS = ("mcg_no_gb", "gb_enhanced")
MULTIPLIERS = (1, 2, 4)


def production_multiplier(scenario: str) -> int:
    return 4 if scenario == "heavy" else 2


def run_5g_stage(distribution: str, scenario: str, num_subframes: int,
                 config_track: str, models_dir: str) -> dict:
    """Replicates the Fig.8 5G stage (run_fig8_schemes) for mcg_no_gb and
    gb_enhanced only, saving TSN arrivals and per-stage counts."""
    from reproduction.core.cmappo_v3 import CMAPPOAgent, PPOConfig

    params, channel_model, frame_structure, sic_decoder = gp.create_system()
    params.gb_eligibility_model = "paper_algorithm"
    params.path_loss_model = "paper_eta"
    gp._set_calibration_params(params, scenario)

    model_path = gp.agent_model_path(models_dir, scenario, distribution,
                                     config_track)
    if not model_path.exists():
        raise FileNotFoundError(
            f"需要已训练的 calibration 模型: {model_path}")
    params.cmappo_action_projection_mode = "paper_dynamic_repetition"
    agent = CMAPPOAgent(PPOConfig())
    agent.load(str(model_path))

    frameworks = gp.create_mcg_frameworks(
        params, channel_model, frame_structure, sic_decoder)
    fg = FlowGenerator(params, channel_model, gp.scenario_devices(scenario),
                       distribution, gp.paper_t_sub(distribution, scenario))

    arrivals = {k: [[] for _ in range(num_subframes)] for k in ACCESS_KEYS}
    counts = {k: {"zero_margin": 0, "out_of_window": 0} for k in ACCESS_KEYS}
    n5g_ids = {k: set() for k in ACCESS_KEYS}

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

        actions, _, _ = agent.select_actions(observations, deterministic=True)
        action_dicts = agent.decode_actions(actions)

        rng_state = np.random.get_state()
        for access_key in ACCESS_KEYS:
            np.random.set_state(rng_state)
            flows_copy = _clone_flows(flows)
            tx_results, stats = frameworks[access_key].process_subframe(
                devices, flows_copy, sf, action_dicts)
            if access_key == "gb_enhanced":
                # R114 (2026-08-27): 观测语义对齐训练路径 (论文端到端),
                # 与 Fig.6/7 和 Fig.8 生产路径同步.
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
                        # R113 (2026-08-27): 论文序 (cc, sc, ic, suc, fail), 与
                        # 训练路径/R112 修复后的评估路径一致 (迁移模型期望论文序)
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
            best = gp._best_transmission_results(tx_results)
            n5g_ids[access_key].update(best.keys())
            for result in best.values():
                tsn_flow = gp._fig8_tsn_flow_from_result(params, result)
                if tsn_flow is None:
                    counts[access_key]["zero_margin"] += 1
                    continue
                entry_slot = int(round(
                    tsn_flow.generation_time / params.slot_duration_ms))
                entry_subframe = entry_slot // params.T_frame
                if 0 <= entry_subframe < num_subframes:
                    arrivals[access_key][entry_subframe].append(tsn_flow)
                else:
                    counts[access_key]["out_of_window"] += 1
        if (sf + 1) % 100 == 0:
            print(f"    sf {sf + 1}/{num_subframes} "
                  f"({time.time() - t0:.0f}s)", flush=True)

    return {
        "params": params,
        "arrivals": arrivals,
        "n5g": {k: len(v) for k, v in n5g_ids.items()},
        "counts": counts,
        "arrivals_in_window": {
            k: sum(len(b) for b in arrivals[k]) for k in ACCESS_KEYS},
        "elapsed_s": time.time() - t0,
    }


def e2e_replay(params, arrivals, scheduler: str, multiplier: int) -> float:
    arrivals_copy = [[copy.deepcopy(f) for f in batch] for batch in arrivals]
    return float(simulate_tsn_scheduler(
        params,
        arrivals_copy,
        scheduler,
        preserve_arrival_slot=True,
        carry_gateway_pending=True,
        aos_priority_order=False,
        gateway_capacity_multiplier=multiplier,
    )["success"])


def pct(a: float, b: float) -> float:
    return (a - b) / b * 100.0 if b else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--subframes", type=int, default=1000)
    ap.add_argument("--combos",
                    default="poisson_heavy,beta_heavy,poisson_light,beta_light")
    ap.add_argument("--config-track", default="calibration")
    ap.add_argument("--models-dir", default=str(ROOT / "artifacts/legacy_5g/models"))
    ap.add_argument("--out", default=str(ROOT / "artifacts/legacy_5g/logs" / "r67_e2e_diagnosis.json"))
    args = ap.parse_args()

    results = {}
    for combo in args.combos.split(","):
        distribution, scenario = combo.strip().split("_", 1)
        print(f"\n=== {combo}: 5G stage ({args.subframes}sf, agent, "
              f"{args.config_track}) ===", flush=True)
        stage = run_5g_stage(distribution, scenario, args.subframes,
                             args.config_track, args.models_dir)
        params = stage["params"]
        prod_mult = production_multiplier(scenario)

        entry = {
            "n5g": stage["n5g"],
            "imp_5g_pct": pct(stage["n5g"]["gb_enhanced"],
                              stage["n5g"]["mcg_no_gb"]),
            "zero_margin": stage["counts"],
            "arrivals_in_window": stage["arrivals_in_window"],
            "stage_elapsed_s": stage["elapsed_s"],
            "e2e_cqf": {},
            "production_multiplier": prod_mult,
        }

        for mult in MULTIPLIERS:
            row = {}
            for key in ACCESS_KEYS:
                row[key] = e2e_replay(params, stage["arrivals"][key],
                                      "cqf", mult)
                row[f"{key}_aos"] = e2e_replay(params, stage["arrivals"][key],
                                               "aos_cqf", mult)
            row["imp_e2e_pct"] = pct(row["gb_enhanced"], row["mcg_no_gb"])
            row["t_gb"] = row["gb_enhanced"] / max(1, stage["n5g"]["gb_enhanced"])
            row["t_mcg"] = row["mcg_no_gb"] / max(1, stage["n5g"]["mcg_no_gb"])
            row["aos_equals_cqf"] = all(
                row[f"{k}_aos"] == row[k] for k in ACCESS_KEYS)
            row["aos_imp_e2e_pct"] = pct(row["gb_enhanced_aos"],
                                         row["mcg_no_gb_aos"])
            entry["e2e_cqf"][f"mult{mult}"] = row
            print(f"  mult={mult}: MCG={row['mcg_no_gb']:.0f} "
                  f"GB={row['gb_enhanced']:.0f} imp={row['imp_e2e_pct']:.2f}% "
                  f"(t_gb={row['t_gb']:.3f}, t_mcg={row['t_mcg']:.3f}) "
                  f"AoS==CQF: {row['aos_equals_cqf']} "
                  f"[AoS imp={row['aos_imp_e2e_pct']:.2f}%]",
                  flush=True)

        print(f"  5G: MCG={entry['n5g']['mcg_no_gb']} "
              f"GB={entry['n5g']['gb_enhanced']} imp={entry['imp_5g_pct']:.2f}%"
              f" | zero_margin={entry['zero_margin']}",
              flush=True)
        results[combo] = entry

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "subframes": args.subframes,
        "config_track": args.config_track,
        "note": "diagnostic only; production config unchanged",
        'results': results,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                        encoding="utf-8")
    print(f"\n结果已保存: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
