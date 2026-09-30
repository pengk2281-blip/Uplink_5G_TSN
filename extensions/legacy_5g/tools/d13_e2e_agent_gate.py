"""R168 (2026-09-03): 主线方案 5G->TSN 端到端对照（agent 轨, read-only）.

问题背景 (P0-2, D13 写作闭环):
  主判词 (R159/R161/R167) 全部是 5G 侧 gb_enhanced bs_decoded (mixed traffic,
  D6/D7-B/ctrl/ctrl_stg agent)。审稿人必问: 论文的端到端指标是 TSN 侧交付
  (Fig.8 语义), 你的方案只证明 5G 侧增量, 未证明该增量经过 TSN 网关
  (cap 截断 / stale 丢弃 / AoS gate / deadline miss) 后仍然保留 —— 尤其
  stagger 把周期流错峰到 slot 0/1/2, 会改变流到达 TSN 网关的时隙分布,
  可能被 AoS gate 拒绝或挤占 CQF 容量。

本探针把主线方案 (E4/R161 模型) 的 agent-track eval 从 "5G 计数" 扩展到
  5G 成功流 (gb_enhanced, best per-flow, R114 观测语义)
    -> TSN 到达转换 (gp._fig8_tsn_flow_from_result, zero_margin)
    -> TSN 调度 (r142 instrumented_tsn_scheduler 语义, 经 e2e_replay 自检
       vs 生产 simulate_tsn_scheduler; mult=1, preserve_arrival_slot,
       carry_gateway_pending) for scheduler in {cqf, aos_cqf}
    -> e2e 成功流数

5G 阶段逐 run 复刻 _d6.eval_agent 的确定性 roll-out (seed=42+run; random/
np/torch seed; sim=build_sim + D5MixedFlowGenerator(phi, stagger); env=
PeriodEnv reward_mode="bs_decoded")。仅在 env.mcg_framework (GBEnhancedMCG
GFNOMA 实例) 的 process_subframe 上挂只读收集器, 不改生产代码/RNG。

锚点 (identity): 每 cell 的 5G gb 从 E4 矩阵 (artifacts/legacy_5g/logs/perturb_E4_phi_matrix.
json; col d7b_agent/ctrl_agent/ctrl_stg_agent) 与 R161 (artifacts/legacy_5g/logs/perturb_E4_
fair_retrain_phi50.json; d7b_gb_runs) 实时读取, 逐 run / mean 对比;
rel err > 0.5% 即锚点 FAIL (roll-out 有偏差, e2e 结论不可信)。

PREREGISTERED VERDICTS (3-run 模式; e2e 均值; scheduler=aos_cqf):
  P1 anchor: 全部 cell 5G mean rel err <= 0.5%。
  A  mainline e2e (phi=0.75): e2e_d7b >= e2e_ctrl 且
     retention_pct_A = (e2e_d7b-e2e_ctrl)/e2e_ctrl /
                        (gb_d7b-gb_ctrl)/gb_ctrl * 100 >= 50%, 两 scen。
  B  stagger 无 TSN 代价 (phi in {0.75,0.5}): ctrl_stg vs ctrl 的 5G 增量
     为正时, e2e retention_pct_B >= 30% 记 PASS, (0,30) 记衰减未翻转
     (审视), <0 记 FAIL (机制在 TSN 端翻负)。
  E  phi=0 回退 (R167 规则): e2e_ctrl >= e2e_d7b (两 scen)。
  F  phi=0.5 fair-retrain 主线 (R161): e2e_d7b50 >= e2e_ctrl (两 scen)。

观测附注 (已知同构): r142 生产轨 cqf == aos_cqf (全 combo 相等) —— 本复现
AoS gate 未造成额外选择; P0-2 同构则记录 e2e_success 即可, 不再区分。

性质: read-only; 只加载模型 + 跑确定性 eval + 输出 logs JSON。不改生产
配置/代码/pkl。失败判词如实上报 (不硬凑)。

运行:
  python extensions/legacy_5g/tools/d13_e2e_agent_gate.py --phis 0.75,0.5,0 --eval-runs 3
  python extensions/legacy_5g/tools/d13_e2e_agent_gate.py --smoke   # heavy_beta x {0.75}, 1 run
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
import importlib.util
import json
import random
import sys
import time
import types
from datetime import datetime
from pathlib import Path

import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reproduction.entrypoints import generate_paper_figures_v2 as gp  # noqa: E402

DIST_BY_SCENARIO = {"heavy_beta": "beta", "heavy_poisson": "poisson"}
SEED = 42
EVAL_SF = 300
SCHEDULERS = ("cqf", "aos_cqf")
MAIN_SCHEDULER = "aos_cqf"   # 论文 AoS 门 + CQF 主判词

# model key -> (file tag suffix, obs dim); ctrl = R136 生产模型
MODEL_KEYS = {
    "d7b": ("d6phi75_stg", 21),    # D7-B feature agent (stagger env)
    "d7b50": ("d6phi50_stg", 21),   # R161 fair-retrain @ phi=0.5
    "ctrl": (None, 20),             # R136 production agent
}
# agent cell -> (col, phi, model key, env_stagger, use_features)
CELLS = [
    ("d7b", 0.75, "d7b", True, True),
    ("ctrl", 0.75, "ctrl", False, False),
    ("ctrl_stg", 0.75, "ctrl", True, False),
    ("d7b", 0.5, "d7b", True, True),
    ("d7b50", 0.5, "d7b50", True, True),
    ("ctrl", 0.5, "ctrl", False, False),
    ("ctrl_stg", 0.5, "ctrl", True, False),
    ("d7b", 0.0, "d7b", True, True),
    ("ctrl", 0.0, "ctrl", False, False),
]
# E4 列名 -> 本探针 col
E4_COL = {"d7b": "d7b_agent", "ctrl": "ctrl_agent",
          "ctrl_stg": "ctrl_stg_agent"}


def _load_tool(name: str, filename: str):
    path = tool_path(filename)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


d6 = _load_tool("perturb_d6_probe", "perturb_d6_mixed_retrain.py")
r142 = _load_tool("r142_probe", "r142_fig8_e2e_decomposition.py")


def model_path(scenario: str, key: str) -> Path:
    tag, _ = MODEL_KEYS[key]
    if tag is None:
        return ROOT / "artifacts/legacy_5g/models" / f"cmappo_{scenario}.pt"
    return ROOT / "artifacts/legacy_5g/models" / f"cmappo_{scenario}_{tag}.pt"



def flow_type_name(t) -> str:
    return {0: 'ES', 1: 'CL', 2: 'LA', 'emergency_stop': 'ES',
            'closed_loop': 'CL', 'level_alarm': 'LA'}.get(t, f'T{t}')


def _aggregate_buckets(buckets: dict) -> dict:
    """{stage: {5g_stage: {latency_band: n}}}  (across flow_type)."""
    agg: dict = {}
    for key_str, val in buckets.items():
        parts = str(key_str).split(' ')
        if len(parts) != 4:
            continue
        stage, _ft, gb_stage, band = parts
        agg.setdefault(stage, {}).setdefault(gb_stage, {})[band] = \
            int(agg.get(stage, {}).get(gb_stage, {}).get(band, 0)) + int(val)
    return agg
def _anchor_runs(scenario: str, col: str, phi: float) -> list[float]:
    """从 E4 矩阵 / R161 日志读取 5G 锚点 (3 runs, seed 42..44)."""
    if col == "d7b50":
        p = ROOT / "artifacts/legacy_5g/logs" / "perturb_E4_fair_retrain_phi50.json"
        d = json.loads(p.read_text(encoding="utf-8"))
        return [float(x) for x in d['models'][scenario]["d7b_gb_runs"]]
    p = ROOT / "artifacts/legacy_5g/logs" / "perturb_E4_phi_matrix.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    for row in d["rows"][scenario]:
        if abs(row["phi"] - phi) < 1e-9:
            cell = row.get(E4_COL[col]) or {}
            if cell.get("error"):
                raise ValueError(f"E4 锚点 {scenario} {col}@{phi} error: "
                                 f"{cell['error']}")
            return [float(x) for x in cell["gb_runs"]]
    raise KeyError(f"E4 锚点缺失 {scenario} {col}@{phi}")




def _agg_runs_mean(runs: list, field: str) -> dict:
    """{stage: {gs: {band: mean}}} over runs of field dict."""
    total: dict = {}
    for rd in runs:
        for stage, gs_map in (rd.get(field) or {}).items():
            for gs, band_map in gs_map.items():
                for band, n in band_map.items():
                    k = (stage, gs, band)
                    total[k] = total.get(k, 0.0) + float(n)
    n = max(1, len(runs))
    out: dict = {}
    for (stage, gs, band), v in sorted(total.items()):
        out.setdefault(stage, {}).setdefault(gs, {})[band] = round(v / n, 1)
    return out
def mean(vals) -> float:
    return float(sum(vals)) / len(vals) if vals else float("nan")


def rel_err(a: float, b: float) -> float:
    return abs(a - b) / b * 100.0 if b else float("inf")


def pct_inc(a: float, b: float) -> float:
    return (a - b) / b * 100.0 if b else float("nan")


def eval_collect(agent, scenario: str, distribution: str, phi: float,
                 stagger: bool, use_features: bool, seed: int,
                 num_runs: int, eval_sf: int) -> list[dict]:
    """逐 run 复刻 _d6.eval_agent 确定性语义 + 逐流 TSN 到达收集.

    只在 env.mcg_framework (GBEnhancedMCGGFNOMA 实例) 上挂只读 process_
    subframe 收集器; 不改 RNG / 生产类.  每 run 重建 sim/env (同 E4/R161).
    """
    runs_out = []
    for run in range(num_runs):
        rs = seed + run
        random.seed(rs)
        np.random.seed(rs)
        torch.manual_seed(rs)
        sim = d6.build_sim(scenario, distribution, eval_sf)
        env = d6.build_env(sim, distribution, eval_sf, phi, stagger,
                           use_features, reward_mode="bs_decoded")
        params = sim.params
        arrivals = [[] for _ in range(eval_sf)]
        flow_meta: dict = {}
        bucket = {"zero_margin": 0, "out_of_window": 0}

        inner = env.mcg_framework
        orig_process = inner.process_subframe

        def _patched(self, devices, flows, sf, action_dicts=None):
            results_5g, stats_5g = orig_process(devices, flows, sf,
                                                action_dicts)
            best = gp._best_transmission_results(results_5g)
            for result in best.values():
                snap = getattr(result, "flow_snapshot", None)
                meta = {
                    "stage": getattr(result, "stage", "?"),
                    "latency_slots": int(getattr(result, "latency_slots", 0)),
                    "flow_type": flow_type_name(
                        snap.flow_type.value if snap is not None else -1),
                    "deadline": float(snap.deadline) if snap is not None else -1.0,
                    "hop": int(r142._tsn_hop_slots(snap))
                           if snap is not None else 1,
                }
                tsn_flow = gp._fig8_tsn_flow_from_result(params, result)
                if tsn_flow is None:
                    bucket["zero_margin"] += 1
                    continue
                entry_slot = int(round(
                    tsn_flow.generation_time / params.slot_duration_ms))
                entry_subframe = entry_slot // params.T_frame
                if 0 <= entry_subframe < eval_sf:
                    tsn_flow._5g_meta = meta
                    arrivals[entry_subframe].append(tsn_flow)
                    flow_meta[int(result.flow_id)] = meta
                else:
                    bucket["out_of_window"] += 1
            return results_5g, stats_5g

        inner.process_subframe = types.MethodType(_patched, inner)
        try:
            obs = env.reset()
            total = 0.0
            t0 = time.time()
            for _ in range(eval_sf):
                actions, _, _ = agent.select_actions(obs,
                                                     deterministic=True)
                obs, reward, done, _ = env.step(
                    agent.decode_actions(actions))
                total += float(reward)
                if done:
                    break
            elapsed = time.time() - t0
        finally:
            inner.process_subframe = orig_process

        e2e = {}
        for scheduler in SCHEDULERS:
            e2e[scheduler] = r142.e2e_replay(params, arrivals, scheduler)
        runs_out.append({
            "rs": rs,
            "gb_total_5g": float(total),
            "n_arrivals_tsn": sum(len(b) for b in arrivals),
            "zero_margin": bucket["zero_margin"],
            "out_of_window": bucket["out_of_window"],
            "e2e_success": {s: int(e2e[s]["success"]) for s in SCHEDULERS},
            "e2e_cqf_eq_aos": bool(
                e2e["cqf"]["success"] == e2e["aos_cqf"]["success"]),
            "aos_discard_agg": _aggregate_buckets(
                e2e["aos_cqf"].get("buckets", {})),
            "aos_success_agg": _aggregate_buckets(
                e2e["aos_cqf"].get("success_detail", {})),
            "elapsed_s": round(elapsed, 1),
        })
        last = runs_out[-1]
        print(f"    run rs={rs} 5G={total:.0f} arr={last['n_arrivals_tsn']} "
              f"e2e_cqf={last['e2e_success']['cqf']} "
              f"e2e_aos={last['e2e_success']['aos_cqf']} "
              f"(t={last['e2e_success']['aos_cqf'] / max(1.0, total):.3f}, "
              f"{elapsed:.0f}s)", flush=True)
    return runs_out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scenarios", nargs="+",
                    default=["heavy_beta", "heavy_poisson"])
    ap.add_argument("--phis", default="0.75,0.5,0.0")
    ap.add_argument("--eval-runs", type=int, default=3)
    ap.add_argument("--sf", type=int, default=EVAL_SF)
    ap.add_argument("--out", default="artifacts/legacy_5g/logs/d13_e2e_agent_gate.json")
    ap.add_argument("--smoke", action="store_true",
                    help="heavy_beta x phi=0.75 x 1 run")
    args = ap.parse_args()

    scenarios = ["heavy_beta"] if args.smoke else list(args.scenarios)
    phis = [0.75] if args.smoke else [
        float(x) for x in args.phis.split(",") if x.strip()]
    eval_runs = 1 if args.smoke else args.eval_runs
    sf = args.sf
    seed = SEED
    adjudicate = (eval_runs >= 3)  # 判词仅 3-run 模式生效

    cells = [c for c in CELLS if c[1] in phis]
    agents_cache: dict = {}
    results = {}
    t_start = time.time()

    for scenario in scenarios:
        distribution = DIST_BY_SCENARIO[scenario]
        scen_rows = {}
        for col, phi, model_key, stagger, use_feat in cells:
            key = (scenario, model_key)
            if key not in agents_cache:
                path = model_path(scenario, model_key)
                if not path.exists():
                    raise FileNotFoundError(f"缺少模型: {path}")
                _, state_dim = MODEL_KEYS[model_key]
                agents_cache[key] = d6.load_agent(str(path), state_dim)
            agent = agents_cache[key]
            print(f"\n=== {scenario} phi={phi} col={col} "
                  f"(model={model_key} stagger={stagger} "
                  f"feat={use_feat}) x {eval_runs} run ===", flush=True)
            runs = eval_collect(agent, scenario, distribution, phi,
                                stagger, use_feat, seed, eval_runs, sf)
            anchor = _anchor_runs(scenario, col, phi)
            anchor_sel = anchor[:eval_runs]
            anchor_mean = mean(anchor_sel)
            gb_mean = mean([r["gb_total_5g"] for r in runs])
            per_run_err = max(
                rel_err(r["gb_total_5g"], a)
                for r, a in zip(runs, anchor_sel)) if runs else float("inf")
            e2e_aos = mean([r["e2e_success"]["aos_cqf"] for r in runs])
            e2e_cqf = mean([r["e2e_success"]["cqf"] for r in runs])
            scen_rows[f"{col}@{phi}"] = {
                "phi": phi,
                "col": col,
                "gb_5g_mean": gb_mean,
                "gb_5g_runs": [r["gb_total_5g"] for r in runs],
                "anchor_gb_mean": anchor_mean,
                "anchor_runs": anchor_sel,
                "anchor_per_run_err_max_pct": per_run_err,
                "anchor_pass": bool(per_run_err <= 0.5),
                "arrivals_tsn_mean": mean(
                    [r["n_arrivals_tsn"] for r in runs]),
                "e2e_cqf_mean": e2e_cqf,
                "e2e_aos_mean": e2e_aos,
                "e2e_cqf_eq_aos_all_runs": all(
                    r["e2e_cqf_eq_aos"] for r in runs),
                "t_aos": (e2e_aos / gb_mean if gb_mean else None),
                "aos_discard_agg_mean": _agg_runs_mean(runs, "aos_discard_agg"),
                "aos_success_agg_mean": _agg_runs_mean(runs, "aos_success_agg"),
                "elapsed_s_mean": mean([r["elapsed_s"] for r in runs]),
            }
        results[scenario] = scen_rows

    # ---- verdicts (adjudicate only) ----
    verdicts = {}
    for scenario in scenarios:
        rows = results[scenario]
        v = {"adjudicated": adjudicate}
        if not adjudicate:
            verdicts[scenario] = v
            continue

        def g(col, phi):
            return rows.get(f"{col}@{phi}", {})

        anchors_ok = all(g(col, phi)["anchor_pass"] for col, phi, *_ in cells
                         if g(col, phi))
        v["p1_anchors_all_pass"] = bool(anchors_ok)
        v["p1_anchor_fail_cells"] = [
            f"{c}@{p}" for (c, p, *_) in cells
            if not g(c, p).get("anchor_pass")]

        # A: mainline e2e @ phi=0.75 (aos_cqf)
        d7b, ctrl, ctrl_stg = g("d7b", 0.75), g("ctrl", 0.75), \
            g("ctrl_stg", 0.75)
        if d7b and ctrl and ctrl_stg:
            inc5 = pct_inc(d7b["gb_5g_mean"], ctrl["gb_5g_mean"])
            inc_e = pct_inc(d7b["e2e_aos_mean"], ctrl["e2e_aos_mean"])
            ret = (inc_e / inc5 * 100.0) if inc5 else None
            v["a_d7b_ge_ctrl_e2e"] = bool(
                d7b["e2e_aos_mean"] >= ctrl["e2e_aos_mean"])
            v["a_inc_5g_pct"] = inc5
            v["a_inc_e2e_pct"] = inc_e
            v["a_retention_pct"] = ret
            v["a_pass"] = bool(v["a_d7b_ge_ctrl_e2e"]
                               and ret is not None and ret >= 50.0)
        # B: stagger 无 TSN 代价 @ phi 0.75 & 0.5
        for phi in (0.75, 0.5):
            cs, cc = g("ctrl_stg", phi), g("ctrl", phi)
            if cs and cc:
                inc5 = pct_inc(cs["gb_5g_mean"], cc["gb_5g_mean"])
                inc_e = pct_inc(cs["e2e_aos_mean"], cc["e2e_aos_mean"])
                ret = (inc_e / inc5 * 100.0) if inc5 else None
                v[f"b_stg@{phi}_inc_5g_pct"] = inc5
                v[f"b_stg@{phi}_inc_e2e_pct"] = inc_e
                v[f"b_stg@{phi}_retention_pct"] = ret
                if inc5 > 0:
                    v[f"b_stg@{phi}_pass"] = bool(
                        ret is not None and ret >= 30.0)
                    v[f"b_stg@{phi}_regime"] = (
                        "pass" if (ret is not None and ret >= 30.0)
                        else ("decay_not_flip" if (ret or 0.0) >= 0.0
                              else "flip_fail"))
                else:
                    v[f"b_stg@{phi}_pass"] = None
                    v[f"b_stg@{phi}_regime"] = "5g_inc_not_positive"
        # E: phi=0 fallback
        d7b0, ctrl0 = g("d7b", 0.0), g("ctrl", 0.0)
        if d7b0 and ctrl0:
            v["e_phi0_ctrl_ge_d7b_e2e"] = bool(
                ctrl0["e2e_aos_mean"] >= d7b0["e2e_aos_mean"])
            v["e_phi0_d7b_gb"] = d7b0["gb_5g_mean"]
            v["e_phi0_ctrl_gb"] = ctrl0["gb_5g_mean"]
            v["e_phi0_d7b_e2e"] = d7b0["e2e_aos_mean"]
            v["e_phi0_ctrl_e2e"] = ctrl0["e2e_aos_mean"]
        # F: phi=0.5 fair-retrain mainline
        d7b50, ctrl50 = g("d7b50", 0.5), g("ctrl", 0.5)
        if d7b50 and ctrl50:
            v["f_d7b50_ge_ctrl_e2e"] = bool(
                d7b50["e2e_aos_mean"] >= ctrl50["e2e_aos_mean"])
            v["f_d7b50_gb"] = d7b50["gb_5g_mean"]
            v["f_ctrl_gb"] = ctrl50["gb_5g_mean"]
            v["f_d7b50_e2e"] = d7b50["e2e_aos_mean"]
            v["f_ctrl_e2e"] = ctrl50["e2e_aos_mean"]
        verdicts[scenario] = v

    out = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "note": ("R168 P0-2 read-only e2e gate; 5G stage replicates "
                 "_d6.eval_agent semantics, TSN stage reuses r142 "
                 "instrumented scheduler (self-checked vs production)"),
        "protocol": {
            "scenarios": scenarios,
            "phis": phis,
            "sf": sf,
            "eval_runs": eval_runs,
            "adjudicated": adjudicate,
            "seed": seed,
            "main_scheduler": MAIN_SCHEDULER,
            "schedulers": list(SCHEDULERS),
            "cells": [
                {"col": c[0], "phi": c[1], "model": c[2],
                 "stagger": c[3], "features": c[4]} for c in cells],
            "anchor_source": ("artifacts/legacy_5g/logs/perturb_E4_phi_matrix.json + "
                              "artifacts/legacy_5g/logs/perturb_E4_fair_retrain_phi50.json"),
            "anchor_tol_pct": 0.5,
        },
        'results': results,
        "verdicts": verdicts,
        "wall_s": round(time.time() - t_start, 1),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False),
                              encoding="utf-8")

    print("\n==== summary ====")
    print(f"{'scenario':<12}{'cell':<10}{'phi':<5}{'5G':>8}{'e2e_cqf':>9}"
          f"{'e2e_aos':>9}{'t_aos':>7}{'anchor%':>8}")
    for scenario in scenarios:
        for key, row in results[scenario].items():
            print(f"{scenario:<12}{key:<10}{row['phi']:<5}"
                  f"{row['gb_5g_mean']:>8.0f}{row['e2e_cqf_mean']:>9.0f}"
                  f"{row['e2e_aos_mean']:>9.0f}{row['t_aos']:>7.3f}"
                  f"{row['anchor_per_run_err_max_pct']:>7.2f}%")
    for scenario in scenarios:
        print(f"\n--- verdicts {scenario} ---")
        for k, val in verdicts[scenario].items():
            print(f"  {k}: {val}")
    ok_final = bool(adjudicate)
    if adjudicate:
        for scenario in scenarios:
            vv = verdicts[scenario]
            for k, val in vv.items():
                if k.endswith("_pass") or k.endswith("_all_pass"):
                    ok_final = ok_final and bool(val)
    print(f"\nALL-PASS={ok_final} (adjudicated={adjudicate}, "
          f"wall {out['wall_s']}s)")
    return 0 if ok_final else (2 if adjudicate else 0)


if __name__ == "__main__":
    raise SystemExit(main())
