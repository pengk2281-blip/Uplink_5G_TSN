"""R142 (2026-08-31): Fig.8 heavy E2E GB-increment compression decomposition (read-only).

问题背景: 5G 侧 GB 增量 (PoH 47.29% / BeH 110.56%, 相对论文过冲) 经过端到端后
反而欠冲 (Fig.8 heavy_poisson +8.73% / heavy_beta +12.54% vs 论文数字化
24.01% / 21.88%)。即 GB 多救的流在 TSN 段被大量淘汰: 5G 增量 47% -> E2E 增量
9% (保留 ~19%), 论文 40% -> 24% (保留 ~60%)。

本脚本在 R125+ 生产配置 (gateway mult=1, R125 重训模型, R105d RNG 隔离,
R114 观测语义) 下分解 E2E 链路, 逐环节量化:

  5G 成功 (stage=gf/gb, latency_slots 分布, flow_type)
    -> TSN 到达转换 (_fig8_tsn_flow_from_result, zero_margin)
    -> TSN 调度 (_simulate_tsn_scheduler 语义, mult=1):
         cap 截断 / stale 丢弃 / AoS gate 拒绝 / 注入后 deadline miss / success
    -> E2E 成功

对 gb_enhanced / mcg_no_gb / scg 三 scheme 分桶, 输出:
  - 每 scheme 5G 成功数、TSN 到达数、E2E 成功数、透过率 t_*
  - GB 增量保留率 (E2E 增量 / 5G 增量) vs 论文隐含保留率
  - 淘汰环节构成 (cap/stale/aos/deadline-miss) x flow_type x stage
  - GB vs MCG 的 5G latency 分布 (压缩根源)

性质: 只读诊断, 不修改任何生产配置/代码/结果; 插桩调度器经逐位自检与生产
simulate_tsn_scheduler 一致后使用 (自检失败即中止)。

运行:
  python extensions/legacy_5g/tools/r142_fig8_e2e_decomposition.py --subframes 1000 --runs 1
  python extensions/legacy_5g/tools/r142_fig8_e2e_decomposition.py --combos poisson_heavy,beta_heavy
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
import pickle
import sys
import time
from collections import Counter, deque
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from reproduction.entrypoints import generate_paper_figures_v2 as gp  # noqa: E402
from reproduction.core.simulation_v4 import (  # noqa: E402
    FlowGenerator, TSNNetwork, _apply_e2e_observation_override, _clone_flows,
)
from reproduction.fig910 import (  # noqa: E402
    _gateway_arrival_slot, _is_stale_by_deadline, _select_batch_unbiased,
    _tsn_hop_slots, paper_aos_gate_allows, simulate_tsn_scheduler,
)

ACCESS_KEYS = ("scg", "mcg_no_gb", "gb_enhanced")
PAPER_IMPLIED_RETENTION = {
    # 论文数字化 (P99): E2E GB_eff / 5G GB_eff (poisson 为正文 40.13; beta
    # 为 R111 无溯源 digitized 111.65, 仅作参考).
    "poisson_heavy": (24.013, 40.13),
    "beta_heavy": (21.875, 111.65),
    "poisson_light": (6.345, 8.68),
    "beta_light": (10.329, 13.71),
}


def _latency_band(latency_slots: int) -> str:
    if latency_slots <= 4:
        return "1-4"
    if latency_slots <= 8:
        return "5-8"
    if latency_slots <= 12:
        return "9-12"
    return "13+"


def run_5g_stage(distribution: str, scenario: str, num_subframes: int,
                 models_dir: str) -> dict:
    """R125+ 生产语义的 Fig.8 5G 阶段 (三 scheme), 附加逐流 meta."""
    from reproduction.core.cmappo_v3 import CMAPPOAgent, PPOConfig

    params, channel_model, frame_structure, sic_decoder = gp.create_system()
    params.gb_eligibility_model = "paper_algorithm"
    params.path_loss_model = "paper_eta"
    gp._set_calibration_params(params, scenario)

    model_path = gp.agent_model_path(models_dir, scenario, distribution,
                                     "calibration")
    if not model_path.exists():
        raise FileNotFoundError(f"缺少 calibration 模型: {model_path}")
    params.cmappo_action_projection_mode = "paper_dynamic_repetition"
    agent = CMAPPOAgent(PPOConfig())
    agent.load(str(model_path))

    frameworks = gp.create_mcg_frameworks(
        params, channel_model, frame_structure, sic_decoder)
    fg = FlowGenerator(params, channel_model, gp.scenario_devices(scenario),
                       distribution, gp.paper_t_sub(distribution, scenario))

    arrivals = {k: [[] for _ in range(num_subframes)] for k in ACCESS_KEYS}
    # 逐流 meta: flow_id -> {stage, latency_slots, flow_type, deadline, hop}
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

        # R105d (生产 run_fig8_schemes 语义): agent 调用前保存 RNG 状态,
        # 三 scheme 都恢复到该状态.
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
                    # R114 生产语义: 观测端到端覆盖 (与训练路径对齐).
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
                meta = {
                    "stage": result.stage,
                    "latency_slots": int(result.latency_slots),
                    "flow_type": snap.flow_type.value if snap is not None else "unknown",
                    "deadline": float(snap.deadline) if snap is not None else -1.0,
                    "hop": int(_tsn_hop_slots(snap)) if snap is not None else 1,
                    "deadline_satisfied": bool(result.deadline_satisfied),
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


def instrumented_tsn_scheduler(params, arrivals, scheduler: str) -> dict:
    """复制 _simulate_tsn_scheduler 的 preserve_arrival_slot +
    carry_gateway_pending 分支 (生产 Fig.8 路径), 增加淘汰环节分桶统计.

    仅支持生产路径参数; 行为必须与 simulate_tsn_scheduler 逐位一致 (自检).
    """
    gateway_capacity = params.tsn_queue_size  # mult=1
    is_aos = scheduler in {"aos_cqf", "aos"}
    tsn_slot_us = params.tsn_slot_duration_us
    T_frame = params.T_frame

    # 闭包复制 (与 fig910 同语义)
    def _deadline_latency_us(flow, slot):
        generation_slot = int(round(flow.generation_time / params.slot_duration_ms))
        hop_slots = _tsn_hop_slots(flow)
        processing_slots = hop_slots * params.tsn_processing_delay_per_hop
        return (slot - generation_slot + hop_slots + processing_slots + 1) * tsn_slot_us

    def _meets_deadline(flow, slot):
        return _deadline_latency_us(flow, slot) / 1000.0 <= flow.deadline

    def _passes_aos_gate(flow, slot):
        arrival_slot = _gateway_arrival_slot(flow, params)
        return paper_aos_gate_allows(params, flow, arrival_slot)

    success = 0
    arrived_total = 0
    injected_total = 0
    attempted_total = 0
    discarded_total = 0
    # 分桶统计: {bucket: Counter} bucket 为 (环节, flow_type, stage, latency_band)
    buckets = Counter()
    success_detail = Counter()

    arrivals_by_slot: dict = {}
    max_arrival_slot = 0
    for subframe_flows in arrivals:
        for flow in subframe_flows:
            gateway_arrival = _gateway_arrival_slot(flow, params)
            arrivals_by_slot.setdefault(gateway_arrival, []).append(flow)
            max_arrival_slot = max(max_arrival_slot, gateway_arrival)

    pending = []
    max_deadline_slots = max(
        (int(np.ceil(flow.deadline / params.slot_duration_ms))
         for batch in arrivals for flow in batch),
        default=T_frame,
    )
    final_slot = max_arrival_slot + max_deadline_slots

    def _bucket(flow, stage):
        meta = getattr(flow, "_5g_meta", {})
        return (
            stage,
            flow_type_name(meta.get("flow_type", -1)),
            meta.get("stage", "?"),
            _latency_band(int(meta.get("latency_slots", 0))),
        )

    for global_slot in range(final_slot + 1):
        new_arrivals = arrivals_by_slot.get(global_slot, [])
        if new_arrivals:
            pending.extend(sorted(new_arrivals, key=lambda f: f.flow_id))
            arrived_total += len(new_arrivals)

        if not pending:
            continue

        cqf_send_cap = gateway_capacity * T_frame
        if len(pending) > cqf_send_cap:
            excess = pending[cqf_send_cap:]
            for flow in excess:
                buckets[_bucket(flow, "cap")] += 1
            discarded_total += len(excess)
            pending = pending[:cqf_send_cap]

        if not pending:
            continue

        fresh_pending = [
            flow for flow in pending
            if not _is_stale_by_deadline(flow, global_slot, params)
        ]
        fresh_ids = {flow.flow_id for flow in fresh_pending}
        stale = [flow for flow in pending if flow.flow_id not in fresh_ids]
        if stale:
            for flow in stale:
                buckets[_bucket(flow, "stale")] += 1
            discarded_total += len(stale)
            pending = fresh_pending

        if not pending:
            continue

        if is_aos:
            discarded = [flow for flow in pending
                         if not _passes_aos_gate(flow, global_slot)]
            discarded_ids = {flow.flow_id for flow in discarded}
            candidates = [flow for flow in pending
                          if flow.flow_id not in discarded_ids]
            for flow in discarded:
                buckets[_bucket(flow, "aos_gate")] += 1
            discarded_total += len(discarded)
            pending = candidates
            batch = _select_batch_unbiased(candidates, gateway_capacity, global_slot)
        else:
            batch = _select_batch_unbiased(pending, gateway_capacity, global_slot)

        if not batch:
            continue

        selected_ids = {flow.flow_id for flow in batch}
        pending = [flow for flow in pending if flow.flow_id not in selected_ids]
        attempted_total += len(batch)
        injected_total += len(batch)
        for flow in batch:
            if _meets_deadline(flow, global_slot):
                success += 1
                success_detail[_bucket(flow, "success")] += 1
            else:
                buckets[_bucket(flow, "deadline_miss")] += 1

    return {
        "success": success,
        "arrived": arrived_total,
        "injected": injected_total,
        "attempted": attempted_total,
        "discarded": discarded_total,
        "buckets": dict(buckets),
        "success_detail": dict(success_detail),
    }


def e2e_replay(params, arrivals, scheduler: str) -> dict:
    """插桩版 + 生产版同跑, 自检一致后返回插桩统计."""
    arrivals_copy = [[copy.deepcopy(f) for f in batch] for batch in arrivals]
    prod = simulate_tsn_scheduler(
        params, arrivals_copy, scheduler,
        preserve_arrival_slot=True,
        carry_gateway_pending=True,
        aos_priority_order=False,
        gateway_capacity_multiplier=1,
    )
    inst = instrumented_tsn_scheduler(params, arrivals_copy, scheduler)
    for key in ("success", "arrived", "injected", "attempted", "discarded"):
        if inst[key] != prod[key]:
            raise AssertionError(
                f"自检失败 {scheduler}: {key} inst={inst[key]} prod={prod[key]}")
    # JSON 安全: tuple 键转字符串 (保持分桶可读性)
    inst["buckets"] = {" ".join(map(str, k)): v
                       for k, v in inst["buckets"].items()}
    inst["success_detail"] = {" ".join(map(str, k)): v
                              for k, v in inst["success_detail"].items()}
    return inst


def pct(a: float, b: float) -> float:
    return (a - b) / b * 100.0 if b else float("nan")


def flow_type_name(t) -> str:
    return {0: "ES", 1: "CL", 2: "LA", "emergency_stop": "ES",
            "closed_loop": "CL", "level_alarm": "LA"}.get(t, f"T{t}")


def _subsample_gb_arrivals(arrivals: dict, scale: float, seed: int) -> int:
    """Read-only A/B: keep a fraction of gb-stage flows (gf flows untouched).

    Emulates the paper-scale 5G-side GB gain feeding the same TSN funnel.
    Fixed RNG; scale=1.0 drops exactly 0 flows (bitwise identical path).
    """
    rng = np.random.RandomState(seed)
    dropped = 0
    for batch in arrivals["gb_enhanced"]:
        keep = [
            flow for flow in batch
            if getattr(flow, "_5g_meta", {}).get("stage") != "gb"
            or rng.random_sample() < scale
        ]
        dropped += len(batch) - len(keep)
        batch[:] = keep
    return dropped


def _load_or_run_stage(distribution: str, scenario: str, num_subframes: int,
                       models_dir: str, cache_path: str | None) -> dict:
    """Load 5G arrivals from pickle cache when available, else run 5G stage."""
    key = f"{distribution}_{scenario}"
    if cache_path and Path(cache_path).exists():
        with open(cache_path, "rb") as fh:
            cache = pickle.load(fh)
        if key in cache:
            print(f"    (load 5G arrivals cache: {key})", flush=True)
            cached = cache[key]
            params, channel_model, frame_structure, sic_decoder = gp.create_system()
            params.gb_eligibility_model = "paper_algorithm"
            params.path_loss_model = "paper_eta"
            gp._set_calibration_params(params, scenario)
            cached["params"] = params
            if "flow_meta" not in cached:
                # 从 arrivals 携带的 _5g_meta 重建逐流 meta (零余量流不在列)
                flow_meta = {k: {} for k in ACCESS_KEYS}
                for k in ACCESS_KEYS:
                    for batch in cached["arrivals"][k]:
                        for flow in batch:
                            meta = getattr(flow, "_5g_meta", None)
                            if meta:
                                flow_meta[k][flow.flow_id] = meta
                cached["flow_meta"] = flow_meta
            return cached
    stage = run_5g_stage(distribution, scenario, num_subframes, models_dir)
    if cache_path:
        cache = {}
        if Path(cache_path).exists():
            with open(cache_path, "rb") as fh:
                cache = pickle.load(fh)
        cache[key] = {
            "arrivals": stage["arrivals"],
            "n5g": stage["n5g"],
            "zero_margin": stage["zero_margin"],
            "out_of_window": stage["out_of_window"],
            "arrivals_in_window": stage["arrivals_in_window"],
            "elapsed_s": stage["elapsed_s"],
        }
        with open(cache_path, "wb") as fh:
            pickle.dump(cache, fh, protocol=4)
    return stage


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--subframes", type=int, default=1000)
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--combos", default="poisson_heavy,beta_heavy")
    ap.add_argument("--models-dir", default=str(ROOT / "artifacts/legacy_5g/models"))
    ap.add_argument("--out", default=str(ROOT / "artifacts/legacy_5g/logs" / "r142_fig8_e2e_decomposition.json"))
    ap.add_argument("--gb-scale", type=float, default=1.0,
                    help="read-only A/B: keep fraction of gb-stage flows before TSN replay (1.0 = production)")
    ap.add_argument("--arrivals-cache", default=None,
                    help="pickle cache path of 5G arrivals (skips 5G stage when present)")
    args = ap.parse_args()

    results = {}
    for combo in args.combos.split(","):
        distribution, scenario = combo.strip().split("_", 1)
        print(f"\n=== {combo}: 5G stage ({args.subframes}sf x {args.runs}run, "
              f"calibration agent, gb_scale={args.gb_scale}) ===", flush=True)
        stage = _load_or_run_stage(distribution, scenario, args.subframes,
                                   args.models_dir, args.arrivals_cache)
        params = stage["params"]

        if abs(args.gb_scale - 1.0) > 1e-9:
            seed = 20260831 + sum(ord(ch) for ch in combo)
            dropped = _subsample_gb_arrivals(stage["arrivals"], args.gb_scale,
                                             seed)
            stage["n5g"]["gb_enhanced"] -= dropped
            stage["arrivals_in_window"]["gb_enhanced"] -= dropped
            print(f"    (A/B gb_scale={args.gb_scale}: dropped {dropped} gb "
                  f"flows; scaled 5G GB={stage['n5g']['gb_enhanced']})",
                  flush=True)

        n5g = stage["n5g"]
        entry = {
            "gb_scale": args.gb_scale,
            "n5g": n5g,
            "imp_5g_pct": pct(n5g["gb_enhanced"], n5g["mcg_no_gb"]),
            "imp_5g_vs_scg_pct": pct(n5g["gb_enhanced"], n5g["scg"]),
            "zero_margin": stage["zero_margin"],
            "out_of_window": stage["out_of_window"],
            "arrivals_in_window": stage["arrivals_in_window"],
            "stage_elapsed_s": stage["elapsed_s"],
            "e2e": {},
            "gb_flow_composition": {},
            "mcg_flow_composition": {},
        }

        # GB vs MCG 的 5G 流构成 (stage/latency 分布)
        for key in ("gb_enhanced", "mcg_no_gb"):
            comp = Counter()
            for meta in stage["flow_meta"][key].values():
                comp[(meta["stage"], _latency_band(meta["latency_slots"]),
                      flow_type_name(meta["flow_type"]))] += 1
            entry[f"{key}_5g_composition"] = {
                " ".join(map(str, k)): v for k, v in sorted(comp.items())
            }

        for scheduler in ("cqf", "aos_cqf"):
            row = {}
            for key in ACCESS_KEYS:
                inst = e2e_replay(params, stage["arrivals"][key], scheduler)
                row[key] = inst
            imp_e2e = pct(row["gb_enhanced"]["success"],
                          row["mcg_no_gb"]["success"])
            imp_e2e_vs_scg = pct(row["gb_enhanced"]["success"],
                                 row["scg"]["success"])
            row["imp_e2e_pct"] = imp_e2e
            row["imp_e2e_vs_scg_pct"] = imp_e2e_vs_scg
            row["t_gb"] = row["gb_enhanced"]["success"] / max(1, n5g["gb_enhanced"])
            row["t_mcg"] = row["mcg_no_gb"]["success"] / max(1, n5g["mcg_no_gb"])
            row["t_scg"] = row["scg"]["success"] / max(1, n5g["scg"])
            # GB 增量保留率: E2E 增量 / 5G 增量
            if entry["imp_5g_pct"]:
                row["gb_increment_retention"] = imp_e2e / entry["imp_5g_pct"]
            # 淘汰环节构成 (仅 gb_enhanced vs mcg_no_gb 的 bucket 汇总)
            row["discard_breakdown"] = {
                key: dict(row[key]["buckets"])
                for key in ("gb_enhanced", "mcg_no_gb")
            }
            row["success_detail"] = {
                key: dict(row[key]["success_detail"])
                for key in ("gb_enhanced", "mcg_no_gb")
            }
            entry["e2e"][scheduler] = row
            print(f"  {scheduler}: MCG={row['mcg_no_gb']['success']} "
                  f"GB={row['gb_enhanced']['success']} "
                  f"SCG={row['scg']['success']} "
                  f"imp_e2e={imp_e2e:.2f}% (vs_SCG={imp_e2e_vs_scg:.2f}%) "
                  f"t_gb={row['t_gb']:.3f} t_mcg={row['t_mcg']:.3f} "
                  f"t_scg={row['t_scg']:.3f} "
                  f"inc_retention={row['gb_increment_retention']:.2f}", flush=True)

        print(f"  5G: MCG={n5g['mcg_no_gb']} GB={n5g['gb_enhanced']} "
              f"SCG={n5g['scg']} imp={entry['imp_5g_pct']:.2f}% "
              f"| zero_margin={entry['zero_margin']} "
              f"| elapsed={entry['stage_elapsed_s']:.0f}s", flush=True)
        results[combo] = entry

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "subframes": args.subframes,
        "runs": args.runs,
        "note": "R142 read-only diagnosis; production config/code unchanged",
        "paper_implied_retention": {
            k: (f"{e2e}/{fiveg} = {e2e/fiveg*100:.1f}%")
            for k, (e2e, fiveg) in PAPER_IMPLIED_RETENTION.items()
        },
        'results': results,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                        encoding="utf-8")
    print(f"\n结果已保存: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
