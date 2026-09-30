"""SCG 基线损失分解诊断 (Track ③ Stage 1).

目的: 量化 SCG-GF-NOMA 基线过弱的损失构成 —— 碰撞/解码失败 vs 截止期超时,
按流类型分解, 验证假设: "SCG 的全量等待时延 (wait = T_frame - s, s∈{0..3})
对 ES 流 (deadline = 1ms = 8 slots) 惩罚过重, 是 vs-SCG 系统性超标的根因".

推导 (分析预期, 待本工具实测验证):
  SCG latency = (8 - s) + slot_index + 1, s∈{0..3} 均匀, slot_index∈{0..3} 均匀
  ES (deadline 8 slots): 仅当 slot_index ≤ s-1 才满足 → P = (0+1+2+3)/16 = 37.5%
  CL (16 slots) / LA (40 slots): max latency 12 ≤ 16 → 100%
  无碰撞上限 S/M = 0.3*0.375 + 0.7 = 0.8125
  论文隐含 S/M (由 vs-MCG/vs-SCG 改进率反推):
    beta_light peak   1.1371/1.1829 = 0.961
    poisson_light all 1.0868/1.1297 = 0.962
    poisson_heavy all 1.4013/1.8806 = 0.745
    beta_heavy peak   2.6/7        ≈ 0.37
  → 0.8125 上限 < 0.96: 当前到达模型 (slots 0-3) 下 SCG 结构性达不到论文轻载比例.

不改生产代码, 仅观测。输出 artifacts/legacy_5g/logs/scg_loss_decomposition.json。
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
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from reproduction.core.mcg_gf_noma_v3 import create_mcg_frameworks  # noqa: E402
from reproduction.fig67 import make_sim_from_profile, scenario_devices  # noqa: E402
from reproduction.core.simulation_v4 import _clone_flows  # noqa: E402

TYPE_NAMES = {
    "EMERGENCY_STOP": "ES",
    "CLOSED_LOOP": "CL",
    "LEVEL_ALARM": "LA",
}


def type_name(flow_type) -> str:
    return TYPE_NAMES.get(str(flow_type).split(".")[-1], str(flow_type))


def analyze_case(distribution: str, scenario: str, num_subframes: int,
                 seed: int) -> dict:
    np.random.seed(seed)
    sim = make_sim_from_profile(
        scenario_devices(scenario), num_subframes, distribution, scenario,
        1000, "paper_public")
    slot_ms = sim.params.slot_duration_ms
    frameworks = create_mcg_frameworks(
        sim.params, sim.channel_model, sim.frame_structure, sim.sic_decoder)

    agg = {}
    for fw_name in ("mcg_no_gb", "scg"):
        agg[fw_name] = {
            "total": 0, "decoded": 0,
            "ok": defaultdict(int),
            "deadline_fail": defaultdict(int),
            "decode_fail": defaultdict(int),
        }
    es_latency_by_slot = defaultdict(lambda: {"ok": 0, "fail": 0})
    scg_latency_hist = defaultdict(int)

    for sf in range(num_subframes):
        flows_data = sim.flow_generator.generate_flows(sf, num_subframes)
        if not flows_data:
            continue
        devices, flows = zip(*flows_data)
        devices = list(devices)
        flows_list = list(flows)

        out = {}
        for fw_name in ("mcg_no_gb", "scg"):
            fw_flows = _clone_flows(flows_list)
            results, _stats = frameworks[fw_name].process_subframe(
                devices, fw_flows, sf)
            best = {}
            for r in results:
                if not r.success:
                    continue
                cur = best.get(r.flow_id)
                if cur is None or r.latency_slots < cur.latency_slots:
                    best[r.flow_id] = r
            out[fw_name] = (fw_flows, best)

        for fw_name in ("mcg_no_gb", "scg"):
            fw_flows, best = out[fw_name]
            a = agg[fw_name]
            for flow in fw_flows:
                a["total"] += 1
                tname = type_name(flow.flow_type)
                r = best.get(flow.flow_id)
                if r is None:
                    a["decode_fail"][tname] += 1
                    continue
                a["decoded"] += 1
                if r.latency_slots * slot_ms <= flow.deadline:
                    a["ok"][tname] += 1
                else:
                    a["deadline_fail"][tname] += 1
                if fw_name == "scg":
                    s = int(flow.generation_time / slot_ms) % sim.params.T_frame
                    scg_latency_hist[int(r.latency_slots)] += 1
                    if tname == "ES":
                        key = "ok" if r.latency_slots * slot_ms <= flow.deadline else "fail"
                        es_latency_by_slot[s][key] += 1

    result = {"distribution": distribution, "scenario": scenario,
              "num_subframes": num_subframes, "seed": seed,
              "slot_ms": slot_ms,
              "frameworks": {},
              "scg_es_latency_by_generation_slot": {
                  str(k): v for k, v in sorted(es_latency_by_slot.items())},
              "scg_latency_histogram": {
                  str(k): v for k, v in sorted(scg_latency_hist.items())}}
    for fw_name in ("mcg_no_gb", "scg"):
        a = agg[fw_name]
        ok_total = sum(a["ok"].values())
        result["frameworks"][fw_name] = {
            "total_flows": a["total"],
            "decoded": a["decoded"],
            "deadline_ok": ok_total,
            "ok_by_type": dict(a["ok"]),
            "deadline_fail_by_type": dict(a["deadline_fail"]),
            "decode_fail_by_type": dict(a["decode_fail"]),
            "decode_rate": a["decoded"] / a["total"] if a["total"] else None,
            "success_rate": ok_total / a["total"] if a["total"] else None,
        }
    scg_ok = sum(agg["scg"]["ok"].values())
    mcg_ok = sum(agg["mcg_no_gb"]["ok"].values())
    result["scg_over_mcg"] = scg_ok / mcg_ok if mcg_ok else None
    return result


PAPER_SCG_OVER_MCG = {
    "beta_light": 1.1371 / 1.1829,      # peak: vs-MCG 13.71 / vs-SCG 18.29
    "poisson_light": 1.0868 / 1.1297,   # overall: 8.68 / 12.97
    "poisson_heavy": 1.4013 / 1.8806,   # overall: 40.13 / 88.06
    "beta_heavy": 2.6 / 7.0,            # peak: ~160% / ~600% (粗略)
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--subframes", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cases", default="beta_light,poisson_light,"
                                        "poisson_heavy,beta_heavy")
    ap.add_argument("--out",
                    default=str(ROOT / "artifacts/legacy_5g/logs" / "scg_loss_decomposition.json"))
    args = ap.parse_args()

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "config": {"subframes": args.subframes, "seed": args.seed},
        "paper_scg_over_mcg_implied": {k: round(v, 4) for k, v in
                                       PAPER_SCG_OVER_MCG.items()},
        "analytic_ceiling_current_model": {
            "es_deadline_pass_rate": 0.375,
            "scg_over_mcg_ceiling_no_collision": 0.8125,
            "note": "arrivals slots 0-3, wait=8-s, slot_index 0-3 均匀",
        },
        "cases": {},
    }
    for case in args.cases.split(","):
        distribution, scenario = case.strip().split("_")
        print(f"\n=== {case} ({args.subframes} sf) ===", flush=True)
        res = analyze_case(distribution, scenario, args.subframes, args.seed)
        payload["cases"][case] = res
        for fw in ("mcg_no_gb", "scg"):
            f = res["frameworks"][fw]
            print(f"  [{fw}] total={f['total_flows']} decoded={f['decoded']}"
                  f" ({f['decode_rate']:.3f}) ok={f['deadline_ok']}"
                  f" ({f['success_rate']:.3f})")
            print(f"      ok_by_type={f['ok_by_type']}")
            print(f"      deadline_fail={f['deadline_fail_by_type']}")
            print(f"      decode_fail={f['decode_fail_by_type']}")
        print(f"  SCG/MCG = {res['scg_over_mcg']:.4f}"
              f"  (论文隐含 {PAPER_SCG_OVER_MCG[case]:.4f})")
        print(f"  SCG ES latency by gen slot: "
              f"{res['scg_es_latency_by_generation_slot']}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                        encoding="utf-8")
    print(f"\n结果已保存: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
