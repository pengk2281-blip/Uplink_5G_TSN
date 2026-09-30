"""SCG V1 解码对等诊断 (Track ③ Stage 2, 2026-08-06).

用户决策的 V1 变体: 让 SCG 获得与 MCG 相同的 K-repetition 解码
(CTU 固定 / 只重抽 channel gain, Round 7 论文忠实语义), 但保持 SCG
时延模型不变 (_scg_latency_slots = wait + slot_index + 1)。
仅诊断, 不改任何生产代码; 主目标 (proposal vs MCG) 不受影响, 只单独
重算 vs-SCG。

K 值映射: MCG 静态配置 max_repetitions = mcg_slots[i] = 4-i
(system_model_v3.get_cg_configurations), 起始偏移 = i。SCG 单 CG
跨 4 个 MCG slot, 流分配到 slot_index s 即对应偏移 s 的 CG 结构,
故对等 K(s) = 4 - s (s=0→4, s=1→3, s=2→2, s=3→1)。

已知刻意取舍 (counterfactual 隔离):
  - 时延记账保持生产 SCG 公式, 不随 repetition 成功位次变化 ——
    目的是单独量化"解码差距"一项; 若 V1 仍不够, 再议 V2 (时延+到达)。
  - collision CTU 的流在所有 repetition 中持续 collision (与 MCG
    Round 7 语义一致: K-repetition 只救 SINR 失败, 不救碰撞)。

vs-SCG 重算 (锚定生产 pkl artifacts/legacy_5g/results/backup_pre_r67c_capfirst/):
  primary   : new_scg_total = prod_scg_total * kappa, kappa = krep_ok/scg_ok
              (诊断实测乘数直接作用于生产 SCG 绝对量)
  secondary : new_vs_scg = (1 + prod_vs_mcg) / ratio_v1 - 1
              (ratio_v1 = krep_ok/mcg_ok, 诊断静态 MCG 下测得)

输出 artifacts/legacy_5g/logs/scg_v1_decode_parity.json。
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
import pickle
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from reproduction.core.mcg_gf_noma_v3 import (  # noqa: E402
    CTUInfo,
    TransmissionResult,
    _build_ctu_pool,
    _build_scg_device_flow_pairs,
    _decode_ctu_assignments,
    _scg_latency_slots,
    create_mcg_frameworks,
)
from reproduction.fig67 import make_sim_from_profile, scenario_devices  # noqa: E402
from reproduction.core.simulation_v4 import _clone_flows  # noqa: E402

TYPE_NAMES = {
    "EMERGENCY_STOP": "ES",
    "CLOSED_LOOP": "CL",
    "LEVEL_ALARM": "LA",
}


def type_name(flow_type) -> str:
    return TYPE_NAMES.get(str(flow_type).split(".")[-1], str(flow_type))


def process_scg_krep(params, channel_model, sic_decoder,
                     devices: List, flows: List, num_slots: int,
                     rep_hist: Dict[int, int],
                     slot_stats: Dict[int, Dict[str, int]]
                     ) -> Tuple[List[TransmissionResult], Dict]:
    """SCG + MCG 对等 K-repetition 解码 (时延模型不变)。

    与生产 _process_scg_gf_common 的唯一差别: 首解失败后按 Round 7
    语义重试至多 K(slot)=num_slots-slot_index 次 (CTU 固定, 重抽
    channel gain); 成功的时延仍记 wait + slot_index + 1。
    """
    stats = {"gf_success": 0, "gf_failed": 0,
             "singleton_ctus": 0, "collision_ctus": 0, "idle_ctus": 0}
    results: List[TransmissionResult] = []
    if not flows:
        return results, stats

    pairs, map_pairs = _build_scg_device_flow_pairs(
        params, channel_model, devices, flows)

    ctu_assignments = _build_ctu_pool(params, params.total_ctus, num_slots)
    device_to_slot: Dict[int, int] = {}
    for device, _flow in pairs:
        ctu_id = np.random.randint(0, params.total_ctus)
        ctu = ctu_assignments[ctu_id]
        ctu.devices.append(device.device_id)
        device_to_slot[device.device_id] = ctu.slot_index
        channel_gain = channel_model.generate_channel_gain(1)[0]
        received_power = channel_model.calculate_received_power(
            params.transmit_power_mw, device.path_loss_linear, channel_gain)
        ctu.received_powers.append((device.device_id, received_power))

    for ctu in ctu_assignments.values():
        stats[ctu.status + "_ctus"] += 1
        if ctu.status == "collision":
            for dev_id in ctu.devices:
                slot_stats[ctu.slot_index]["collision_devices"] += 1

    success_devices = set()
    decoded, failed = _decode_ctu_assignments(sic_decoder, ctu_assignments)
    for device_id in decoded:
        device, flow = map_pairs[device_id]
        s = device_to_slot[device_id]
        results.append(TransmissionResult(
            flow_id=flow.flow_id, device_id=device_id, success=True,
            latency_slots=_scg_latency_slots(params, flow, s),
            stage="gf", cg_id=0, repetition=1, flow_snapshot=flow))
        flow.is_received_at_bs = True
        success_devices.add(device_id)
        rep_hist[1] += 1
        slot_stats[s]["decoded"] += 1

    for _d, f in pairs:
        slot_stats[device_to_slot[_d.device_id]]["total"] += 1

    # K-repetition 重试 (Round 7 语义: CTU 固定, 只重抽 channel gain;
    # collision 持续 collision, 不会解码成功, 但保持与 MCG 相同进入重试)
    device_to_ctu = {dev: ctu_id
                     for ctu_id, ctu in ctu_assignments.items()
                     for dev in ctu.devices}
    remaining_pairs = [(d, f) for d, f in pairs
                       if d.device_id in failed]

    for rep in range(2, num_slots + 1):
        eligible = []
        for device, flow in remaining_pairs:
            s = device_to_slot[device.device_id]
            if rep <= num_slots - s:  # K(s) = num_slots - s
                eligible.append((device, flow))
        if not eligible:
            break

        new_assignments = {}
        for ctu_id, ctu in ctu_assignments.items():
            new_assignments[ctu_id] = CTUInfo(
                ctu_id=ctu.ctu_id, rb_id=ctu.rb_id,
                ma_signature_id=ctu.ma_signature_id,
                slot_index=ctu.slot_index, devices=[], received_powers=[])
        for device, _flow in eligible:
            ctu = new_assignments[device_to_ctu[device.device_id]]
            ctu.devices.append(device.device_id)
            channel_gain = channel_model.generate_channel_gain(1)[0]
            received_power = channel_model.calculate_received_power(
                params.transmit_power_mw, device.path_loss_linear,
                channel_gain)
            ctu.received_powers.append((device.device_id, received_power))

        decoded, failed = _decode_ctu_assignments(sic_decoder, new_assignments)
        for device_id in decoded:
            device, flow = map_pairs[device_id]
            s = device_to_slot[device_id]
            results.append(TransmissionResult(
                flow_id=flow.flow_id, device_id=device_id, success=True,
                latency_slots=_scg_latency_slots(params, flow, s),
                stage="gf", cg_id=0, repetition=rep, flow_snapshot=flow))
            flow.is_received_at_bs = True
            success_devices.add(device_id)
            rep_hist[rep] += 1
            slot_stats[s]["decoded"] += 1
        ctu_assignments = new_assignments
        remaining_pairs = [(d, f) for d, f in eligible
                           if d.device_id not in success_devices]

    stats["gf_success"] = len(success_devices)
    stats["gf_failed"] = len(pairs) - len(success_devices)
    return results, stats


def aggregate(best_results, fw_flows, slot_ms) -> dict:
    ok = defaultdict(int)
    deadline_fail = defaultdict(int)
    decode_fail = defaultdict(int)
    total = 0
    decoded = 0
    for flow in fw_flows:
        total += 1
        tname = type_name(flow.flow_type)
        r = best_results.get(flow.flow_id)
        if r is None:
            decode_fail[tname] += 1
            continue
        decoded += 1
        if r.latency_slots * slot_ms <= flow.deadline:
            ok[tname] += 1
        else:
            deadline_fail[tname] += 1
    ok_total = sum(ok.values())
    return {
        "total_flows": total, "decoded": decoded,
        "deadline_ok": ok_total,
        "ok_by_type": dict(ok),
        "deadline_fail_by_type": dict(deadline_fail),
        "decode_fail_by_type": dict(decode_fail),
        "decode_rate": decoded / total if total else None,
        "success_rate": ok_total / total if total else None,
    }


def analyze_case(distribution: str, scenario: str, num_subframes: int,
                 seed: int) -> dict:
    np.random.seed(seed)
    sim = make_sim_from_profile(
        scenario_devices(scenario), num_subframes, distribution, scenario,
        1000, "paper_public")
    slot_ms = sim.params.slot_duration_ms
    num_slots = sim.params.mcg_ctu_slots
    frameworks = create_mcg_frameworks(
        sim.params, sim.channel_model, sim.frame_structure, sim.sic_decoder)

    rep_hist: Dict[int, int] = defaultdict(int)
    slot_stats: Dict[int, Dict[str, int]] = defaultdict(
        lambda: {"total": 0, "decoded": 0, "collision_devices": 0})
    agg_runs = {"mcg_no_gb": [], "scg": [], "scg_krep": []}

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

        krep_flows = _clone_flows(flows_list)
        krep_results, _ = process_scg_krep(
            sim.params, sim.channel_model, sim.sic_decoder,
            devices, krep_flows, num_slots, rep_hist, slot_stats)
        krep_best = {}
        for r in krep_results:
            if r.success and r.flow_id not in krep_best:
                krep_best[r.flow_id] = r
        out["scg_krep"] = (krep_flows, krep_best)

        for fw_name, (fw_flows, best) in out.items():
            agg_runs[fw_name].append(aggregate(best, fw_flows, slot_ms))

    def merge(fw_name):
        runs = agg_runs[fw_name]
        merged = {"total_flows": 0, "decoded": 0, "deadline_ok": 0,
                  "ok_by_type": defaultdict(int),
                  "deadline_fail_by_type": defaultdict(int),
                  "decode_fail_by_type": defaultdict(int)}
        for a in runs:
            merged["total_flows"] += a["total_flows"]
            merged["decoded"] += a["decoded"]
            merged["deadline_ok"] += a["deadline_ok"]
            for key in ("ok_by_type", "deadline_fail_by_type",
                        "decode_fail_by_type"):
                for tname, n in a[key].items():
                    merged[key][tname] += n
        merged["ok_by_type"] = dict(merged["ok_by_type"])
        merged["deadline_fail_by_type"] = dict(merged["deadline_fail_by_type"])
        merged["decode_fail_by_type"] = dict(merged["decode_fail_by_type"])
        merged["decode_rate"] = (merged["decoded"] / merged["total_flows"]
                                 if merged["total_flows"] else None)
        merged["success_rate"] = (merged["deadline_ok"] / merged["total_flows"]
                                  if merged["total_flows"] else None)
        return merged

    result = {
        "distribution": distribution, "scenario": scenario,
        "num_subframes": num_subframes, "seed": seed,
        "slot_ms": slot_ms, "num_slots": num_slots,
        "frameworks": {fw: merge(fw)
                       for fw in ("mcg_no_gb", "scg", "scg_krep")},
        "krep_success_by_repetition": dict(sorted(rep_hist.items())),
        "krep_slot_decode": {
            str(s): dict(v) for s, v in sorted(slot_stats.items())},
    }
    scg_ok = result["frameworks"]["scg"]["deadline_ok"]
    mcg_ok = result["frameworks"]["mcg_no_gb"]["deadline_ok"]
    krep_ok = result["frameworks"]["scg_krep"]["deadline_ok"]
    result["scg_over_mcg"] = scg_ok / mcg_ok if mcg_ok else None
    result["krep_over_mcg"] = krep_ok / mcg_ok if mcg_ok else None
    result["kappa_krep_over_scg"] = krep_ok / scg_ok if scg_ok else None
    return result


PAPER_SCG_OVER_MCG = {
    "beta_light": 1.1371 / 1.1829,      # peak: vs-MCG 13.71 / vs-SCG 18.29
    "poisson_light": 1.0868 / 1.1297,   # overall: 8.68 / 12.97
    "poisson_heavy": 1.4013 / 1.8806,   # overall: 40.13 / 88.06
    "beta_heavy": 2.6 / 7.0,            # peak: ~160% / ~600% (粗略)
}
PAPER_VS_SCG = {
    "beta_light": 18.29,
    "poisson_light": 12.97,
    "poisson_heavy": 88.06,
    "beta_heavy": 600.0,  # 粗略 (peak ~2.6/7 反推, 读图值)
}


def load_prod_totals(pkl_path: Path) -> dict:
    with pkl_path.open("rb") as f:
        pkg = pickle.load(f)
    totals = {}
    for dist in ("beta", "poisson"):
        for load in ("light", "heavy"):
            raw = pkg["fig6_7"][dist][load]["raw"]
            totals[f"{dist}_{load}"] = {
                "gb_total": float(raw["gb_total"]),
                "mcg_total": float(raw["mcg_total"]),
                "scg_total": float(raw["scg_total"]),
            }
    return totals


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--subframes", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cases", default="beta_light,poisson_light,"
                                        "poisson_heavy,beta_heavy")
    ap.add_argument("--pkl", default=str(
        ROOT / "artifacts/legacy_5g/results" / "backup_pre_r67c_capfirst" /
        "paper_figures_results.pkl"))
    ap.add_argument("--out", default=str(
        ROOT / "artifacts/legacy_5g/logs" / "scg_v1_decode_parity.json"))
    args = ap.parse_args()

    prod_totals = load_prod_totals(Path(args.pkl))

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "variant": "V1_decode_parity",
        "config": {"subframes": args.subframes, "seed": args.seed,
                   "pkl_anchor": args.pkl},
        "design": {
            "k_mapping": "K(slot s) = num_slots - s (MCG 静态 max_repetitions=4/3/2/1)",
            "latency_model": "unchanged (_scg_latency_slots)",
            "collision_semantics": "Round 7: K-repetition 不救碰撞",
        },
        "paper_scg_over_mcg_implied": {k: round(v, 4) for k, v in
                                       PAPER_SCG_OVER_MCG.items()},
        "paper_vs_scg_improvement_pct": PAPER_VS_SCG,
        "prod_pkl_totals": prod_totals,
        "cases": {},
    }

    for case in args.cases.split(","):
        case = case.strip()
        distribution, scenario = case.split("_")
        print(f"\n=== {case} ({args.subframes} sf) ===", flush=True)
        res = analyze_case(distribution, scenario, args.subframes, args.seed)
        payload["cases"][case] = res

        for fw in ("mcg_no_gb", "scg", "scg_krep"):
            f = res["frameworks"][fw]
            print(f"  [{fw}] total={f['total_flows']} decoded={f['decoded']}"
                  f" ({f['decode_rate']:.3f}) ok={f['deadline_ok']}"
                  f" ({f['success_rate']:.3f})")
            print(f"      ok_by_type={f['ok_by_type']}"
                  f" decode_fail={f['decode_fail_by_type']}")
        print(f"  krep success by rep: {res['krep_success_by_repetition']}")
        print(f"  SCG/MCG = {res['scg_over_mcg']:.4f} | "
              f"krep/MCG = {res['krep_over_mcg']:.4f} | "
              f"kappa = {res['kappa_krep_over_scg']:.4f} | "
              f"论文隐含 = {PAPER_SCG_OVER_MCG[case]:.4f}")

        pt = prod_totals[case]
        vs_mcg_prod = pt["gb_total"] / pt["mcg_total"] - 1.0
        vs_scg_prod = pt["gb_total"] / pt["scg_total"] - 1.0
        kappa = res["kappa_krep_over_scg"]
        ratio_v1 = res["krep_over_mcg"]
        new_scg_total = pt["scg_total"] * kappa
        new_vs_scg_primary = pt["gb_total"] / new_scg_total - 1.0
        new_vs_scg_secondary = (1.0 + vs_mcg_prod) / ratio_v1 - 1.0
        res["vs_scg_recalc"] = {
            "prod_vs_mcg_pct": round(vs_mcg_prod * 100, 2),
            "prod_vs_scg_pct": round(vs_scg_prod * 100, 2),
            "new_vs_scg_primary_pct": round(new_vs_scg_primary * 100, 2),
            "new_vs_scg_secondary_pct": round(new_vs_scg_secondary * 100, 2),
            "paper_vs_scg_pct": PAPER_VS_SCG[case],
            "note": "primary=生产scg_total*kappa; secondary=(1+vs_mcg)/ratio_v1-1"
                    " (ratio_v1 为诊断静态MCG下测得)",
        }
        print(f"  prod vs-MCG {vs_mcg_prod*100:.2f}% | "
              f"prod vs-SCG {vs_scg_prod*100:.2f}% -> "
              f"V1 primary {new_vs_scg_primary*100:.2f}% / "
              f"secondary {new_vs_scg_secondary*100:.2f}% "
              f"(论文 {PAPER_VS_SCG[case]:.2f}%)")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                        encoding="utf-8")
    print(f"\n结果已保存: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
