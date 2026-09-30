"""SCG V1 采纳对照测试 (R67c Stage 3, 2026-08-06).

用户决策: 采纳 V1 解码对等进生产 (SCG 获 MCG 相同 K-repetition 解码,
时延模型不变)。本工具保证主目标不受影响:

Phase baseline (编辑生产代码前运行):
  agent 轨 run_5g_side_comparison_with_agent (与 fig6/7 生产完全同路径),
  80sf x 1 run, poisson_light + beta_heavy, 记录 per-subframe
  gb/mcg/scg counts 与 flow_counts。

Phase compare (编辑后运行):
  同参数重跑, 逐位比对:
    - gb_enhanced / mcg_no_gb / flow_counts 必须与 baseline 逐位一致
      (RNG 隔离验证: SCG 内部消耗不得泄漏进流量流);
    - scg 预期提升 (解码对等生效);
    - 等价性: 新生产 frameworks['scg'] 与 extensions/legacy_5g/tools/scg_v1_decode_parity.
      process_scg_krep 在相同 RNG 状态下 success flow_id + latency
      逐位一致 (200 个子帧抽样)。

输出 artifacts/legacy_5g/logs/scg_v1_adoption_{phase}.json。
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
from collections import defaultdict, deque
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from reproduction.entrypoints.generate_paper_figures_v2 import (  # noqa: E402
    agent_model_path,
    get_config_track,
    make_sim,
    paper_t_sub,
    scenario_devices,
)
from reproduction.core.mcg_gf_noma_v3 import create_mcg_frameworks  # noqa: E402
from reproduction.core.simulation_v4 import _clone_flows  # noqa: E402

CASES = (("poisson", "light"), ("beta", "heavy"))
NUM_SUBFRAMES = 80
SEED = 42


def run_agent_case(distribution: str, scenario: str) -> dict:
    from reproduction.core.cmappo_v3 import CMAPPOAgent, PPOConfig

    num_devices = scenario_devices(scenario)
    # R67c fix (2026-08-06): seed BEFORE make_sim. FlowGenerator.__init__
    # consumes np.random in _generate_devices (device positions/path loss);
    # seeding after make_sim leaves device layout dependent on whatever the
    # global RNG state happens to be, which drifts across processes/passes and
    # makes bit-exact baseline-vs-compare impossible. Mirrors production
    # seed_all() at the top of generate_paper_figures_v2.main (before any
    # make_sim).
    np.random.seed(SEED)
    sim = make_sim(
        num_devices=num_devices,
        num_subframes=NUM_SUBFRAMES,
        distribution=distribution,
        scenario=scenario,
        t_sub=paper_t_sub(distribution, scenario),
        fig67_assumption_profile="paper_public",
        config_track="calibration",
    )
    applied = get_config_track().strip().lower()
    model_path = agent_model_path("artifacts/legacy_5g/models", scenario, distribution, applied)
    if not model_path.exists():
        raise FileNotFoundError(f"missing model {model_path}")
    sim.params.cmappo_action_projection_mode = "paper_dynamic_repetition"
    agent = CMAPPOAgent(PPOConfig())
    agent.load(str(model_path))

    raw = sim.run_5g_side_comparison_with_agent(agent, num_runs=1)
    return {
        "gb": [int(v) for v in raw["gb_enhanced"][0]],
        "mcg": [int(v) for v in raw["mcg_no_gb"][0]],
        "scg": [int(v) for v in raw["scg"][0]],
        "flow_counts": [int(v) for v in raw["flow_counts"][0]],
        "gb_total": float(np.sum(raw["gb_enhanced"][0])),
        "mcg_total": float(np.sum(raw["mcg_no_gb"][0])),
        "scg_total": float(np.sum(raw["scg"][0])),
    }


def equivalence_check(distribution: str, scenario: str,
                      num_subframes: int = 200) -> dict:
    """新生产 SCG vs V1 工具逻辑, 相同 RNG 状态逐位比对。"""
    sys.path.insert(0, str(ROOT / "extensions/legacy_5g/tools"))
    from scg_v1_decode_parity import process_scg_krep

    np.random.seed(SEED)
    sim = make_sim(
        num_devices=scenario_devices(scenario),
        num_subframes=num_subframes,
        distribution=distribution,
        scenario=scenario,
        t_sub=paper_t_sub(distribution, scenario),
        fig67_assumption_profile="paper_public",
        config_track="calibration",
    )
    frameworks = create_mcg_frameworks(
        sim.params, sim.channel_model, sim.frame_structure, sim.sic_decoder)

    mismatches = 0
    total_flows = 0
    for sf in range(num_subframes):
        flows_data = sim.flow_generator.generate_flows(sf, num_subframes)
        if not flows_data:
            continue
        devices, flows = zip(*flows_data)
        devices = list(devices)
        flows_list = list(flows)

        state = np.random.get_state()
        flows_a = _clone_flows(flows_list)
        results_prod, _ = frameworks["scg"].process_subframe(
            devices, flows_a, sf)
        prod = {r.flow_id: r.latency_slots for r in results_prod if r.success}

        np.random.set_state(state)
        rep_hist: dict = defaultdict(int)
        slot_stats: dict = defaultdict(
            lambda: {"total": 0, "decoded": 0, "collision_devices": 0})
        flows_b = _clone_flows(flows_list)
        results_v1, _ = process_scg_krep(
            sim.params, sim.channel_model, sim.sic_decoder,
            devices, flows_b, sim.params.mcg_ctu_slots, rep_hist, slot_stats)
        v1 = {r.flow_id: r.latency_slots for r in results_v1 if r.success}

        total_flows += len(flows_list)
        if prod != v1:
            mismatches += 1
    return {"subframes": num_subframes, "total_flows": total_flows,
            "mismatch_subframes": mismatches,
            "equivalent": mismatches == 0}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase", choices=("baseline", "compare"), required=True)
    ap.add_argument("--skip-equivalence", action="store_true")
    args = ap.parse_args()

    payload = {
        "phase": args.phase,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "config": {"num_subframes": NUM_SUBFRAMES, "seed": SEED,
                   "runs": 1, "track": "agent",
                   "config_track": "calibration"},
        "cases": {},
    }
    for distribution, scenario in CASES:
        case = f"{distribution}_{scenario}"
        print(f"=== {case} ({args.phase}) ===", flush=True)
        payload["cases"][case] = run_agent_case(distribution, scenario)
        c = payload["cases"][case]
        print(f"  gb={c['gb_total']} mcg={c['mcg_total']} scg={c['scg_total']}",
              flush=True)

    if args.phase == "compare":
        baseline_path = ROOT / "artifacts/legacy_5g/logs" / "scg_v1_adoption_baseline.json"
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        verdicts = {}
        for distribution, scenario in CASES:
            case = f"{distribution}_{scenario}"
            new = payload["cases"][case]
            old = baseline["cases"][case]
            v = {
                "gb_identical": new["gb"] == old["gb"],
                "mcg_identical": new["mcg"] == old["mcg"],
                "flow_counts_identical":
                    new["flow_counts"] == old["flow_counts"],
                "scg_delta": new["scg_total"] - old["scg_total"],
            }
            v["main_target_preserved"] = (
                v["gb_identical"] and v["mcg_identical"]
                and v["flow_counts_identical"])
            verdicts[case] = v
            print(f"  [{case}] gb同={v['gb_identical']} "
                  f"mcg同={v['mcg_identical']} "
                  f"flows同={v['flow_counts_identical']} "
                  f"scg增量={v['scg_delta']}", flush=True)
        payload["verdicts"] = verdicts

        if not args.skip_equivalence:
            eq = {}
            for distribution, scenario in CASES:
                case = f"{distribution}_{scenario}"
                print(f"=== equivalence {case} ===", flush=True)
                eq[case] = equivalence_check(distribution, scenario)
                print(f"  {eq[case]}", flush=True)
            payload["equivalence_prod_vs_v1tool"] = eq

        all_ok = all(v["main_target_preserved"] for v in verdicts.values())
        eq_ok = args.skip_equivalence or all(
            e["equivalent"] for e in
            payload.get("equivalence_prod_vs_v1tool", {}).values())
        payload["FINAL_VERDICT"] = (
            "PASS" if all_ok and eq_ok else "FAIL")
        print(f"\nFINAL VERDICT: {payload['FINAL_VERDICT']}", flush=True)

    out = ROOT / "artifacts/legacy_5g/logs" / f"scg_v1_adoption_{args.phase}.json"
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    print(f"saved: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
