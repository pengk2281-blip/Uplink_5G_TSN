"""Throwaway V0 premise smoke: is GB polling capacity binding in heavy scenarios?

Structural property measurement (not a treatment effect): per-CG per-subframe
len(eligible_pairs) vs gb_capacity. Informs R188 pre-registration framing.
"""
from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path

import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from reproduction.entrypoints import generate_paper_figures_v2 as gp  # noqa: E402
from reproduction.core.simulation_v4 import FlowGenerator  # noqa: E402


def run(distribution: str, scenario: str, num_subframes: int = 60) -> None:
    from reproduction.core.cmappo_v3 import CMAPPOAgent, PPOConfig

    params, channel_model, frame_structure, sic_decoder = gp.create_system()
    params.gb_eligibility_model = "paper_algorithm"
    params.path_loss_model = "paper_eta"
    gp._set_calibration_params(params, scenario)
    params.cmappo_action_projection_mode = "paper_dynamic_repetition"

    model_path = gp.agent_model_path(str(ROOT / "artifacts/legacy_5g/models"), scenario, distribution,
                                     "calibration")
    agent = CMAPPOAgent(PPOConfig())
    agent.load(str(model_path))

    frameworks = gp.create_mcg_frameworks(
        params, channel_model, frame_structure, sic_decoder)
    fw = frameworks["gb_enhanced"]
    fg = FlowGenerator(params, channel_model, gp.scenario_devices(scenario),
                       distribution, gp.paper_t_sub(distribution, scenario))

    # instrument: record eligible size + capacity per call
    records = []
    orig_cap = __import__("reproduction.core.mcg_gf_noma_v3", fromlist=["*"])._reserved_ctu_capacity
    cap_lookup = {}

    def cap_wrapper(params_, reserved_slots, ctu_count=0, cg_mcg_slots=1,
                    total_slot_count=0):
        cap = orig_cap(params_, reserved_slots, ctu_count, cg_mcg_slots,
                       total_slot_count)
        cap_lookup[(reserved_slots, ctu_count, cg_mcg_slots,
                    total_slot_count)] = cap
        return cap

    from reproduction.core import mcg_gf_noma_v3
    mcg_gf_noma_v3._reserved_ctu_capacity = cap_wrapper

    orig_elig = fw._check_gb_eligibility_shared

    def elig_wrapper(failed_pairs, current_subframe, total_reserved_slots):
        eligible = orig_elig(failed_pairs, current_subframe,
                             total_reserved_slots)
        # capacity this CG will get (same args as the real call site)
        cg = {}
        if eligible or failed_pairs:
            probe = (eligible or failed_pairs)[0][1]
            cg_id = getattr(probe, "assigned_cg", -1)
            if 0 <= cg_id < len(fw.cg_configs):
                cg = fw.cg_configs[cg_id]
        cap = cap_lookup.get((total_reserved_slots, cg.get("ctu_count", 0),
                              cg.get("mcg_ctu_slots", 1),
                              cg.get("total_slot_count", 0)))
        records.append({
            "sf": current_subframe,
            "cg": cg.get("cg_id", -1),
            "buf": len(failed_pairs),
            "eligible": len(eligible),
            "reserved": total_reserved_slots,
            "cap": cap,
            "binding": (cap is not None and len(eligible) > cap),
        })
        return eligible

    fw._check_gb_eligibility_shared = elig_wrapper

    from collections import deque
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

    for sf in range(num_subframes):
        flows_data = fg.generate_flows(sf, num_subframes)
        if not flows_data:
            continue
        devices, flows = zip(*flows_data)
        devices, flows = list(devices), list(flows)
        rng_state_before = np.random.get_state()
        actions, _, _ = agent.select_actions(observations, deterministic=True)
        action_dicts = agent.decode_actions(actions)
        np.random.set_state(rng_state_before)
        from reproduction.core.simulation_v4 import _clone_flows, _apply_e2e_observation_override
        from reproduction.core.simulation_v4 import TSNNetwork
        flows_copy = _clone_flows(flows)
        tx_results, stats = fw.process_subframe(devices, flows_copy, sf,
                                                action_dicts)
        _apply_e2e_observation_override(
            flows_copy, tx_results, TSNNetwork(params),
            params.slot_duration_ms,
            stats.get('cg_stats', {}), params.num_cgs)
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
            observations.append(np.concatenate(list(obs_history[cg_id])))

    mcg_gf_noma_v3._reserved_ctu_capacity = orig_cap
    n_calls = len(records)
    n_binding = sum(1 for r in records if r["binding"])
    elig_vals = [r["eligible"] for r in records]
    cap_vals = [r["cap"] for r in records if r["cap"] is not None]
    print(f"\n== {distribution}_{scenario} ({num_subframes}sf) ==")
    print(f"GB calls (per CG): {n_calls}, binding (eligible>cap): {n_binding} "
          f"({n_binding / max(1, n_calls) * 100:.1f}%)")
    if elig_vals:
        print(f"eligible: mean={np.mean(elig_vals):.2f} "
              f"p50={np.percentile(elig_vals, 50):.0f} "
              f"p95={np.percentile(elig_vals, 95):.0f} "
              f"max={max(elig_vals)}")
    if cap_vals:
        print(f"capacity: mean={np.mean(cap_vals):.2f} "
              f"min={min(cap_vals)} max={max(cap_vals)}")
    by_cg = {}
    for r in records:
        by_cg.setdefault(r["cg"], []).append(r)
    for cg, rows in sorted(by_cg.items()):
        nb = sum(1 for r in rows if r["binding"])
        print(f"  CG{cg}: calls={len(rows)} binding={nb} "
              f"elig_mean={np.mean([r['eligible'] for r in rows]):.1f} "
              f"cap={rows[0]['cap'] if rows else '?'} reserved={rows[0]['reserved'] if rows else '?'}")


if __name__ == "__main__":
    run("poisson", "heavy", 60)
    run("beta", "heavy", 60)
