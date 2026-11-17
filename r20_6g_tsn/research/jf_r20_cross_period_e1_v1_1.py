"""Strong-static-common-prehistory repair for cross-period E1 v1."""
from __future__ import annotations

import argparse
import json
import time
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Sequence

from r20_6g_tsn.research import jf_r20_cross_period_e1_v1 as V1
from r20_6g_tsn.research import jf_r20_vq_su_keyed_replay_preflight_v1 as R


ROOT = V1.ROOT
DEFAULT_CONFIG = ROOT / "r20_6g_tsn/configs/jf_r20_cross_period_e1_v1_1.json"
DEFAULT_OUTPUT = ROOT / "r20_6g_tsn/artifacts/jf_r20_cross_period_e1_v1_1/results.json"


def merged_config(path: Path = DEFAULT_CONFIG) -> Dict[str, Any]:
    repair = V1.load(path)
    base = V1.load(ROOT / repair["base_config"])
    result = deepcopy(base)
    for key in ("id", "date", "status", "development_split", "execution_bounds"):
        result[key] = repair[key]
    result["repair"] = {key: value for key, value in repair.items() if key not in result}
    return result


def simulate_with_common(tape, candidate, config, base, common):
    original = V1.common_action
    V1.common_action = lambda _config, _base: common
    try:
        return V1.simulate(tape, candidate, config, base)
    finally:
        V1.common_action = original


def materialize(indices: Iterable[int], config: Mapping[str, Any], base: Mapping[str, Any], actions, common):
    observations = []
    rows_by_action = [[] for _ in actions]
    for tape_index in indices:
        tape = R.TapeRef(config["development_split"]["namespace"], tape_index)
        common_observation = None
        for action_index, action in enumerate(actions):
            result, obs = simulate_with_common(tape, action, config, base, common)
            if common_observation is None:
                common_observation = obs
            elif obs != common_observation:
                raise AssertionError("candidate action changed the repaired common prehistory")
            rows_by_action[action_index].append(V1.outcome_row(result))
        observations.append(common_observation)
    return observations, rows_by_action


def select_full_calendar_common(tune_ids, config, base, actions):
    rows_by_action = [[] for _ in actions]
    for tape_index in tune_ids:
        tape = R.TapeRef(config["development_split"]["namespace"], tape_index)
        for action_index, action in enumerate(actions):
            result, _ = simulate_with_common(tape, action, config, base, action)
            rows_by_action[action_index].append(V1.outcome_row(result))
    selected = V1.best_action(rows_by_action, list(range(len(tune_ids))))
    return selected, rows_by_action


def run(config_path: Path = DEFAULT_CONFIG) -> Dict[str, Any]:
    started = time.perf_counter()
    config = merged_config(config_path)
    base, base_path = V1.base_contract(config)
    actions = V1.candidate_actions(config, base)
    tune_ids = list(V1.tape_range(config["development_split"]["tuning_tapes"]))
    probe_ids = list(V1.tape_range(config["development_split"]["probe_tapes"]))
    if set(tune_ids) & set(probe_ids):
        raise AssertionError("tuning and probe tapes overlap")
    common_index, full_static_tune = select_full_calendar_common(tune_ids, config, base, actions)
    common = actions[common_index]
    tune_obs, tune_rows = materialize(tune_ids, config, base, actions, common)
    probe_obs, probe_rows = materialize(probe_ids, config, base, actions, common)
    static = V1.best_action(tune_rows, list(range(len(tune_ids))))
    public_map = V1.group_policy([row["coarse_key"] for row in tune_obs], tune_rows, static)
    planner_map = V1.group_policy([row["exact_key"] for row in tune_obs], tune_rows, static)
    vq_map = V1.vq_policy([row["vq_key"] for row in tune_obs], tune_obs, tune_rows, static)
    static_choices = [static] * len(probe_ids)
    public_choices = [public_map.get(row["coarse_key"], static) for row in probe_obs]
    vq_choices = [vq_map.get(row["vq_key"], static) for row in probe_obs]
    planner_choices = [planner_map.get(row["exact_key"], public_map.get(row["coarse_key"], static)) for row in probe_obs]
    ceiling_map = V1.group_policy([row["exact_key"] for row in probe_obs], probe_rows, static)
    ceiling_choices = [ceiling_map[row["exact_key"]] for row in probe_obs]
    oracle_choices = [V1.best_action(probe_rows, [index]) for index in range(len(probe_ids))]
    methods = {
        "optimized_static": V1.chosen_metrics(probe_rows, static_choices),
        "public_ewma_lookup": V1.chosen_metrics(probe_rows, public_choices),
        "vq_maxweight_lookup": V1.chosen_metrics(probe_rows, vq_choices),
        "short_belief_planner": V1.chosen_metrics(probe_rows, planner_choices),
        "public_information_ceiling": V1.chosen_metrics(probe_rows, ceiling_choices),
        "full_state_oracle": V1.chosen_metrics(probe_rows, oracle_choices),
    }
    versus_static = {name: V1.comparison(value, methods["optimized_static"], config) for name, value in methods.items() if name != "optimized_static"}
    vq_increment = V1.comparison(methods["vq_maxweight_lookup"], methods["public_ewma_lookup"], config)
    deployable = ("public_ewma_lookup", "vq_maxweight_lookup", "short_belief_planner")
    passing = [name for name in deployable if versus_static[name]["material_gate_pass"]]
    if not versus_static["public_information_ceiling"]["material_gate_pass"]:
        decision = "STOP_NO_MATERIAL_PUBLIC_HISTORY_VALUE_AFTER_STRONG_PREHISTORY_REPAIR"
    elif passing and "short_belief_planner" in passing:
        decision = "PUBLIC_OR_SHORT_CONTROL_COVERS_BOUNDED_VALUE__NO_RL_ADMISSION"
    elif vq_increment["material_gate_pass"]:
        decision = "PASS_BOUNDED_VQ_RESIDUAL__REQUIRE_E2_DESIGN_REVIEW_BEFORE_ANY_TRAINING"
    elif passing:
        decision = "PASS_BOUNDED_ADAPTIVE_VALUE__NO_VQ_OR_RL_INCREMENT_ESTABLISHED"
    else:
        decision = "PUBLIC_INFORMATION_VALUE_NOT_REALIZED_BY_REGISTERED_DEPLOYABLE_CONTROLS__REVIEW_MODEL_AND_COST_BEFORE_RL"
    elapsed = time.perf_counter() - started
    if elapsed > float(config["execution_bounds"]["wall_clock_seconds"]):
        raise TimeoutError("v1.1 exceeded the frozen wall-clock bound")
    debt_reachable = {
        "periodic": any(any(value > 0 for value in row["public"]["periodic_vq"].values()) for row in probe_obs),
        "registered_event": any(any(value > 0 for value in row["public"]["registered_event_vq"].values()) for row in probe_obs),
    }
    action_variation = sum(
        len({tuple(probe_rows[action][index][name][0] for name in V1.PERIODIC + V1.EVENTS) for action in range(len(actions))}) > 1
        for index in range(len(probe_ids)))
    return {
        "id": config["id"], "decision": decision,
        "superseded_result": "v1 is retained as an under-informative geometry-only-prehistory failure-cost record",
        "scope": "single conditional bounded E1 after tuning-only strong-static common-prehistory repair; no deployment, learning, RL, evaluation, or confirmation claim",
        "repair": {"selected_full_calendar_common_action": common_index, "action": V1.action_record(common),
                   "selection_used_probe": False, "unchanged_model_and_gates": True},
        "action_bank": {"count": len(actions), "actions": [V1.action_record(action) for action in actions],
                        "fixed_cb_totals": sorted({sum(action[0]) for action in actions}),
                        "fixed_data_totals": sorted({sum(action[1]) for action in actions})},
        "split": {"tuning_tapes": len(tune_ids), "probe_tapes": len(probe_ids), "disjoint": True},
        "public_state": {"common_prehistory_invariant": True, "debt_reachable": debt_reachable,
                         "unique_probe_coarse_keys": len({row["coarse_key"] for row in probe_obs}),
                         "unique_probe_exact_keys": len({row["exact_key"] for row in probe_obs}),
                         "probe_tapes_with_any_action_endpoint_variation": action_variation,
                         "hidden_population_exposed": False, "future_outcomes_exposed": False},
        "selected_static_branch_action": static,
        "methods": methods,
        "comparisons_vs_static": versus_static,
        "vq_increment_vs_public": vq_increment,
        "interpretation": {"adaptive_value_established": bool(passing),
                           "vq_increment_established": bool(vq_increment["material_gate_pass"]),
                           "rl_value_established": False,
                           "next_step": "Do not train; stop this E1 route if the public-information ceiling remains below the frozen material gate."},
        "controls": {"training_updates": 0, "evaluation_or_confirmation_accesses": 0, "post_result_parameter_scan": False},
        "execution": {"wall_clock_seconds": elapsed,
                      "simulations": len(actions) * (len(tune_ids) + len(tune_ids) + len(probe_ids))},
        "reproducibility": {"config": str(config_path.relative_to(ROOT)), "config_sha256": V1.sha256(config_path),
                            "base_config": "r20_6g_tsn/configs/jf_r20_cross_period_e1_v1.json",
                            "base_contract": str(base_path.relative_to(ROOT)), "base_contract_sha256": V1.sha256(base_path),
                            "script": str(Path(__file__).resolve().relative_to(ROOT)), "script_sha256": V1.sha256(Path(__file__).resolve())},
    }


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(list(argv) if argv is not None else None)
    result = run(args.config.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"decision": result["decision"], "repair": result["repair"],
                      "public_state": result["public_state"], "comparisons": result["comparisons_vs_static"],
                      "vq_increment": result["vq_increment_vs_public"], "seconds": result["execution"]["wall_clock_seconds"]},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
