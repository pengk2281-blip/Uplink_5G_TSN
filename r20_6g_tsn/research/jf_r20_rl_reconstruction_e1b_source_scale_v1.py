from __future__ import annotations

import argparse
import functools
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Dict, Iterable, Mapping, Tuple


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "r20_6g_tsn" / "configs" / "jf_r20_rl_reconstruction_e1b_source_scale_v1.json"
DEFAULT_OUTPUT = ROOT / "r20_6g_tsn" / "artifacts" / "jf_r20_rl_reconstruction_e1b_source_scale_v1" / "results.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def binomial_expected_cap(n: int, probability: float, capacity: int) -> float:
    if capacity <= 0 or n <= 0 or probability <= 0:
        return 0.0
    if probability >= 1:
        return float(min(n, capacity))
    term = (1.0 - probability) ** n
    total = 0.0
    for k in range(n + 1):
        total += min(k, capacity) * term
        if k < n:
            term *= (n - k) / (k + 1) * probability / (1.0 - probability)
    return total


def poisson_split_value(lam: float, choices: int, detection: float, capacity: int) -> float:
    singleton_success = (lam / choices) * math.exp(-lam / choices) * detection
    return binomial_expected_cap(choices, singleton_success, capacity)


@functools.lru_cache(maxsize=None)
def singleton_count_distribution(population: int, choices: int) -> Tuple[Tuple[int, float], ...]:
    states: Dict[Tuple[int, int], float] = {(choices, 0): 1.0}
    for _ in range(population):
        next_states: Dict[Tuple[int, int], float] = {}
        for (empty, singleton), probability in states.items():
            multi = choices - empty - singleton
            if empty:
                key = (empty - 1, singleton + 1)
                next_states[key] = next_states.get(key, 0.0) + probability * empty / choices
            if singleton:
                key = (empty, singleton - 1)
                next_states[key] = next_states.get(key, 0.0) + probability * singleton / choices
            if multi:
                key = (empty, singleton)
                next_states[key] = next_states.get(key, 0.0) + probability * multi / choices
        states = next_states
    by_singleton: Dict[int, float] = {}
    for (_, singleton), probability in states.items():
        by_singleton[singleton] = by_singleton.get(singleton, 0.0) + probability
    assert abs(sum(by_singleton.values()) - 1.0) < 1e-12
    return tuple(sorted(by_singleton.items()))


def conditional_value(population: int, choices: int, detection: float, capacity: int) -> float:
    return sum(
        probability * binomial_expected_cap(singletons, detection, capacity)
        for singletons, probability in singleton_count_distribution(population, choices)
    )


def poisson_support(lam: float, tail_bound: float) -> Tuple[Tuple[Tuple[int, float], ...], float]:
    probability = math.exp(-lam)
    values = [(0, probability)]
    cumulative = probability
    n = 0
    while 1.0 - cumulative > tail_bound:
        n += 1
        probability *= lam / n
        values.append((n, probability))
        cumulative += probability
        if n > 10000:
            raise RuntimeError("Poisson support failed to converge")
    return tuple(values), max(0.0, 1.0 - cumulative)


def incremental_loss(g: int, rb: int, symbols: int, tb_prb_symbols: int, mode: str) -> int:
    ratio = (g - 1) * rb * symbols / tb_prb_symbols
    if mode == "floor":
        return math.floor(ratio)
    if mode == "ceil":
        return math.ceil(ratio)
    raise ValueError(mode)


def _best_action(values: Mapping[int, float], tolerance: float = 1e-12) -> Tuple[int, bool]:
    best_value = max(values.values())
    winners = [g for g, value in values.items() if best_value - value <= tolerance]
    return min(winners), len(winners) == 1


def evaluate_cell(
    lam: float,
    signature_choices: int,
    detection: float,
    rb: int,
    symbols: int,
    gross_capacity: int,
    periodic_due: int,
    packing: str,
    actions: Iterable[int],
    tb_prb_symbols: int,
    tail_bound: float,
) -> dict:
    action_values: Dict[int, float] = {}
    capacities: Dict[int, int] = {}
    for g in actions:
        capacity = max(0, gross_capacity - periodic_due - incremental_loss(g, rb, symbols, tb_prb_symbols, packing))
        capacities[g] = capacity
        action_values[g] = poisson_split_value(lam, g * signature_choices, detection, capacity)
    fixed_action, _ = _best_action(action_values)
    fixed_value = action_values[fixed_action]

    support, omitted_tail = poisson_support(lam, tail_bound)
    oracle_value = 0.0
    conflict_probability = 0.0
    conditional_fixed = 0.0
    for population, probability in support:
        values = {
            g: conditional_value(population, g * signature_choices, detection, capacities[g])
            for g in actions
        }
        oracle_action, unique = _best_action(values)
        oracle_value += probability * values[oracle_action]
        conditional_fixed += probability * values[fixed_action]
        if unique and oracle_action != fixed_action:
            conflict_probability += probability

    consistency_error = abs(conditional_fixed - fixed_value)
    max_capacity = max(capacities.values())
    error_bound = omitted_tail * max_capacity + 5e-12
    if consistency_error > error_bound:
        raise AssertionError((consistency_error, error_bound))
    return {
        "coordinate": {
            "lambda": lam,
            "signature_choices": signature_choices,
            "detection": detection,
            "rb": rb,
            "symbols": symbols,
            "gross_capacity": gross_capacity,
            "periodic_due": periodic_due,
            "packing": packing,
        },
        "capacities": {str(k): v for k, v in capacities.items()},
        "action_values": {str(k): v for k, v in action_values.items()},
        "fixed_action": fixed_action,
        "fixed_value": fixed_value,
        "population_oracle_value": oracle_value,
        "population_oracle_gain": oracle_value - conditional_fixed,
        "unique_action_conflict_probability": conflict_probability,
        "poisson_tail_omitted": omitted_tail,
        "expectation_consistency_error": consistency_error,
        "absolute_error_bound": error_bound,
    }


def run(config_path: Path = DEFAULT_CONFIG) -> dict:
    started = time.perf_counter()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    coordinates = config["research_coordinates"]
    accounting = config["accounting"]
    source = config["sources"]
    oracle = config["oracle_screen"]
    actions = tuple(coordinates["time_frequency_opportunities"])
    cells = []
    for lam in source["joint_flow"]["poisson_mean_per_ms"]:
        for signatures in coordinates["choice_count_per_opportunity"]:
            for detection in coordinates["singleton_detection_probability"]:
                for rb in source["sixgr_work_item"]["cb_pusch_rb_options"]:
                    for symbols in coordinates["cb_symbols"]:
                        for capacity in coordinates["gross_data_tb_capacity_per_ms"]:
                            for periodic_due in coordinates["periodic_messages_due"]:
                                for packing in coordinates["incremental_packing_bounds"]:
                                    cell = evaluate_cell(
                                        float(lam), int(signatures), float(detection), int(rb), int(symbols),
                                        int(capacity), int(periodic_due), str(packing), actions,
                                        int(accounting["data_tb_prb_symbols"]), float(oracle["poisson_tail_bound"]),
                                    )
                                    cells.append(cell)

    gain_gate = float(oracle["material_oracle_gain_messages_per_ms"])
    conflict_gate = float(oracle["material_action_conflict_probability"])
    material = [
        cell for cell in cells
        if cell["population_oracle_gain"] >= gain_gate
        and cell["unique_action_conflict_probability"] >= conflict_gate
    ]
    material_shared = [cell for cell in material if cell["coordinate"]["signature_choices"] == 1]
    material_inherited = [cell for cell in material if cell["coordinate"]["signature_choices"] == 16]

    def base_key(cell: dict) -> Tuple[object, ...]:
        c = cell["coordinate"]
        return (c["lambda"], c["signature_choices"], c["detection"], c["rb"], c["symbols"], c["gross_capacity"], c["periodic_due"])

    by_key: Dict[Tuple[object, ...], set] = {}
    for cell in material:
        by_key.setdefault(base_key(cell), set()).add(cell["coordinate"]["packing"])
    robust_keys = {key for key, modes in by_key.items() if modes == {"floor", "ceil"}}
    robust_shared = [key for key in robust_keys if key[1] == 1]
    robust_inherited = [key for key in robust_keys if key[1] == 16]

    load_groups: Dict[Tuple[object, ...], Dict[float, int]] = {}
    for cell in cells:
        c = cell["coordinate"]
        key = (c["signature_choices"], c["detection"], c["rb"], c["symbols"], c["gross_capacity"], c["periodic_due"], c["packing"])
        load_groups.setdefault(key, {})[c["lambda"]] = cell["fixed_action"]
    load_action_disagreements = [
        {"coordinate_without_lambda": list(key), "actions_by_lambda": {str(k): v for k, v in sorted(actions_by_load.items())}}
        for key, actions_by_load in load_groups.items()
        if len(set(actions_by_load.values())) > 1
    ]

    if robust_shared:
        decision = "PASS_SOURCE_SCALE_ACTION_VALUE_IN_SHARED_CHOICE_BRANCH__ALLOW_CAUSAL_RETRY_SCREEN"
    elif robust_inherited or material:
        decision = "CONDITIONAL_SOURCE_SCALE_VALUE_REQUIRES_DMRS_OR_PACKING_CLOSURE__BLOCK_RL"
    else:
        decision = "STOP_NO_MATERIAL_SOURCE_SCALE_ACTION_VALUE_EVEN_IN_OPTIMISTIC_BOUND"

    max_gain = max((cell["population_oracle_gain"] for cell in cells), default=0.0)
    max_conflict = max((cell["unique_action_conflict_probability"] for cell in cells), default=0.0)
    return {
        "protocol_id": config["protocol_id"],
        "decision": decision,
        "controls": {
            **config["budgets"],
            "business_randomness_sampled": False,
            "population_oracle_is_non_deployable_upper_bound": True,
            "complete_message_endpoint_is_optimistic_necessary_bound": True,
        },
        "summary": {
            "cell_count": len(cells),
            "material_cell_count": len(material),
            "material_shared_single_choice_cell_count": len(material_shared),
            "material_inherited_16_choice_cell_count": len(material_inherited),
            "robust_shared_coordinate_count": len(robust_shared),
            "robust_inherited_coordinate_count": len(robust_inherited),
            "load_fixed_action_disagreement_count": len(load_action_disagreements),
            "max_population_oracle_gain": max_gain,
            "max_unique_action_conflict_probability": max_conflict,
            "max_absolute_error_bound": max(cell["absolute_error_bound"] for cell in cells),
        },
        "witnesses": {
            "material_shared": material_shared[:5],
            "material_inherited": material_inherited[:5],
            "load_action_disagreements": load_action_disagreements[:20],
        },
        "cells": cells,
        "provenance": {
            "config_sha256": sha256(config_path),
            "source_sha256": sha256(Path(__file__)),
        },
        "runtime_seconds": time.perf_counter() - started,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = run(args.config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"decision": result["decision"], "summary": result["summary"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
