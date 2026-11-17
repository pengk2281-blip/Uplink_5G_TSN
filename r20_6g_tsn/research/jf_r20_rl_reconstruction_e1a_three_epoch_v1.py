from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Dict, Iterable, Mapping, Tuple


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "r20_6g_tsn" / "configs" / "jf_r20_rl_reconstruction_e1a_three_epoch_v1.json"
DEFAULT_OUTPUT = ROOT / "r20_6g_tsn" / "artifacts" / "jf_r20_rl_reconstruction_e1a_three_epoch_v1" / "results.json"


def F(value: str | int | Fraction) -> Fraction:
    return value if isinstance(value, Fraction) else Fraction(str(value))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frac(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def singleton_success_distribution(n: int, q: int, p: Fraction) -> Dict[int, Fraction]:
    """Exact distribution of successfully reported singleton UEs."""
    result: Dict[int, Fraction] = {}
    assignments = tuple(itertools.product(range(q), repeat=n))
    assignment_probability = Fraction(1, q**n)
    for assignment in assignments:
        counts = [assignment.count(i) for i in range(q)]
        singletons = sum(1 for count in counts if count == 1)
        for successes in range(singletons + 1):
            combinations = _choose(singletons, successes)
            probability = assignment_probability * combinations * p**successes * (1 - p) ** (singletons - successes)
            if probability == 0:
                continue
            result[successes] = result.get(successes, Fraction(0)) + probability
    assert sum(result.values(), Fraction(0)) == 1
    return result


def _choose(n: int, k: int) -> int:
    if k < 0 or k > n:
        return 0
    numerator = 1
    denominator = 1
    for i in range(1, k + 1):
        numerator *= n - (k - i)
        denominator *= i
    return numerator // denominator


@dataclass(frozen=True)
class ServiceOutcome:
    event_delivered: int
    periodic_delivered: int
    reported_carry: int
    next_debt: Fraction


def serve(reported: int, q: int, debt: Fraction, periodic_weight: Fraction, use_vq: bool) -> ServiceOutcome:
    capacity = {1: 2, 2: 1}[q]
    effective_debt = debt if use_vq else Fraction(0)
    periodic_first = periodic_weight + effective_debt >= 1
    if periodic_first:
        periodic_delivered = 1 if capacity else 0
        event_delivered = min(reported, capacity - periodic_delivered)
    else:
        event_delivered = min(reported, capacity)
        periodic_delivered = 1 if capacity - event_delivered >= 1 else 0
    carry = reported - event_delivered
    next_debt = max(Fraction(0), debt + Fraction(1, 2) - periodic_delivered)
    return ServiceOutcome(event_delivered, periodic_delivered, carry, next_debt)


Belief = Tuple[Tuple[int, Fraction], ...]


def normalize(mapping: Mapping[int, Fraction]) -> Belief:
    total = sum(mapping.values(), Fraction(0))
    assert total > 0
    return tuple(sorted((state, probability / total) for state, probability in mapping.items() if probability))


def stage_distribution(
    belief: Belief,
    reported: int,
    q: int,
    debt: Fraction,
    periodic_weight: Fraction,
    p: Fraction,
    use_vq: bool,
) -> Dict[int, Tuple[Fraction, Fraction, int, Fraction, Fraction, Fraction, Belief]]:
    """Map public success observation to probability, reward, carry, debt and delivered counts."""
    raw: Dict[int, Dict[str, object]] = {}
    for hidden, hidden_probability in belief:
        for successes, success_probability in singleton_success_distribution(hidden, q, p).items():
            probability = hidden_probability * success_probability
            outcome = serve(reported + successes, q, debt, periodic_weight, use_vq)
            item = raw.setdefault(
                successes,
                {
                    "probability": Fraction(0),
                    "hidden": {},
                    "outcome": outcome,
                },
            )
            assert item["outcome"] == outcome
            item["probability"] = F(item["probability"]) + probability
            hidden_map = item["hidden"]
            assert isinstance(hidden_map, dict)
            next_hidden = hidden - successes
            hidden_map[next_hidden] = hidden_map.get(next_hidden, Fraction(0)) + probability

    result = {}
    for successes, item in raw.items():
        probability = F(item["probability"])
        hidden_map = item["hidden"]
        assert isinstance(hidden_map, dict)
        outcome = item["outcome"]
        assert isinstance(outcome, ServiceOutcome)
        reward = Fraction(outcome.event_delivered) + periodic_weight * outcome.periodic_delivered
        result[successes] = (
            probability,
            reward,
            outcome.reported_carry,
            outcome.next_debt,
            Fraction(outcome.event_delivered),
            Fraction(outcome.periodic_delivered),
            normalize(hidden_map),
        )
    return result


def terminal_action_value(
    belief: Belief,
    reported: int,
    debt: Fraction,
    periodic_weight: Fraction,
    p: Fraction,
    q: int,
    use_vq: bool,
) -> Tuple[Fraction, Fraction, Fraction, Fraction]:
    value = event = periodic = expected_final_debt = Fraction(0)
    for probability, reward, _carry, next_debt, de, dp, _next_belief in stage_distribution(
        belief, reported, q, debt, periodic_weight, p, use_vq
    ).values():
        value += probability * reward
        event += probability * de
        periodic += probability * dp
        expected_final_debt += probability * next_debt
    return value, event, periodic, expected_final_debt


def best_terminal(
    belief: Belief,
    reported: int,
    debt: Fraction,
    periodic_weight: Fraction,
    p: Fraction,
    use_vq: bool,
) -> Tuple[int, Tuple[Fraction, Fraction, Fraction, Fraction]]:
    candidates = {q: terminal_action_value(belief, reported, debt, periodic_weight, p, q, use_vq) for q in (1, 2)}
    q = max((1, 2), key=lambda action: (candidates[action][0], -action))
    return q, candidates[q]


def evaluate_first_action(
    prior: Belief,
    debt: Fraction,
    periodic_weight: Fraction,
    p: Fraction,
    beta: Fraction,
    q0: int,
    mode: str,
    fixed_q: int | None = None,
    use_vq: bool = True,
) -> Dict[str, object]:
    value = event = periodic = final_debt = Fraction(0)
    q1_by_observation: Dict[str, int] = {}
    for successes, (probability, reward0, carry, debt1, de0, dp0, belief1) in stage_distribution(
        prior, 0, q0, debt, periodic_weight, p, use_vq
    ).items():
        if mode == "fixed":
            assert fixed_q is not None
            q1 = fixed_q
            continuation = terminal_action_value(belief1, carry, debt1, periodic_weight, p, q1, use_vq)
        elif mode == "myopic":
            q1, continuation = best_terminal(belief1, carry, debt1, periodic_weight, p, use_vq)
        elif mode == "exact":
            q1, continuation = best_terminal(belief1, carry, debt1, periodic_weight, p, use_vq)
        else:
            raise ValueError(mode)
        q1_by_observation[str(successes)] = q1
        v1, de1, dp1, debt2 = continuation
        value += probability * (reward0 + beta * v1)
        event += probability * (de0 + de1)
        periodic += probability * (dp0 + dp1)
        final_debt += probability * debt2
    return {
        "value": value,
        "event": event,
        "periodic": periodic,
        "final_debt": final_debt,
        "q0": q0,
        "q1_by_success_observation": q1_by_observation,
    }


def solve_cell(pi: Fraction, p: Fraction, periodic_weight: Fraction, beta: Fraction, debt: Fraction, use_vq: bool = True) -> Dict[str, object]:
    prior = normalize({1: 1 - pi, 3: pi})

    exact_candidates = {
        q: evaluate_first_action(prior, debt, periodic_weight, p, beta, q, "exact", use_vq=use_vq)
        for q in (1, 2)
    }
    exact_q = max((1, 2), key=lambda action: (exact_candidates[action]["value"], -action))
    exact = exact_candidates[exact_q]

    fixed_candidates = {
        q: evaluate_first_action(prior, debt, periodic_weight, p, beta, q, "fixed", fixed_q=q, use_vq=use_vq)
        for q in (1, 2)
    }
    fixed_q = max((1, 2), key=lambda action: (fixed_candidates[action]["value"], -action))
    fixed = fixed_candidates[fixed_q]

    immediate_values = {}
    for q in (1, 2):
        immediate = Fraction(0)
        for probability, reward, *_rest in stage_distribution(prior, 0, q, debt, periodic_weight, p, use_vq).values():
            immediate += probability * reward
        immediate_values[q] = immediate
    myopic_q = max((1, 2), key=lambda action: (immediate_values[action], -action))
    myopic = evaluate_first_action(prior, debt, periodic_weight, p, beta, myopic_q, "myopic", use_vq=use_vq)

    return {
        "exact": exact,
        "fixed": fixed,
        "myopic": myopic,
        "exact_minus_fixed": exact["value"] - fixed["value"],
        "exact_minus_myopic": exact["value"] - myopic["value"],
    }


def encode(obj: object) -> object:
    if isinstance(obj, Fraction):
        return frac(obj)
    if isinstance(obj, dict):
        return {str(key): encode(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [encode(value) for value in obj]
    return obj


def run(config_path: Path = DEFAULT_CONFIG, output_path: Path = DEFAULT_OUTPUT) -> dict:
    started = time.perf_counter()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    cells = []
    for pi_text, p_text, w_text, beta_text, debt_text in itertools.product(
        config["hidden_population"]["high_prior_grid"],
        config["radio"]["singleton_endpoint_success_grid"],
        config["mixed_flow_contract"]["periodic_base_weight_grid"],
        config["mixed_flow_contract"]["discount_grid"],
        config["mixed_flow_contract"]["initial_debt_grid"],
    ):
        pi, p, w, beta, debt = map(F, (pi_text, p_text, w_text, beta_text, debt_text))
        result = solve_cell(pi, p, w, beta, debt, use_vq=True)
        no_vq = solve_cell(pi, p, w, beta, debt, use_vq=False)
        cells.append(
            {
                "coordinate": {"pi": pi, "p": p, "periodic_weight": w, "beta": beta, "initial_debt": debt},
                **result,
                "no_vq": no_vq["exact"],
            }
        )

    non_endpoint = [
        cell for cell in cells
        if cell["coordinate"]["p"] < 1
        and cell["coordinate"]["beta"] < 1
        and cell["coordinate"]["initial_debt"] == Fraction(1, 2)
    ]
    dynamic = [cell for cell in non_endpoint if cell["exact_minus_fixed"] > 0]
    nonmyopic = [cell for cell in non_endpoint if cell["exact_minus_myopic"] > 0]

    grouped: Dict[Tuple[Fraction, Fraction, Fraction, Fraction], Dict[Fraction, int]] = {}
    for cell in cells:
        coordinate = cell["coordinate"]
        key = (coordinate["pi"], coordinate["p"], coordinate["periodic_weight"], coordinate["beta"])
        grouped.setdefault(key, {})[coordinate["initial_debt"]] = cell["exact"]["q0"]
    flips = [
        {"coordinate_without_debt": key, "actions_by_debt": actions}
        for key, actions in grouped.items()
        if len(set(actions.values())) > 1
        and key[1] < 1
        and key[3] < 1
    ]

    passed = bool(dynamic and nonmyopic and flips)
    decision = (
        "PASS_STRICT_DYNAMIC_NONMYOPIC_AND_VQ_ACTION_VALUE__ALLOW_SOURCE_SCALE_MAPPING"
        if passed
        else "STOP_NO_JOINT_THREE_EPOCH_MECHANISM_VALUE"
    )
    result = {
        "protocol_id": config["protocol_id"],
        "decision": decision,
        "controls": {
            "training_updates": 0,
            "random_business_episodes": 0,
            "evaluation_tapes": 0,
            "confirmation_tapes": 0,
            "all_probabilities_exact_rational": True,
            "complete_message_cqf_endpoint": True,
        },
        "summary": {
            "cell_count": len(cells),
            "non_endpoint_gate_cell_count": len(non_endpoint),
            "strict_dynamic_value_cell_count": len(dynamic),
            "strict_nonmyopic_value_cell_count": len(nonmyopic),
            "vq_first_action_flip_group_count": len(flips),
            "max_exact_minus_fixed": max((cell["exact_minus_fixed"] for cell in cells), default=Fraction(0)),
            "max_exact_minus_myopic": max((cell["exact_minus_myopic"] for cell in cells), default=Fraction(0)),
        },
        "witnesses": {
            "dynamic": dynamic[:5],
            "nonmyopic": nonmyopic[:5],
            "vq_action_flips": flips[:10],
        },
        "cells": cells,
        "provenance": {
            "config_sha256": sha256(config_path),
            "source_sha256": sha256(Path(__file__)),
        },
        "runtime_seconds": time.perf_counter() - started,
    }
    encoded = encode(result)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(encoded, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return encoded


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(json.dumps(run(args.config, args.output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
