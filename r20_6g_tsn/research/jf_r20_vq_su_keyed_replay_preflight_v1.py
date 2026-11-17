"""Reduced keyed stochastic replay preflight for the SU service kernel."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, Hashable, Iterable, Mapping, Sequence, Tuple

from r20_6g_tsn.research import jf_r20_vq_stagea_mc_kernel_preflight_v1_5 as MC
from r20_6g_tsn.research import jf_r20_vq_su_aggregate_resource_action_v1 as A
from r20_6g_tsn.research import jf_r20_vq_su_bounded_static_protocol_v1 as B
from r20_6g_tsn.research import jf_r20_vq_su_factorized_static_evaluator_preflight_v1 as F
from r20_6g_tsn.research import jf_r20_vq_su_message_kernel_v1 as K
from r20_6g_tsn.research import jf_r20_vq_su_tape_archive_preflight_v1 as T


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTRACT = ROOT / "configs" / "jf_r20_vq_su_keyed_replay_preflight_v1.json"


def load_contract(path: Path = DEFAULT_CONTRACT) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class TapeRef:
    namespace: str
    index: int

    def __post_init__(self) -> None:
        if not self.namespace or self.index < 0:
            raise ValueError("invalid tape reference")

    @property
    def tape_id(self) -> str:
        return T.tape_key(self.namespace, self.index)


def _canonical_key(parts: Sequence[Hashable]) -> bytes:
    return json.dumps(
        list(parts), ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")


def keyed_uniform(tape: TapeRef, scenario: str, *parts: Hashable) -> float:
    if not scenario:
        raise ValueError("scenario must be nonempty")
    digest = hashlib.sha256(
        _canonical_key((tape.namespace, tape.index, scenario, *parts))
    ).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


@dataclass(frozen=True)
class KeyedSuOutcomes:
    tape: TapeRef
    scenario: str
    p_det: Fraction
    p_data: Fraction
    message_classes: Mapping[str, str]

    def __post_init__(self) -> None:
        if not 0 <= self.p_det <= 1 or not 0 <= self.p_data <= 1:
            raise ValueError("probabilities must lie in [0,1]")

    def _class(self, message_id: str) -> str:
        if message_id not in self.message_classes:
            raise KeyError(f"unregistered message id: {message_id}")
        return self.message_classes[message_id]

    def access_unit(self, message_id: str, attempt: int, g: int) -> int:
        if attempt < 0 or g < 1:
            raise ValueError("invalid access coordinate")
        uniform = keyed_uniform(
            self.tape,
            self.scenario,
            "message",
            message_id,
            self._class(message_id),
            "access_choice",
            attempt,
        )
        return min(int(uniform * g), g - 1)

    def detected(self, message_id: str, attempt: int) -> bool:
        if attempt < 0:
            raise ValueError("invalid detection attempt")
        uniform = keyed_uniform(
            self.tape,
            self.scenario,
            "message",
            message_id,
            self._class(message_id),
            "singleton_detection",
            attempt,
        )
        return Fraction.from_float(uniform) < self.p_det

    def tb_success(self, message_id: str, fragment: int, attempt: int) -> bool:
        if fragment < 0 or attempt < 0:
            raise ValueError("invalid data coordinate")
        uniform = keyed_uniform(
            self.tape,
            self.scenario,
            "message",
            message_id,
            self._class(message_id),
            "fragment",
            fragment,
            "data_tb",
            attempt,
        )
        return Fraction.from_float(uniform) < self.p_data


def technical_specs(
    tape: TapeRef,
    fixture: Dict[str, Any],
    service_contract: Dict[str, Any],
) -> Tuple[K.MessageSpec, ...]:
    scenario = fixture["scenario"]
    periods = fixture["arrival_periods"]
    repeat = service_contract["time_grid"]["su_repeat_ticks"]
    specs = []
    for flow in fixture["periodic_flows"]:
        for release in range(flow["phase"], periods, flow["period"]):
            generation = release * repeat
            specs.append(
                K.MessageSpec(
                    f"p:{flow['id']}:{release}",
                    flow["id"],
                    "periodic",
                    generation,
                    generation + flow["deadline_periods"] * repeat,
                    fixture["event_payload_bytes"],
                    fixture["event_hop_count"],
                )
            )
    event_classes = fixture["event_classes"]
    for period in range(periods):
        count = MC.poisson_from_uniform(
            fixture["event_poisson_mean"],
            keyed_uniform(tape, scenario, "arrival", period, "arrival_process"),
        )
        for ordinal in range(count):
            class_uniform = keyed_uniform(
                tape, scenario, "event_class", period, ordinal
            )
            class_index = min(int(class_uniform * len(event_classes)), len(event_classes) - 1)
            event_class = event_classes[class_index]
            generation = period * repeat
            specs.append(
                K.MessageSpec(
                    f"e:{period}:{ordinal}",
                    event_class["id"],
                    "event",
                    generation,
                    generation + event_class["deadline_periods"] * repeat,
                    fixture["event_payload_bytes"],
                    fixture["event_hop_count"],
                )
            )
    return tuple(sorted(specs, key=lambda spec: (spec.generation_tick, spec.message_id)))


def _calendar_pair(
    service_contract: Dict[str, Any], total_periods: int
) -> Tuple[Tuple[A.SuAggregateAction, ...], Tuple[A.SuAggregateAction, ...]]:
    seeds = B.primary_seed_actions(service_contract)
    balanced = min(
        seeds,
        key=lambda action: (
            max(action.budgets) - min(action.budgets),
            action.budgets,
            action.g,
            action.n_rb,
        ),
    )
    event_heavy = max(
        seeds,
        key=lambda action: (
            action.budgets[1],
            -action.budgets[0],
            action.g,
            -action.n_rb,
        ),
    )
    constant = (balanced,) * total_periods
    alternating = tuple(
        event_heavy if period % 4 in (0, 1) else balanced
        for period in range(total_periods)
    )
    if constant == alternating:
        raise AssertionError("technical calendars must be distinct")
    return constant, alternating


def _primitive_suite(contract: Dict[str, Any], tape_contract: Dict[str, Any]) -> Dict[str, Any]:
    fixture = contract["technical_fixture"]
    namespace = tape_contract["development_tapes"]["namespace"]
    axis = tuple(
        Fraction(value)
        for value in tape_contract["probability_coordinates"]["axis_fractions"]
    )
    message_classes = {f"m{index}": f"c{index % 3}" for index in range(24)}
    call_order_independent = True
    detection_nested = True
    data_nested = True
    access_refinement = True
    probability_does_not_change_access = True
    for tape_index in fixture["development_tape_indices"]:
        tape = TapeRef(namespace, tape_index)
        parts = [
            ("probe", index, "coordinate", index % 3)
            for index in range(32)
        ]
        forward = [keyed_uniform(tape, fixture["scenario"], *item) for item in parts]
        reverse = {
            item: keyed_uniform(tape, fixture["scenario"], *item)
            for item in reversed(parts)
        }
        call_order_independent &= all(
            value == reverse[item] for item, value in zip(parts, forward)
        )

        detection_sets = []
        data_sets = []
        for probability in axis:
            outcomes = KeyedSuOutcomes(
                tape, fixture["scenario"], probability, probability, message_classes
            )
            detection_sets.append(
                {
                    message_id
                    for message_id in message_classes
                    if outcomes.detected(message_id, 0)
                }
            )
            data_sets.append(
                {
                    message_id
                    for message_id in message_classes
                    if outcomes.tb_success(message_id, 0, 0)
                }
            )
        detection_nested &= all(
            left.issubset(right)
            for left, right in zip(detection_sets, detection_sets[1:])
        )
        data_nested &= all(
            left.issubset(right) for left, right in zip(data_sets, data_sets[1:])
        )
        low = KeyedSuOutcomes(tape, fixture["scenario"], axis[1], axis[1], message_classes)
        high = KeyedSuOutcomes(tape, fixture["scenario"], axis[-2], axis[-2], message_classes)
        for message_id in message_classes:
            g2 = low.access_unit(message_id, 0, 2)
            g4 = low.access_unit(message_id, 0, 4)
            access_refinement &= g4 // 2 == g2
            probability_does_not_change_access &= (
                low.access_unit(message_id, 0, 17)
                == high.access_unit(message_id, 0, 17)
            )
    return {
        "call_order_independent": call_order_independent,
        "detection_threshold_sets_nested": detection_nested,
        "data_threshold_sets_nested": data_nested,
        "same_uniform_refinement_g2_to_g4": access_refinement,
        "probability_does_not_change_access_coordinate": probability_does_not_change_access,
        "messages_per_tape": len(message_classes),
        "tapes": len(fixture["development_tape_indices"]),
    }


def _replay_suite(contract: Dict[str, Any], tape_contract: Dict[str, Any]) -> Dict[str, Any]:
    fixture = contract["technical_fixture"]
    namespace = tape_contract["development_tapes"]["namespace"]
    p_det = Fraction(fixture["p_det"])
    p_data = Fraction(fixture["p_data"])
    equivalence_pairs = 0
    order_checks = 0
    episode_replays = 0
    arrival_order_invariant = True
    backend_equivalent = True
    candidate_order_invariant = True
    total_messages = 0
    cells = {}
    for branch in contract["replay_matrix"]["resource_branches"]:
        service = F._service_contract(branch)
        total_periods = fixture["arrival_periods"] + fixture["drain_periods"]
        calendars = _calendar_pair(service, total_periods)
        for reclaim_mode in contract["replay_matrix"]["reclaim_branches"]:
            cell_key = f"{branch}__{reclaim_mode}"
            cell_pairs = 0
            cell_messages = 0
            for tape_index in fixture["development_tape_indices"]:
                tape = TapeRef(namespace, tape_index)
                specs = technical_specs(tape, fixture, service)
                keyed_uniform(tape, fixture["scenario"], "unrelated", 999)
                repeated_specs = technical_specs(tape, fixture, service)
                arrival_order_invariant &= specs == repeated_specs
                message_classes = {spec.message_id: spec.class_id for spec in specs}
                outcomes = KeyedSuOutcomes(
                    tape, fixture["scenario"], p_det, p_data, message_classes
                )
                total_messages += len(specs)
                cell_messages += len(specs)

                forward = []
                for calendar in calendars:
                    forward.append(
                        A.simulate_episode(
                            specs,
                            calendar,
                            outcomes,
                            response_delay_ticks=2208,
                            service_contract=service,
                            reclaim_mode=reclaim_mode,
                        )
                    )
                    episode_replays += 1
                reverse = []
                for calendar in reversed(calendars):
                    reverse.append(
                        A.simulate_episode(
                            specs,
                            calendar,
                            outcomes,
                            response_delay_ticks=2208,
                            service_contract=service,
                            reclaim_mode=reclaim_mode,
                        )
                    )
                    episode_replays += 1
                reverse = list(reversed(reverse))
                indexed = []
                for calendar in calendars:
                    indexed.append(
                        F.simulate_episode_indexed(
                            specs,
                            calendar,
                            outcomes,
                            response_delay_ticks=2208,
                            service_contract=service,
                            reclaim_mode=reclaim_mode,
                        )
                    )
                    episode_replays += 1

                for first, reordered, accelerated in zip(forward, reverse, indexed):
                    first_signature = F._state_signature(first)
                    candidate_order_invariant &= first_signature == F._state_signature(reordered)
                    backend_equivalent &= first_signature == F._state_signature(accelerated)
                    equivalence_pairs += 1
                    order_checks += 1
                    cell_pairs += 1
            cells[cell_key] = {
                "candidate_backend_pairs": cell_pairs,
                "technical_message_instances": cell_messages,
            }
    return {
        "backend_equivalent": backend_equivalent,
        "candidate_call_order_invariant": candidate_order_invariant,
        "arrival_materialization_call_order_invariant": arrival_order_invariant,
        "candidate_backend_pairs": equivalence_pairs,
        "candidate_order_checks": order_checks,
        "technical_episode_replays": episode_replays,
        "technical_message_instances_across_cells": total_messages,
        "cells": cells,
    }


def run_preflight(contract: Dict[str, Any] | None = None) -> Dict[str, Any]:
    contract = load_contract() if contract is None else contract
    tape_contract = T.load_contract()
    primitive = _primitive_suite(contract, tape_contract)
    replay = _replay_suite(contract, tape_contract)
    bounds = contract["execution_bounds"]
    controls = {
        "only_frozen_development_tapes_used": contract["technical_fixture"]["development_tape_indices"] == tape_contract["development_tapes"]["indices"],
        "evaluation_namespace_not_instantiated": bounds["evaluation_tape_accesses"] == 0,
        "keyed_uniform_is_call_order_independent": primitive["call_order_independent"],
        "probability_threshold_sets_are_nested": primitive["detection_threshold_sets_nested"] and primitive["data_threshold_sets_nested"],
        "access_uses_same_refined_base_uniform": primitive["same_uniform_refinement_g2_to_g4"],
        "probability_does_not_change_access_coordinate": primitive["probability_does_not_change_access_coordinate"],
        "arrival_materialization_is_call_order_invariant": replay["arrival_materialization_call_order_invariant"],
        "candidate_results_are_call_order_invariant": replay["candidate_call_order_invariant"],
        "reference_and_indexed_backends_match": replay["backend_equivalent"],
        "registered_replay_bounds_match_execution": replay["candidate_backend_pairs"] == bounds["technical_candidate_backend_pairs"] and replay["technical_episode_replays"] == bounds["technical_episode_replays"],
        "business_and_evaluation_access_remain_zero": all(
            bounds[key] == 0
            for key in (
                "business_traffic_samples",
                "business_objectives_evaluated",
                "business_static_calendars_evaluated",
                "controllers_evaluated",
                "optimizer_constructions",
                "training_updates",
                "evaluation_tape_accesses",
                "confirmation_accesses",
            )
        ),
    }
    assert all(controls.values())
    return {
        "status": "PASS_KEYED_SU_REPLAY_INVARIANCE__ALLOW_RESUMABLE_BOUNDED_SEARCH_RUNNER",
        "controls": controls,
        "primitive_checks": primitive,
        "replay_checks": replay,
        "decision": {
            "established": "The frozen development tapes now drive SU arrivals, access choices, singleton detections, and data outcomes without mutable RNG order, and the indexed evaluator preserves the full reduced stochastic trajectory.",
            "not_established": "No business endpoint, static frontier, adaptive gap, VQ value, RL value, calibrated probability, or evaluation result has been read.",
            "next_step": "Implement a fail-closed resumable bounded-search runner with per-calendar atomic checkpoints, then execute it on the 25 conditional probability coordinates and four resource-reclaim cells; its serial cap exceeds 20 minutes, so launch it in the background and report the PID without polling.",
        },
        **bounds,
    }


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(list(argv) if argv is not None else None)
    rendered = json.dumps(run_preflight(load_contract(args.contract)), ensure_ascii=False, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
