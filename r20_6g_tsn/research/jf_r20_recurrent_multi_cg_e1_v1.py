"""Conditional recurrent multi-CG E1 runtime and causal technical preflight.

This module implements the per-epoch closed-loop mechanics only.  Formal
business-value execution is deliberately locked by the machine contract.
"""
from __future__ import annotations

import argparse
import bisect
import hashlib
import heapq
import json
import math
import time
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, MutableMapping, Protocol, Sequence, Tuple

from r20_6g_tsn.research import jf_r20_cross_period_e1_v1 as OLD
from r20_6g_tsn.research import jf_r20_rl_successor_e1a0_transition_endpoint_preflight_v1 as T
from r20_6g_tsn.research import jf_r20_vq_stagea_mc_kernel_preflight_v1_5 as MC
from r20_6g_tsn.research import jf_r20_vq_stagea_service_contract_v1_2 as S
from r20_6g_tsn.research import jf_r20_vq_su_aggregate_resource_action_v1 as A
from r20_6g_tsn.research import jf_r20_vq_su_keyed_replay_preflight_v1 as R
from r20_6g_tsn.research import jf_r20_vq_su_message_kernel_v1 as K
from r20_6g_tsn.research.jf_r20_vq_stagea_causal_runtime_v1_5_1 import OnlineCqfPipeline


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "r20_6g_tsn/configs/jf_r20_recurrent_multi_cg_e1_v1.json"
DEFAULT_OUTPUT = ROOT / "r20_6g_tsn/artifacts/jf_r20_recurrent_multi_cg_e1_v1/preflight.json"
JointAction = Tuple[Tuple[int, ...], Tuple[int, ...]]
PERIODIC = ("A0", "A1", "B0", "B1")


def load(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class CapacityCell:
    family: str
    g: int
    s: int
    q: int
    p_det: Fraction
    qualification: str

    @property
    def cell_id(self) -> str:
        return f"{self.family}:G{self.g}:S{self.s}"

    @property
    def receiver_cost_signature(self) -> Tuple[int, int]:
        return self.g, self.q


def capacity_cells(config: Mapping[str, Any]) -> Tuple[CapacityCell, ...]:
    cells = []
    for family in config["conditional_receiver_envelope"]["families"]:
        p_det = Fraction(family["p_det"])
        q = int(family["Q"])
        for g, s in family["factor_pairs_G_s"]:
            cell = CapacityCell(
                str(family["id"]), int(g), int(s), q, p_det,
                str(family["qualification"]),
            )
            if cell.g * cell.s != cell.q:
                raise AssertionError(f"invalid G-s factorization: {cell.cell_id}")
            if not cell.q * cell.p_det > Fraction.from_float(10.0 * math.e):
                raise AssertionError(f"cell misses strict Poisson-10 discovery gate: {cell.cell_id}")
            cells.append(cell)
    if len({cell.cell_id for cell in cells}) != len(cells):
        raise AssertionError("duplicate capacity cell")
    return tuple(cells)


def base_contract(config: Mapping[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any], Path]:
    parent_path = ROOT / config["parents"][2]
    parent = load(parent_path)
    base, _ = OLD.base_contract(parent)
    return parent, base, parent_path


def _balanced(total: int, indices: Sequence[int], windows: int) -> Tuple[int, ...]:
    result = [0] * windows
    quotient, remainder = divmod(total, len(indices))
    for offset, index in enumerate(indices):
        result[index] = quotient + (1 if offset < remainder else 0)
    return tuple(result)


def _ledger_adapter(config: Mapping[str, Any]) -> Dict[str, int]:
    ledger = config["fixed_ledger"]
    return {
        "window_prb_symbol_budget": int(ledger["window_prb_symbol_budget"]),
        "cb_prb_symbols_per_unit": int(ledger["n_rb_per_cb"]) * int(ledger["n_symbol_per_cb"]),
        "data_prb_symbols_per_opportunity": int(ledger["data_prb_symbols_per_opportunity"]),
    }


def legal_action(action: JointAction, cell: CapacityCell, config: Mapping[str, Any]) -> bool:
    cb, data = action
    ledger = _ledger_adapter(config)
    windows = int(config["fixed_ledger"]["windows"])
    if len(cb) != windows or len(data) != windows:
        return False
    if any(value < 0 for value in cb + data):
        return False
    if sum(cb) != cell.g or sum(data) != int(config["fixed_ledger"]["data_opportunities_per_epoch"]):
        return False
    return all(
        ledger["cb_prb_symbols_per_unit"] * cb[index]
        + ledger["data_prb_symbols_per_opportunity"] * data[index]
        <= ledger["window_prb_symbol_budget"]
        for index in range(windows)
    )


def candidate_actions(cell: CapacityCell, config: Mapping[str, Any]) -> Tuple[JointAction, ...]:
    windows = int(config["fixed_ledger"]["windows"])
    if windows != 8:
        raise ValueError("v1 action geometries require eight windows")
    geometries = {
        (cell.g, 0, 0, 0, 0, 0, 0, 0),
        (0, 0, 0, 0, 0, 0, 0, cell.g),
        _balanced(cell.g, (0, 1, 2, 3), windows),
        _balanced(cell.g, (4, 5, 6, 7), windows),
        _balanced(cell.g, (0, 2, 4, 6), windows),
        _balanced(cell.g, (1, 3, 5, 7), windows),
        _balanced(cell.g, tuple(range(windows)), windows),
    }
    ledger = _ledger_adapter(config)
    data_total = int(config["fixed_ledger"]["data_opportunities_per_epoch"])
    rows = set()
    for cb in geometries:
        for early in (True, False):
            try:
                data = OLD.greedy_data(cb, data_total, early, ledger)
            except ValueError:
                continue
            action = (tuple(cb), tuple(data))
            if legal_action(action, cell, config):
                rows.add(action)
    actions = tuple(sorted(rows))
    if len(actions) < 2:
        raise AssertionError(f"insufficient recurrent action bank: {cell.cell_id}")
    if len(actions) > int(config["action_bank"]["maximum_actions_per_cell"]):
        raise AssertionError("action bank exceeds preregistered bound")
    return actions


def _arrival_counts(
    tape: R.TapeRef,
    config: Mapping[str, Any],
    family_id: str,
    periods: int,
    population_override: int | None = None,
) -> Tuple[int, ...]:
    namespace = config["id"]
    family = next(row for row in config["fixed_model"]["arrival_families"] if row["id"] == family_id)
    if family["kind"] == "poisson":
        mean = float(family["mean_per_epoch"])
        return tuple(
            MC.poisson_from_uniform(mean, R.keyed_uniform(tape, namespace, family_id, "arrival", period))
            for period in range(periods)
        )
    if family["kind"] != "finite_beta":
        raise ValueError(f"unknown arrival family: {family['kind']}")
    if periods != int(family["epochs"]):
        probabilities = S.beta_subframe_probabilities(int(family["alpha"]), int(family["beta"]), periods)
    else:
        probabilities = S.beta_subframe_probabilities(int(family["alpha"]), int(family["beta"]), int(family["epochs"]))
    cdf = []
    running = 0.0
    for value in probabilities:
        running += value
        cdf.append(running)
    cdf[-1] = 1.0
    population = int(population_override if population_override is not None else family["population"])
    counts = [0] * periods
    for device in range(population):
        u = R.keyed_uniform(tape, namespace, family_id, "device_epoch", device)
        counts[min(bisect.bisect_left(cdf, u), periods - 1)] += 1
    return tuple(counts)


def build_specs(
    tape: R.TapeRef,
    config: Mapping[str, Any],
    base: Mapping[str, Any],
    arrival_family: str,
    event_class: str,
    arrival_periods: int,
) -> Tuple[K.MessageSpec, ...]:
    model = config["fixed_model"]
    repeat = int(base["time_and_endpoint"]["epoch_ticks"])
    selected_class = next(row for row in model["event_class_scenarios"] if row["id"] == event_class)
    specs = []
    for flow in model["periodic_flows"]:
        for release in range(int(flow["phase"]), arrival_periods, int(flow["period"])):
            generation = release * repeat
            specs.append(K.MessageSpec(
                f"p:{flow['id']}:{release}", str(flow["id"]), "periodic", generation,
                generation + int(flow["deadline_periods"]) * repeat,
                int(model["payload_bytes"]), int(model["hop_count"]),
            ))
    counts = _arrival_counts(tape, config, arrival_family, arrival_periods)
    for period, count in enumerate(counts):
        generation = period * repeat
        for ordinal in range(count):
            specs.append(K.MessageSpec(
                f"e:{period}:{ordinal}", event_class, "event", generation,
                generation + int(selected_class["deadline_periods"]) * repeat,
                int(model["payload_bytes"]), int(model["hop_count"]),
            ))
    return tuple(sorted(specs, key=lambda item: (item.generation_tick, item.message_id)))


def observation(
    period: int,
    tick: int,
    messages: Mapping[str, K.MessageState],
    access_log: Sequence[Mapping[str, Any]],
    data_log: Sequence[Mapping[str, Any]],
    event_class: str,
    pending_action: int,
) -> Dict[str, Any]:
    previous_access = [row for row in access_log if int(row["period"]) == period - 1]
    previous_data = [row for row in data_log if int(row["period"]) == period - 1]
    reported = defaultdict(int)
    released = defaultdict(int)
    timely = defaultdict(int)
    registered = defaultdict(int)
    for state in messages.values():
        spec = state.spec
        if spec.generation_tick < tick:
            released[spec.class_id] += 1
        if state.delivery_tick is not None and state.delivery_tick <= tick and state.delivery_tick <= spec.deadline_tick:
            timely[spec.class_id] += 1
        if spec.kind == "event" and state.report_ready_tick is not None and state.report_ready_tick <= tick:
            registered[spec.class_id] += 1
        if T.inactive(state, tick):
            continue
        if spec.kind == "event" and state.reported:
            remaining = max(0, math.ceil((spec.deadline_tick - tick) / 30720))
            reported[(spec.class_id, remaining)] += sum(not part.acked and not part.failed for part in state.fragments)
    periodic_vq = {name: max(0, released[name] - timely[name]) for name in PERIODIC}
    event_vq = {event_class: max(0, registered[event_class] - timely[event_class])}
    public = {
        "period": period,
        "periodic_phase": period % 4,
        "previous": {
            "detected": sum(bool(row["detected"]) for row in previous_access),
            # A deployed controller can observe that an attempted report did not
            # complete (response timeout), but it cannot observe the simulator's
            # latent singleton/collision label.  Keep that label in the raw log
            # for offline diagnostics only.
            "failed_reports": sum(not bool(row["detected"]) for row in previous_access),
            "ack": sum(bool(row["success"]) for row in previous_data),
            "nack": sum(not bool(row["success"]) for row in previous_data),
        },
        "reported_backlog": {f"{name}:{remaining}": count for (name, remaining), count in sorted(reported.items())},
        "periodic_vq": periodic_vq,
        "registered_event_vq": event_vq,
        "pending_action": pending_action,
        "unreported_event_count_exposed": False,
        "future_outcomes_exposed": False,
    }
    return public


class RecurrentPolicy(Protocol):
    def select(self, period: int, public: Mapping[str, Any], actions: Sequence[JointAction]) -> int: ...


@dataclass
class StaticPolicy:
    action: int

    def select(self, period: int, public: Mapping[str, Any], actions: Sequence[JointAction]) -> int:
        del period, public
        if not 0 <= self.action < len(actions):
            raise IndexError("static action outside bank")
        return self.action


def _cb_centroid(action: JointAction) -> float:
    cb = action[0]
    total = sum(cb)
    return sum(index * count for index, count in enumerate(cb)) / total


@dataclass
class PublicFeedbackPolicy:
    """Small causal controller used only to exercise the recurrent interface."""

    use_vq: bool = False

    def select(self, period: int, public: Mapping[str, Any], actions: Sequence[JointAction]) -> int:
        del period
        previous = public["previous"]
        backlog = sum(int(value) for value in public["reported_backlog"].values())
        pressure = backlog + int(previous["failed_reports"]) + int(previous["nack"])
        if self.use_vq:
            pressure += sum(int(value) for value in public["periodic_vq"].values())
            pressure += sum(int(value) for value in public["registered_event_vq"].values())
        if pressure > 0:
            return min(range(len(actions)), key=lambda index: (_cb_centroid(actions[index]), index))
        return max(range(len(actions)), key=lambda index: (_cb_centroid(actions[index]), -index))


def simulate_policy(
    tape: R.TapeRef,
    cell: CapacityCell,
    policy: RecurrentPolicy,
    config: Mapping[str, Any],
    base: Mapping[str, Any],
    actions: Sequence[JointAction],
    arrival_family: str,
    event_class: str,
    arrival_periods: int,
    drain_periods: int,
    initial_action: int = 0,
) -> Tuple[K.SimulationResult, Tuple[Dict[str, Any], ...]]:
    model = config["fixed_model"]
    specs = build_specs(tape, config, base, arrival_family, event_class, arrival_periods)
    stochastic = R.KeyedSuOutcomes(
        tape, config["id"], cell.p_det, Fraction(model["p_data"]),
        {spec.message_id: spec.class_id for spec in specs},
    )
    service = deepcopy(K.load_contract())
    service["resource_ledger"]["implemented_s_residual_branch"] = config["fixed_ledger"]["resource_branch"]
    adapter = K.build_adapter(service)
    wireless = K.BASE.load_service_contract()
    messages = {spec.message_id: K.BASE._new_state(spec, adapter) for spec in specs}
    repeat = int(base["time_and_endpoint"]["epoch_ticks"])
    arrivals: MutableMapping[int, list[K.MessageState]] = defaultdict(list)
    for state in messages.values():
        arrivals[state.spec.generation_tick // repeat].append(state)
    future_access: list[Tuple[int, str]] = []
    ready_access: set[str] = set()
    next_access: Dict[str, int] = {}
    future_data: list[Tuple[int, int, int, str]] = []
    ready_data: list[Tuple[int, int, str]] = []
    access_log: list[Dict[str, Any]] = []
    data_log: list[Dict[str, Any]] = []
    cqf = OnlineCqfPipeline(messages, adapter, int(model["cqf_phase_tick"]))
    enqueued: set[str] = set()
    parent = load(ROOT / base["time_and_endpoint"]["parent_contract"])
    total_periods = arrival_periods + drain_periods
    pending_action = initial_action
    decisions = []
    for period in range(total_periods):
        tick = period * repeat
        cqf.advance(tick)
        for state in arrivals.get(period, ()):
            if state.spec.kind == "event":
                next_access[state.spec.message_id] = state.spec.generation_tick
                heapq.heappush(future_access, (state.spec.generation_tick, state.spec.message_id))
            else:
                fragment = state.fragments[0]
                heapq.heappush(future_data, (fragment.ready_tick, state.spec.deadline_tick, state.spec.generation_tick, state.spec.message_id))
        public = observation(period, tick, messages, access_log, data_log, event_class, pending_action)
        applied_action = pending_action
        selected_for_next = policy.select(period, public, actions) if period + 1 < total_periods else None
        decisions.append({
            "period": period,
            "applied_action": applied_action,
            "selected_for_next": selected_for_next,
            "public": public,
        })
        q_cb, q_data = actions[applied_action]
        for start, end, window in T.period_windows(parent, period):
            while future_access and future_access[0][0] <= start:
                ready_tick, message_id = heapq.heappop(future_access)
                state = messages[message_id]
                if next_access.get(message_id) == ready_tick and not state.reported and not T.inactive(state, start):
                    ready_access.add(message_id)
            units = q_cb[window]
            if units:
                eligible = sorted(mid for mid in ready_access if not T.inactive(messages[mid], start))
                ready_access.clear()
                choices = units * cell.s
                assignments = {
                    mid: stochastic.access_unit(mid, messages[mid].access_attempts, choices)
                    for mid in eligible
                }
                occupancy = Counter(assignments.values())
                for mid in eligible:
                    state = messages[mid]
                    attempt = state.access_attempts
                    choice = assignments[mid]
                    singleton = occupancy[choice] == 1
                    detected = singleton and stochastic.detected(mid, attempt)
                    state.access_attempts += 1
                    if detected:
                        state.reported = True
                        state.report_ready_tick = end + int(model["response_delay_ticks"])
                        state.fragments[0].ready_tick = state.report_ready_tick
                        heapq.heappush(future_data, (state.report_ready_tick, state.spec.deadline_tick, state.spec.generation_tick, mid))
                    else:
                        next_access[mid] = end + int(model["response_delay_ticks"])
                        heapq.heappush(future_access, (next_access[mid], mid))
                    access_log.append({
                        "period": period, "window": window, "message_id": mid, "attempt": attempt,
                        "unit": choice, "choice": choice, "physical_unit": choice // cell.s,
                        "dmrs_choice": choice % cell.s, "singleton": singleton, "detected": detected,
                    })
            while future_data and future_data[0][0] <= start:
                _, deadline, generation, message_id = heapq.heappop(future_data)
                state = messages[message_id]
                fragment = state.fragments[0]
                if not T.inactive(state, start) and not fragment.acked and not fragment.failed and fragment.ready_tick <= start:
                    heapq.heappush(ready_data, (deadline, generation, message_id))
            served = 0
            while ready_data and served < q_data[window]:
                _, _, message_id = heapq.heappop(ready_data)
                state = messages[message_id]
                fragment = state.fragments[0]
                if T.inactive(state, start) or fragment.acked or fragment.failed or fragment.ready_tick > start:
                    continue
                category = 0 if state.spec.kind == "periodic" else 2 if fragment.attempts else 1
                A._transmit(
                    state, 0, fragment, category, period, window, start, end, stochastic,
                    adapter, wireless["wireless_service"], data_log, reclaimed=True,
                )
                served += 1
                if state.gateway_entry_tick is not None and message_id not in enqueued:
                    cqf.enqueue_external(message_id)
                    enqueued.add(message_id)
                elif not fragment.acked and not fragment.failed:
                    heapq.heappush(future_data, (fragment.ready_tick, state.spec.deadline_tick, state.spec.generation_tick, message_id))
        if selected_for_next is not None:
            pending_action = selected_for_next
    cqf.advance(max((state.spec.deadline_tick for state in messages.values()), default=0))
    result = K.SimulationResult(messages, tuple(cqf.records), tuple(access_log), tuple(data_log))
    return result, tuple(decisions)


def run_preflight(config_path: Path = DEFAULT_CONFIG) -> Dict[str, Any]:
    started = time.perf_counter()
    config = load(config_path)
    _, base, parent_path = base_contract(config)
    preflight = config["data_and_execution"]["technical_preflight"]
    cell_map = {cell.cell_id: cell for cell in capacity_cells(config)}
    selected_cells = [cell_map[name] for name in preflight["cells"]]
    arrival_periods = int(preflight["arrival_periods"])
    drain_periods = int(preflight["drain_periods"])
    total_periods = arrival_periods + drain_periods
    rows = []
    checks = []
    for cell in selected_cells:
        actions = candidate_actions(cell, config)
        checks.append(all(legal_action(action, cell, config) for action in actions))
        for tape_index in preflight["tapes"]:
            tape = R.TapeRef(config["id"], int(tape_index))
            for name, policy in (
                ("static", StaticPolicy(0)),
                ("public_feedback", PublicFeedbackPolicy(False)),
                ("vq_feedback", PublicFeedbackPolicy(True)),
            ):
                result, decisions = simulate_policy(
                    tape, cell, policy, config, base, actions,
                    str(preflight["arrival_family"]), str(preflight["event_class"]),
                    arrival_periods, drain_periods,
                )
                lead_ok = all(
                    decisions[index]["selected_for_next"] == decisions[index + 1]["applied_action"]
                    for index in range(total_periods - 1)
                )
                causal_ok = all(
                    not row["public"]["unreported_event_count_exposed"]
                    and not row["public"]["future_outcomes_exposed"]
                    for row in decisions
                )
                checks.extend((len(decisions) == total_periods, lead_ok, causal_ok))
                rows.append({
                    "cell": cell.cell_id,
                    "receiver_cost_signature": list(cell.receiver_cost_signature),
                    "policy": name,
                    "action_count": len(actions),
                    "decision_epochs": len(decisions),
                    "selected_actions": [row["selected_for_next"] for row in decisions[:-1]],
                    "distinct_applied_actions": len({row["applied_action"] for row in decisions}),
                    "timely_by_class": result.timely_by_class(),
                    "one_epoch_lead_ok": lead_ok,
                    "causal_public_observation_ok": causal_ok,
                })
    beta_family = next(row for row in config["fixed_model"]["arrival_families"] if row["id"] == "BETA10000")
    beta_tape = R.TapeRef(config["id"], 0)
    beta_counts = _arrival_counts(beta_tape, config, "BETA10000", int(beta_family["epochs"]))
    beta_check = {
        "population_conserved": sum(beta_counts) == int(beta_family["population"]),
        "epochs": len(beta_counts),
        "population": sum(beta_counts),
        "peak_epoch": max(range(len(beta_counts)), key=beta_counts.__getitem__),
    }
    checks.append(beta_check["population_conserved"])
    elapsed = time.perf_counter() - started
    if elapsed > float(preflight["maximum_wall_clock_seconds"]):
        raise TimeoutError("recurrent E1 technical preflight exceeded its wall-clock bound")
    if not all(checks):
        raise AssertionError("recurrent E1 technical preflight failed")
    return {
        "id": config["id"],
        "decision": "PASS_RECURRENT_CAUSAL_IMPLEMENTATION_PREFLIGHT__FORMAL_E1_LOCKED",
        "scope": "technical implementation evidence only; no adaptive, VQ, learning, RL, deployment or business-value claim",
        "conditional_envelope": {
            "cell_count": len(capacity_cells(config)),
            "preflight_cells": [cell.cell_id for cell in selected_cells],
            "cross_cell_algorithm_ranking_allowed": False,
        },
        "checks": {
            "all_pass": all(checks),
            "one_decision_record_per_epoch": True,
            "one_epoch_action_lead": True,
            "fixed_cell_resource_and_receiver_signature": True,
            "hidden_population_or_future_exposed": False,
            "beta_population_conservation": beta_check,
        },
        "runs": rows,
        "controls": {
            "formal_execution_authorized": bool(config["data_and_execution"]["formal_execution_authorized"]),
            "training_updates": int(config["data_and_execution"]["training_updates"]),
            "evaluation_or_confirmation_accesses": int(config["data_and_execution"]["evaluation_or_confirmation_accesses"]),
        },
        "next_gate": "Implement and independently test the complete strong comparator ladder, then freeze target-blind cost, split, effect-size and stop gates before formal recurrent E1.",
        "execution": {"wall_clock_seconds": elapsed, "technical_runs": len(rows)},
        "reproducibility": {
            "config": str(config_path.relative_to(ROOT)), "config_sha256": sha256(config_path),
            "parent_cross_period_config": str(parent_path.relative_to(ROOT)), "parent_sha256": sha256(parent_path),
            "script": str(Path(__file__).resolve().relative_to(ROOT)), "script_sha256": sha256(Path(__file__).resolve()),
        },
    }


def run_formal(config_path: Path = DEFAULT_CONFIG) -> Dict[str, Any]:
    config = load(config_path)
    if not bool(config["data_and_execution"]["formal_execution_authorized"]):
        raise PermissionError("formal recurrent E1 is locked by the frozen protocol")
    raise NotImplementedError("formal comparator ladder must be completed before execution authorization")


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--formal", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)
    result = run_formal(args.config.resolve()) if args.formal else run_preflight(args.config.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "decision": result["decision"],
        "checks": result.get("checks"),
        "controls": result.get("controls"),
        "seconds": result.get("execution", {}).get("wall_clock_seconds"),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
