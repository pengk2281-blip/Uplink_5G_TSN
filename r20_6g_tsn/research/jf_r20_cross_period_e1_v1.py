"""Bounded no-training cross-period E1 for fixed-ledger joint CB/data timing."""
from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import math
import time
from collections import Counter, defaultdict
from copy import deepcopy
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, MutableMapping, Sequence, Tuple

from r20_6g_tsn.research import jf_r20_joint_template_structural_witness_v1 as V1
from r20_6g_tsn.research import jf_r20_rl_successor_e1a0_transition_endpoint_preflight_v1 as T
from r20_6g_tsn.research import jf_r20_vq_stagea_mc_kernel_preflight_v1_5 as MC
from r20_6g_tsn.research import jf_r20_vq_su_aggregate_resource_action_v1 as A
from r20_6g_tsn.research import jf_r20_vq_su_keyed_replay_preflight_v1 as R
from r20_6g_tsn.research import jf_r20_vq_su_message_kernel_v1 as K
from r20_6g_tsn.research.jf_r20_vq_stagea_causal_runtime_v1_5_1 import OnlineCqfPipeline


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "r20_6g_tsn/configs/jf_r20_cross_period_e1_v1.json"
DEFAULT_OUTPUT = ROOT / "r20_6g_tsn/artifacts/jf_r20_cross_period_e1_v1/results.json"
JointAction = V1.JointAction
PERIODIC = ("A0", "A1", "B0", "B1")
EVENTS = ("E2", "E5")


def load(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def base_contract(config: Mapping[str, Any]) -> Tuple[Dict[str, Any], Path]:
    path = ROOT / config["parents"][1]
    return load(path), path


def greedy_data(cb: Sequence[int], total: int, early: bool, ledger: Mapping[str, Any]) -> Tuple[int, ...]:
    caps = tuple(
        (int(ledger["window_prb_symbol_budget"]) - int(ledger["cb_prb_symbols_per_unit"]) * q)
        // int(ledger["data_prb_symbols_per_opportunity"])
        for q in cb
    )
    if any(value < 0 for value in caps) or sum(caps) < total:
        raise ValueError("CB geometry cannot host the fixed data total")
    result = [0] * len(cb)
    remaining = total
    order = range(len(cb)) if early else range(len(cb) - 1, -1, -1)
    for index in order:
        result[index] = min(caps[index], remaining)
        remaining -= result[index]
    if remaining:
        raise AssertionError("greedy data placement did not exhaust total")
    return tuple(result)


def candidate_actions(config: Mapping[str, Any], base: Mapping[str, Any]) -> Tuple[JointAction, ...]:
    geometries = (
        (4, 0, 0, 0, 0, 0, 0, 0),
        (0, 0, 0, 0, 0, 0, 0, 4),
        (1, 1, 1, 1, 0, 0, 0, 0),
        (0, 0, 0, 0, 1, 1, 1, 1),
        (1, 0, 1, 0, 1, 0, 1, 0),
        (0, 1, 0, 1, 0, 1, 0, 1),
    )
    total = int(config["fixed_ledger"]["data_opportunities_per_period"])
    rows = {
        (tuple(cb), greedy_data(cb, total, early, config["fixed_ledger"]))
        for cb in geometries
        for early in (True, False)
    }
    actions = tuple(sorted(rows))
    if len(actions) > int(config["execution_bounds"]["candidate_actions_max"]):
        raise AssertionError("candidate bank exceeds frozen bound")
    if not all(V1.legal(action, base) for action in actions):
        raise AssertionError("candidate bank violates the inherited fixed ledger")
    return actions


def common_action(config: Mapping[str, Any], base: Mapping[str, Any]) -> JointAction:
    cb = tuple(config["common_prehistory"]["common_action_cb"])
    action = (cb, greedy_data(cb, int(config["fixed_ledger"]["data_opportunities_per_period"]), True, config["fixed_ledger"]))
    if not V1.legal(action, base):
        raise AssertionError("common action violates the fixed ledger")
    return action


def tape_range(pair: Sequence[int]) -> range:
    if len(pair) != 2 or int(pair[1]) < int(pair[0]):
        raise ValueError("split range must be inclusive [lo,hi]")
    return range(int(pair[0]), int(pair[1]) + 1)


def build_specs(tape: R.TapeRef, config: Mapping[str, Any], base: Mapping[str, Any]) -> Tuple[K.MessageSpec, ...]:
    model = config["fixed_model"]
    repeat = int(base["time_and_endpoint"]["epoch_ticks"])
    specs = []
    for flow in model["periodic_flows"]:
        for release in range(int(flow["phase"]), int(model["arrival_periods"]), int(flow["period"])):
            generation = release * repeat
            specs.append(K.MessageSpec(
                f"p:{flow['id']}:{release}", str(flow["id"]), "periodic", generation,
                generation + int(flow["deadline_periods"]) * repeat,
                int(model["payload_bytes"]), int(model["hop_count"])))
    classes = tuple(model["event_classes"])
    namespace = config["development_split"]["namespace"]
    for period in range(int(model["arrival_periods"])):
        count = MC.poisson_from_uniform(
            10.0, R.keyed_uniform(tape, namespace, "arrival", period, "arrival_process"))
        generation = period * repeat
        for ordinal in range(count):
            u = R.keyed_uniform(tape, namespace, "event_class", period, ordinal)
            event_class = classes[min(int(u * len(classes)), len(classes) - 1)]
            deadline = int(event_class["deadline_periods"])
            specs.append(K.MessageSpec(
                f"e:{period}:{ordinal}", str(event_class["id"]), "event", generation,
                generation + deadline * repeat, int(model["payload_bytes"]), int(model["hop_count"])))
    return tuple(sorted(specs, key=lambda item: (item.generation_tick, item.message_id)))


def outcomes(tape: R.TapeRef, config: Mapping[str, Any], specs: Sequence[K.MessageSpec]) -> R.KeyedSuOutcomes:
    return R.KeyedSuOutcomes(
        tape, config["development_split"]["namespace"], Fraction(config["fixed_model"]["p_det"]),
        Fraction(config["fixed_model"]["p_data"]), {spec.message_id: spec.class_id for spec in specs})


def _bin(value: float) -> int:
    if value <= 0:
        return 0
    if value <= 2:
        return 1
    if value <= 5:
        return 2
    return 3


def observation(
    period: int,
    tick: int,
    messages: Mapping[str, K.MessageState],
    access_log: Sequence[Mapping[str, Any]],
    data_log: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    previous_access = [row for row in access_log if int(row["period"]) == period - 1]
    previous_data = [row for row in data_log if int(row["period"]) == period - 1]
    occupied = {int(row["unit"]) for row in previous_access}
    singleton = {int(row["unit"]) for row in previous_access if row["singleton"]}
    reported = defaultdict(int)
    delivered = defaultdict(int)
    timely = defaultdict(int)
    registered = defaultdict(int)
    releases = defaultdict(int)
    hidden = defaultdict(int)
    history = []
    ewma = {"detected": 0.0, "collision": 0.0, "ack": 0.0, "nack": 0.0}
    for p in range(period):
        ar = [row for row in access_log if int(row["period"]) == p]
        dr = [row for row in data_log if int(row["period"]) == p]
        occ = {int(row["unit"]) for row in ar}
        sing = {int(row["unit"]) for row in ar if row["singleton"]}
        row = {
            "detected": sum(bool(x["detected"]) for x in ar),
            "collision": len(occ - sing),
            "ack": sum(bool(x["success"]) for x in dr),
            "nack": sum(not bool(x["success"]) for x in dr),
        }
        history.append(row)
        for key in ewma:
            ewma[key] = 0.5 * row[key] + 0.5 * ewma[key]
    for state in messages.values():
        spec = state.spec
        if spec.generation_tick < tick:
            releases[spec.class_id] += 1
        if state.delivery_tick is not None and state.delivery_tick <= tick:
            delivered[spec.class_id] += 1
            if state.delivery_tick <= spec.deadline_tick:
                timely[spec.class_id] += 1
        if spec.kind == "event" and state.report_ready_tick is not None and state.report_ready_tick <= tick:
            registered[spec.class_id] += 1
        if T.inactive(state, tick):
            continue
        remaining = max(0, math.ceil((spec.deadline_tick - tick) / 30720))
        if spec.kind == "event" and not state.reported and spec.generation_tick <= tick:
            hidden[(spec.class_id, remaining)] += 1
        elif spec.kind == "event" and state.reported:
            reported[(spec.class_id, remaining)] += sum(not f.acked and not f.failed for f in state.fragments)
    periodic_debt = {name: max(0, releases[name] - timely[name]) for name in PERIODIC}
    event_debt = {name: max(0, registered[name] - timely[name]) for name in EVENTS}
    public = {
        "periodic_phase": period % 4,
        "previous": {
            "detected": sum(bool(row["detected"]) for row in previous_access),
            "collision_units": len(occupied - singleton),
            "ack": sum(bool(row["success"]) for row in previous_data),
            "nack": sum(not bool(row["success"]) for row in previous_data),
        },
        "history": history,
        "ewma": ewma,
        "reported_backlog": {f"{name}:{remaining}": count for (name, remaining), count in sorted(reported.items())},
        "periodic_vq": periodic_debt,
        "registered_event_vq": event_debt,
        "unreported_event_count_exposed": False,
        "future_outcomes_exposed": False,
    }
    coarse = (
        period % 4,
        *(_bin(ewma[name]) for name in ("detected", "collision", "ack", "nack")),
        _bin(sum(reported.values())),
    )
    vq = coarse + tuple(_bin(periodic_debt[name]) for name in PERIODIC) + tuple(_bin(event_debt[name]) for name in EVENTS)
    exact = json.dumps(public, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return {
        "public": public,
        "coarse_key": coarse,
        "vq_key": vq,
        "exact_key": exact,
        "hidden_oracle": {f"{name}:{remaining}": count for (name, remaining), count in sorted(hidden.items())},
    }


def simulate(tape: R.TapeRef, candidate: JointAction, config: Mapping[str, Any], base: Mapping[str, Any]) -> Tuple[K.SimulationResult, Dict[str, Any]]:
    model = config["fixed_model"]
    specs = build_specs(tape, config, base)
    stochastic = outcomes(tape, config, specs)
    service = deepcopy(K.load_contract())
    service["resource_ledger"]["implemented_s_residual_branch"] = config["fixed_ledger"]["resource_branch"]
    adapter = K.build_adapter(service)
    wireless = K.BASE.load_service_contract()
    messages = {spec.message_id: K.BASE._new_state(spec, adapter) for spec in specs}
    arrivals: MutableMapping[int, list[K.MessageState]] = defaultdict(list)
    repeat = int(base["time_and_endpoint"]["epoch_ticks"])
    for state in messages.values():
        arrivals[state.spec.generation_tick // repeat].append(state)
    future_access: list[Tuple[int, str]] = []
    ready_access: set[str] = set()
    next_access: Dict[str, int] = {}
    future_data: list[Tuple[int, int, int, str]] = []
    ready_data: list[Tuple[int, int, str]] = []
    access_log: list[Dict[str, Any]] = []
    data_log: list[Dict[str, Any]] = []
    live: Dict[str, K.MessageState] = {}
    cqf = OnlineCqfPipeline(messages, adapter, int(model["cqf_phase_tick"]))
    enqueued: set[str] = set()
    common = common_action(config, base)
    total_periods = int(model["arrival_periods"]) + int(model["drain_periods"])
    effective = int(model["candidate_effective_period"])
    decision = int(model["decision_period"])
    decision_observation = None
    for period in range(total_periods):
        tick = period * repeat
        cqf.advance(tick)
        for state in arrivals.get(period, ()):
            live[state.spec.message_id] = state
            if state.spec.kind == "event":
                next_access[state.spec.message_id] = state.spec.generation_tick
                heapq.heappush(future_access, (state.spec.generation_tick, state.spec.message_id))
            else:
                fragment = state.fragments[0]
                heapq.heappush(future_data, (fragment.ready_tick, state.spec.deadline_tick, state.spec.generation_tick, state.spec.message_id))
        if period == decision:
            decision_observation = observation(period, tick, messages, access_log, data_log)
        action = candidate if period == effective else common
        q_cb, q_data = action
        for start, end, window in T.period_windows(load(ROOT / base["time_and_endpoint"]["parent_contract"]), period):
            while future_access and future_access[0][0] <= start:
                ready_tick, message_id = heapq.heappop(future_access)
                state = messages[message_id]
                if next_access.get(message_id) == ready_tick and not state.reported and not T.inactive(state, start):
                    ready_access.add(message_id)
            units = q_cb[window]
            if units:
                eligible = sorted(mid for mid in ready_access if not T.inactive(messages[mid], start))
                ready_access.clear()
                assignments = {mid: stochastic.access_unit(mid, messages[mid].access_attempts, units) for mid in eligible}
                occupancy = Counter(assignments.values())
                for mid in eligible:
                    state = messages[mid]
                    attempt = state.access_attempts
                    singleton = occupancy[assignments[mid]] == 1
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
                    access_log.append({"period": period, "window": window, "message_id": mid, "attempt": attempt,
                                       "unit": assignments[mid], "singleton": singleton, "detected": detected})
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
                A._transmit(state, 0, fragment, category, period, window, start, end, stochastic,
                            adapter, wireless["wireless_service"], data_log, reclaimed=True)
                served += 1
                if state.gateway_entry_tick is not None and message_id not in enqueued:
                    cqf.enqueue_external(message_id)
                    enqueued.add(message_id)
                elif not fragment.acked and not fragment.failed:
                    heapq.heappush(future_data, (fragment.ready_tick, state.spec.deadline_tick, state.spec.generation_tick, message_id))
    if decision_observation is None:
        raise AssertionError("decision observation was not generated")
    cqf.advance(max((state.spec.deadline_tick for state in messages.values()), default=0))
    result = K.SimulationResult(messages, tuple(cqf.records), tuple(access_log), tuple(data_log))
    return result, decision_observation


def outcome_row(result: K.SimulationResult) -> Dict[str, Tuple[int, int]]:
    raw = result.timely_by_class()
    return {name: tuple(raw.get(name, (0, 0))) for name in PERIODIC + EVENTS}


def aggregate(rows: Sequence[Mapping[str, Tuple[int, int]]], indices: Sequence[int]) -> Dict[str, Tuple[int, int]]:
    return {
        name: (sum(rows[index][name][0] for index in indices), sum(rows[index][name][1] for index in indices))
        for name in PERIODIC + EVENTS
    }


def rates(totals: Mapping[str, Tuple[int, int]]) -> Dict[str, float]:
    result = {name: (pair[0] / pair[1] if pair[1] else 0.0) for name, pair in totals.items()}
    event_timely = sum(totals[name][0] for name in EVENTS)
    event_total = sum(totals[name][1] for name in EVENTS)
    result["event"] = event_timely / event_total if event_total else 0.0
    return result


def score(rows_by_action: Sequence[Sequence[Mapping[str, Tuple[int, int]]]], tape_indices: Sequence[int], action: int) -> Tuple[float, float, int, int]:
    totals = aggregate(rows_by_action[action], tape_indices)
    r = rates(totals)
    return (min(r[name] for name in PERIODIC), r["event"], sum(totals[name][0] for name in PERIODIC), -action)


def best_action(rows_by_action: Sequence[Sequence[Mapping[str, Tuple[int, int]]]], tape_indices: Sequence[int]) -> int:
    return max(range(len(rows_by_action)), key=lambda action: score(rows_by_action, tape_indices, action))


def group_policy(keys: Sequence[Any], rows_by_action: Sequence[Sequence[Mapping[str, Tuple[int, int]]]], fallback: int) -> Dict[Any, int]:
    groups: MutableMapping[Any, list[int]] = defaultdict(list)
    for index, key in enumerate(keys):
        groups[key].append(index)
    return {key: best_action(rows_by_action, indices) if indices else fallback for key, indices in groups.items()}


def vq_policy(keys: Sequence[Any], observations: Sequence[Mapping[str, Any]], rows_by_action: Sequence[Sequence[Mapping[str, Tuple[int, int]]]], fallback: int) -> Dict[Any, int]:
    groups: MutableMapping[Any, list[int]] = defaultdict(list)
    for index, key in enumerate(keys):
        groups[key].append(index)
    result = {}
    for key, indices in groups.items():
        def weighted(action: int) -> Tuple[float, float, int]:
            value = 0.0
            plain = 0
            for index in indices:
                row = rows_by_action[action][index]
                public = observations[index]["public"]
                event_debt = public["registered_event_vq"]
                periodic_debt = public["periodic_vq"]
                plain += sum(row[name][0] for name in EVENTS)
                value += sum(row[name][0] * (1.0 + event_debt[name]) for name in EVENTS)
                value += sum(row[name][0] * periodic_debt[name] for name in PERIODIC)
            return value, float(plain), -action
        result[key] = max(range(len(rows_by_action)), key=weighted)
    return result


def chosen_metrics(rows_by_action: Sequence[Sequence[Mapping[str, Tuple[int, int]]]], choices: Sequence[int]) -> Dict[str, Any]:
    selected = [rows_by_action[action][index] for index, action in enumerate(choices)]
    totals = {name: (sum(row[name][0] for row in selected), sum(row[name][1] for row in selected)) for name in PERIODIC + EVENTS}
    return {"timely_by_class": totals, "rates_by_class": rates(totals), "distinct_actions": len(set(choices)), "action_counts": dict(sorted(Counter(choices).items()))}


def comparison(candidate: Mapping[str, Any], reference: Mapping[str, Any], config: Mapping[str, Any]) -> Dict[str, Any]:
    cr = candidate["rates_by_class"]; rr = reference["rates_by_class"]; gates = config["gates"]
    margins = {name: cr[name] - rr[name] for name in PERIODIC}
    protected = all(value >= -float(gates["periodic_relative_no_harm"]) - 1e-15 for value in margins.values())
    gain = cr["event"] - rr["event"]
    miss = 1.0 - rr["event"]
    relative = gain / miss if miss > 0 else 0.0
    passed = protected and gain >= float(gates["absolute_event_rate_gain"]) and relative >= float(gates["relative_event_miss_reduction"])
    return {"periodic_rate_margins": margins, "periodic_protection_pass": protected,
            "absolute_event_rate_gain": gain, "relative_event_miss_reduction": relative, "material_gate_pass": passed}


def action_record(action: JointAction) -> Dict[str, Any]:
    return {"q_cb": list(action[0]), "q_data": list(action[1])}


def materialize(indices: Iterable[int], config: Mapping[str, Any], base: Mapping[str, Any], actions: Sequence[JointAction]):
    observations = []
    rows_by_action = [[] for _ in actions]
    for offset, tape_index in enumerate(indices):
        tape = R.TapeRef(config["development_split"]["namespace"], tape_index)
        common_observation = None
        for action_index, action in enumerate(actions):
            result, obs = simulate(tape, action, config, base)
            if common_observation is None:
                common_observation = obs
            elif obs != common_observation:
                raise AssertionError("candidate action changed the common prehistory observation")
            rows_by_action[action_index].append(outcome_row(result))
        observations.append(common_observation)
    return observations, rows_by_action


def run(config_path: Path = DEFAULT_CONFIG) -> Dict[str, Any]:
    started = time.perf_counter()
    config = load(config_path)
    base, base_path = base_contract(config)
    actions = candidate_actions(config, base)
    tune_ids = list(tape_range(config["development_split"]["tuning_tapes"]))
    probe_ids = list(tape_range(config["development_split"]["probe_tapes"]))
    if set(tune_ids) & set(probe_ids):
        raise AssertionError("tuning and probe tapes overlap")
    tune_obs, tune_rows = materialize(tune_ids, config, base, actions)
    probe_obs, probe_rows = materialize(probe_ids, config, base, actions)
    static = best_action(tune_rows, list(range(len(tune_ids))))
    public_map = group_policy([row["coarse_key"] for row in tune_obs], tune_rows, static)
    planner_map = group_policy([row["exact_key"] for row in tune_obs], tune_rows, static)
    vq_map = vq_policy([row["vq_key"] for row in tune_obs], tune_obs, tune_rows, static)
    static_choices = [static] * len(probe_ids)
    public_choices = [public_map.get(row["coarse_key"], static) for row in probe_obs]
    vq_choices = [vq_map.get(row["vq_key"], static) for row in probe_obs]
    planner_choices = [planner_map.get(row["exact_key"], public_map.get(row["coarse_key"], static)) for row in probe_obs]
    ceiling_map = group_policy([row["exact_key"] for row in probe_obs], probe_rows, static)
    ceiling_choices = [ceiling_map[row["exact_key"]] for row in probe_obs]
    oracle_choices = [best_action(probe_rows, [index]) for index in range(len(probe_ids))]
    methods = {
        "optimized_static": chosen_metrics(probe_rows, static_choices),
        "public_ewma_lookup": chosen_metrics(probe_rows, public_choices),
        "vq_maxweight_lookup": chosen_metrics(probe_rows, vq_choices),
        "short_belief_planner": chosen_metrics(probe_rows, planner_choices),
        "public_information_ceiling": chosen_metrics(probe_rows, ceiling_choices),
        "full_state_oracle": chosen_metrics(probe_rows, oracle_choices),
    }
    versus_static = {name: comparison(value, methods["optimized_static"], config) for name, value in methods.items() if name != "optimized_static"}
    vq_increment = comparison(methods["vq_maxweight_lookup"], methods["public_ewma_lookup"], config)
    deployable = ("public_ewma_lookup", "vq_maxweight_lookup", "short_belief_planner")
    passing = [name for name in deployable if versus_static[name]["material_gate_pass"]]
    if not versus_static["public_information_ceiling"]["material_gate_pass"]:
        decision = "STOP_NO_MATERIAL_PUBLIC_HISTORY_VALUE_IN_BOUNDED_E1"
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
        raise TimeoutError("cross-period E1 exceeded the frozen wall-clock bound")
    debt_reachable = {
        "periodic": any(any(value > 0 for value in row["public"]["periodic_vq"].values()) for row in probe_obs),
        "registered_event": any(any(value > 0 for value in row["public"]["registered_event_vq"].values()) for row in probe_obs),
    }
    return {
        "id": config["id"], "decision": decision,
        "scope": "single conditional bounded E1; no Rel-20 deployment calibration, learning, RL, evaluation, or confirmation claim",
        "action_bank": {"count": len(actions), "actions": [action_record(action) for action in actions],
                        "fixed_cb_totals": sorted({sum(action[0]) for action in actions}),
                        "fixed_data_totals": sorted({sum(action[1]) for action in actions})},
        "split": {"tuning_tapes": len(tune_ids), "probe_tapes": len(probe_ids), "disjoint": True},
        "public_state": {"common_prehistory_invariant": True, "debt_reachable": debt_reachable,
                         "unique_probe_coarse_keys": len({row["coarse_key"] for row in probe_obs}),
                         "unique_probe_exact_keys": len({row["exact_key"] for row in probe_obs}),
                         "hidden_population_exposed": False, "future_outcomes_exposed": False},
        "selected_static_action": static,
        "methods": methods,
        "comparisons_vs_static": versus_static,
        "vq_increment_vs_public": vq_increment,
        "interpretation": {
            "adaptive_value_established": bool(passing),
            "vq_increment_established": bool(vq_increment["material_gate_pass"]),
            "rl_value_established": False,
            "next_step": "Do not train. Follow the decision string and the frozen gate: stop if public information has no material value; otherwise review whether simple control or short planning already covers it."
        },
        "controls": {"training_updates": 0, "evaluation_or_confirmation_accesses": 0, "post_result_parameter_scan": False},
        "execution": {"wall_clock_seconds": elapsed, "simulations": len(actions) * (len(tune_ids) + len(probe_ids))},
        "reproducibility": {"config": str(config_path.relative_to(ROOT)), "config_sha256": sha256(config_path),
                            "base_contract": str(base_path.relative_to(ROOT)), "base_contract_sha256": sha256(base_path),
                            "script": str(Path(__file__).resolve().relative_to(ROOT)), "script_sha256": sha256(Path(__file__).resolve())},
    }


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(list(argv) if argv is not None else None)
    result = run(args.config.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"decision": result["decision"], "action_count": result["action_bank"]["count"],
                      "comparisons": result["comparisons_vs_static"], "vq_increment": result["vq_increment_vs_public"],
                      "seconds": result["execution"]["wall_clock_seconds"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
