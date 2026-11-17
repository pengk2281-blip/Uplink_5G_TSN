"""Formal no-training Stage 1 for finite-SRS channel-aware profile control."""

from __future__ import annotations

import argparse
import bisect
import hashlib
import heapq
import json
import math
import os
import sys
import time
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from r20_6g_tsn.research import jf_r20_recurrent_multi_cg_e1_formal_v1 as ENDPOINT
from r20_6g_tsn.research import jf_r20_recurrent_multi_cg_e1_v1 as ARRIVAL
from r20_6g_tsn.research import jf_r20_vq_stagea_mc_kernel_preflight_v1_5 as MC
from r20_6g_tsn.research import jf_r20_vq_stagea_service_contract_v1_2 as SOURCE
from r20_6g_tsn.research import jf_r20_vq_su_keyed_replay_preflight_v1 as KEYED
from r20_6g_tsn.research import jf_r20_vq_stagea_message_kernel_v1_5_1 as BASE
from r20_6g_tsn.research.jf_r20_channel_aware_channel_srs_kernel_v1 import KeyedChannelSrsKernel, keyed_uniform
from r20_6g_tsn.research.jf_r20_channel_aware_profile_comparator_cost_v1 import (
    OllaSelector,
    PublicCandidate,
    _future_periodic,
    _source_event_report_mean,
    _success_tuple,
    select_certainty_equivalent,
    select_short_belief_mpc,
)
from r20_6g_tsn.research.jf_r20_channel_aware_profile_e1_cost_preflight_v1 import action_vectors, pack_requests, Request
from r20_6g_tsn.research.jf_r20_channel_aware_profile_message_integration_v1 import (
    Candidate,
    _eligible_candidates,
    load_floor_curves,
    profile_adapter,
    profile_metadata,
)
from r20_6g_tsn.research.jf_r20_channel_aware_profile_separability_v1 import tb_success


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FORMAL = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_profile_formal_stage1_v1.json"
DEFAULT_AUTHORIZATION = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_profile_stage1_execution_authorization_v1.json"
DEFAULT_PROTOCOL = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_profile_e1_protocol_v1.json"
DEFAULT_AMENDMENT = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_profile_comparator_amendment_v1.json"
DEFAULT_SRS_POPULATION = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_srs_population_contract_v1.json"
DEFAULT_LINK = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_link_srs_ledger_v1.json"
DEFAULT_RECURRENT = ROOT / "r20_6g_tsn/configs/jf_r20_recurrent_multi_cg_e1_v1.json"
DEFAULT_SEPARABILITY = ROOT / "r20_6g_tsn/artifacts/jf_r20_channel_aware_profile_separability_v1/results.json"


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def atomic_write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(canonical_bytes(value))
    os.replace(temporary, path)


def validate_authorization(formal_path: Path, authorization_path: Path) -> dict[str, Any]:
    authorization = load(authorization_path)
    if not authorization.get("authorized") or authorization.get("scope") != "single_no_training_business_stage1":
        raise PermissionError("formal Stage 1 authorization is absent or has the wrong scope")
    if authorization.get("formal_protocol_sha256") != sha256(formal_path):
        raise PermissionError("formal protocol hash mismatch")
    for relative, expected in authorization.get("bound_files", {}).items():
        path = ROOT / relative
        if not path.is_file() or sha256(path) != expected:
            raise PermissionError(f"bound file hash mismatch: {relative}")
    return authorization


def build_specs_and_ues(
    tape: KEYED.TapeRef,
    recurrent: Mapping[str, Any],
    arrival_family: str,
    event_class: str,
    periods: int,
) -> tuple[tuple[BASE.MessageSpec, ...], dict[str, str]]:
    model = recurrent["fixed_model"]
    family = next(row for row in model["arrival_families"] if row["id"] == arrival_family)
    epoch_ticks = 30720
    selected_class = next(row for row in model["event_class_scenarios"] if row["id"] == event_class)
    specs: list[BASE.MessageSpec] = []
    ue_by_message: dict[str, str] = {}
    for flow in model["periodic_flows"]:
        flow_id = str(flow["id"])
        for release in range(int(flow["phase"]), periods, int(flow["period"])):
            message_id = f"p:{flow_id}:{release}"
            generation = release * epoch_ticks
            specs.append(BASE.MessageSpec(
                message_id, flow_id, "periodic", generation,
                generation + int(flow["deadline_periods"]) * epoch_ticks,
                int(model["payload_bytes"]), int(model["hop_count"]),
            ))
            ue_by_message[message_id] = f"periodic-flow-{flow_id}"
    if family["kind"] == "finite_beta":
        probabilities = SOURCE.beta_subframe_probabilities(int(family["alpha"]), int(family["beta"]), periods)
        cdf = []
        running = 0.0
        for value in probabilities:
            running += value
            cdf.append(running)
        cdf[-1] = 1.0
        for device in range(int(family["population"])):
            draw = KEYED.keyed_uniform(tape, recurrent["id"], arrival_family, "device_epoch", device)
            epoch = min(bisect.bisect_left(cdf, draw), periods - 1)
            message_id = f"e:{epoch}:d{device}"
            generation = epoch * epoch_ticks
            specs.append(BASE.MessageSpec(
                message_id, event_class, "event", generation,
                generation + int(selected_class["deadline_periods"]) * epoch_ticks,
                int(model["payload_bytes"]), int(model["hop_count"]),
            ))
            ue_by_message[message_id] = f"beta-device-{device}"
    elif family["kind"] == "poisson":
        mean = float(family["mean_per_epoch"])
        for epoch in range(periods):
            draw = KEYED.keyed_uniform(tape, recurrent["id"], arrival_family, "arrival", epoch)
            count = MC.poisson_from_uniform(mean, draw)
            generation = epoch * epoch_ticks
            for ordinal in range(count):
                message_id = f"e:{epoch}:{ordinal}"
                specs.append(BASE.MessageSpec(
                    message_id, event_class, "event", generation,
                    generation + int(selected_class["deadline_periods"]) * epoch_ticks,
                    int(model["payload_bytes"]), int(model["hop_count"]),
                ))
                ue_by_message[message_id] = f"poisson-{epoch}-{ordinal}"
    else:
        raise ValueError(f"unsupported arrival family: {family['kind']}")
    return tuple(sorted(specs, key=lambda item: (item.generation_tick, item.message_id))), ue_by_message


def fixed_population_prior(
    amendment: Mapping[str, Any],
    protocol: Mapping[str, Any],
    link: Mapping[str, Any],
    metadata: Mapping[str, Mapping[str, Any]],
    curves: Mapping[str, tuple],
) -> tuple[tuple[float, ...], tuple[tuple[str, float], ...]]:
    fixture = amendment["technical_cost_fixture"]
    kernel = KeyedChannelSrsKernel(protocol, link, str(fixture["namespace"]), int(fixture["tape_index"]))
    values = tuple(
        kernel.public_observation(f"population-event-ue-{index}", 0).estimated_sinr_db
        for index in range(int(fixture["population_average_event_ues"]))
    )
    probabilities = tuple(sorted(
        (
            profile_id,
            sum(tb_success(curves[profile_id], sinr, int(metadata[profile_id]["code_blocks"])) for sinr in values) / len(values),
        )
        for profile_id in metadata
    ))
    return values, probabilities


def prior_with_backoff(
    prior_sinr: Sequence[float],
    correction: float,
    metadata: Mapping[str, Mapping[str, Any]],
    curves: Mapping[str, tuple],
) -> tuple[tuple[str, float], ...]:
    return tuple(sorted(
        (
            profile_id,
            sum(tb_success(curves[profile_id], sinr - correction, int(metadata[profile_id]["code_blocks"])) for sinr in prior_sinr) / len(prior_sinr),
        )
        for profile_id in metadata
    ))


@dataclass
class MethodState:
    name: str
    static_action: int | None = None
    olla: OllaSelector | None = None
    gamma_shape: float = 10.0
    gamma_rate: float = 1.0


def _event_srs_key(state: BASE.MessageState, ue_id: str, last_srs: Mapping[str, int]) -> tuple[Any, ...]:
    return (
        state.spec.deadline_tick,
        1 if ue_id in last_srs else 0,
        int(last_srs.get(ue_id, -1)),
        ue_id,
    )


def _candidate_view(
    messages: Mapping[str, BASE.MessageState],
    ue_by_message: Mapping[str, str],
    next_epoch: int,
    observations: Mapping[str, Any],
    prior_probabilities: tuple[tuple[str, float], ...],
    metadata: Mapping[str, Mapping[str, Any]],
    curves: Mapping[str, tuple],
    correction_by_pool: Mapping[str, float] | None = None,
) -> tuple[PublicCandidate, ...]:
    first_start = next_epoch * 30720 + 17568
    rows = []
    for state in messages.values():
        if state.spec.kind == "periodic":
            if state.spec.generation_tick > first_start:
                continue
        elif not state.reported or state.report_ready_tick is None or state.report_ready_tick > first_start:
            continue
        if BASE._radio_parent_inactive(state, first_start):
            continue
        fragment = state.fragments[0]
        if fragment.acked or fragment.failed or fragment.ready_tick > first_start:
            continue
        pool = "periodic" if state.spec.kind == "periodic" else "reported_event"
        ue_id = ue_by_message[state.spec.message_id]
        correction = 0.0 if correction_by_pool is None else float(correction_by_pool[pool])
        if ue_id in observations:
            success = _success_tuple(observations[ue_id].estimated_sinr_db, metadata, curves, correction)
        elif pool == "reported_event" and correction == 0.0:
            success = prior_probabilities
        else:
            success = None
        rows.append((state, fragment, pool, ue_id, success, correction))
    rows.sort(key=lambda item: (item[0].spec.deadline_tick, item[0].spec.generation_tick, item[0].spec.message_id))
    return tuple(
        PublicCandidate(
            candidate_id=state.spec.message_id,
            pool=pool,
            generation_epoch=state.spec.generation_tick // 30720,
            deadline_tick=state.spec.deadline_tick,
            hop_count=state.spec.hop_count,
            attempt=fragment.attempts,
            success_by_profile=success if success is not None else prior_probabilities,
        )
        for state, fragment, pool, ue_id, success, correction in rows
    )


def simulate_replay(
    namespace: str,
    tape_index: int,
    method: MethodState,
    arrival_family: str,
    formal: Mapping[str, Any],
    protocol: Mapping[str, Any],
    amendment: Mapping[str, Any],
    srs_population: Mapping[str, Any],
    link: Mapping[str, Any],
    recurrent: Mapping[str, Any],
    metadata: Mapping[str, Mapping[str, Any]],
    curves: Mapping[str, tuple],
    prior_sinr: Sequence[float],
    prior_probabilities: tuple[tuple[str, float], ...],
) -> tuple[BASE.SimulationResult, dict[str, Any]]:
    tape = KEYED.TapeRef(namespace, tape_index)
    periods = int(formal["execution"]["arrival_periods"])
    drain = int(formal["execution"]["drain_periods"])
    specs, ue_by_message = build_specs_and_ues(tape, recurrent, arrival_family, formal["gates"]["event_class"], periods)
    adapter = profile_adapter()
    service = BASE.load_service_contract()
    messages = {spec.message_id: BASE._new_state(spec, adapter) for spec in specs}
    arrivals: dict[int, list[BASE.MessageState]] = {}
    for state in messages.values():
        arrivals.setdefault(state.spec.generation_tick // 30720, []).append(state)
    access_outcomes = KEYED.KeyedSuOutcomes(
        tape, recurrent["id"], Fraction(3, 4), Fraction(3, 4),
        {spec.message_id: spec.class_id for spec in specs},
    )
    kernel = KeyedChannelSrsKernel(protocol, link, namespace, tape_index)
    actions = action_vectors(protocol)
    applied_action = int(method.static_action if method.static_action is not None else 0)
    last_srs_epoch: dict[str, int] = {}
    observations: dict[str, Any] = {}
    access_log: list[dict[str, Any]] = []
    data_log: list[dict[str, Any]] = []
    live: dict[str, BASE.MessageState] = {}
    decision_log: list[dict[str, Any]] = []
    pair_ends = tuple(int(value) for value in protocol["resource_and_time_geometry"]["pair_end_ticks"])
    processing = adapter["time_adapter"]["retained_m0_processing_ticks"]
    beta_family = next(row for row in recurrent["fixed_model"]["arrival_families"] if row["id"] == "BETA10000")
    beta_profile = SOURCE.beta_subframe_probabilities(int(beta_family["alpha"]), int(beta_family["beta"]), int(beta_family["epochs"]))
    for epoch in range(periods + drain):
        epoch_start = epoch * 30720
        for state in arrivals.get(epoch, ()):
            live[state.spec.message_id] = state

        # One charged comb-4 occasion: four periodic entities plus at most eight
        # previously reported, still-live event UEs.
        for flow_id in ("A0", "A1", "B0", "B1"):
            ue_id = f"periodic-flow-{flow_id}"
            observations[ue_id] = kernel.public_observation(ue_id, epoch)
            last_srs_epoch[ue_id] = epoch
        event_states = []
        for state in live.values():
            if state.spec.kind != "event" or not state.reported or state.report_ready_tick is None:
                continue
            ue_id = ue_by_message[state.spec.message_id]
            if state.report_ready_tick >= epoch_start or BASE._radio_parent_inactive(state, epoch_start):
                continue
            event_states.append((state, ue_id))
        event_states.sort(key=lambda item: _event_srs_key(item[0], item[1], last_srs_epoch))
        for state, ue_id in event_states[: int(srs_population["event_allocation"]["maximum_event_ues_per_occasion"])]:
            observations[ue_id] = kernel.public_observation(ue_id, epoch)
            last_srs_epoch[ue_id] = epoch

        # Fixed Q40:G4:S10 access region.  Reports become public at 17569 and
        # therefore miss both this epoch's SRS and the first data-packing boundary.
        cb_start = epoch_start + 13168
        cb_end = epoch_start + 15360
        eligible_access = [
            state for state in live.values()
            if state.spec.kind == "event" and not state.reported
            and state.spec.generation_tick <= cb_start and not BASE._radio_parent_inactive(state, cb_start)
        ]
        assignments = {
            state.spec.message_id: access_outcomes.access_unit(state.spec.message_id, state.access_attempts, 40)
            for state in eligible_access
        }
        occupancy = Counter(assignments.values())
        new_reports = 0
        for state in sorted(eligible_access, key=lambda item: item.spec.message_id):
            mid = state.spec.message_id
            attempt = state.access_attempts
            choice = assignments[mid]
            singleton = occupancy[choice] == 1
            detected = singleton and access_outcomes.detected(mid, attempt)
            state.access_attempts += 1
            if detected:
                state.reported = True
                state.report_ready_tick = cb_end + int(recurrent["fixed_model"]["response_delay_ticks"])
                state.fragments[0].ready_tick = state.report_ready_tick
                new_reports += 1
            access_log.append({
                "epoch": epoch, "message_id": mid, "attempt": attempt,
                "choice": choice, "physical_unit": choice // 10,
                "dmrs_choice": choice % 10, "singleton": singleton, "detected": detected,
            })

        first_start = epoch_start + pair_ends[0] - 2192
        candidates = _eligible_candidates(live, ue_by_message, first_start)
        requests = tuple(Request(item.pool, item.state.spec.deadline_tick, ordinal) for ordinal, item in enumerate(candidates))
        placements = pack_requests(requests, actions[applied_action], protocol)
        by_ordinal = {index: item for index, item in enumerate(candidates)}
        for placement in placements:
            candidate = by_ordinal[int(placement["ordinal"])]
            state = candidate.state
            fragment = candidate.fragment
            attempt = fragment.attempts
            profile_id = str(placement["profile_id"])
            tx_end = epoch_start + pair_ends[int(placement["pair_end_exclusive"]) - 1]
            static = kernel.ue_static(candidate.ue_id)
            true_channel = kernel.true_channel(candidate.ue_id, epoch)
            sinr_linear = max(static.average_srs_sinr_linear * abs(true_channel) ** 2, 1e-300)
            probability = tb_success(
                curves[profile_id], 10.0 * math.log10(sinr_linear), int(metadata[profile_id]["code_blocks"])
            )
            draw = keyed_uniform(namespace, tape_index, "business-data", state.spec.message_id, attempt)
            success = draw < probability
            fragment.attempts += 1
            fragment.tx_end_tick = tx_end
            decode_tick = tx_end + int(processing["decode"])
            if success:
                fragment.acked = True
                fragment.ack_tick = decode_tick
                state.gateway_entry_tick = decode_tick + int(processing["radio_to_gateway_forward"])
            elif fragment.attempts < int(service["wireless_service"]["max_attempts_per_tb"]):
                fragment.ready_tick = decode_tick + int(processing["feedback"]) + int(processing["ue_prepare"])
            else:
                fragment.failed = True
            data_log.append({
                "epoch": epoch, "release_tick": decode_tick, "message_id": state.spec.message_id,
                "fragment": 0, "pool": candidate.pool, "profile_id": profile_id,
                "attempt": attempt, "success": success,
            })

        if epoch + 1 < periods + drain:
            if method.name == "fixed":
                selected = int(method.static_action)
            else:
                feedback = [row for row in data_log if int(row["epoch"]) == epoch]
                if method.olla is not None:
                    method.olla.update(feedback)
                    correction = method.olla.backoff_by_pool
                    corrected_prior = prior_with_backoff(
                        prior_sinr, float(correction["reported_event"]), metadata, curves
                    )
                else:
                    correction = None
                    corrected_prior = prior_probabilities
                # Retain only live public backlog and add the next epoch's
                # deterministic periodic releases.  Future event arrivals are
                # never inserted into the online view.
                live = {
                    mid: state for mid, state in live.items()
                    if not BASE._radio_parent_inactive(state, (epoch + 1) * 30720)
                }
                decision_view = dict(live)
                for state in arrivals.get(epoch + 1, ()):
                    if state.spec.kind == "periodic":
                        decision_view[state.spec.message_id] = state
                candidates_next = _candidate_view(
                    decision_view, ue_by_message, epoch + 1, observations, corrected_prior,
                    metadata, curves, correction,
                )
                if method.name in ("ce", "olla"):
                    selected = select_certainty_equivalent(candidates_next, epoch + 1, protocol)[0]
                elif method.name == "mpc":
                    method.gamma_shape = 0.5 * method.gamma_shape + float(new_reports)
                    method.gamma_rate = 0.5 * method.gamma_rate + 1.0
                    posterior = method.gamma_shape / method.gamma_rate
                    source_mean = _source_event_report_mean(beta_profile if arrival_family == "BETA10000" else (), epoch + 1)
                    report_mean = max(posterior, source_mean)
                    future_periodic = _future_periodic(epoch, kernel, metadata, curves)
                    selected = select_short_belief_mpc(
                        candidates_next, epoch, protocol, namespace, tape_index,
                        amendment["comparators"]["public_short_belief_mpc_h2"]["belief_uniform_quantiles"],
                        future_periodic, report_mean, prior_probabilities,
                    )[0]
                else:
                    raise ValueError(f"unknown method: {method.name}")
            decision_log.append({"epoch": epoch, "applied": applied_action, "selected_for_next": selected})
            applied_action = selected
        live = {
            mid: state for mid, state in live.items()
            if not BASE._radio_parent_inactive(state, (epoch + 1) * 30720)
        }

    cqf_records, deliveries = BASE.schedule_cqf(messages, adapter, int(protocol["resource_and_time_geometry"]["cqf_phase_tick"]))
    for message_id, delivery_tick in deliveries.items():
        messages[message_id].delivery_tick = delivery_tick
    result = BASE.SimulationResult(messages, tuple(cqf_records), tuple(access_log), tuple(data_log))
    diagnostics = {
        "message_count": len(messages),
        "access_attempts": len(access_log),
        "data_attempts": len(data_log),
        "srs_observed_ues": len(last_srs_epoch),
        "decision_count": len(decision_log),
    }
    return result, diagnostics


def method_spec(name: str, static_action: int | None = None) -> MethodState:
    if name == "fixed":
        return MethodState(name, static_action=static_action)
    if name == "ce":
        return MethodState(name)
    if name == "olla_0.01":
        return MethodState("olla", olla=OllaSelector.create(0.01, ("periodic", "reported_event")))
    if name == "olla_0.10":
        return MethodState("olla", olla=OllaSelector.create(0.10, ("periodic", "reported_event")))
    if name == "mpc":
        return MethodState(name)
    raise ValueError(name)


def replay_key(stage: str, method: str, tape: int, static_action: int | None = None) -> str:
    suffix = "" if static_action is None else f"-a{static_action}"
    return f"{stage}-{method}{suffix}-t{tape}"


def checkpointed_replay(
    checkpoint_dir: Path,
    identity: Mapping[str, Any],
    key: str,
    run_function,
) -> dict[str, Any]:
    path = checkpoint_dir / f"{key}.json"
    expected = {**identity, "replay_key": key}
    if path.exists():
        row = json.loads(path.read_text(encoding="utf-8"))
        if row.get("identity") != expected:
            raise ValueError(f"checkpoint identity mismatch: {path}")
        return row
    result, diagnostics = run_function()
    contributions = ENDPOINT.generation_epoch_contributions(result, 30720, 1000)
    row = {
        "identity": expected,
        "contributions": {name: [list(item) for item in values] for name, values in contributions.items()},
        "summary": ENDPOINT.endpoint_summary(contributions),
        "diagnostics": diagnostics,
    }
    atomic_write(path, row)
    return row


def execute(
    formal_path: Path = DEFAULT_FORMAL,
    authorization_path: Path = DEFAULT_AUTHORIZATION,
) -> dict[str, Any]:
    started = time.perf_counter()
    formal = load(formal_path)
    authorization = validate_authorization(formal_path, authorization_path)
    protocol, amendment = load(DEFAULT_PROTOCOL), load(DEFAULT_AMENDMENT)
    srs_population, link = load(DEFAULT_SRS_POPULATION), load(DEFAULT_LINK)
    recurrent, separability = load(DEFAULT_RECURRENT), load(DEFAULT_SEPARABILITY)
    metadata = profile_metadata(separability, protocol)
    curves = load_floor_curves(metadata)
    prior_sinr, prior_probabilities = fixed_population_prior(amendment, protocol, link, metadata, curves)
    checkpoint_dir = ROOT / formal["execution"]["checkpoint_directory"]
    hard = float(formal["execution"]["hard_wall_clock_seconds"])
    reserve = float(formal["execution"]["atomic_replay_reserve_seconds"])
    identity = {
        "formal_sha256": sha256(formal_path),
        "authorization_sha256": sha256(authorization_path),
        "runner_sha256": sha256(Path(__file__).resolve()),
    }

    def require_budget() -> None:
        if time.perf_counter() - started + reserve > hard:
            raise TimeoutError("formal Stage 1 stopped before next atomic replay")

    def run_one(stage: str, namespace: str, tape: int, name: str, family: str, static_action: int | None = None) -> dict[str, Any]:
        require_budget()
        key = replay_key(stage, name, tape, static_action)
        row = checkpointed_replay(
            checkpoint_dir, identity, key,
            lambda: simulate_replay(
                namespace, tape, method_spec(name, static_action), family, formal,
                protocol, amendment, srs_population, link, recurrent, metadata,
                curves, prior_sinr, prior_probabilities,
            ),
        )
        print(json.dumps({"completed": key, "elapsed_seconds": time.perf_counter() - started}, ensure_ascii=False), flush=True)
        return row

    dev_cfg = formal["business_matrix"]["development"]
    dev_tape = int(dev_cfg["tapes"][0])
    development = []
    for action_index in range(9):
        row = run_one("development", dev_cfg["namespace"], dev_tape, "fixed", "BETA10000", action_index)
        development.append({"method": "fixed", "static_action": action_index, **row})
    for name in ("ce", "olla_0.01", "olla_0.10"):
        row = run_one("development", dev_cfg["namespace"], dev_tape, name, "BETA10000")
        development.append({"method": name, **row})

    fixed_rows = development[:9]
    best_fixed_local = ENDPOINT.select_lexicographic_summary(fixed_rows, formal["gates"]["event_class"])
    best_fixed = fixed_rows[best_fixed_local]
    nonplanning = [best_fixed, *development[9:]]
    best_nonplanning_index = ENDPOINT.select_lexicographic_summary(nonplanning, formal["gates"]["event_class"])
    best_nonplanning = nonplanning[best_nonplanning_index]
    comparator_name = str(best_nonplanning["method"])
    comparator_action = best_nonplanning.get("static_action")

    probe_cfg = formal["business_matrix"]["beta_probe"]
    beta_mpc, beta_baseline = [], []
    for tape in probe_cfg["tapes"]:
        beta_mpc.append(run_one("beta_probe", probe_cfg["namespace"], int(tape), "mpc", "BETA10000"))
        beta_baseline.append(run_one(
            "beta_probe", probe_cfg["namespace"], int(tape), comparator_name, "BETA10000",
            int(comparator_action) if comparator_action is not None else None,
        ))

    control_cfg = formal["business_matrix"]["poisson_control"]
    poisson_mpc, poisson_baseline = [], []
    for tape in control_cfg["tapes"]:
        poisson_mpc.append(run_one("poisson_control", control_cfg["namespace"], int(tape), "mpc", "POISSON10"))
        poisson_baseline.append(run_one(
            "poisson_control", control_cfg["namespace"], int(tape), comparator_name, "POISSON10",
            int(comparator_action) if comparator_action is not None else None,
        ))

    event = formal["gates"]["event_class"]
    candidate_tapes = [tuple(tuple(item) for item in row["contributions"][event]) for row in beta_mpc]
    baseline_tapes = [tuple(tuple(item) for item in row["contributions"][event]) for row in beta_baseline]
    lower = ENDPOINT.paired_moving_block_lower_bound(
        candidate_tapes, baseline_tapes,
        int(formal["gates"]["bootstrap_block_epochs"]),
        int(formal["gates"]["bootstrap_resamples"]),
        int(formal["gates"]["bootstrap_seed"]),
    )
    combined_candidate = {
        name: tuple(tuple(item) for row in beta_mpc for item in row["contributions"][name])
        for name in ("A0", "A1", "B0", "B1", event)
    }
    combined_baseline = {
        name: tuple(tuple(item) for row in beta_baseline for item in row["contributions"][name])
        for name in ("A0", "A1", "B0", "B1", event)
    }
    gate = ENDPOINT.endpoint_gate(
        combined_candidate, combined_baseline, event,
        formal["gates"]["periodic_classes"],
        float(formal["gates"]["absolute_event_rate_gain"]),
        float(formal["gates"]["relative_event_miss_reduction"]),
        float(formal["gates"]["maximum_periodic_rate_loss"]),
        lower,
    )
    decision = (
        "PASS_STAGE1_PROFILE_ADAPTIVE_VALUE__AUTHORIZE_SEPARATE_MATCHED_VQ_STAGE2_DECISION"
        if gate["pass"] else
        "STOP_STAGE1_NO_PREREGISTERED_PROFILE_ADAPTIVE_VALUE__NO_VQ_NO_LEARNING"
    )
    result = {
        "schema": "jf-r20-channel-aware-profile-formal-stage1-v1",
        "decision": decision,
        "development": development,
        "frozen_best_fixed": {"action": best_fixed["static_action"], "summary": best_fixed["summary"]},
        "frozen_primary_comparator": {
            "method": comparator_name,
            "static_action": comparator_action,
            "development_summary": best_nonplanning["summary"],
        },
        "beta_probe": {"mpc": beta_mpc, "baseline": beta_baseline, "gate": gate},
        "poisson_control": {"mpc": poisson_mpc, "baseline": poisson_baseline},
        "execution": {
            "complete_replays": 24,
            "elapsed_seconds": time.perf_counter() - started,
            "training_updates": 0,
            "evaluation_or_confirmation_accesses": 0,
        },
        "reproducibility": {
            **identity,
            "authorization_id": authorization["id"],
            "bound_files": authorization["bound_files"],
        },
    }
    output_path = ROOT / formal["execution"]["result_path"]
    atomic_write(output_path, result)
    print(json.dumps({"decision": decision, "gate": gate, "elapsed_seconds": result["execution"]["elapsed_seconds"]}, ensure_ascii=False), flush=True)
    return result


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--formal", type=Path, default=DEFAULT_FORMAL)
    parser.add_argument("--authorization", type=Path, default=DEFAULT_AUTHORIZATION)
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    execute(args.formal, args.authorization)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
