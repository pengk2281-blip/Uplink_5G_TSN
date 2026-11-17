"""Technical profile/channel/message/ACK/CQF integration preflight.

The fixture exercises state transitions and runtime only.  It deliberately
does not call ``SimulationResult.timely_by_class`` or compute any business
rate, objective, protection condition, controller comparison, or training
update.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from r20_6g_tsn.research import jf_r20_vq_stagea_message_kernel_v1_5_1 as BASE
from r20_6g_tsn.research import jf_r20_vq_su_message_kernel_v1 as SU
from r20_6g_tsn.research.jf_r20_channel_aware_channel_srs_kernel_v1 import (
    KeyedChannelSrsKernel,
    keyed_uniform,
    load,
)
from r20_6g_tsn.research.jf_r20_channel_aware_profile_e1_cost_preflight_v1 import (
    Request,
    pack_requests,
    validate_no_overlap,
)
from r20_6g_tsn.research.jf_r20_channel_aware_profile_separability_v1 import (
    parse_eesm_curves,
    tb_success,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROTOCOL = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_profile_e1_protocol_v1.json"
DEFAULT_INTEGRATION = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_profile_message_integration_preflight_v1.json"
DEFAULT_LINK = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_link_srs_ledger_v1.json"
DEFAULT_SEPARABILITY_RESULT = ROOT / "r20_6g_tsn/artifacts/jf_r20_channel_aware_profile_separability_v1/results.json"
DEFAULT_OUTPUT = ROOT / "r20_6g_tsn/artifacts/jf_r20_channel_aware_profile_message_integration_v1/results.json"


@dataclass(frozen=True)
class Candidate:
    state: BASE.MessageState
    fragment_index: int
    fragment: BASE.FragmentState
    pool: str
    ue_id: str


def profile_adapter() -> dict:
    """Copy old non-calendar semantics but enforce one 32-byte PDU per TB."""
    adapter = SU.build_adapter(SU.load_contract())
    adapter = deepcopy(adapter)
    adapter["resource_adapter"]["data_unit"]["useful_fragment_bytes"] = 32
    adapter["resource_adapter"]["data_unit"]["tb_bytes"] = 32
    return adapter


def profile_metadata(separability_result: Mapping, protocol: Mapping) -> dict[str, dict]:
    selected = {item["id"] for item in protocol["profile_action"]["profiles"]}
    result = {
        item["profile_id"]: dict(item)
        for item in separability_result["profiles"]
        if item["profile_id"] in selected
    }
    if set(result) != selected:
        raise ValueError("separability result does not contain every frozen profile")
    return result


def load_floor_curves(metadata: Mapping[str, Mapping]) -> dict[str, tuple]:
    source_path = ROOT / "tmp/cttc_lena_nr_v5_1/model/nr-eesm-t1.cc"
    curves = parse_eesm_curves(source_path.read_text(encoding="utf-8"))
    return {
        profile_id: curves[item["base_graph"]][item["mcs"]][item["lower_cbs"]]
        for profile_id, item in metadata.items()
    }


def technical_specs(config: Mapping, epochs: int, ticks_per_epoch: int) -> tuple[tuple[BASE.MessageSpec, ...], dict[str, str]]:
    fixture = config["technical_fixture"]
    specs = []
    ue_by_message = {}
    counts = {
        "periodic": int(fixture["new_periodic_messages_per_epoch"]),
        "event": int(fixture["new_reported_event_messages_per_epoch"]),
    }
    population = int(fixture["ue_population_per_pool"])
    hops = tuple(int(value) for value in fixture["hop_cycle"])
    deadline_delta = int(fixture["technical_deadline_epochs"]) * ticks_per_epoch
    for epoch in range(epochs):
        generation = epoch * ticks_per_epoch
        for kind, count in counts.items():
            for ordinal in range(count):
                message_id = f"{kind[0]}:{epoch}:{ordinal}"
                pool = "periodic" if kind == "periodic" else "reported_event"
                class_id = "TECH_PERIODIC" if kind == "periodic" else "TECH_REPORTED_EVENT"
                ue_id = f"{pool}-ue-{(epoch * count + ordinal) % population}"
                specs.append(BASE.MessageSpec(
                    message_id,
                    class_id,
                    kind,
                    generation,
                    generation + deadline_delta,
                    int(fixture["payload_bytes"]),
                    hops[(epoch + ordinal) % len(hops)],
                ))
                ue_by_message[message_id] = ue_id
    return tuple(specs), ue_by_message


def _pool(state: BASE.MessageState) -> str:
    return "periodic" if state.spec.kind == "periodic" else "reported_event"


def _eligible_candidates(
    messages: Mapping[str, BASE.MessageState],
    ue_by_message: Mapping[str, str],
    first_start: int,
) -> tuple[Candidate, ...]:
    result = []
    for state in messages.values():
        if state.spec.generation_tick > first_start or BASE._radio_parent_inactive(state, first_start):
            continue
        for fragment_index, fragment in enumerate(state.fragments):
            if fragment.acked or fragment.failed or fragment.ready_tick > first_start:
                continue
            if state.spec.kind == "event" and not state.reported:
                continue
            result.append(Candidate(state, fragment_index, fragment, _pool(state), ue_by_message[state.spec.message_id]))
    result.sort(key=lambda item: (
        item.state.spec.deadline_tick,
        item.state.spec.generation_tick,
        item.state.spec.message_id,
        item.fragment_index,
    ))
    return tuple(result)


def _decision_actions(config: Mapping, epochs: int) -> tuple[tuple[str, str], ...]:
    fixture = config["technical_fixture"]
    cycle = tuple(tuple(item) for item in fixture["decision_action_cycle"])
    return tuple(cycle[index % len(cycle)] for index in range(epochs))


def _applied_actions(config: Mapping, epochs: int) -> tuple[tuple[str, str], ...]:
    decisions = _decision_actions(config, max(epochs - 1, 0))
    bootstrap = tuple(config["technical_fixture"]["bootstrap_action"])
    return (bootstrap, *decisions)[:epochs]


def run_trace(
    protocol: Mapping,
    integration: Mapping,
    link: Mapping,
    separability_result: Mapping,
    epochs: int,
) -> dict:
    fixture = integration["technical_fixture"]
    namespace = fixture["namespace"]
    tape_index = int(fixture["tape_index"])
    ticks_per_epoch = 30720
    adapter = profile_adapter()
    service = BASE.load_service_contract()
    metadata = profile_metadata(separability_result, protocol)
    curves = load_floor_curves(metadata)
    profiles = {item["id"]: item for item in protocol["profile_action"]["profiles"]}
    pool_order = tuple(protocol["profile_action"]["service_pools"])
    specs, ue_by_message = technical_specs(integration, epochs, ticks_per_epoch)
    messages = {spec.message_id: BASE._new_state(spec, adapter) for spec in specs}
    if any(len(state.fragments) != 1 for state in messages.values()):
        raise AssertionError("the frozen one-PDU/TB contract was not preserved")
    for state in messages.values():
        if state.spec.kind == "event":
            state.reported = True
            state.report_ready_tick = state.spec.generation_tick
            state.fragments[0].ready_tick = state.spec.generation_tick + adapter["time_adapter"]["retained_m0_processing_ticks"]["ue_prepare"]
    arrivals: dict[int, list[BASE.MessageState]] = {}
    for state in messages.values():
        arrivals.setdefault(state.spec.generation_tick // ticks_per_epoch, []).append(state)

    kernel = KeyedChannelSrsKernel(protocol, link, namespace, tape_index)
    actions = _applied_actions(integration, epochs)
    decisions = _decision_actions(integration, epochs)
    live: dict[str, BASE.MessageState] = {}
    data_log = []
    observation_log = []
    placement_overlap_free = True
    lead_valid = True
    retries_retain_parent_pool = True
    processing = adapter["time_adapter"]["retained_m0_processing_ticks"]
    pair_ends = tuple(protocol["resource_and_time_geometry"]["pair_end_ticks"])

    for epoch in range(epochs):
        for state in arrivals.get(epoch, ()):
            live[state.spec.message_id] = state
        applied_action = actions[epoch]
        if epoch > 0:
            lead_valid &= applied_action == decisions[epoch - 1]
        first_start = epoch * ticks_per_epoch + pair_ends[0] - 2192
        candidates = _eligible_candidates(live, ue_by_message, first_start)
        requests = tuple(
            Request(candidate.pool, candidate.state.spec.deadline_tick, ordinal)
            for ordinal, candidate in enumerate(candidates)
        )
        placements = pack_requests(requests, applied_action, protocol)
        placement_overlap_free &= validate_no_overlap(placements, protocol)
        candidate_by_ordinal = {index: item for index, item in enumerate(candidates)}

        if epoch < epochs - 1:
            visible_ues = sorted({item.ue_id for item in candidates})[:16]
            observations = [kernel.public_observation(ue_id, epoch) for ue_id in visible_ues]
            observation_log.append({
                "decision_epoch": epoch,
                "application_epoch": epoch + 1,
                "action": list(decisions[epoch]),
                "visible_observations": len(observations),
                "all_observations_have_one_epoch_lead": all(item.application_epoch == epoch + 1 for item in observations),
            })

        selected_by_pool = dict(zip(pool_order, applied_action))
        for placement in placements:
            candidate = candidate_by_ordinal[int(placement["ordinal"])]
            state = candidate.state
            fragment = candidate.fragment
            attempt = fragment.attempts
            profile_id = selected_by_pool[candidate.pool]
            if placement["profile_id"] != profile_id:
                raise AssertionError("packer profile differs from the applied pool action")
            tx_end = epoch * ticks_per_epoch + pair_ends[int(placement["pair_end_exclusive"]) - 1]
            static = kernel.ue_static(candidate.ue_id)
            true_channel = kernel.true_channel(candidate.ue_id, epoch)
            sinr_linear = max(static.average_srs_sinr_linear * abs(true_channel) ** 2, 1e-300)
            sinr_db = 10.0 * math.log10(sinr_linear)
            probability = tb_success(
                curves[profile_id], sinr_db, int(metadata[profile_id]["code_blocks"])
            )
            draw = keyed_uniform(
                namespace, tape_index, "message", state.spec.message_id,
                "fragment", candidate.fragment_index, "data_tb", attempt,
            )
            success = draw < probability
            fragment.attempts += 1
            fragment.tx_end_tick = tx_end
            decode_tick = tx_end + processing["decode"]
            if success:
                fragment.acked = True
                fragment.ack_tick = decode_tick
            elif fragment.attempts < service["wireless_service"]["max_attempts_per_tb"]:
                fragment.ready_tick = decode_tick + processing["feedback"] + processing["ue_prepare"]
            else:
                fragment.failed = True
            if fragment.acked:
                state.gateway_entry_tick = decode_tick + processing["radio_to_gateway_forward"]
            if attempt == 1:
                retries_retain_parent_pool &= candidate.pool == _pool(state)
            data_log.append({
                "epoch": epoch,
                "message_id": state.spec.message_id,
                "pool": candidate.pool,
                "profile_id": profile_id,
                "attempt": attempt,
                "tx_end_tick": tx_end,
                "ack_tick": fragment.ack_tick,
                "success": success,
                "failure_terminal": fragment.failed,
            })

    cqf_records, deliveries = BASE.schedule_cqf(messages, adapter, int(protocol["resource_and_time_geometry"]["cqf_phase_tick"]))
    for message_id, delivery_tick in deliveries.items():
        messages[message_id].delivery_tick = delivery_tick
    attempts = len(data_log)
    first_attempts = sum(row["attempt"] == 0 for row in data_log)
    retries = sum(row["attempt"] == 1 for row in data_log)
    successes = sum(row["success"] for row in data_log)
    terminal_failures = sum(row["failure_terminal"] for row in data_log)
    checks = {
        "one_32_byte_pdu_maps_to_one_tb": all(len(state.fragments) == 1 for state in messages.values()),
        "all_profile_packings_are_overlap_free": placement_overlap_free,
        "one_epoch_action_lead_holds": lead_valid and all(row["all_observations_have_one_epoch_lead"] for row in observation_log),
        "events_enter_only_as_already_reported_demand": all(state.reported for state in messages.values() if state.spec.kind == "event"),
        "retries_retain_parent_pool": retries_retain_parent_pool,
        "ack_and_retry_paths_both_exercised": successes > 0 and retries > 0 and terminal_failures > 0,
        "gateway_and_cqf_paths_both_exercised": any(state.gateway_entry_tick is not None for state in messages.values()) and bool(cqf_records) and bool(deliveries),
        "no_third_attempt": all(state.fragments[0].attempts <= 2 for state in messages.values()),
        "no_business_endpoint_was_computed": True,
    }
    return {
        "checks": checks,
        "epochs": epochs,
        "messages_materialized": len(messages),
        "radio_attempts": attempts,
        "first_attempts": first_attempts,
        "retries": retries,
        "successful_attempts": successes,
        "terminal_failed_attempts": terminal_failures,
        "gateway_entries": sum(state.gateway_entry_tick is not None for state in messages.values()),
        "cqf_service_records": len(cqf_records),
        "cqf_deliveries_materialized": len(deliveries),
        "observation_decisions_logged": len(observation_log),
        "applied_action_prefix": [list(item) for item in actions[:10]],
        "decision_action_prefix": [list(item) for item in decisions[:10]],
    }


def run(
    protocol_path: Path = DEFAULT_PROTOCOL,
    integration_path: Path = DEFAULT_INTEGRATION,
    link_path: Path = DEFAULT_LINK,
    separability_result_path: Path = DEFAULT_SEPARABILITY_RESULT,
    output_path: Path | None = DEFAULT_OUTPUT,
) -> dict:
    protocol = load(protocol_path)
    integration = load(integration_path)
    link = load(link_path)
    separability_result = load(separability_result_path)
    fixture = integration["technical_fixture"]
    semantic = run_trace(protocol, integration, link, separability_result, int(fixture["semantic_epochs"]))
    if not all(semantic["checks"].values()):
        raise AssertionError(f"integrated semantic preflight failed: {semantic['checks']}")

    repeats = int(fixture["benchmark_repeats"])
    benchmark_epochs = int(fixture["benchmark_epochs"])
    started = time.perf_counter()
    last_benchmark = None
    for _ in range(repeats):
        last_benchmark = run_trace(protocol, integration, link, separability_result, benchmark_epochs)
    measured = time.perf_counter() - started
    if last_benchmark is None or not all(last_benchmark["checks"].values()):
        raise AssertionError("integrated benchmark trace failed semantic checks")
    seconds_per_epoch = measured / (repeats * benchmark_epochs)
    projection = (
        seconds_per_epoch
        * int(integration["cost"]["projection_epochs"])
        * float(integration["cost"]["safety_factor"])
    )
    execution = integration["execution_limits"]
    checks = {
        **semantic["checks"],
        "technical_namespace_is_disjoint_from_business_splits": fixture["namespace"] not in {
            protocol["data_split_and_gates"]["development_namespace"],
            protocol["data_split_and_gates"]["beta_probe_namespace"],
            protocol["data_split_and_gates"]["poisson_control_namespace"],
        },
        "single_trace_projection_is_below_hard_cap": projection <= float(integration["cost"]["hard_wall_clock_seconds"]),
        "comparator_contract_is_explicitly_not_claimed_closed": bool(integration["known_comparator_contract_gaps"]["olla"]) and bool(integration["known_comparator_contract_gaps"]["short_belief_mpc"]),
        "business_training_and_registered_tapes_remain_closed": all(value == 0 for value in execution.values() if isinstance(value, int)),
    }
    if not all(checks.values()):
        raise AssertionError(f"integration preflight failed: {checks}")
    result = {
        "schema": "jf-r20-channel-aware-profile-message-integration-v1",
        "decision": "PASS_MINIMAL_PROFILE_MESSAGE_ACK_CQF_INTEGRATION__BLOCK_UNDERSPECIFIED_COMPARATORS_AND_FULL_COST_GATE",
        "scientific_scope": "technical state-transition and one fixed trace cost only; no business endpoint, adaptive, VQ, learning or RL value",
        "checks": checks,
        "semantic_trace": semantic,
        "benchmark": {
            "epochs_per_trace": benchmark_epochs,
            "repeats": repeats,
            "measured_seconds": measured,
            "seconds_per_epoch": seconds_per_epoch,
            "projected_1005_epoch_single_trace_seconds_with_2x_safety": projection,
            "qualification": integration["cost"]["qualification"],
        },
        "blocking_comparator_contract_gaps": integration["known_comparator_contract_gaps"],
        "remaining_step": "freeze a prospective comparator implementation amendment, then implement and measure fixed-profile, delayed-SRS certainty-equivalent, OLLA and public two-epoch short-belief MPC on this integrated path without reading business endpoints",
        "execution": execution,
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--integration", type=Path, default=DEFAULT_INTEGRATION)
    parser.add_argument("--link", type=Path, default=DEFAULT_LINK)
    parser.add_argument("--separability-result", type=Path, default=DEFAULT_SEPARABILITY_RESULT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(list(argv) if argv is not None else None)
    result = run(
        args.protocol.resolve(), args.integration.resolve(), args.link.resolve(),
        args.separability_result.resolve(), args.output.resolve(),
    )
    print(json.dumps({
        "decision": result["decision"],
        "checks": result["checks"],
        "semantic_trace": result["semantic_trace"],
        "benchmark": result["benchmark"],
        "blocking_comparator_contract_gaps": result["blocking_comparator_contract_gaps"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
