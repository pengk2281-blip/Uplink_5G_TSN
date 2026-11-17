"""Bounded technical gate for the virtual gateway shadow successor."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

from r20_6g_tsn.research import jf_r20_vq_stagea_message_kernel_v1_5_1 as BASE
from r20_6g_tsn.research.jf_r20_causal_cqf_projection_v1 import (
    CausalCqfService,
    batch_equivalence,
)
from r20_6g_tsn.research.jf_r20_channel_aware_profile_comparator_repaired_v2 import (
    PublicCandidate,
    score_action,
)
from r20_6g_tsn.research.jf_r20_channel_aware_profile_e1_cost_preflight_v1 import action_vectors
from r20_6g_tsn.research.jf_r20_channel_aware_profile_message_integration_v1 import profile_adapter
from r20_6g_tsn.research.jf_r20_virtual_gateway_shadow_v1 import VirtualGatewayShadow


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RELEASED = ROOT / "r20_6g_tsn/artifacts/profile_action01_calibration_diagnostic/results.json"
DEFAULT_PROTOCOL = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_profile_e1_protocol_v1.json"
DEFAULT_OUTPUT = ROOT / "r20_6g_tsn/artifacts/jf_r20_virtual_gateway_shadow_technical_gate_v1/results.json"


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _generation_tick(message_id: str) -> int:
    parts = message_id.split(":")
    if parts[0] == "p":
        return int(parts[2]) * 30720
    if parts[0] == "e":
        return int(parts[1]) * 30720
    raise ValueError(f"unknown released message id: {message_id}")


def _released_specs(rows: list[dict]) -> tuple[BASE.MessageSpec, ...]:
    return tuple(
        BASE.MessageSpec(
            str(row["message_id"]),
            str(row["class_id"]),
            "periodic" if str(row["message_id"]).startswith("p:") else "event",
            _generation_tick(str(row["message_id"])),
            int(row["deadline_tick"]),
            20,
            1,
        )
        for row in rows
    )


def _records(service: CausalCqfService) -> tuple[tuple[str, int, int, int], ...]:
    return tuple(sorted(
        (row.message_id, row.hop_index, row.service_boundary_tick, row.completion_tick)
        for row in service.records
    ))


def run(released_path: Path = DEFAULT_RELEASED, protocol_path: Path = DEFAULT_PROTOCOL) -> dict:
    released = _load(released_path)
    protocol = _load(protocol_path)
    rows = list(released["raw"]["cqf"])
    specs = _released_specs(rows)
    spec_by_id = {spec.message_id: spec for spec in specs}
    entries = {str(row["message_id"]): int(row["gateway_entry_tick"]) for row in rows}
    adapter = profile_adapter()
    phase = int(protocol["resource_and_time_geometry"]["cqf_phase_tick"])

    batch = batch_equivalence(specs, entries, adapter, phase)

    chunked = CausalCqfService(adapter, phase)
    grouped: dict[int, list[str]] = {}
    for message_id, tick in entries.items():
        grouped.setdefault(tick, []).append(message_id)
    for tick in sorted(grouped):
        chunked.advance_to(tick)
        for message_id in sorted(grouped[tick]):
            chunked.add(spec_by_id[message_id], tick)
    chunked.drain()
    batch_service = CausalCqfService(adapter, phase)
    for message_id, tick in sorted(entries.items(), key=lambda item: (item[1], item[0])):
        batch_service.add(spec_by_id[message_id], tick)
    batch_service.drain()
    chunk_equal = (
        _records(chunked) == _records(batch_service)
        and chunked.deliveries == batch_service.deliveries
        and chunked.dropped == batch_service.dropped
    )

    forwarding = int(adapter["time_adapter"]["retained_m0_processing_ticks"]["radio_to_gateway_forward"])
    shadow = VirtualGatewayShadow(adapter, phase, payload_bytes=20)
    for row in rows:
        message_id = str(row["message_id"])
        decode = int(row["gateway_entry_tick"]) - forwarding
        shadow.observe_confirmed_success(spec_by_id[message_id], decode_tick=decode, known_tick=decode)
    rebuilt = shadow._rebuild(max(entries.values()) + 100 * 3840)  # technical gate; never a controller input
    released_deliveries = {
        str(row["message_id"]): int(row["actual_delivery_tick"])
        for row in rows
        if row["actual_delivery_tick"] is not None
    }
    shadow_equal = (
        _records(rebuilt) == _records(batch_service)
        and rebuilt.deliveries == batch_service.deliveries == released_deliveries
        and rebuilt.dropped == batch_service.dropped
    )

    probabilities = (
        ("p12s2m8", 0.8657874246092822),
        ("p6s4m7", 0.8859436402344425),
        ("p4s6m7", 0.883276),
    )
    candidates = tuple(
        PublicCandidate(f"technical-event-{index}", "reported_event", 0, 30720, 1, 0, probabilities)
        for index in range(4)
    )
    actions = action_vectors(protocol)
    action0, action1 = actions[0], actions[1]
    independent0 = score_action(candidates, action0, 0, protocol)
    independent1 = score_action(candidates, action1, 0, protocol)
    empty_shadow = VirtualGatewayShadow(adapter, phase, payload_bytes=20)
    shadow0 = empty_shadow.project_action(
        candidates,
        action0,
        observation_tick=0,
        application_epoch=0,
        protocol=protocol,
        sample_count=4096,
        namespace="SHADOW_TECH_V1",
        tape_index=1,
        decision_epoch=0,
    )
    shadow1 = empty_shadow.project_action(
        candidates,
        action1,
        observation_tick=0,
        application_epoch=0,
        protocol=protocol,
        sample_count=4096,
        namespace="SHADOW_TECH_V1",
        tape_index=1,
        decision_epoch=0,
    )
    action_discrimination = (
        independent1.timely_mass > independent0.timely_mass
        and shadow0.mean_total_timely > shadow1.mean_total_timely
    )

    passed = bool(
        batch["records_equal"]
        and batch["deliveries_equal"]
        and chunk_equal
        and shadow_equal
        and action_discrimination
    )
    return {
        "schema": "jf-r20-virtual-gateway-shadow-technical-gate-v1",
        "scope": {
            "released_namespace": released["scope"]["namespace"],
            "released_tape": released["scope"]["tape"],
            "new_business_replays": 0,
            "new_seed_or_tape_reads": 0,
            "training_updates": 0,
            "actual_gateway_occupancy_as_controller_input": False,
        },
        "engine_equivalence": {
            key: value for key, value in batch.items()
            if key not in {"batch_deliveries", "causal_deliveries"}
        },
        "chunking_invariance": chunk_equal,
        "shadow_reconstruction": {
            "confirmed_local_decodes": len(rows),
            "deliveries": len(rebuilt.deliveries),
            "drops": len(rebuilt.dropped),
            "equals_released_no_hidden_arrival_model": shadow_equal,
        },
        "synthetic_action_witness": {
            "candidate_count": len(candidates),
            "deadline_ticks": 30720,
            "independent_action0_timely_mass": independent0.timely_mass,
            "independent_action1_timely_mass": independent1.timely_mass,
            "shadow_action0_mean_timely": shadow0.mean_total_timely,
            "shadow_action1_mean_timely": shadow1.mean_total_timely,
            "shadow_action0_mean_drops": shadow0.mean_shadow_drops,
            "shadow_action1_mean_drops": shadow1.mean_shadow_drops,
            "preference_reversed": action_discrimination,
        },
        "decision": (
            "PASS_TECHNICAL_SHADOW_QUALIFICATION__FREEZE_NEW_BUSINESS_AND_TRAINING"
            if passed
            else "FAIL_TECHNICAL_SHADOW_QUALIFICATION"
        ),
        "passed": passed,
    }


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--released", type=Path, default=DEFAULT_RELEASED)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    result = run(args.released, args.protocol)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

