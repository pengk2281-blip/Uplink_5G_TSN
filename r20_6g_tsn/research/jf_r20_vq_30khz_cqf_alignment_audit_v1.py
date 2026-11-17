"""Target-blind 30 kHz radio/CQF alignment audit for JF-R20-VQ.

The audit distinguishes equal periods from a valid common time grid.  It does
not evaluate any business objective or controller.  It also checks whether the
Stage A service contract uniquely defines service beyond the current 1 ms
action period before a formal parser is allowed to run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

from r20_6g_tsn.research.jf_r20_vq_stagea_preflight_v1_1 import (
    data_entries_before_deadline,
    load_contract as load_adapter_contract,
    strict_next_boundary,
    validate_contract as validate_adapter_contract,
)
from r20_6g_tsn.research.jf_r20_vq_stagea_service_contract_v1_2 import (
    load_contract as load_service_contract,
    validate_contract as validate_service_contract,
)


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AUDIT_CONTRACT = (
    PACKAGE_ROOT / "configs" / "jf_r20_vq_30khz_cqf_alignment_audit_v1.json"
)
DEFAULT_STUDY_PROFILE = PACKAGE_ROOT / "configs" / "study_profile.json"


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def _compress_linear(values: Sequence[int]) -> Tuple[Tuple[int, int], ...]:
    if not values:
        return ()
    ranges: List[Tuple[int, int]] = []
    start = previous = values[0]
    for value in values[1:]:
        if value != previous + 1:
            ranges.append((start, previous))
            start = value
        previous = value
    ranges.append((start, previous))
    return tuple(ranges)


def induced_phase_classes(
    adapter: Dict[str, Any], deadline_ms: int
) -> Tuple[Dict[str, Any], ...]:
    """Exact CQF phase equivalence classes for the registered gateway entries."""

    time = adapter["time_adapter"]
    tsn = adapter["tsn_adapter"]
    cycle = tsn["cycle_ticks"]
    deadline = deadline_ms * time["ticks_per_ms"]
    entries = data_entries_before_deadline(adapter, deadline_ms)
    hops: Sequence[int] = tsn["hop_count_classes"]
    grouped: Dict[Tuple[bool, ...], List[int]] = defaultdict(list)
    for phase in range(cycle):
        signature = tuple(
            strict_next_boundary(entry, phase, cycle) + hop * cycle <= deadline
            for entry in entries
            for hop in hops
        )
        grouped[signature].append(phase)

    classes = []
    for signature, phases in grouped.items():
        classes.append({
            "representative_phase_tick": phases[0],
            "phase_count": len(phases),
            "phase_ranges_inclusive": _compress_linear(phases),
            "timely_entry_hop_pairs": sum(signature),
            "signature_sha256": hashlib.sha256(bytes(signature)).hexdigest(),
        })
    classes.sort(key=lambda item: item["representative_phase_tick"])
    return tuple(classes)


def cross_period_semantic_gaps(service: Dict[str, Any]) -> Tuple[str, ...]:
    """Fields needed for deadlines longer than the one-period action contract."""

    deadlines = (1, 2, 5)
    action_period = service["slow_action"]["period_ticks"]
    gaps: List[str] = []
    if max(deadlines) * action_period > action_period:
        if "cross_period_action_application" not in service["slow_action"]:
            gaps.append("cross_period_action_application")
        if "overlapping_arrival_queue_state" not in service["wireless_service"]:
            gaps.append("overlapping_arrival_queue_state")
        if "failed_access_retry_schedule" not in service["wireless_service"]:
            gaps.append("failed_access_retry_schedule")
        if "static_periodic_phase_policy" not in service["protection_and_endpoints"]:
            gaps.append("static_periodic_phase_policy")
    return tuple(gaps)


def audit_summary(
    audit: Dict[str, Any],
    adapter: Dict[str, Any],
    service: Dict[str, Any],
    study: Dict[str, Any],
) -> Dict[str, Any]:
    validate_adapter_contract(adapter)
    validate_service_contract(service)
    time = adapter["time_adapter"]
    cycle = time["cqf_cycle_ticks"]
    slot = time["rel19_slot_ticks"]
    ticks_per_ms = time["ticks_per_ms"]
    selected_scs = study["parameters"]["subcarrier_spacing_khz"]["value"]
    assert selected_scs == audit["decision"]["primary_scs_khz"] == 30
    assert slot % cycle == 0
    assert ticks_per_ms % slot == 0

    processing = time["retained_m0_processing_ticks"]
    window_ends = tuple(end for _, end in time["retained_data_windows_each_ms"])
    gateway_entries = tuple(
        end + processing["decode"] + processing["radio_to_gateway_forward"]
        for end in window_ends
    )
    phase_classes = {
        str(deadline): induced_phase_classes(adapter, deadline)
        for deadline in (1, 2, 5)
    }
    gaps = cross_period_semantic_gaps(service)
    status = (
        "PASS_30KHZ_TIMING_ADAPTER__BLOCK_FORMAL_STAGEA_CROSS_PERIOD_SEMANTICS"
        if gaps
        else "PASS_30KHZ_TIMING_ADAPTER__READY_FORMAL_STAGEA"
    )
    return {
        "status": status,
        "primary_profile": {
            "subcarrier_spacing_khz": selected_scs,
            "slot_ticks": slot,
            "slot_ms": slot / ticks_per_ms,
            "cqf_cycle_ticks": cycle,
            "cqf_cycle_ms": cycle / ticks_per_ms,
            "cqf_cycles_per_slot": slot // cycle,
            "slot_boundaries_coincide_with_cqf": all(
                boundary % cycle == 0 for boundary in range(0, ticks_per_ms + 1, slot)
            ),
            "periods_equal": slot == cycle,
        },
        "radio_to_cqf_phase": {
            "data_window_end_residues": tuple(end % cycle for end in window_ends),
            "gateway_entry_ticks": gateway_entries,
            "gateway_entry_residues": tuple(entry % cycle for entry in gateway_entries),
            "deadline_phase_classes": phase_classes,
            "phase_class_counts": {
                deadline: len(classes) for deadline, classes in phase_classes.items()
            },
        },
        "sixty_khz_not_a_scalar_substitution": {
            "current_data_symbols_per_tb": adapter["resource_adapter"]["data_unit"]["symbols"],
            "joint_flow_alignment_symbols": 7,
            "requires_new_symbol_calendar": True,
            "requires_new_rb_and_tbs_mapping": True,
            "requires_new_cb_data_packing": True,
            "requires_new_processing_and_cqf_phase_audit": True,
        },
        "formal_stage_a_readiness": {
            "ready": not gaps,
            "missing_cross_period_semantics": gaps,
            "reason": (
                "The action freezes two windows in one 1 ms period, while 2/5 ms event messages, "
                "retained failed access, and overlapping new arrivals require an explicit common rule "
                "for subsequent periods before oracle/static business values are unique."
            ),
        },
        "decision": {
            "keep_30khz_primary": True,
            "execute_sixty_khz_now": False,
            "sixty_khz_future_role": audit["decision"]["sixty_khz_role"],
        },
        "business_objectives_evaluated": 0,
        "controllers_evaluated": 0,
        "training_updates": 0,
        "optimizer_constructions": 0,
        "formal_stage_a_executed": False,
    }


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-contract", type=Path, default=DEFAULT_AUDIT_CONTRACT)
    parser.add_argument("--study-profile", type=Path, default=DEFAULT_STUDY_PROFILE)
    args = parser.parse_args(list(argv) if argv is not None else None)
    result = audit_summary(
        _load_json(args.audit_contract),
        load_adapter_contract(),
        load_service_contract(),
        _load_json(args.study_profile),
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
