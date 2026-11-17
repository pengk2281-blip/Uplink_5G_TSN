"""Frozen analytic Stage1 screen for Candidate Y; no learner or dataset access."""
from __future__ import annotations

from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
import json
import platform
import sys


ROOT = Path(__file__).resolve().parents[3]
SPEC_PATH = ROOT / "r20_6g_tsn" / "configs" / "thesis_candidate_y_stage1_analytic_v1.json"
M0_PATH = ROOT / "r20_6g_tsn" / "configs" / "thesis_message_service_v1.json"
REGISTRY_PATH = ROOT / "r20_6g_tsn" / "configs" / "source_registry.json"
PROTOCOL_PATH = ROOT / "r20_6g_tsn" / "docs" / "THESIS_CANDIDATE_Y_STAGE1_ANALYTIC_SCREEN_PROTOCOL_20261021.md"
SOURCE_PATH = ROOT / "r20_6g_tsn" / "docs" / "assessment_20260930" / "local_sources" / "38760-1-050_cl.txt"
OUT = ROOT / "r20_6g_tsn" / "artifacts" / "thesis_candidate_y_stage1_analytic_v1"
SCRIPT_PATH = Path(__file__).resolve()


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def encode(value):
    if isinstance(value, F):
        return {"numerator": value.numerator, "denominator": value.denominator,
                "decimal": float(value)}
    if isinstance(value, dict):
        return {str(key): encode(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode(item) for item in value]
    return value


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(encode(value), ensure_ascii=False, indent=2), encoding="utf-8")


def wire_finish(window_end: int, decode: int, forward: int, cycle: int) -> int:
    arrival = window_end + decode + forward
    return (arrival // cycle + 1) * cycle + cycle


def periodic_phase_counts(m0: dict) -> list[int]:
    ticks_per_ms = m0["clock"]["ticks_per_ms"]
    cohorts = m0["business"]["cohorts"]
    counts = []
    for ms_phase in range(4):
        tick = ms_phase * ticks_per_ms
        per_cohort = sum(
            tick >= phase and (tick - phase) % period == 0
            for _, period, phase in m0["business"]["periodic"]
        )
        counts.append(cohorts * per_cohort)
    return counts


def validate(spec: dict, m0: dict, registry: dict) -> dict:
    bindings = {
        "m0_sha256": digest(M0_PATH),
        "source_registry_sha256": digest(REGISTRY_PATH),
        "protocol_sha256": digest(PROTOCOL_PATH),
        "ran1_source_sha256": digest(SOURCE_PATH),
    }
    if bindings != spec["bindings"]:
        raise AssertionError(f"binding mismatch: {bindings}")
    if m0["clock"] != spec["expected_m0"]["clock"]:
        raise AssertionError("M0 clock/timing drift")
    for section in ("business", "radio", "wire"):
        for key, expected in spec["expected_m0"][section].items():
            if m0[section][key] != expected:
                raise AssertionError(f"M0 {section}.{key} drift")
    source_record = next(item for item in registry if item["source_id"] == "STD_RAN1_050")
    if source_record["sha256"] != bindings["ran1_source_sha256"]:
        raise AssertionError("registered RAN1 source hash mismatch")
    return bindings


def main() -> int:
    if "--execute-authorized" not in sys.argv[1:]:
        raise PermissionError("formal Stage1 execution requires --execute-authorized")
    if OUT.exists():
        raise FileExistsError(f"exclusive formal artifact exists: {OUT}")

    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    m0 = json.loads(M0_PATH.read_text(encoding="utf-8"))
    registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    bindings = validate(spec, m0, registry)

    clock, radio, wire = m0["clock"], m0["radio"], m0["wire"]
    ticks_per_ms = clock["ticks_per_ms"]
    windows = clock["windows"]
    if len(windows) != 2 or windows[0][1] - windows[0][0] != windows[1][1] - windows[1][0]:
        raise AssertionError("registered two-window equal-duration structure changed")
    duration_ticks = windows[0][1] - windows[0][0]
    duration_seconds = F(duration_ticks, ticks_per_ms * 1000)

    first_ack_release = windows[0][1] + clock["decode"] + clock["feedback"]
    second_decision = windows[1][0] - clock["prepare"]
    ack_margin = second_decision - first_ack_release
    second_finish = wire_finish(windows[1][1], clock["decode"], clock["forward"], wire["cycle"])
    deadline = m0["business"]["periodic_deadline"]
    causal_ack = ack_margin >= 0
    second_is_timely = second_finish <= deadline
    if not second_is_timely:
        raise AssertionError("second attempt no longer reaches complete-message deadline")

    counts = periodic_phase_counts(m0)
    if counts != spec["expected_phase_tb_counts"]:
        raise AssertionError(f"periodic phase drift: {counts}")
    if any(n <= 0 or n > radio["lanes"] for n in counts):
        raise AssertionError("periodic phase is empty or exceeds first-window lanes")

    p = F(str(radio["success_probability"]))
    q_one = p
    q_two = 1 - (1 - p) ** 2
    static_loss_per_affected_tb = q_two - q_one
    static_all_active_required = 0 < p < 1 and all(n > 0 for n in counts)
    sleep_probabilities = [p ** n for n in counts]
    expected_sleeps = sum(sleep_probabilities, F(0))
    total_opportunities = 2 * len(counts)
    sleep_fraction = expected_sleeps / total_opportunities

    energy_rows = []
    for row in spec["power_rows"]:
        active = F(str(row["active_ul"]))
        micro = F(str(row["micro_sleep"]))
        if not micro < active:
            raise AssertionError("registered power ordering not strict")
        transition_threshold_joule = (active - micro) * duration_seconds
        zero_transition_reduction = sleep_fraction * (active - micro) / active
        energy_rows.append({
            **row,
            "delta_power": active - micro,
            "sleep_duration_seconds": duration_seconds,
            "positive_if_transition_energy_joule_below": transition_threshold_joule,
            "periodic_skeleton_zero_transition_relative_reduction": zero_transition_reduction,
        })

    if not causal_ack:
        decision = "STOP_NO_CAUSAL_ACK_GAP"
    elif not static_all_active_required:
        decision = "REVIEW_STATIC_MASK_NOT_FORCED_ACTIVE"
    elif expected_sleeps <= 0:
        decision = "STOP_NO_DYNAMIC_SLEEP_OPPORTUNITY"
    else:
        decision = "STOP_Y_CERTIFIED_VALUE_COVERED_BY_ACK_RULE"

    result = {
        "stage": "CANDIDATE_Y_STAGE1_ANALYTIC_NECESSARY_CONDITION",
        "decision": decision,
        "bindings": bindings,
        "training_updates": 0,
        "optimizer_constructions": 0,
        "dataset_namespaces_opened": [],
        "timing": {
            "opportunity_duration_ticks": duration_ticks,
            "first_ack_release_tick": first_ack_release,
            "second_decision_tick": second_decision,
            "ack_visibility_margin_ticks": ack_margin,
            "ack_visibility_margin_ms": F(ack_margin, ticks_per_ms),
            "second_complete_message_finish_tick": second_finish,
            "periodic_deadline_tick": deadline,
            "second_attempt_timely": second_is_timely,
        },
        "periodic_skeleton": {
            "phase_ms": [0, 1, 2, 3],
            "first_opportunity_tb_counts": counts,
            "one_attempt_timely_radio_success": q_one,
            "two_attempt_timely_radio_success": q_two,
            "static_single_opportunity_removal_loss_per_affected_tb": static_loss_per_affected_tb,
            "optimized_static_activity_mask": ["ACTIVE_UL"] * total_opportunities,
            "static_all_active_required_for_per_flow_noninferiority": static_all_active_required,
            "ack_gated_sleep_probabilities": sleep_probabilities,
            "expected_sleep_opportunities_per_4ms_event_free_skeleton": expected_sleeps,
            "sleep_fraction_of_all_opportunities_event_free_skeleton": sleep_fraction,
            "event_scope_warning": "This is an event-free periodic-skeleton bound, not a mixed-flow mean. With events, sleep only when the full legal nonempty action set is empty.",
        },
        "lead_time_map": {
            "L0_current_registered_decision": "ACK-gated second-opportunity sleep is causal because the first ACK is public before the second decision.",
            "L_ge_1_additional_opportunity_commitment": "The adjacent first-opportunity ACK cannot select the second opportunity; exact periodic reliability therefore forces pre-activation.",
        },
        "strong_rule": {
            "name": "ACK_GATED_EMPTY_WORK_SLEEP",
            "uses_vq": False,
            "uses_rl": False,
            "suppresses_legal_nonempty_action": False,
            "periodic_endpoint_relation_to_all_active": "pathwise_equal",
            "optimality_scope": "maximal sleep inside the class that never suppresses a legal nonempty TB action",
        },
        "power_phase_map": energy_rows,
        "claim_boundary": {
            "established": "A causal dynamic-vs-static energy gap exists at L=0 whenever per-sleep transition energy is below the listed threshold, but the certified gap is fully generated by an ACK-gated empty-work rule.",
            "not_established": "No claim about full mixed-flow average energy, total network joules, unknown micro-sleep transition cost, or universal RL uselessness.",
        },
    }

    OUT.mkdir(parents=True)
    write_json(OUT / "results.json", result)
    write_json(OUT / "decision.json", {
        "decision": decision,
        "e1b_authorized": False,
        "training_authorized": False,
        "reason": "The only certified protected dynamic value is attained by the deterministic ACK-gated empty-work rule; L>=1 removes that immediate causal adaptation.",
    })
    write_json(OUT / "manifest.json", {
        "protocol": str(PROTOCOL_PATH.relative_to(ROOT)),
        "protocol_sha256": bindings["protocol_sha256"],
        "run_spec": str(SPEC_PATH.relative_to(ROOT)),
        "run_spec_sha256": digest(SPEC_PATH),
        "script": str(SCRIPT_PATH.relative_to(ROOT)),
        "script_sha256": digest(SCRIPT_PATH),
        "python": platform.python_version(),
        "formal_runs": 1,
    })
    print(json.dumps({
        "decision": decision,
        "ack_margin_ticks": ack_margin,
        "expected_sleeps_per_4ms": float(expected_sleeps),
        "sleep_fraction": float(sleep_fraction),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
