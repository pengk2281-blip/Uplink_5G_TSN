"""Corrected Candidate Y Stage1 analytic screen; no learner or dataset access."""
from __future__ import annotations

from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
import json
import platform
import sys


ROOT = Path(__file__).resolve().parents[3]
SPEC_PATH = ROOT / "r20_6g_tsn" / "configs" / "thesis_candidate_y_stage1_analytic_v1_1.json"
M0_PATH = ROOT / "r20_6g_tsn" / "configs" / "thesis_message_service_v1.json"
REGISTRY_PATH = ROOT / "r20_6g_tsn" / "configs" / "source_registry.json"
PROTOCOL_PATH = ROOT / "r20_6g_tsn" / "docs" / "THESIS_CANDIDATE_Y_STAGE1_ANALYTIC_SCREEN_V1_1_PROTOCOL_20261021.md"
PARENT_PROTOCOL_PATH = ROOT / "r20_6g_tsn" / "docs" / "THESIS_CANDIDATE_Y_STAGE1_ANALYTIC_SCREEN_PROTOCOL_20261021.md"
SOURCE_PATH = ROOT / "r20_6g_tsn" / "docs" / "assessment_20260930" / "local_sources" / "38760-1-050_cl.txt"
OUT = ROOT / "r20_6g_tsn" / "artifacts" / "thesis_candidate_y_stage1_analytic_v1_1"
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


def phase_counts(m0: dict) -> list[int]:
    ms = m0["clock"]["ticks_per_ms"]
    cohorts = m0["business"]["cohorts"]
    return [
        cohorts * sum(t >= phase and (t - phase) % period == 0
                      for _, period, phase in m0["business"]["periodic"])
        for t in (k * ms for k in range(4))
    ]


def validate(spec: dict, m0: dict, registry: list[dict]) -> dict:
    bindings = {
        "m0_sha256": digest(M0_PATH),
        "source_registry_sha256": digest(REGISTRY_PATH),
        "parent_protocol_sha256": digest(PARENT_PROTOCOL_PATH),
        "protocol_v1_1_sha256": digest(PROTOCOL_PATH),
        "ran1_source_sha256": digest(SOURCE_PATH),
    }
    if bindings != spec["bindings"]:
        raise AssertionError(f"binding mismatch: {bindings}")
    for section, expected_values in spec["expected_m0"].items():
        for key, expected in expected_values.items():
            if m0[section][key] != expected:
                raise AssertionError(f"M0 {section}.{key} drift")
    record = next(item for item in registry if item["source_id"] == "STD_RAN1_050")
    if record["sha256"] != bindings["ran1_source_sha256"]:
        raise AssertionError("registered RAN1 source hash mismatch")
    return bindings


def main() -> int:
    if "--execute-authorized" not in sys.argv[1:]:
        raise PermissionError("formal Stage1 v1.1 execution requires --execute-authorized")
    if OUT.exists():
        raise FileExistsError(f"exclusive formal artifact exists: {OUT}")
    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    m0 = json.loads(M0_PATH.read_text(encoding="utf-8"))
    registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    bindings = validate(spec, m0, registry)

    clock, radio, wire = m0["clock"], m0["radio"], m0["wire"]
    ms = clock["ticks_per_ms"]
    w0, w1 = clock["windows"]
    duration_ticks = w0[1] - w0[0]
    if duration_ticks != w1[1] - w1[0]:
        raise AssertionError("opportunity duration drift")
    duration_seconds = F(duration_ticks, ms * 1000)
    ack_release = w0[1] + clock["decode"] + clock["feedback"]
    decision1 = w1[0] - clock["prepare"]
    ack_margin = decision1 - ack_release
    retry_finish = wire_finish(w1[1], clock["decode"], clock["forward"], wire["cycle"])
    retry_timely = retry_finish <= m0["business"]["periodic_deadline"]
    if not retry_timely:
        raise AssertionError("single retry witness cannot meet complete-message deadline")

    counts = phase_counts(m0)
    if counts != spec["expected_phase_tb_counts"]:
        raise AssertionError(f"periodic phase drift: {counts}")
    if any(n <= 0 or n > radio["lanes"] for n in counts):
        raise AssertionError("phase load outside registered first-opportunity capacity")
    if max(counts) - 1 > 2 * wire["quota"]:
        raise AssertionError("other first-success messages do not fit pre-deadline CQF witness")

    p = F(str(radio["success_probability"]))
    strict_endpoint_loss_witness = [(1 - p) * p ** n for n in counts]
    static_all_active = 0 < p < 1 and all(x > 0 for x in strict_endpoint_loss_witness)
    causal_ack = ack_margin >= 0
    sleep_probabilities = [p ** n for n in counts]
    expected_sleeps = sum(sleep_probabilities, F(0))
    sleep_fraction = expected_sleeps / (2 * len(counts))

    power_map = []
    for row in spec["power_rows"]:
        active = F(str(row["active_ul_relative_power"]))
        micro = F(str(row["micro_sleep_relative_power"]))
        if not micro < active:
            raise AssertionError("relative power ordering is not strict")
        power_map.append({
            **row,
            "delta_relative_power": active - micro,
            "sleep_duration_seconds": duration_seconds,
            "positive_if_transition_cost_relative_power_seconds_below":
                (active - micro) * duration_seconds,
            "event_free_periodic_skeleton_zero_transition_relative_reduction":
                sleep_fraction * (active - micro) / active,
            "absolute_joule_interpretation_allowed": False,
        })

    if not causal_ack:
        decision = "STOP_NO_CAUSAL_ACK_GAP"
    elif not static_all_active:
        decision = "REVIEW_STATIC_MASK_NOT_FORCED_ACTIVE"
    elif expected_sleeps <= 0:
        decision = "STOP_NO_DYNAMIC_SLEEP_OPPORTUNITY"
    else:
        decision = "STOP_Y_CERTIFIED_VALUE_COVERED_BY_ACK_RULE"

    result = {
        "stage": "CANDIDATE_Y_STAGE1_ANALYTIC_NECESSARY_CONDITION_V1_1",
        "decision": decision,
        "supersedes_v1_for_scientific_adjudication": True,
        "bindings": bindings,
        "training_updates": 0,
        "optimizer_constructions": 0,
        "dataset_namespaces_opened": [],
        "timing": {
            "opportunity_duration_ticks": duration_ticks,
            "first_ack_release_tick": ack_release,
            "second_decision_tick": decision1,
            "ack_visibility_margin_ticks": ack_margin,
            "ack_visibility_margin_ms": F(ack_margin, ms),
            "single_retry_complete_message_finish_tick": retry_finish,
            "periodic_deadline_tick": m0["business"]["periodic_deadline"],
        },
        "complete_endpoint_static_proof": {
            "phase_ms": [0, 1, 2, 3],
            "first_opportunity_tb_counts": counts,
            "per_flow_strict_loss_probability_witness_if_opportunity_removed":
                strict_endpoint_loss_witness,
            "witness_is_lower_bound_not_exact_loss": True,
            "optimized_static_activity_mask": ["ACTIVE_UL"] * 8,
            "static_all_active_required_for_per_flow_noninferiority": static_all_active,
            "cqf_quota_explicitly_checked": wire["quota"],
        },
        "dynamic_rule": {
            "name": "ACK_GATED_EMPTY_WORK_SLEEP",
            "uses_vq": False,
            "uses_rl": False,
            "suppresses_legal_nonempty_action": False,
            "periodic_endpoint_relation_to_all_active": "pathwise_equal",
            "ack_gated_sleep_probabilities_event_free_periodic_skeleton": sleep_probabilities,
            "expected_sleep_opportunities_per_4ms_event_free_periodic_skeleton": expected_sleeps,
            "sleep_fraction_event_free_periodic_skeleton": sleep_fraction,
            "mixed_flow_mean_claimed": False,
            "event_rule": "Sleep only if the full M0 legal nonempty TB action set, including event work and retries, is empty.",
        },
        "lead_time_map": {
            "L0": "Causal under the M0 registered decision/prepare timing; preceding ACK is public by 564 ticks.",
            "L_ge_1": "Immediate predecessor ACK cannot select the adjacent opportunity; exact periodic noninferiority forces pre-activation.",
        },
        "power_phase_map": power_map,
        "claim_boundary": {
            "established": "The certified L=0 dynamic-vs-static gap is attainable by a deterministic ACK-gated empty-work rule for every registered relative-power row when symbolic transition cost is below its row threshold.",
            "not_established": "No full mixed-flow mean, absolute joules, micro-sleep transition value, residual value after strong rules, or universal no-RL claim is established.",
        },
    }
    OUT.mkdir(parents=True)
    write_json(OUT / "results.json", result)
    write_json(OUT / "decision.json", {
        "decision": decision,
        "e1b_authorized": False,
        "training_authorized": False,
        "reason": "The corrected complete-endpoint proof leaves the same result: all certified protected dynamic value is explained by deterministic ACK-gated empty-work sleep.",
    })
    write_json(OUT / "manifest.json", {
        "protocol": str(PROTOCOL_PATH.relative_to(ROOT)),
        "protocol_sha256": bindings["protocol_v1_1_sha256"],
        "parent_protocol_sha256": bindings["parent_protocol_sha256"],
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
        "endpoint_loss_witnesses": [float(x) for x in strict_endpoint_loss_witness],
        "expected_sleeps_per_4ms": float(expected_sleeps),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
