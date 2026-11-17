"""Bounded offline calibration audit for repaired action-0/action-1 scores.

This diagnostic replays the already released PRED_REPAIR_V2_PROBE tape once.
Offline keyed-channel truth is recorded only by wrappers around the public
candidate/selector interfaces; it is never returned to the deployed selector.
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from r20_6g_tsn.research import jf_r20_channel_aware_profile_runtime_repaired_v2 as R
from r20_6g_tsn.research import jf_r20_channel_aware_profile_comparator_repaired_v2 as C
from r20_6g_tsn.research import jf_r20_constrained_e2e_action_value_bound_v1 as B
from r20_6g_tsn.research.jf_r20_channel_aware_profile_separability_v1 import tb_success


OUT = R.ROOT / "r20_6g_tsn/artifacts/profile_action01_calibration_diagnostic"
NAMESPACE = "PRED_REPAIR_V2_PROBE"
TAPE = 2951100
CLASSES = ("A0", "A1", "B0", "B1", "E2")


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _probabilities(
    kernel: R.KeyedChannelSrsKernel,
    ue_id: str,
    epoch: int,
    metadata: Mapping[str, Mapping[str, Any]],
    curves: Mapping[str, tuple],
) -> dict[str, float]:
    static = kernel.ue_static(ue_id)
    channel = kernel.true_channel(ue_id, epoch)
    sinr = max(static.average_srs_sinr_linear * abs(channel) ** 2, 1e-300)
    sinr_db = 10.0 * math.log10(sinr)
    return {
        profile_id: tb_success(curves[profile_id], sinr_db, int(item["code_blocks"]))
        for profile_id, item in metadata.items()
    }


def _summarize_attempts(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[f"{row['srs_group']}|attempt{row['attempt']}"].append(row)
    result = {}
    for key, items in sorted(grouped.items()):
        result[key] = {
            "count": len(items),
            "observed_success_rate": _mean([float(item["success"]) for item in items]),
            "mean_public_predicted_probability": _mean([float(item["predicted_probability"]) for item in items]),
            "mean_offline_true_probability": _mean([float(item["offline_true_probability"]) for item in items]),
            "mean_public_minus_true": _mean([
                float(item["predicted_probability"]) - float(item["offline_true_probability"])
                for item in items
            ]),
            "public_brier": _mean([
                (float(item["predicted_probability"]) - float(item["success"])) ** 2
                for item in items
            ]),
            "offline_true_brier": _mean([
                (float(item["offline_true_probability"]) - float(item["success"])) ** 2
                for item in items
            ]),
        }
    return result


def _summarize_cqf(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["class_id"])].append(row)
        grouped["ALL"].append(row)
    result = {}
    for key, items in sorted(grouped.items()):
        finite = [item for item in items if item["actual_delivery_tick"] is not None]
        extras = [int(item["actual_delivery_tick"]) - int(item["isolated_delivery_tick"]) for item in finite]
        result[key] = {
            "gateway_messages": len(items),
            "actual_delivered": len(finite),
            "actual_not_delivered": len(items) - len(finite),
            "isolated_predicted_timely": sum(bool(item["isolated_predicted_timely"]) for item in items),
            "actual_timely": sum(bool(item["actual_timely"]) for item in items),
            "false_timely_due_to_shared_queue": sum(
                bool(item["isolated_predicted_timely"]) and not bool(item["actual_timely"])
                for item in items
            ),
            "shared_queue_delayed_messages": sum(value > 0 for value in extras),
            "mean_extra_ticks_when_delivered": _mean([float(value) for value in extras]),
            "max_extra_ticks_when_delivered": max(extras) if extras else None,
        }
    return result


def main() -> None:
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    destination = OUT / "results.json"
    if destination.exists():
        raise RuntimeError("diagnostic is single-execution; preserve the existing result")

    formal, protocol, amendment, srs_population, link, recurrent, separability = [
        R.load(path)
        for path in (
            R.DEFAULT_FORMAL,
            R.DEFAULT_PROTOCOL,
            R.DEFAULT_AMENDMENT,
            R.DEFAULT_SRS_POPULATION,
            R.DEFAULT_LINK,
            R.DEFAULT_RECURRENT,
            R.DEFAULT_SEPARABILITY,
        )
    ]
    metadata = R.profile_metadata(separability, protocol)
    curves = R.load_floor_curves(metadata)
    prior_sinr, prior_probabilities = R.fixed_population_prior(
        amendment, protocol, link, metadata, curves
    )
    actions = R.action_vectors(protocol)
    if tuple(actions[0]) != ("p12s2m8", "p12s2m8") or tuple(actions[1]) != ("p12s2m8", "p6s4m7"):
        raise AssertionError("registered action 0/1 semantics changed")

    diagnostic_kernel = R.KeyedChannelSrsKernel(protocol, link, NAMESPACE, TAPE)
    snapshots: dict[int, dict[tuple[str, int], dict[str, Any]]] = {}
    decisions: list[dict[str, Any]] = []
    original_view = R._candidate_view
    original_select = R.select_short_belief_mpc

    def audited_view(
        messages,
        ue_by_message,
        next_epoch,
        observations,
        public_prior,
        local_metadata,
        local_curves,
        correction_by_pool=None,
    ):
        candidates = original_view(
            messages, ue_by_message, next_epoch, observations, public_prior,
            local_metadata, local_curves, correction_by_pool,
        )
        rows = {}
        for candidate in candidates:
            state = messages[candidate.candidate_id]
            ue_id = ue_by_message[candidate.candidate_id]
            observation = observations.get(ue_id)
            if observation is None:
                srs_group = "missing"
                age_epochs = None
            else:
                age_epochs = int(next_epoch - int(observation.measurement_epoch))
                srs_group = "fresh" if age_epochs == 1 else "stale"
            rows[(candidate.candidate_id, int(candidate.attempt))] = {
                "candidate_id": candidate.candidate_id,
                "pool": candidate.pool,
                "class_id": state.spec.class_id,
                "ue_id": ue_id,
                "application_epoch": int(next_epoch),
                "attempt": int(candidate.attempt),
                "srs_group": srs_group,
                "srs_age_at_application_epochs": age_epochs,
                "predicted": dict(candidate.success_by_profile),
                "offline_true": _probabilities(
                    diagnostic_kernel, ue_id, int(next_epoch), metadata, curves
                ),
            }
        snapshots[int(next_epoch)] = rows
        return candidates

    def audited_select(
        candidates,
        decision_epoch,
        local_protocol,
        namespace,
        tape_index,
        quantiles,
        future_periodic,
        event_report_mean,
        future_event_probabilities,
    ):
        selected = original_select(
            candidates, decision_epoch, local_protocol, namespace, tape_index,
            quantiles, future_periodic, event_report_mean, future_event_probabilities,
        )
        application_epoch = int(decision_epoch) + 1
        lookup = snapshots[application_epoch]
        truth_candidates = tuple(
            replace(
                candidate,
                success_by_profile=tuple(sorted(
                    lookup[(candidate.candidate_id, int(candidate.attempt))]["offline_true"].items()
                )),
            )
            for candidate in candidates
        )
        public_scores = [C.score_action(candidates, actions[index], application_epoch, local_protocol) for index in (0, 1)]
        truth_scores = [C.score_action(truth_candidates, actions[index], application_epoch, local_protocol) for index in (0, 1)]
        decisions.append({
            "decision_epoch": int(decision_epoch),
            "application_epoch": application_epoch,
            "selected_action": int(selected[0]),
            "candidate_count": len(candidates),
            "cohorts": dict(sorted(Counter(
                f"{row['pool']}|{row['srs_group']}|attempt{row['attempt']}"
                for row in lookup.values()
            ).items())),
            "public_action0": asdict(public_scores[0]),
            "public_action1": asdict(public_scores[1]),
            "truth_action0": asdict(truth_scores[0]),
            "truth_action1": asdict(truth_scores[1]),
            "public_delta_1_minus_0": public_scores[1].timely_mass - public_scores[0].timely_mass,
            "truth_delta_1_minus_0": truth_scores[1].timely_mass - truth_scores[0].timely_mass,
        })
        return selected

    R._candidate_view = audited_view
    R.select_short_belief_mpc = audited_select
    try:
        result, diagnostics = R.simulate_replay(
            NAMESPACE, TAPE, R.method_spec("mpc"), "BETA10000", formal,
            protocol, amendment, srs_population, link, recurrent, metadata,
            curves, prior_sinr, prior_probabilities,
        )
    finally:
        R._candidate_view = original_view
        R.select_short_belief_mpc = original_select

    contributions = R.ENDPOINT.generation_epoch_contributions(result, 30720, 1000)
    summary = B.combined_summary([{"contributions": contributions}], CLASSES)
    saved = R.load(R.ROOT / "r20_6g_tsn/artifacts/profile_prediction_repair_probe_v2/repaired_mpc.json")
    if summary != saved["summary"]:
        raise AssertionError("instrumented replay no longer matches the preserved repaired-MPC result")

    attempt_rows = []
    unmatched_attempts = 0
    for row in result.data_log:
        key = (str(row["message_id"]), int(row["attempt"]))
        candidate = snapshots.get(int(row["epoch"]), {}).get(key)
        if candidate is None:
            unmatched_attempts += 1
            continue
        profile_id = str(row["profile_id"])
        attempt_rows.append({
            "epoch": int(row["epoch"]),
            "message_id": str(row["message_id"]),
            "class_id": candidate["class_id"],
            "pool": candidate["pool"],
            "attempt": int(row["attempt"]),
            "srs_group": candidate["srs_group"],
            "srs_age_at_application_epochs": candidate["srs_age_at_application_epochs"],
            "profile_id": profile_id,
            "success": bool(row["success"]),
            "predicted_probability": float(candidate["predicted"][profile_id]),
            "offline_true_probability": float(candidate["offline_true"][profile_id]),
        })

    opportunity_rows = [
        row for snapshot in snapshots.values() for row in snapshot.values()
        if row["pool"] == "reported_event"
    ]
    opportunity_summary = {}
    for group in ("missing", "fresh", "stale"):
        rows = [row for row in opportunity_rows if row["srs_group"] == group]
        opportunity_summary[group] = {
            "candidate_opportunities": len(rows),
            "mean_public_p12": _mean([float(row["predicted"]["p12s2m8"]) for row in rows]),
            "mean_public_p6": _mean([float(row["predicted"]["p6s4m7"]) for row in rows]),
            "mean_true_p12": _mean([float(row["offline_true"]["p12s2m8"]) for row in rows]),
            "mean_true_p6": _mean([float(row["offline_true"]["p6s4m7"]) for row in rows]),
            "public_prefers_p6": sum(
                float(row["predicted"]["p6s4m7"]) > float(row["predicted"]["p12s2m8"])
                for row in rows
            ),
            "truth_prefers_p6": sum(
                float(row["offline_true"]["p6s4m7"]) > float(row["offline_true"]["p12s2m8"])
                for row in rows
            ),
            "profile_ranking_disagreements": sum(
                (float(row["predicted"]["p6s4m7"]) > float(row["predicted"]["p12s2m8"]))
                != (float(row["offline_true"]["p6s4m7"]) > float(row["offline_true"]["p12s2m8"]))
                for row in rows
            ),
        }

    cqf = []
    cycle = int(protocol["resource_and_time_geometry"]["cqf_cycle_ticks"])
    phase = int(protocol["resource_and_time_geometry"]["cqf_phase_tick"])
    for state in result.messages.values():
        if state.gateway_entry_tick is None:
            continue
        isolated = R.BASE.strict_next_boundary(state.gateway_entry_tick, phase, cycle) + state.spec.hop_count * cycle
        actual = state.delivery_tick
        cqf.append({
            "message_id": state.spec.message_id,
            "class_id": state.spec.class_id,
            "gateway_entry_tick": int(state.gateway_entry_tick),
            "isolated_delivery_tick": int(isolated),
            "actual_delivery_tick": None if actual is None else int(actual),
            "deadline_tick": int(state.spec.deadline_tick),
            "isolated_predicted_timely": isolated <= state.spec.deadline_tick,
            "actual_timely": actual is not None and actual <= state.spec.deadline_tick,
        })

    public_positive = sum(row["public_delta_1_minus_0"] > 0.0 for row in decisions)
    truth_positive = sum(row["truth_delta_1_minus_0"] > 0.0 for row in decisions)
    ranking_disagreements = sum(
        (row["public_delta_1_minus_0"] > 0.0) != (row["truth_delta_1_minus_0"] > 0.0)
        for row in decisions
    )
    output = {
        "schema": "profile-action01-calibration-diagnostic-v1",
        "scope": {
            "namespace": NAMESPACE,
            "tape": TAPE,
            "replays": 1,
            "training_updates": 0,
            "new_seed_or_tape_selection": False,
            "offline_truth_policy_input": False,
            "purpose": "bounded causal-score calibration audit; not method confirmation",
        },
        "replay_identity": {
            "matches_preserved_repaired_mpc_summary": True,
            "summary": summary,
            "decision_count": len(decisions),
            "data_attempts": len(result.data_log),
            "matched_attempts": len(attempt_rows),
            "unmatched_attempts": unmatched_attempts,
        },
        "action01_first_stage": {
            "public_action1_preferred_epochs": public_positive,
            "offline_truth_action1_preferred_epochs": truth_positive,
            "ranking_disagreements": ranking_disagreements,
            "mean_public_delta_1_minus_0": _mean([row["public_delta_1_minus_0"] for row in decisions]),
            "mean_truth_delta_1_minus_0": _mean([row["truth_delta_1_minus_0"] for row in decisions]),
            "selected_action1_epochs": sum(row["selected_action"] == 1 for row in decisions),
        },
        "event_candidate_opportunities": opportunity_summary,
        "realized_attempt_calibration": _summarize_attempts(attempt_rows),
        "cqf_isolated_vs_shared": _summarize_cqf(cqf),
        "contract_scope": {
            "paired_method_comparison": "valid only within the same namespace/tape deployment and common keyed randomness",
            "fixed_deployment_service_claim": "requires a preregistered coverage-admissible deployment; current probe A1 is outside the registered action menu's serviceable range",
            "cross_deployment_robustness": "must be a separate predefined deployment ensemble or stress sensitivity; do not pool it into controller value or screen seeds",
            "relative_no_harm": "a comparative constraint, not an absolute industrial SLA; common zero service can satisfy it",
        },
        "raw": {
            "decisions": decisions,
            "attempts": attempt_rows,
            "cqf": cqf,
            "runtime_diagnostics": diagnostics,
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    R.atomic_write(destination, output)
    print(json.dumps({
        "output": str(destination),
        "action01": output["action01_first_stage"],
        "cqf_all": output["cqf_isolated_vs_shared"].get("ALL"),
        "elapsed_seconds": output["elapsed_seconds"],
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
