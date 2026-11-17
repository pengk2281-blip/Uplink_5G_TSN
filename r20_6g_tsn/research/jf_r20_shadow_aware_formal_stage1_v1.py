"""Locked no-training Stage 1 runner for the virtual-shadow successor.

The module is inert without a separate hash-bound business authorization.
Tests use only namespaces containing ``TECH`` and never call ``execute``.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import multiprocessing
import sys
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from r20_6g_tsn.research import jf_r20_channel_aware_profile_formal_stage1_v1 as PARENT
from r20_6g_tsn.research import jf_r20_recurrent_multi_cg_e1_formal_v1 as ENDPOINT
from r20_6g_tsn.research import jf_r20_vq_stagea_message_kernel_v1_5_1 as BASE
from r20_6g_tsn.research import jf_r20_vq_stagea_service_contract_v1_2 as SOURCE
from r20_6g_tsn.research import jf_r20_vq_su_keyed_replay_preflight_v1 as KEYED
from r20_6g_tsn.research.jf_r20_channel_aware_channel_srs_kernel_v1 import keyed_uniform
from r20_6g_tsn.research.jf_r20_channel_aware_profile_comparator_repaired_v2 import (
    _future_periodic,
    _source_event_report_mean,
    score_action,
    select_certainty_equivalent,
)
from r20_6g_tsn.research.jf_r20_channel_aware_profile_e1_cost_preflight_v1 import (
    Request,
    action_vectors,
    pack_requests,
)
from r20_6g_tsn.research.jf_r20_channel_aware_profile_message_integration_v1 import (
    _eligible_candidates,
    load_floor_curves,
    profile_adapter,
    profile_metadata,
)
from r20_6g_tsn.research.jf_r20_channel_aware_profile_separability_v1 import tb_success
from r20_6g_tsn.research.jf_r20_provisioned_periodic_channel_v1 import (
    ProvisionedPeriodicChannelSrsKernel,
)
from r20_6g_tsn.research.jf_r20_shadow_aware_comparators_v1 import (
    select_shadow_ce,
    select_shadow_h2,
)
from r20_6g_tsn.research.jf_r20_virtual_gateway_shadow_v1 import VirtualGatewayShadow


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FORMAL = ROOT / "r20_6g_tsn/configs/jf_r20_shadow_aware_formal_stage1_v1.json"
DEFAULT_AUTHORIZATION = ROOT / "r20_6g_tsn/configs/jf_r20_shadow_aware_stage1_execution_authorization_v1.json"
DEFAULT_SUCCESSOR = ROOT / "r20_6g_tsn/configs/jf_r20_shadow_aware_e1_successor_contract_v1.json"


load = PARENT.load
sha256 = PARENT.sha256
atomic_write = PARENT.atomic_write


def validate_authorization(formal_path: Path, authorization_path: Path) -> dict[str, Any]:
    if not authorization_path.is_file():
        raise PermissionError("separate shadow-aware business authorization is absent")
    authorization = load(authorization_path)
    if not authorization.get("authorized") or authorization.get("scope") != "single_no_training_shadow_stage1":
        raise PermissionError("shadow Stage 1 authorization is absent or has the wrong scope")
    if authorization.get("formal_protocol_sha256") != sha256(formal_path):
        raise PermissionError("formal protocol hash mismatch")
    for relative, expected in authorization.get("bound_files", {}).items():
        path = ROOT / relative
        if not path.is_file() or sha256(path) != expected:
            raise PermissionError(f"bound file hash mismatch: {relative}")
    return authorization


def _ranking(values: Sequence[Any], key) -> tuple[int, ...]:
    return tuple(sorted(range(len(values)), key=lambda index: key(values[index], index), reverse=True))


def _summary_key(row: Mapping[str, Any], classes: Sequence[str], order: int) -> tuple[Any, ...]:
    summary = row["summary"]
    contributions = row["contributions"]
    rates = []
    timely_sum = 0
    total_sum = 0
    for class_id in classes:
        class_rows = contributions[class_id]
        timely_sum += sum(int(item[0]) for item in class_rows)
        total_sum += sum(int(item[1]) for item in class_rows)
        rates.append(float(summary[class_id]))
    return (
        float(timely_sum) / total_sum if total_sum else 0.0,
        min(rates),
        timely_sum,
        -int(order),
    )


def select_development_baseline(rows: Sequence[Mapping[str, Any]], classes: Sequence[str]) -> int:
    if not rows:
        raise ValueError("development rows must not be empty")
    return max(
        range(len(rows)),
        key=lambda index: _summary_key(rows[index], classes, index),
    )


def _mechanism_comparison(
    shadow: VirtualGatewayShadow,
    candidates,
    *,
    observation_tick: int,
    application_epoch: int,
    protocol: Mapping[str, Any],
    namespace: str,
    tape_index: int,
    decision_epoch: int,
    sample_count: int,
) -> dict[str, Any]:
    actions = action_vectors(protocol)
    independent = tuple(
        score_action(candidates, action, application_epoch, protocol) for action in actions
    )
    shadow_decision = select_shadow_ce(
        shadow,
        candidates,
        observation_tick=observation_tick,
        application_epoch=application_epoch,
        protocol=protocol,
        sample_count=sample_count,
        namespace=namespace,
        tape_index=tape_index,
        decision_epoch=decision_epoch,
    )
    independent_ranking = _ranking(independent, lambda value, index: value.key(index))
    shadow_ranking = _ranking(
        shadow_decision.action_scores, lambda value, index: value.key(index)
    )
    return {
        "epoch": decision_epoch,
        "independent_ranking": list(independent_ranking),
        "shadow_ranking": list(shadow_ranking),
        "ranking_changed": independent_ranking != shadow_ranking,
    }


def simulate_replay(
    namespace: str,
    tape_index: int,
    method: PARENT.MethodState,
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
    deployment: Mapping[str, Any],
    *,
    executor: Any | None = None,
    shadow_h2_selector=select_shadow_h2,
    shadow_factory=VirtualGatewayShadow,
    deadline_monotonic: float | None = None,
) -> tuple[BASE.SimulationResult, dict[str, Any]]:
    tape = KEYED.TapeRef(namespace, tape_index)
    periods = int(formal["execution"]["arrival_periods"])
    drain = int(formal["execution"]["drain_periods"])
    specs, ue_by_message = PARENT.build_specs_and_ues(
        tape, recurrent, arrival_family, formal["gates"]["classes"][-1], periods
    )
    adapter = profile_adapter()
    service = BASE.load_service_contract()
    messages = {spec.message_id: BASE._new_state(spec, adapter) for spec in specs}
    arrivals: dict[int, list[BASE.MessageState]] = {}
    for state in messages.values():
        arrivals.setdefault(state.spec.generation_tick // 30720, []).append(state)
    access_outcomes = KEYED.KeyedSuOutcomes(
        tape,
        recurrent["id"],
        Fraction(3, 4),
        Fraction(3, 4),
        {spec.message_id: spec.class_id for spec in specs},
    )
    kernel = ProvisionedPeriodicChannelSrsKernel(
        protocol, link, namespace, tape_index, deployment
    )
    shadow = shadow_factory(
        adapter,
        int(protocol["resource_and_time_geometry"]["cqf_phase_tick"]),
        payload_bytes=int(recurrent["fixed_model"]["payload_bytes"]),
    )
    actions = action_vectors(protocol)
    applied_action = int(method.static_action if method.static_action is not None else 0)
    last_srs_epoch: dict[str, int] = {}
    observations: dict[str, Any] = {}
    access_log: list[dict[str, Any]] = []
    data_log: list[dict[str, Any]] = []
    live: dict[str, BASE.MessageState] = {}
    decision_log: list[dict[str, Any]] = []
    mechanism: list[dict[str, Any]] = []
    pair_ends = tuple(int(value) for value in protocol["resource_and_time_geometry"]["pair_end_ticks"])
    processing = adapter["time_adapter"]["retained_m0_processing_ticks"]
    beta_family = next(
        row for row in recurrent["fixed_model"]["arrival_families"] if row["id"] == "BETA10000"
    )
    beta_profile = SOURCE.beta_subframe_probabilities(
        int(beta_family["alpha"]), int(beta_family["beta"]), int(beta_family["epochs"])
    )
    mechanism_epoch = int(
        formal["business_matrix"][
            "beta_probe" if arrival_family == "BETA10000" else "poisson_control"
        ]["mechanism_epoch"]
    )

    for epoch in range(periods + drain):
        if deadline_monotonic is not None and time.perf_counter() >= deadline_monotonic:
            raise TimeoutError("shadow replay hard deadline reached before epoch")
        epoch_start = epoch * 30720
        for state in arrivals.get(epoch, ()):
            live[state.spec.message_id] = state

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
        event_states.sort(key=lambda item: PARENT._event_srs_key(item[0], item[1], last_srs_epoch))
        for state, ue_id in event_states[: int(srs_population["event_allocation"]["maximum_event_ues_per_occasion"])]:
            observations[ue_id] = kernel.public_observation(ue_id, epoch)
            last_srs_epoch[ue_id] = epoch

        cb_start = epoch_start + 13168
        cb_end = epoch_start + 15360
        eligible_access = [
            state for state in live.values()
            if state.spec.kind == "event"
            and not state.reported
            and state.spec.generation_tick <= cb_start
            and not BASE._radio_parent_inactive(state, cb_start)
        ]
        assignments = {
            state.spec.message_id: access_outcomes.access_unit(
                state.spec.message_id, state.access_attempts, 40
            )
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
                "epoch": epoch,
                "message_id": mid,
                "attempt": attempt,
                "choice": choice,
                "physical_unit": choice // 10,
                "dmrs_choice": choice % 10,
                "singleton": singleton,
                "detected": detected,
            })

        first_start = epoch_start + pair_ends[0] - 2192
        candidates = _eligible_candidates(live, ue_by_message, first_start)
        requests = tuple(
            Request(item.pool, item.state.spec.deadline_tick, ordinal)
            for ordinal, item in enumerate(candidates)
        )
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
                curves[profile_id],
                10.0 * math.log10(sinr_linear),
                int(metadata[profile_id]["code_blocks"]),
            )
            draw = keyed_uniform(
                namespace, tape_index, "business-data", state.spec.message_id, attempt
            )
            success = draw < probability
            fragment.attempts += 1
            fragment.tx_end_tick = tx_end
            decode_tick = tx_end + int(processing["decode"])
            if success:
                fragment.acked = True
                fragment.ack_tick = decode_tick
                state.gateway_entry_tick = decode_tick + int(processing["radio_to_gateway_forward"])
                shadow.observe_confirmed_success(
                    state.spec, decode_tick=decode_tick, known_tick=decode_tick
                )
            elif fragment.attempts < int(service["wireless_service"]["max_attempts_per_tb"]):
                fragment.ready_tick = (
                    decode_tick + int(processing["feedback"]) + int(processing["ue_prepare"])
                )
            else:
                fragment.failed = True
            data_log.append({
                "epoch": epoch,
                "release_tick": decode_tick,
                "message_id": state.spec.message_id,
                "fragment": 0,
                "pool": candidate.pool,
                "profile_id": profile_id,
                "attempt": attempt,
                "success": success,
            })

        if epoch + 1 < periods + drain:
            if method.name == "fixed":
                selected = int(method.static_action)
            else:
                feedback = [row for row in data_log if int(row["epoch"]) == epoch]
                if method.olla is not None:
                    method.olla.update(feedback)
                    correction = method.olla.backoff_by_pool
                    corrected_prior = PARENT.prior_with_backoff(
                        prior_sinr,
                        float(correction["reported_event"]),
                        metadata,
                        curves,
                    )
                else:
                    correction = None
                    corrected_prior = prior_probabilities
                live = {
                    mid: state
                    for mid, state in live.items()
                    if not BASE._radio_parent_inactive(state, (epoch + 1) * 30720)
                }
                decision_view = dict(live)
                for state in arrivals.get(epoch + 1, ()):
                    if state.spec.kind == "periodic":
                        decision_view[state.spec.message_id] = state
                candidates_next = PARENT._candidate_view(
                    decision_view,
                    ue_by_message,
                    epoch + 1,
                    observations,
                    corrected_prior,
                    metadata,
                    curves,
                    correction,
                )
                if method.name in ("ce", "olla"):
                    selected = select_certainty_equivalent(
                        candidates_next, epoch + 1, protocol
                    )[0]
                elif method.name == "shadow_h2":
                    if deadline_monotonic is not None and time.perf_counter() >= deadline_monotonic:
                        raise TimeoutError("shadow replay hard deadline reached before H2 decision")
                    method.gamma_shape = 0.5 * method.gamma_shape + float(new_reports)
                    method.gamma_rate = 0.5 * method.gamma_rate + 1.0
                    posterior = method.gamma_shape / method.gamma_rate
                    source_mean = _source_event_report_mean(
                        beta_profile if arrival_family == "BETA10000" else (), epoch + 1
                    )
                    report_mean = max(posterior, source_mean)
                    future_periodic = _future_periodic(epoch, kernel, metadata, curves)
                    selected = shadow_h2_selector(
                        shadow,
                        candidates_next,
                        observation_tick=(epoch + 1) * 30720,
                        decision_epoch=epoch,
                        protocol=protocol,
                        adapter=adapter,
                        quantiles=tuple(formal["shadow_h2"]["belief_quantiles"]),
                        second_sample_count=int(formal["shadow_h2"]["second_stage_samples"]),
                        future_periodic=future_periodic,
                        event_report_mean=report_mean,
                        future_event_probabilities=prior_probabilities,
                        payload_bytes=int(recurrent["fixed_model"]["payload_bytes"]),
                        namespace=namespace,
                        tape_index=tape_index,
                        executor=executor,
                        **(
                            {"deadline_monotonic": deadline_monotonic}
                            if deadline_monotonic is not None
                            else {}
                        ),
                    ).action_index
                    if epoch == mechanism_epoch:
                        mechanism.append(_mechanism_comparison(
                            shadow,
                            candidates_next,
                            observation_tick=(epoch + 1) * 30720,
                            application_epoch=epoch + 1,
                            protocol=protocol,
                            namespace=namespace,
                            tape_index=tape_index,
                            decision_epoch=epoch,
                            sample_count=int(
                                formal["mechanism_diagnostic"]["shadow_ce_samples"]
                            ),
                        ))
                else:
                    raise ValueError(f"unknown method: {method.name}")
            decision_log.append({
                "epoch": epoch,
                "applied": applied_action,
                "selected_for_next": selected,
            })
            applied_action = selected
        live = {
            mid: state
            for mid, state in live.items()
            if not BASE._radio_parent_inactive(state, (epoch + 1) * 30720)
        }

    cqf_records, deliveries = BASE.schedule_cqf(
        messages,
        adapter,
        int(protocol["resource_and_time_geometry"]["cqf_phase_tick"]),
    )
    for message_id, delivery_tick in deliveries.items():
        messages[message_id].delivery_tick = delivery_tick
    result = BASE.SimulationResult(
        messages, tuple(cqf_records), tuple(access_log), tuple(data_log)
    )
    diagnostics = {
        "message_count": len(messages),
        "access_attempts": len(access_log),
        "data_attempts": len(data_log),
        "srs_observed_ues": len(last_srs_epoch),
        "decision_count": len(decision_log),
        "applied_action_trace": [row["applied"] for row in decision_log],
        "selected_action_trace": [row["selected_for_next"] for row in decision_log],
        "mechanism": mechanism,
        "actual_cqf_state_reads": 0,
    }
    return result, diagnostics


def method_spec(name: str, static_action: int | None = None) -> PARENT.MethodState:
    if name == "shadow_h2":
        return PARENT.MethodState(name)
    return PARENT.method_spec(name, static_action)


def _total_epoch_rows(contributions: Mapping[str, Sequence[Sequence[int]]], classes: Sequence[str]):
    length = len(contributions[classes[0]])
    return tuple(
        (
            sum(int(contributions[name][index][0]) for name in classes),
            sum(int(contributions[name][index][1]) for name in classes),
        )
        for index in range(length)
    )


def constrained_total_gate(
    candidate_rows: Sequence[Mapping[str, Any]],
    baseline_rows: Sequence[Mapping[str, Any]],
    formal: Mapping[str, Any],
    mechanism_rows: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    classes = tuple(formal["gates"]["classes"])
    candidate = {
        name: tuple(tuple(item) for row in candidate_rows for item in row["contributions"][name])
        for name in classes
    }
    baseline = {
        name: tuple(tuple(item) for row in baseline_rows for item in row["contributions"][name])
        for name in classes
    }
    candidate_tapes = [_total_epoch_rows(row["contributions"], classes) for row in candidate_rows]
    baseline_tapes = [_total_epoch_rows(row["contributions"], classes) for row in baseline_rows]
    lower = ENDPOINT.paired_moving_block_lower_bound(
        candidate_tapes,
        baseline_tapes,
        int(formal["gates"]["bootstrap_block_epochs"]),
        int(formal["gates"]["bootstrap_resamples"]),
        int(formal["gates"]["bootstrap_seed"]),
    )
    candidate_timely = sum(value[0] for rows in candidate.values() for value in rows)
    baseline_timely = sum(value[0] for rows in baseline.values() for value in rows)
    candidate_total = sum(value[1] for rows in candidate.values() for value in rows)
    baseline_total = sum(value[1] for rows in baseline.values() for value in rows)
    if candidate_total != baseline_total:
        raise AssertionError("paired methods changed generated-message denominators")
    total_gain = (candidate_timely - baseline_timely) / candidate_total
    class_losses = {}
    for name in classes:
        c_t, c_n = map(sum, zip(*candidate[name]))
        b_t, b_n = map(sum, zip(*baseline[name]))
        if c_n != b_n:
            raise AssertionError(f"class denominator changed: {name}")
        class_losses[name] = b_t / b_n - c_t / c_n if c_n else 0.0
    action_changed = any(
        left != right
        for candidate_row, baseline_row in zip(candidate_rows, baseline_rows)
        for left, right in zip(
            candidate_row["diagnostics"]["applied_action_trace"],
            baseline_row["diagnostics"]["applied_action_trace"],
        )
    )
    ranking_changed = any(
        item["ranking_changed"]
        for row in (mechanism_rows if mechanism_rows is not None else candidate_rows)
        for item in row["diagnostics"]["mechanism"]
    )
    checks = {
        "magnitude": total_gain >= float(formal["gates"]["absolute_total_timely_rate_gain"]),
        "confidence": lower > 0.0,
        "class_no_harm": all(
            loss <= float(formal["gates"]["maximum_class_timely_rate_loss"])
            for loss in class_losses.values()
        ),
        "action_changed": action_changed,
        "shadow_ranking_changed": ranking_changed,
    }
    return {
        "pass": all(checks.values()),
        "checks": checks,
        "total_timely_rate_gain": total_gain,
        "one_sided_95pct_lower_bound": lower,
        "class_rate_losses": class_losses,
    }


def execute(
    formal_path: Path = DEFAULT_FORMAL,
    authorization_path: Path = DEFAULT_AUTHORIZATION,
) -> dict[str, Any]:
    """Run once only after a separate authorization file has been issued."""

    formal = load(formal_path)
    authorization = validate_authorization(formal_path, authorization_path)
    started = time.perf_counter()
    protocol = load(PARENT.DEFAULT_PROTOCOL)
    amendment = load(PARENT.DEFAULT_AMENDMENT)
    srs_population = load(PARENT.DEFAULT_SRS_POPULATION)
    link = load(PARENT.DEFAULT_LINK)
    recurrent = load(PARENT.DEFAULT_RECURRENT)
    separability = load(PARENT.DEFAULT_SEPARABILITY)
    deployment = load(DEFAULT_SUCCESSOR)
    metadata = profile_metadata(separability, protocol)
    curves = load_floor_curves(metadata)
    prior_sinr, prior_probabilities = PARENT.fixed_population_prior(
        amendment, protocol, link, metadata, curves
    )
    checkpoint_dir = ROOT / formal["execution"]["checkpoint_directory"]
    identity = {
        "formal_sha256": sha256(formal_path),
        "authorization_sha256": sha256(authorization_path),
        "runner_sha256": sha256(Path(__file__).resolve()),
    }
    hard = float(formal["execution"]["hard_wall_clock_seconds"])
    reserve = float(formal["execution"]["atomic_replay_reserve_seconds"])

    def require_budget():
        if time.perf_counter() - started + reserve > hard:
            raise TimeoutError("shadow Stage 1 stopped before next atomic replay")

    executor = concurrent.futures.ProcessPoolExecutor(
        max_workers=int(formal["shadow_h2"]["parallel_workers"]),
        mp_context=multiprocessing.get_context("spawn"),
    )
    try:
        list(executor.map(int, range(int(formal["shadow_h2"]["parallel_workers"]))))

        def run_one(stage, namespace, tape, name, family, static_action=None):
            require_budget()
            key = PARENT.replay_key(stage, name, tape, static_action)
            row = PARENT.checkpointed_replay(
                checkpoint_dir,
                identity,
                key,
                lambda: simulate_replay(
                    namespace,
                    tape,
                    method_spec(name, static_action),
                    family,
                    formal,
                    protocol,
                    amendment,
                    srs_population,
                    link,
                    recurrent,
                    metadata,
                    curves,
                    prior_sinr,
                    prior_probabilities,
                    deployment,
                    executor=executor if name == "shadow_h2" else None,
                ),
            )
            print(json.dumps({"completed": key, "elapsed_seconds": time.perf_counter() - started}), flush=True)
            return row

        dev = formal["business_matrix"]["development"]
        development = []
        for action in range(9):
            row = run_one("development", dev["namespace"], int(dev["tapes"][0]), "fixed", "BETA10000", action)
            development.append({"method": "fixed", "static_action": action, **row})
        for name in ("ce", "olla_0.01", "olla_0.10"):
            row = run_one("development", dev["namespace"], int(dev["tapes"][0]), name, "BETA10000")
            development.append({"method": name, **row})
        fixed_index = select_development_baseline(development[:9], formal["gates"]["classes"])
        nonplanning = [development[fixed_index], *development[9:]]
        baseline = nonplanning[
            select_development_baseline(nonplanning, formal["gates"]["classes"])
        ]
        baseline_name = str(baseline["method"])
        baseline_action = baseline.get("static_action")

        stage_rows = {}
        for stage, family in (("beta_probe", "BETA10000"), ("poisson_control", "POISSON10")):
            cfg = formal["business_matrix"][stage]
            candidates, baselines = [], []
            for tape in cfg["tapes"]:
                candidates.append(run_one(stage, cfg["namespace"], int(tape), "shadow_h2", family))
                baselines.append(run_one(
                    stage,
                    cfg["namespace"],
                    int(tape),
                    baseline_name,
                    family,
                    int(baseline_action) if baseline_action is not None else None,
                ))
            stage_rows[stage] = {"shadow_h2": candidates, "baseline": baselines}
        gate = constrained_total_gate(
            stage_rows["beta_probe"]["shadow_h2"],
            stage_rows["beta_probe"]["baseline"],
            formal,
            [
                *stage_rows["beta_probe"]["shadow_h2"],
                *stage_rows["poisson_control"]["shadow_h2"],
            ],
        )
        decision = (
            "PASS_SHADOW_STAGE1_ADAPTIVE_VALUE__AUTHORIZE_SEPARATE_VQ_STAGE2_DESIGN"
            if gate["pass"]
            else "STOP_SHADOW_STAGE1_NO_PREREGISTERED_ADAPTIVE_VALUE__NO_VQ_NO_LEARNING"
        )
        result = {
            "schema": "jf-r20-shadow-aware-formal-stage1-v1",
            "decision": decision,
            "development": development,
            "frozen_primary_comparator": {
                "method": baseline_name,
                "static_action": baseline_action,
                "development_summary": baseline["summary"],
            },
            **stage_rows,
            "primary_gate": gate,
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
        atomic_write(ROOT / formal["execution"]["result_path"], result)
        return result
    finally:
        executor.shutdown(wait=True)


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--formal", type=Path, default=DEFAULT_FORMAL)
    parser.add_argument("--authorization", type=Path, default=DEFAULT_AUTHORIZATION)
    args = parser.parse_args(list(argv) if argv is not None else None)
    result = execute(args.formal, args.authorization)
    print(json.dumps({"decision": result["decision"], "gate": result["primary_gate"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
