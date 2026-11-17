"""Locked formal-runner kernels for recurrent multi-CG E1 Stage 1.

Only synthetic implementation preflight is executable while the machine
protocol keeps ``formal_execution_authorized`` false.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Sequence, Tuple

from r20_6g_tsn.research import jf_r20_recurrent_multi_cg_e1_comparators_v1 as C
from r20_6g_tsn.research import jf_r20_recurrent_multi_cg_e1_v1 as E1
from r20_6g_tsn.research import jf_r20_vq_su_keyed_replay_preflight_v1 as R
from r20_6g_tsn.research import jf_r20_vq_su_message_kernel_v1 as K


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROTOCOL = ROOT / "r20_6g_tsn/configs/jf_r20_recurrent_multi_cg_e1_formal_protocol_v1.json"
DEFAULT_AUTHORIZATION = ROOT / "r20_6g_tsn/configs/jf_r20_recurrent_multi_cg_e1_stage1_execution_authorization_v1.json"
DEFAULT_OUTPUT = ROOT / "r20_6g_tsn/artifacts/jf_r20_recurrent_multi_cg_e1_formal_runner_preflight_v1/preflight.json"


def load(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def generation_epoch_contributions(
    result: K.SimulationResult,
    epoch_ticks: int,
    arrival_periods: int,
) -> Dict[str, Tuple[Tuple[int, int], ...]]:
    """Return (timely,total) by message class and generation epoch."""
    rows: Dict[str, list[list[int]]] = {}
    for state in result.messages.values():
        epoch = state.spec.generation_tick // epoch_ticks
        if not 0 <= epoch < arrival_periods:
            raise AssertionError("message generation is outside the registered arrival horizon")
        class_rows = rows.setdefault(state.spec.class_id, [[0, 0] for _ in range(arrival_periods)])
        class_rows[epoch][1] += 1
        if state.delivery_tick is not None and state.delivery_tick <= state.spec.deadline_tick:
            class_rows[epoch][0] += 1
    return {
        class_id: tuple((timely, total) for timely, total in class_rows)
        for class_id, class_rows in sorted(rows.items())
    }


def aggregate_rate(rows: Sequence[Tuple[int, int]]) -> float:
    timely = sum(row[0] for row in rows)
    total = sum(row[1] for row in rows)
    if total == 0:
        raise ZeroDivisionError("registered endpoint has zero denominator")
    return timely / total


def paired_gain(
    candidate: Sequence[Tuple[int, int]],
    baseline: Sequence[Tuple[int, int]],
) -> Tuple[int, int, float]:
    if len(candidate) != len(baseline):
        raise ValueError("paired endpoint vectors have different horizons")
    if any(left[1] != right[1] for left, right in zip(candidate, baseline)):
        raise AssertionError("paired methods do not share the same generated-message denominator")
    timely_delta = sum(left[0] - right[0] for left, right in zip(candidate, baseline))
    denominator = sum(left[1] for left in candidate)
    if denominator == 0:
        raise ZeroDivisionError("paired endpoint has zero denominator")
    return timely_delta, denominator, timely_delta / denominator


def paired_moving_block_lower_bound(
    candidate_tapes: Sequence[Sequence[Tuple[int, int]]],
    baseline_tapes: Sequence[Sequence[Tuple[int, int]]],
    block_length: int,
    resamples: int,
    seed: int,
    alpha: float = 0.05,
) -> float:
    """One-sided percentile lower bound with blocks sampled within each tape."""
    if len(candidate_tapes) != len(baseline_tapes) or not candidate_tapes:
        raise ValueError("paired tape collections must be non-empty and equal length")
    horizons = {len(rows) for rows in candidate_tapes} | {len(rows) for rows in baseline_tapes}
    if len(horizons) != 1:
        raise ValueError("all paired tapes must share one horizon")
    horizon = horizons.pop()
    if horizon % block_length:
        raise ValueError("v1 bootstrap requires a block length dividing the horizon")
    for candidate, baseline in zip(candidate_tapes, baseline_tapes):
        if any(left[1] != right[1] for left, right in zip(candidate, baseline)):
            raise AssertionError("bootstrap pairs do not share denominators")
    blocks_per_tape = horizon // block_length
    rng = random.Random(seed)
    values = []
    for _ in range(resamples):
        delta = 0
        denominator = 0
        for candidate, baseline in zip(candidate_tapes, baseline_tapes):
            for _ in range(blocks_per_tape):
                block = rng.randrange(blocks_per_tape)
                start = block * block_length
                for offset in range(start, start + block_length):
                    delta += candidate[offset][0] - baseline[offset][0]
                    denominator += candidate[offset][1]
        values.append(delta / denominator)
    values.sort()
    return values[max(0, math_floor(alpha * resamples))]


def math_floor(value: float) -> int:
    # Kept local so the bootstrap kernel has no dependency beyond stdlib.
    return int(value // 1)


def relative_miss_reduction(candidate_rate: float, baseline_rate: float) -> float:
    baseline_miss = 1.0 - baseline_rate
    if baseline_miss <= 0:
        return 0.0 if candidate_rate <= baseline_rate else float("inf")
    return (candidate_rate - baseline_rate) / baseline_miss


def endpoint_gate(
    candidate: Mapping[str, Sequence[Tuple[int, int]]],
    baseline: Mapping[str, Sequence[Tuple[int, int]]],
    event_class: str,
    periodic_classes: Sequence[str],
    absolute_gain: float,
    relative_miss: float,
    periodic_loss: float,
    confidence_lower: float,
) -> Dict[str, Any]:
    event_candidate = aggregate_rate(candidate[event_class])
    event_baseline = aggregate_rate(baseline[event_class])
    event_gain = event_candidate - event_baseline
    periodic = {
        name: aggregate_rate(baseline[name]) - aggregate_rate(candidate[name])
        for name in periodic_classes
    }
    checks = {
        "absolute_event_gain": event_gain >= absolute_gain,
        "relative_miss_reduction": relative_miss_reduction(event_candidate, event_baseline) >= relative_miss,
        "periodic_protection": all(loss <= periodic_loss for loss in periodic.values()),
        "confidence": confidence_lower > 0.0,
    }
    return {
        "pass": all(checks.values()),
        "checks": checks,
        "event_candidate_rate": event_candidate,
        "event_baseline_rate": event_baseline,
        "event_gain": event_gain,
        "relative_miss_reduction": relative_miss_reduction(event_candidate, event_baseline),
        "periodic_rate_losses": periodic,
        "confidence_lower": confidence_lower,
    }


def endpoint_summary(contributions: Mapping[str, Sequence[Tuple[int, int]]]) -> Dict[str, float]:
    return {name: aggregate_rate(rows) for name, rows in sorted(contributions.items())}


def lexicographic_business_key(summary: Mapping[str, float], event_class: str, tie_index: int) -> Tuple[float, float, float, int]:
    periodic = tuple(float(summary[name]) for name in ("A0", "A1", "B0", "B1"))
    return float(summary[event_class]), min(periodic), sum(periodic), -int(tie_index)


def select_lexicographic_summary(
    rows: Sequence[Mapping[str, Any]],
    event_class: str,
) -> int:
    if not rows:
        raise ValueError("cannot select from an empty development table")
    return max(
        range(len(rows)),
        key=lambda index: lexicographic_business_key(rows[index]["summary"], event_class, index),
    )


def validate_split(protocol: Mapping[str, Any]) -> None:
    split = protocol["data_split"]
    named = {
        "development": set(split["development_tapes"]),
        "beta_probe": set(split["beta_probe_tapes"]),
        "poisson_control": set(split["poisson_control_tapes"]),
        "evaluation": set(split["evaluation_tapes"]),
        "confirmation": set(split["confirmation_tapes"]),
    }
    names = tuple(named)
    for index, left in enumerate(names):
        for right in names[index + 1:]:
            if named[left] & named[right]:
                raise AssertionError(f"data split overlap: {left} and {right}")
    namespaces = (
        split["development_namespace"],
        split["beta_probe_namespace"],
        split["poisson_control_namespace"],
    )
    if len(set(namespaces)) != len(namespaces):
        raise AssertionError("formal namespaces are not isolated")


@dataclass
class AtomicBudget:
    hard_seconds: float
    started: float

    @classmethod
    def start(cls, hard_seconds: float) -> "AtomicBudget":
        return cls(float(hard_seconds), time.perf_counter())

    def require_before_next_run(self) -> None:
        if time.perf_counter() - self.started >= self.hard_seconds:
            raise TimeoutError("formal Stage 1 wall-clock exhausted before an atomic replay")

    @property
    def elapsed(self) -> float:
        return time.perf_counter() - self.started


def _fresh_policy(
    name: str,
    cell: E1.CapacityCell,
    e1_config: Mapping[str, Any],
    actions: Sequence[E1.JointAction],
    static_action: int,
    arrival_family: str,
) -> E1.RecurrentPolicy:
    profile = C.beta_expected_counts(e1_config) if arrival_family == "BETA10000" else tuple()
    if name == "optimized_constant_static":
        return E1.StaticPolicy(static_action)
    if name == "source_model_phase_static":
        return C.structural_phase_static_policy(cell, e1_config, actions)
    if name == "ewma_mle":
        return C.EwmaMlePolicy(cell, profile=profile)
    if name == "discounted_gamma_poisson":
        return C.DiscountedGammaPoissonPolicy(cell, profile=profile)
    if name == "short_belief_mpc_h2":
        return C.ShortBeliefMpcPolicy(cell, profile=profile, use_vq=False)
    raise KeyError(f"unknown Stage 1 policy: {name}")


def _one_replay(
    budget: AtomicBudget,
    namespace: str,
    tape_index: int,
    cell: E1.CapacityCell,
    policy: E1.RecurrentPolicy,
    e1_config: Mapping[str, Any],
    base: Mapping[str, Any],
    actions: Sequence[E1.JointAction],
    arrival_family: str,
    event_class: str,
) -> Dict[str, Any]:
    budget.require_before_next_run()
    model = e1_config["fixed_model"]
    started = time.perf_counter()
    result, decisions = E1.simulate_policy(
        R.TapeRef(namespace, tape_index), cell, policy, e1_config, base, actions,
        arrival_family, event_class, int(model["arrival_periods_formal"]), int(model["drain_periods"]),
    )
    contributions = generation_epoch_contributions(
        result, int(base["time_and_endpoint"]["epoch_ticks"]), int(model["arrival_periods_formal"]),
    )
    return {
        "namespace": namespace,
        "tape": tape_index,
        "summary": endpoint_summary(contributions),
        "contributions": contributions,
        "decision_epochs": len(decisions),
        "wall_clock_seconds": time.perf_counter() - started,
    }


def _concat_contributions(rows: Sequence[Mapping[str, Any]], class_id: str) -> Tuple[Tuple[int, int], ...]:
    return tuple(
        pair
        for row in rows
        for pair in row["contributions"][class_id]
    )


def _checkpointed_replay(
    path: Path,
    identity: Mapping[str, Any],
    build: Any,
) -> Tuple[Dict[str, Any], bool]:
    """Load an exact replay or atomically persist it after full completion."""
    if path.exists():
        payload = load(path)
        if payload.get("identity") != dict(identity):
            raise AssertionError(f"checkpoint identity mismatch: {path}")
        return dict(payload["replay"]), True
    replay = build()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps({"identity": dict(identity), "replay": replay}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)
    return replay, False


def validate_authorization(protocol: Mapping[str, Any], protocol_path: Path, authorization_path: Path) -> Dict[str, Any]:
    authorization = load(authorization_path)
    if not bool(authorization.get("authorized")):
        raise PermissionError("Stage 1 authorization is not active")
    if authorization.get("protocol_id") != protocol.get("id"):
        raise PermissionError("authorization protocol id mismatch")
    if authorization.get("protocol_sha256") != E1.sha256(protocol_path):
        raise PermissionError("authorization protocol hash mismatch")
    allowed = authorization["allowed"]
    budget = protocol["cost_budget"]
    split = protocol["data_split"]
    checks = (
        int(allowed["maximum_complete_replays"]) == int(budget["stage_1_full_replays"]),
        float(allowed["hard_wall_clock_seconds"]) == float(budget["hard_wall_clock_seconds"]),
        int(allowed["development_tapes"]) == len(split["development_tapes"]),
        int(allowed["beta_probe_tapes"]) == len(split["beta_probe_tapes"]),
        int(allowed["poisson_control_tapes"]) == len(split["poisson_control_tapes"]),
    )
    if not all(checks):
        raise PermissionError("authorization scope does not match the frozen Stage 1 protocol")
    return authorization


def execute_stage1(
    protocol_path: Path = DEFAULT_PROTOCOL,
    authorization_path: Path | None = None,
    checkpoint_dir: Path | None = None,
) -> Dict[str, Any]:
    protocol = load(protocol_path)
    validate_split(protocol)
    if authorization_path is None:
        raise PermissionError("formal recurrent Stage 1 requires an explicit bound authorization receipt")
    authorization = validate_authorization(protocol, protocol_path, authorization_path)
    if checkpoint_dir is None:
        raise PermissionError("formal recurrent Stage 1 requires an explicit checkpoint directory")
    expected_checkpoint = ROOT / authorization.get("checkpoint_directory", "")
    if not authorization.get("checkpoint_directory") or checkpoint_dir.resolve() != expected_checkpoint.resolve():
        raise PermissionError("checkpoint directory does not match the authorization receipt")
    e1_path = ROOT / protocol["parents"][0]
    e1_config = E1.load(e1_path)
    _, base, _ = E1.base_contract(e1_config)
    cell_map = {cell.cell_id: cell for cell in E1.capacity_cells(e1_config)}
    cells = [cell_map[row["id"]] for row in protocol["primary_cells"]]
    split = protocol["data_split"]
    primary = protocol["stage_1_problem_suitability"]
    gate_spec = protocol["primary_endpoints_and_gate"]
    attempt_limit = min(
        float(protocol["cost_budget"]["hard_wall_clock_seconds"]),
        float(authorization["allowed"].get(
            "attempt_wall_clock_seconds", protocol["cost_budget"]["hard_wall_clock_seconds"],
        )),
    )
    budget = AtomicBudget.start(attempt_limit)
    completed_replays = 0
    new_replays = 0
    reused_replays = 0
    development: Dict[str, Any] = {}
    beta_probe: Dict[str, Any] = {}
    poisson_control: Dict[str, Any] = {}
    try:
        for cell in cells:
            actions = E1.candidate_actions(cell, e1_config)
            cell_key = cell.cell_id.replace(":", "__")

            def replay_for(
                stage: str,
                method: str,
                tape_index: int,
                policy: E1.RecurrentPolicy,
                arrival_family: str,
                event_class: str,
                action_index: int | None = None,
            ) -> Dict[str, Any]:
                nonlocal completed_replays, new_replays, reused_replays
                namespace_key = {
                    "development": split["development_namespace"],
                    "beta_probe": split["beta_probe_namespace"],
                    "poisson_control": split["poisson_control_namespace"],
                }[stage]
                identity = {
                    "protocol_sha256": E1.sha256(protocol_path),
                    "parent_e1_sha256": E1.sha256(e1_path),
                    "cell": cell.cell_id,
                    "stage": stage,
                    "method": method,
                    "tape": int(tape_index),
                    "action_index": action_index,
                    "arrival_family": arrival_family,
                    "event_class": event_class,
                }
                file_name = f"{method}__tape_{int(tape_index)}"
                if action_index is not None:
                    file_name += f"__action_{action_index}"
                replay, reused = _checkpointed_replay(
                    checkpoint_dir / cell_key / stage / f"{file_name}.json",
                    identity,
                    lambda: _one_replay(
                        budget, namespace_key, int(tape_index), cell, policy, e1_config,
                        base, actions, arrival_family, event_class,
                    ),
                )
                completed_replays += 1
                reused_replays += int(reused)
                new_replays += int(not reused)
                return replay

            dev_rows = []
            for action_index in range(len(actions)):
                replay = replay_for(
                    "development", "constant_static", int(split["development_tapes"][0]),
                    E1.StaticPolicy(action_index), str(primary["primary_arrival_family"]),
                    str(primary["primary_event_class"]), action_index,
                )
                replay["action"] = action_index
                dev_rows.append(replay)
            metrics = (str(primary["primary_event_class"]), "A0", "A1", "B0", "B1")
            pareto = C.pareto_indices([row["summary"] for row in dev_rows], metrics)
            constant_row_index = select_lexicographic_summary(dev_rows, str(primary["primary_event_class"]))
            constant_action = int(dev_rows[constant_row_index]["action"])
            phase_replay = replay_for(
                "development", "source_model_phase_static", int(split["development_tapes"][0]),
                C.structural_phase_static_policy(cell, e1_config, actions),
                str(primary["primary_arrival_family"]), str(primary["primary_event_class"]),
            )
            static_candidates = (
                {"name": "optimized_constant_static", "summary": dev_rows[constant_row_index]["summary"]},
                {"name": "source_model_phase_static", "summary": phase_replay["summary"]},
            )
            primary_static_index = select_lexicographic_summary(static_candidates, str(primary["primary_event_class"]))
            primary_static = static_candidates[primary_static_index]["name"]
            development[cell.cell_id] = {
                "constant_action": constant_action,
                "constant_pareto_actions": [int(dev_rows[index]["action"]) for index in pareto],
                "phase_action_by_bin": list(C.structural_phase_static_policy(cell, e1_config, actions).action_by_bin),
                "primary_static": primary_static,
                "constant_summaries": [
                    {"action": row["action"], "summary": row["summary"], "wall_clock_seconds": row["wall_clock_seconds"]}
                    for row in dev_rows
                ],
                "phase_summary": phase_replay["summary"],
            }
            beta_probe[cell.cell_id] = {}
            for method in (
                "optimized_constant_static", "source_model_phase_static", "ewma_mle",
                "discounted_gamma_poisson", "short_belief_mpc_h2",
            ):
                method_rows = []
                for tape_index in split["beta_probe_tapes"]:
                    method_rows.append(replay_for(
                        "beta_probe", method, int(tape_index),
                        _fresh_policy(method, cell, e1_config, actions, constant_action, str(primary["primary_arrival_family"])),
                        str(primary["primary_arrival_family"]), str(primary["primary_event_class"]),
                    ))
                beta_probe[cell.cell_id][method] = method_rows
            poisson_control[cell.cell_id] = {}
            stationary = primary["stationary_control"]
            for method in (
                "optimized_constant_static", "ewma_mle", "discounted_gamma_poisson", "short_belief_mpc_h2",
            ):
                method_rows = []
                for tape_index in split["poisson_control_tapes"]:
                    method_rows.append(replay_for(
                        "poisson_control", method, int(tape_index),
                        _fresh_policy(method, cell, e1_config, actions, constant_action, str(stationary["arrival_family"])),
                        str(stationary["arrival_family"]), str(stationary["event_class"]),
                    ))
                poisson_control[cell.cell_id][method] = method_rows
    except TimeoutError as error:
        return {
            "id": protocol["id"],
            "decision": "INDETERMINATE_BUDGET_STOP",
            "error": str(error),
            "completed_replays": completed_replays,
            "new_replays": new_replays,
            "reused_replays": reused_replays,
            "wall_clock_seconds": budget.elapsed,
            "development": development,
            "beta_probe": beta_probe,
            "poisson_control": poisson_control,
            "training_updates": 0,
            "evaluation_or_confirmation_accesses": 0,
        }

    cell_gates = {}
    event_class = str(primary["primary_event_class"])
    periodic = ("A0", "A1", "B0", "B1")
    for cell in cells:
        cell_id = cell.cell_id
        baseline_name = development[cell_id]["primary_static"]
        candidate_rows = beta_probe[cell_id]["short_belief_mpc_h2"]
        baseline_rows = beta_probe[cell_id][baseline_name]
        confidence = paired_moving_block_lower_bound(
            [row["contributions"][event_class] for row in candidate_rows],
            [row["contributions"][event_class] for row in baseline_rows],
            int(gate_spec["bootstrap_block_length_epochs"]),
            int(gate_spec["bootstrap_resamples"]),
            int(gate_spec["bootstrap_seed"]),
        )
        candidate = {name: _concat_contributions(candidate_rows, name) for name in (event_class, *periodic)}
        baseline = {name: _concat_contributions(baseline_rows, name) for name in (event_class, *periodic)}
        cell_gates[cell_id] = endpoint_gate(
            candidate, baseline, event_class, periodic,
            float(gate_spec["absolute_event_rate_gain"]),
            float(gate_spec["relative_event_miss_reduction"]),
            float(gate_spec["periodic_rate_loss_max"]),
            confidence,
        )
        cell_gates[cell_id]["baseline"] = baseline_name
    return {
        "id": protocol["id"],
        "decision": (
            "PASS_STAGE1_ADAPTIVE_VALUE__ALLOW_SEPARATELY_AUTHORIZED_VQ_STAGE"
            if all(row["pass"] for row in cell_gates.values())
            else "STOP_STAGE1_NO_PREREGISTERED_ADAPTIVE_VALUE__NO_VQ_OR_LEARNING"
        ),
        "completed_replays": completed_replays,
        "new_replays": new_replays,
        "reused_replays": reused_replays,
        "checkpoint_directory": str(checkpoint_dir.relative_to(ROOT)),
        "wall_clock_seconds": budget.elapsed,
        "cell_gates": cell_gates,
        "development": development,
        "beta_probe": beta_probe,
        "poisson_control": poisson_control,
        "diagnostic_ceilings_executed": False,
        "training_updates": 0,
        "evaluation_or_confirmation_accesses": 0,
        "reproducibility": {
            "protocol": str(protocol_path.relative_to(ROOT)),
            "protocol_sha256": E1.sha256(protocol_path),
            "parent_e1_config": str(e1_path.relative_to(ROOT)),
            "parent_e1_config_sha256": E1.sha256(e1_path),
            "script": str(Path(__file__).resolve().relative_to(ROOT)),
            "script_sha256": E1.sha256(Path(__file__).resolve()),
            "authorization": str(authorization_path.relative_to(ROOT)),
            "authorization_sha256": E1.sha256(authorization_path),
            "authorization_id": authorization["id"],
        },
    }


def _synthetic_result() -> K.SimulationResult:
    messages = {}
    for epoch, delivered in enumerate((True, False, True, True)):
        spec = K.MessageSpec(f"e:{epoch}", "E2", "event", epoch * 10, epoch * 10 + 20, 20, 1)
        state = K.MessageState(spec, [], delivery_tick=spec.deadline_tick if delivered else None)
        messages[spec.message_id] = state
    for epoch in range(4):
        spec = K.MessageSpec(f"p:{epoch}", "A0", "periodic", epoch * 10, epoch * 10 + 10, 20, 1)
        state = K.MessageState(spec, [], delivery_tick=spec.deadline_tick)
        messages[spec.message_id] = state
    return K.SimulationResult(messages, tuple(), tuple(), tuple())


def run_preflight(protocol_path: Path = DEFAULT_PROTOCOL) -> Dict[str, Any]:
    protocol = load(protocol_path)
    validate_split(protocol)
    contributions = generation_epoch_contributions(_synthetic_result(), 10, 4)
    if contributions["E2"] != ((1, 1), (0, 1), (1, 1), (1, 1)):
        raise AssertionError("generation-epoch endpoint attribution failed")
    candidate = ((1, 1), (1, 1), (1, 1), (1, 1))
    baseline = contributions["E2"]
    delta, denominator, gain = paired_gain(candidate, baseline)
    lower = paired_moving_block_lower_bound((candidate,), (baseline,), 2, 100, 20261024)
    if (delta, denominator, gain) != (1, 4, 0.25) or lower < 0.0:
        raise AssertionError("paired endpoint or bootstrap kernel failed")
    e1_config = E1.load(ROOT / protocol["parents"][0])
    _, base, _ = E1.base_contract(e1_config)
    cell = next(cell for cell in E1.capacity_cells(e1_config) if cell.cell_id == protocol["primary_cells"][0]["id"])
    actions = E1.candidate_actions(cell, e1_config)
    smoke_rows = []
    for name, policy in (
        ("static", E1.StaticPolicy(0)),
        ("ewma", C.EwmaMlePolicy(cell)),
    ):
        result, decisions = E1.simulate_policy(
            R.TapeRef("JF_R20_FORMAL_RUNNER_END_TO_END_SMOKE", 0), cell, policy,
            e1_config, base, actions, "POISSON10", "E2", 4, 2,
        )
        smoke_rows.append((name, generation_epoch_contributions(
            result, int(base["time_and_endpoint"]["epoch_ticks"]), 4,
        ), len(decisions)))
    smoke_gate = endpoint_gate(
        smoke_rows[1][1], smoke_rows[0][1], "E2", ("A0", "A1", "B0", "B1"),
        -1.0, -1.0, 1.0, 0.001,
    )
    if any(row[2] != 6 for row in smoke_rows) or not isinstance(smoke_gate.get("pass"), bool):
        raise AssertionError("end-to-end formal runner smoke failed")
    if protocol["execution"]["formal_execution_authorized"]:
        raise AssertionError("synthetic preflight must not unlock formal execution")
    return {
        "id": protocol["id"],
        "decision": "PASS_LOCKED_FORMAL_RUNNER_KERNEL_PREFLIGHT__FORMAL_STAGE1_NOT_EXECUTED",
        "scope": "synthetic implementation evidence only; no formal development, probe, control, evaluation or confirmation tape accessed",
        "checks": {
            "generation_epoch_attribution": True,
            "complete_message_ack_cqf_deadline_rule": True,
            "paired_denominator_identity": True,
            "moving_block_bootstrap_deterministic": True,
            "split_and_namespace_isolation": True,
            "atomic_budget_guard_available": True,
            "end_to_end_simulation_attribution_and_gate": True,
            "formal_execution_authorized": False,
        },
        "synthetic": {"event_delta": delta, "denominator": denominator, "gain": gain, "bootstrap_lower": lower},
        "accesses": {
            "development": 0,
            "beta_probe": 0,
            "poisson_control": 0,
            "evaluation": 0,
            "confirmation": 0,
            "training_updates": 0,
        },
        "reproducibility": {
            "protocol": str(protocol_path.relative_to(ROOT)),
            "protocol_sha256": E1.sha256(protocol_path),
            "script": str(Path(__file__).resolve().relative_to(ROOT)),
            "script_sha256": E1.sha256(Path(__file__).resolve()),
        },
    }


def run_formal(
    protocol_path: Path = DEFAULT_PROTOCOL,
    authorization_path: Path | None = None,
    checkpoint_dir: Path | None = None,
) -> Dict[str, Any]:
    return execute_stage1(protocol_path, authorization_path, checkpoint_dir)


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--formal", action="store_true")
    parser.add_argument("--authorization", type=Path)
    parser.add_argument("--checkpoint-dir", type=Path)
    args = parser.parse_args(list(argv) if argv is not None else None)
    result = (
        run_formal(
            args.protocol.resolve(),
            args.authorization.resolve() if args.authorization is not None else None,
            args.checkpoint_dir.resolve() if args.checkpoint_dir is not None else None,
        )
        if args.formal else run_preflight(args.protocol.resolve())
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "decision": result["decision"],
        "accesses": result.get("accesses"),
        "completed_replays": result.get("completed_replays"),
        "wall_clock_seconds": result.get("wall_clock_seconds"),
        "cell_gates": result.get("cell_gates"),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
