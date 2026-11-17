"""Locked no-training conditional-VQ business comparison.

The runner is inert without a separate hash-bound authorization.  Its only
dynamic methods are matched one-step CE arms; VQ changes class weights, not
information, actions, scenarios or the virtual-CQF transition model.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
import time
from typing import Any, Iterable, Mapping, Sequence

from r20_6g_tsn.research import jf_r20_recurrent_multi_cg_e1_formal_v1 as ENDPOINT
from r20_6g_tsn.research import jf_r20_shadow_aware_formal_stage1_v1 as FORMAL
from r20_6g_tsn.research import jf_r20_shadow_aware_formal_stage1_v2 as ATOMIC
from r20_6g_tsn.research import jf_r20_shadow_aware_locked_runner_preflight_v1 as LOCKED
from r20_6g_tsn.research import jf_r20_vq_stagea_service_contract_v1_2 as SOURCE
from r20_6g_tsn.research.jf_r20_shadow_vq_cost_matched_ce_v1 import (
    CostMatchedCeSelector,
)
from r20_6g_tsn.research.jf_r20_virtual_gateway_shadow_v2 import (
    IncrementalVirtualGatewayShadow,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROTOCOL = ROOT / "r20_6g_tsn/configs/jf_r20_shadow_vq_formal_stage1_v1.json"
DEFAULT_AUTHORIZATION = ROOT / "r20_6g_tsn/configs/jf_r20_shadow_vq_stage1_execution_authorization_v1.json"

load = FORMAL.load
sha256 = FORMAL.sha256
atomic_write = FORMAL.atomic_write


def validate_authorization(protocol_path: Path, authorization_path: Path) -> dict[str, Any]:
    if not authorization_path.is_file():
        raise PermissionError("conditional-VQ business authorization is absent")
    authorization = load(authorization_path)
    if not authorization.get("authorized") or authorization.get("scope") != "single_no_training_shadow_vq_stage1_1800s":
        raise PermissionError("conditional-VQ authorization has the wrong scope")
    if authorization.get("formal_protocol_sha256") != sha256(protocol_path):
        raise PermissionError("conditional-VQ protocol hash mismatch")
    for relative, expected in authorization.get("bound_files", {}).items():
        path = ROOT / relative
        if not path.is_file() or sha256(path) != expected:
            raise PermissionError(f"conditional-VQ bound file mismatch: {relative}")
    allowed = authorization.get("allowed", {})
    if int(allowed.get("maximum_complete_replays", -1)) != 31:
        raise PermissionError("authorization must bind at most 31 complete replays")
    if int(allowed.get("hard_wall_clock_seconds", -1)) != 1800:
        raise PermissionError("authorization must bind the 1800 second wall")
    if int(allowed.get("training_updates", -1)) != 0:
        raise PermissionError("training is forbidden")
    return authorization


def _rate(row: Mapping[str, Any], class_id: str) -> float:
    values = row["contributions"][class_id]
    timely = sum(int(item[0]) for item in values)
    total = sum(int(item[1]) for item in values)
    return timely / total if total else 0.0


def _total_rate(rows: Sequence[Mapping[str, Any]]) -> float:
    timely = total = 0
    for row in rows:
        for values in row["contributions"].values():
            timely += sum(int(item[0]) for item in values)
            total += sum(int(item[1]) for item in values)
    return timely / total if total else 0.0


def _class_rate(rows: Sequence[Mapping[str, Any]], class_id: str) -> float:
    timely = sum(int(item[0]) for row in rows for item in row["contributions"][class_id])
    total = sum(int(item[1]) for row in rows for item in row["contributions"][class_id])
    return timely / total if total else 0.0


def _total_epoch_rows(row: Mapping[str, Any], classes: Sequence[str]) -> tuple[tuple[int, int], ...]:
    length = len(row["contributions"][classes[0]])
    return tuple(
        (
            sum(int(row["contributions"][name][index][0]) for name in classes),
            sum(int(row["contributions"][name][index][1]) for name in classes),
        )
        for index in range(length)
    )


def _class_epoch_rows(row: Mapping[str, Any], class_id: str) -> tuple[tuple[int, int], ...]:
    return tuple(tuple(int(value) for value in item) for item in row["contributions"][class_id])


def development_targets(fixed_row: Mapping[str, Any], classes: Sequence[str], tolerance: float) -> dict[str, float]:
    return {name: max(0.0, _rate(fixed_row, name) - float(tolerance)) for name in classes}


def select_vq_development(
    candidates: Sequence[Mapping[str, Any]],
    fixed_row: Mapping[str, Any],
    classes: Sequence[str],
    tolerance: float,
) -> int | None:
    eligible = []
    for index, row in enumerate(candidates):
        losses = {name: _rate(fixed_row, name) - _rate(row, name) for name in classes}
        if all(value <= float(tolerance) for value in losses.values()):
            eligible.append(index)
    if not eligible:
        return None
    return max(
        eligible,
        key=lambda index: (
            _total_rate([candidates[index]]),
            float(candidates[index]["utility_v"]),
            -index,
        ),
    )


def primary_gate(
    fixed_rows: Sequence[Mapping[str, Any]],
    no_vq_rows: Sequence[Mapping[str, Any]],
    vq_rows: Sequence[Mapping[str, Any]],
    protocol: Mapping[str, Any],
) -> dict[str, Any]:
    gates = protocol["gates"]
    classes = tuple(gates["classes"])
    event = str(gates["event_class"])
    if not (len(fixed_rows) == len(no_vq_rows) == len(vq_rows) and fixed_rows):
        raise ValueError("primary rows must be paired and non-empty")
    for fixed, no_vq, vq in zip(fixed_rows, no_vq_rows, vq_rows):
        for name in classes:
            denominators = [
                tuple(int(item[1]) for item in row["contributions"][name])
                for row in (fixed, no_vq, vq)
            ]
            if denominators[0] != denominators[1] or denominators[0] != denominators[2]:
                raise AssertionError(f"paired denominator mismatch for {name}")
    block = int(gates["bootstrap_block_epochs"])
    resamples = int(gates["bootstrap_resamples"])
    e2_lower = ENDPOINT.paired_moving_block_lower_bound(
        [_class_epoch_rows(row, event) for row in vq_rows],
        [_class_epoch_rows(row, event) for row in no_vq_rows],
        block, resamples, int(gates["bootstrap_seed_e2"]),
    )
    total_lower = ENDPOINT.paired_moving_block_lower_bound(
        [_total_epoch_rows(row, classes) for row in vq_rows],
        [_total_epoch_rows(row, classes) for row in fixed_rows],
        block, resamples, int(gates["bootstrap_seed_total"]),
    )
    fixed_total = _total_rate(fixed_rows)
    no_vq_total = _total_rate(no_vq_rows)
    vq_total = _total_rate(vq_rows)
    no_vq_gain = no_vq_total - fixed_total
    vq_gain = vq_total - fixed_total
    retention = vq_gain / no_vq_gain if no_vq_gain > 0.0 else None
    class_losses = {
        name: _class_rate(fixed_rows, name) - _class_rate(vq_rows, name)
        for name in classes
    }
    event_gain = _class_rate(vq_rows, event) - _class_rate(no_vq_rows, event)
    action_changed = any(
        left != right
        for vq, no_vq in zip(vq_rows, no_vq_rows)
        for left, right in zip(
            vq["diagnostics"]["applied_action_trace"],
            no_vq["diagnostics"]["applied_action_trace"],
        )
    )
    ranking_changed = any(
        bool(value)
        for row in vq_rows
        for value in row["diagnostics"]["matched_ce"]["debt_ranking_change_trace"]
    )
    checks = {
        "class_no_harm_vs_fixed": all(
            loss <= float(gates["maximum_class_timely_rate_loss_vs_fixed"])
            for loss in class_losses.values()
        ),
        "vq_e2_gain_vs_no_vq": event_gain >= float(gates["vq_e2_gain_vs_no_vq_minimum"]),
        "vq_e2_confidence": e2_lower > 0.0,
        "vq_total_confidence_vs_fixed": total_lower > 0.0,
        "no_vq_positive_total_gain_vs_fixed": no_vq_gain > 0.0,
        "positive_gain_retention": (
            retention is not None
            and retention >= float(gates["minimum_fraction_of_positive_no_vq_total_gain_retained"])
        ),
        "action_changed": action_changed,
        "debt_ranking_changed": ranking_changed,
    }
    return {
        "pass": all(checks.values()),
        "checks": checks,
        "fixed_total_timely_rate": fixed_total,
        "no_vq_total_timely_rate": no_vq_total,
        "vq_total_timely_rate": vq_total,
        "no_vq_total_gain_vs_fixed": no_vq_gain,
        "vq_total_gain_vs_fixed": vq_gain,
        "positive_no_vq_gain_retained_fraction": retention,
        "vq_e2_gain_vs_no_vq": event_gain,
        "vq_e2_gain_one_sided_95pct_lower_bound": e2_lower,
        "vq_total_gain_vs_fixed_one_sided_95pct_lower_bound": total_lower,
        "class_rate_losses_vs_fixed": class_losses,
    }


def _selector(
    protocol: Mapping[str, Any], arrival_family: str, use_vq: bool,
    utility_v: float, targets: Mapping[str, float], beta_expected: Sequence[float],
    adapter: Mapping[str, Any], payload_bytes: int,
) -> CostMatchedCeSelector:
    return CostMatchedCeSelector(
        targets=targets,
        utility_v=float(utility_v),
        arrival_family=arrival_family,
        sample_count=int(protocol["method_contract"]["sample_count"]),
        adapter=adapter,
        payload_bytes=int(payload_bytes),
        use_vq=bool(use_vq),
        beta_expected_arrivals=beta_expected,
        share_reconstruction=True,
    )


def execute(
    protocol_path: Path = DEFAULT_PROTOCOL,
    authorization_path: Path = DEFAULT_AUTHORIZATION,
) -> dict[str, Any]:
    protocol = load(protocol_path)
    authorization = validate_authorization(protocol_path, authorization_path)
    dependencies = LOCKED._dependencies()
    adapter = FORMAL.profile_adapter()
    payload_bytes = int(dependencies[4]["fixed_model"]["payload_bytes"])
    beta_expected = tuple(10000.0 * value for value in SOURCE.beta_subframe_probabilities(3, 4, 1000))
    started = time.perf_counter()
    hard_deadline = started + float(protocol["execution"]["hard_wall_clock_seconds"])
    work_deadline = hard_deadline - float(protocol["execution"]["cooperative_shutdown_guard_seconds"])
    checkpoint_dir = ROOT / protocol["execution"]["checkpoint_directory"]
    identity = {
        "protocol_sha256": sha256(protocol_path),
        "authorization_sha256": sha256(authorization_path),
        "runner_sha256": sha256(Path(__file__).resolve()),
        "comparator_sha256": sha256(ROOT / "r20_6g_tsn/research/jf_r20_shadow_vq_cost_matched_ce_v1.py"),
        "shadow_sha256": sha256(ROOT / "r20_6g_tsn/research/jf_r20_virtual_gateway_shadow_v2.py"),
    }

    def check_deadline(label: str) -> None:
        if time.perf_counter() >= work_deadline:
            raise TimeoutError(f"conditional-VQ work deadline reached {label}")

    def run_fixed(stage: str, namespace: str, tape: int, family: str, action: int):
        check_deadline("before fixed replay")
        key = FORMAL.PARENT.replay_key(stage, "fixed", tape, action)
        return ATOMIC.checkpointed_replay(
            checkpoint_dir, identity, key, work_deadline,
            lambda: FORMAL.simulate_replay(
                namespace, tape, FORMAL.method_spec("fixed", action), family, protocol,
                dependencies[0], dependencies[1], dependencies[2], dependencies[3],
                dependencies[4], dependencies[6], dependencies[7], dependencies[8],
                dependencies[9], dependencies[5],
                shadow_factory=IncrementalVirtualGatewayShadow,
                deadline_monotonic=work_deadline,
            ),
        )

    def run_dynamic(
        stage: str, namespace: str, tape: int, family: str, label: str,
        use_vq: bool, utility_v: float, targets: Mapping[str, float],
    ):
        check_deadline("before dynamic replay")
        key = FORMAL.PARENT.replay_key(stage, label, tape)
        selector = _selector(
            protocol, family, use_vq, utility_v, targets, beta_expected,
            adapter, payload_bytes,
        )

        def simulate():
            result, diagnostics = FORMAL.simulate_replay(
                namespace, tape, FORMAL.method_spec("shadow_h2"), family, protocol,
                dependencies[0], dependencies[1], dependencies[2], dependencies[3],
                dependencies[4], dependencies[6], dependencies[7], dependencies[8],
                dependencies[9], dependencies[5],
                shadow_h2_selector=selector,
                shadow_factory=IncrementalVirtualGatewayShadow,
                deadline_monotonic=work_deadline,
            )
            diagnostics["matched_ce"] = {
                "use_vq": bool(use_vq),
                "utility_v": float(utility_v),
                "targets": dict(targets),
                "selector_calls": selector.calls,
                "max_debt_seen": selector.max_debt_seen,
                "debt_ranking_change_trace": list(selector.debt_ranking_change_trace),
            }
            return result, diagnostics

        return ATOMIC.checkpointed_replay(
            checkpoint_dir, identity, key, work_deadline, simulate
        )

    completed = 0
    try:
        dev = protocol["business_matrix"]["development"]
        fixed_rows = []
        for action in dev["fixed_actions"]:
            row = run_fixed("development", dev["namespace"], int(dev["tapes"][0]), "BETA10000", int(action))
            fixed_rows.append({"method": "fixed", "static_action": int(action), **row})
            completed += 1
            print(json.dumps({"completed_replays": completed, "key": f"development-fixed-a{action}"}), flush=True)
        classes = tuple(protocol["gates"]["classes"])
        fixed_index = FORMAL.select_development_baseline(fixed_rows, classes)
        fixed = fixed_rows[fixed_index]
        tolerance = float(protocol["gates"]["maximum_class_timely_rate_loss_vs_fixed"])
        targets = development_targets(fixed, classes, tolerance)
        no_vq_dev = run_dynamic(
            "development", dev["namespace"], int(dev["tapes"][0]), "BETA10000",
            "no_vq_ce", False, 5.0, targets,
        )
        completed += 1
        vq_development = []
        for utility_v in protocol["method_contract"]["utility_v_candidates"]:
            row = run_dynamic(
                "development", dev["namespace"], int(dev["tapes"][0]), "BETA10000",
                f"vq_ce_v{utility_v:g}", True, float(utility_v), targets,
            )
            vq_development.append({"method": "vq_ce", "utility_v": float(utility_v), **row})
            completed += 1
        selected_index = select_vq_development(vq_development, fixed, classes, tolerance)
        development = {
            "fixed_candidates": fixed_rows,
            "frozen_fixed_action": int(fixed["static_action"]),
            "targets": targets,
            "no_vq": no_vq_dev,
            "vq_candidates": vq_development,
            "selected_vq_index": selected_index,
        }
        if selected_index is None:
            result = {
                "schema": "jf-r20-shadow-vq-formal-stage1-v1",
                "decision": "STOP_DEVELOPMENT_NO_VQ_CANDIDATE_SATISFIES_FIVE_CLASS_PROTECTION__NO_PRIMARY_ACCESS",
                "development": development,
                "execution": {"complete_replays": completed, "elapsed_seconds": time.perf_counter() - started, "training_updates": 0},
                "reproducibility": {**identity, "authorization_id": authorization["id"]},
            }
            atomic_write(ROOT / protocol["execution"]["result_path"], result)
            return result
        selected_v = float(vq_development[selected_index]["utility_v"])
        stages = {}
        fixed_action = int(fixed["static_action"])
        for stage, family in (("beta_probe", "BETA10000"), ("poisson_control", "POISSON10")):
            cfg = protocol["business_matrix"][stage]
            stage_fixed, stage_no_vq, stage_vq = [], [], []
            for tape in cfg["tapes"]:
                stage_fixed.append(run_fixed(stage, cfg["namespace"], int(tape), family, fixed_action)); completed += 1
                stage_no_vq.append(run_dynamic(stage, cfg["namespace"], int(tape), family, "no_vq_ce", False, selected_v, targets)); completed += 1
                stage_vq.append(run_dynamic(stage, cfg["namespace"], int(tape), family, f"vq_ce_v{selected_v:g}", True, selected_v, targets)); completed += 1
                print(json.dumps({"completed_replays": completed, "stage": stage, "tape": tape}), flush=True)
            stages[stage] = {"fixed": stage_fixed, "no_vq": stage_no_vq, "vq": stage_vq}
        check_deadline("before primary gate")
        gate = primary_gate(
            stages["beta_probe"]["fixed"],
            stages["beta_probe"]["no_vq"],
            stages["beta_probe"]["vq"],
            protocol,
        )
        decision = (
            "PASS_CONDITIONAL_VQ_INCREMENT__AUTHORIZE_SEPARATE_LEARNING_VALUE_PROTOCOL"
            if gate["pass"] else
            "STOP_SHADOW_PROFILE_VQ_SUCCESSOR_NO_PREREGISTERED_CONDITIONAL_INCREMENT__NO_LEARNING_NO_RL"
        )
        result = {
            "schema": "jf-r20-shadow-vq-formal-stage1-v1",
            "decision": decision,
            "development": development,
            "selected_utility_v": selected_v,
            **stages,
            "primary_gate": gate,
            "execution": {
                "complete_replays": completed,
                "elapsed_seconds": time.perf_counter() - started,
                "hard_wall_clock_seconds": protocol["execution"]["hard_wall_clock_seconds"],
                "training_updates": 0,
                "evaluation_or_confirmation_accesses": 0,
            },
            "reproducibility": {**identity, "authorization_id": authorization["id"], "bound_files": authorization["bound_files"]},
        }
        check_deadline("before result commit")
        atomic_write(ROOT / protocol["execution"]["result_path"], result)
        return result
    except Exception as error:
        failure = {
            "schema": "jf-r20-shadow-vq-formal-stage1-v1-runtime-stop",
            "decision": "STOP_RUNTIME_FAILURE_OR_DEADLINE__KEEP_COMPLETE_ATOMIC_CHECKPOINTS__NO_SCIENTIFIC_RESULT",
            "error_type": type(error).__name__,
            "error": str(error),
            "complete_replays": completed,
            "elapsed_seconds": time.perf_counter() - started,
            "training_updates": 0,
            "evaluation_or_confirmation_accesses": 0,
        }
        atomic_write(ROOT / protocol["execution"]["failure_path"], failure)
        raise


def technical_preflight(protocol_path: Path = DEFAULT_PROTOCOL) -> dict[str, Any]:
    protocol = load(protocol_path)
    fixture = deepcopy(protocol)
    fixture["execution"]["arrival_periods"] = 4
    fixture["execution"]["drain_periods"] = 0
    fixture["business_matrix"]["beta_probe"]["mechanism_epoch"] = -1
    dependencies = LOCKED._dependencies()
    beta_expected = tuple(10000.0 * value for value in SOURCE.beta_subframe_probabilities(3, 4, 1000))
    selector = _selector(
        fixture, "BETA10000", True, 5.0,
        {name: 0.5 for name in fixture["gates"]["classes"]},
        beta_expected, FORMAL.profile_adapter(), int(dependencies[4]["fixed_model"]["payload_bytes"]),
    )
    _, diagnostics = FORMAL.simulate_replay(
        "JF_R20_SHADOW_VQ_FORMAL_RUNNER_TECH_PREFLIGHT", 0,
        FORMAL.method_spec("shadow_h2"), "BETA10000", fixture,
        dependencies[0], dependencies[1], dependencies[2], dependencies[3],
        dependencies[4], dependencies[6], dependencies[7], dependencies[8],
        dependencies[9], dependencies[5],
        shadow_h2_selector=selector,
        shadow_factory=IncrementalVirtualGatewayShadow,
    )
    if diagnostics["actual_cqf_state_reads"] != 0 or selector.calls != diagnostics["decision_count"]:
        raise AssertionError("technical preflight violated the controller interface")
    return {
        "schema": "jf-r20-shadow-vq-formal-stage1-runner-preflight-v1",
        "decision": "PASS_LOCKED_RUNNER_TECHNICAL_PREFLIGHT__BUSINESS_AUTHORIZATION_REQUIRED",
        "decisions": diagnostics["decision_count"],
        "selector_calls": selector.calls,
        "actual_cqf_state_reads": diagnostics["actual_cqf_state_reads"],
        "business_endpoint_accesses": 0,
        "training_updates": 0,
    }


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--authorization", type=Path, default=DEFAULT_AUTHORIZATION)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--preflight-output", type=Path, default=ROOT / "r20_6g_tsn/artifacts/jf_r20_shadow_vq_formal_stage1_runner_preflight_v1/results.json")
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.preflight:
        result = technical_preflight(args.protocol)
        atomic_write(args.preflight_output, result)
    else:
        result = execute(args.protocol, args.authorization)
    print(json.dumps({"decision": result["decision"]}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
