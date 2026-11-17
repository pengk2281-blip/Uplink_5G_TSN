"""No-training constrained end-to-end action-value upper bound.

The candidate is an explicitly noncausal per-tape static-action oracle.  It is
used only as a ceiling: failure closes this registered action set before VQ or
learning; success only admits a separate causal rule/planning probe.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from r20_6g_tsn.research import jf_r20_channel_aware_profile_formal_stage1_v1 as PARENT
from r20_6g_tsn.research import jf_r20_recurrent_multi_cg_e1_formal_v1 as ENDPOINT
from r20_6g_tsn.research.jf_r20_channel_aware_profile_e1_cost_preflight_v1 import action_vectors
from r20_6g_tsn.research.jf_r20_channel_aware_profile_message_integration_v1 import (
    load_floor_curves,
    profile_metadata,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROTOCOL = ROOT / "r20_6g_tsn/configs/jf_r20_constrained_e2e_action_value_bound_v1.json"
DEFAULT_AUTHORIZATION = ROOT / "r20_6g_tsn/configs/jf_r20_constrained_e2e_action_value_bound_execution_authorization_v1.json"
PHYSICAL_PROTOCOL = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_profile_e1_protocol_v1.json"
AMENDMENT = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_profile_comparator_amendment_v1.json"
SRS_POPULATION = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_srs_population_contract_v1.json"
LINK = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_link_srs_ledger_v1.json"
RECURRENT = ROOT / "r20_6g_tsn/configs/jf_r20_recurrent_multi_cg_e1_v1.json"
SEPARABILITY = ROOT / "r20_6g_tsn/artifacts/jf_r20_channel_aware_profile_separability_v1/results.json"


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


def validate_split(protocol: Mapping[str, Any]) -> None:
    split = protocol["data_split"]
    stages = ("development", "beta_probe", "poisson_control", "evaluation", "confirmation")
    namespaces = [str(split[name]["namespace"]) for name in stages]
    if len(namespaces) != len(set(namespaces)):
        raise AssertionError("data namespaces are not disjoint")
    tape_sets = {name: set(int(value) for value in split[name]["tapes"]) for name in stages}
    for index, left in enumerate(stages):
        for right in stages[index + 1:]:
            if tape_sets[left] & tape_sets[right]:
                raise AssertionError(f"data tape overlap: {left} and {right}")


def validate_authorization(protocol_path: Path, authorization_path: Path) -> dict[str, Any]:
    authorization = load(authorization_path)
    if not authorization.get("authorized"):
        raise PermissionError("action-value-bound execution is not authorized")
    if authorization.get("scope") != "single_no_training_constrained_e2e_action_value_bound":
        raise PermissionError("authorization scope mismatch")
    if authorization.get("protocol_sha256") != sha256(protocol_path):
        raise PermissionError("protocol hash mismatch")
    if authorization.get("runner_sha256") != sha256(Path(__file__).resolve()):
        raise PermissionError("runner hash mismatch")
    for relative, expected in authorization.get("bound_files", {}).items():
        path = ROOT / relative
        if not path.is_file() or sha256(path) != expected:
            raise PermissionError(f"bound file hash mismatch: {relative}")
    return authorization


def aggregate_rows(rows: Sequence[Sequence[Sequence[int]]]) -> tuple[tuple[int, int], ...]:
    if not rows:
        raise ValueError("cannot aggregate an empty row collection")
    horizon = len(rows[0])
    if any(len(row) != horizon for row in rows):
        raise ValueError("contribution horizons differ")
    return tuple(
        (sum(int(row[epoch][0]) for row in rows), sum(int(row[epoch][1]) for row in rows))
        for epoch in range(horizon)
    )


def total_rows(contributions: Mapping[str, Sequence[Sequence[int]]], classes: Sequence[str]) -> tuple[tuple[int, int], ...]:
    return aggregate_rows([contributions[name] for name in classes])


def combined_summary(rows: Sequence[Mapping[str, Any]], classes: Sequence[str]) -> dict[str, float]:
    summary = {
        name: ENDPOINT.aggregate_rate(aggregate_rows([row["contributions"][name] for row in rows]))
        for name in classes
    }
    summary["TOTAL"] = ENDPOINT.aggregate_rate(aggregate_rows([
        total_rows(row["contributions"], classes) for row in rows
    ]))
    return summary


def anchor_key(summary: Mapping[str, float], classes: Sequence[str], action: int) -> tuple[float, float, float, int]:
    rates = tuple(float(summary[name]) for name in classes)
    return float(summary["TOTAL"]), min(rates), sum(rates), -int(action)


def choose_anchor(action_rows: Mapping[int, Sequence[Mapping[str, Any]]], classes: Sequence[str]) -> tuple[int, dict[str, float]]:
    summaries = {action: combined_summary(rows, classes) for action, rows in action_rows.items()}
    action = max(summaries, key=lambda item: anchor_key(summaries[item], classes, item))
    return int(action), summaries[action]


def no_harm(candidate: Mapping[str, float], baseline: Mapping[str, float], classes: Sequence[str], tolerance: float) -> bool:
    return all(float(baseline[name]) - float(candidate[name]) <= tolerance + 1e-15 for name in classes)


def choose_tape_oracle(
    rows_by_action: Mapping[int, Mapping[str, Any]],
    anchor_action: int,
    classes: Sequence[str],
    tolerance: float,
) -> tuple[int, tuple[int, ...]]:
    baseline = rows_by_action[anchor_action]["summary_all"]
    eligible = tuple(
        action for action, row in sorted(rows_by_action.items())
        if no_harm(row["summary_all"], baseline, classes, tolerance)
    )
    if anchor_action not in eligible:
        raise AssertionError("paired anchor must always be oracle-eligible")
    chosen = max(
        eligible,
        key=lambda action: anchor_key(rows_by_action[action]["summary_all"], classes, action),
    )
    return int(chosen), eligible


def relative_miss_reduction(candidate: float, baseline: float) -> float:
    miss = 1.0 - baseline
    if miss <= 0.0:
        return 0.0 if candidate <= baseline else float("inf")
    return (candidate - baseline) / miss


def execute(protocol_path: Path = DEFAULT_PROTOCOL, authorization_path: Path = DEFAULT_AUTHORIZATION) -> dict[str, Any]:
    started = time.perf_counter()
    protocol = load(protocol_path)
    validate_split(protocol)
    authorization = validate_authorization(protocol_path, authorization_path)
    physical = load(PHYSICAL_PROTOCOL)
    amendment = load(AMENDMENT)
    srs_population = load(SRS_POPULATION)
    link = load(LINK)
    recurrent = load(RECURRENT)
    separability = load(SEPARABILITY)
    metadata = profile_metadata(separability, physical)
    curves = load_floor_curves(metadata)
    prior_sinr, prior_probabilities = PARENT.fixed_population_prior(amendment, physical, link, metadata, curves)
    actions = action_vectors(physical)
    classes = tuple(str(name) for name in protocol["objective"]["classes"])
    if len(actions) != 9:
        raise AssertionError("registered action set is no longer the frozen nine-profile set")
    checkpoint_dir = ROOT / protocol["execution"]["checkpoint_directory"]
    hard = float(protocol["execution"]["hard_wall_clock_seconds"])
    reserve = float(protocol["execution"]["atomic_replay_reserve_seconds"])
    identity = {
        "protocol_sha256": sha256(protocol_path),
        "authorization_sha256": sha256(authorization_path),
        "runner_sha256": sha256(Path(__file__).resolve()),
    }

    def require_budget() -> None:
        if time.perf_counter() - started + reserve > hard:
            raise TimeoutError("action-value bound stopped before next atomic replay")

    def run_one(stage: str, namespace: str, tape: int, family: str, action: int) -> dict[str, Any]:
        require_budget()
        key = f"{stage}-fixed-a{action}-t{tape}"
        path = checkpoint_dir / f"{key}.json"
        expected = {**identity, "replay_key": key}
        if path.exists():
            row = load(path)
            if row.get("identity") != expected:
                raise ValueError(f"checkpoint identity mismatch: {path}")
            return row
        parent_view = {
            "execution": {
                "arrival_periods": int(protocol["execution"]["arrival_periods"]),
                "drain_periods": int(protocol["execution"]["drain_periods"]),
            },
            "gates": {"event_class": "E2"},
        }
        result, diagnostics = PARENT.simulate_replay(
            namespace, tape, PARENT.method_spec("fixed", action), family, parent_view,
            physical, amendment, srs_population, link, recurrent, metadata, curves,
            prior_sinr, prior_probabilities,
        )
        contributions = ENDPOINT.generation_epoch_contributions(
            result, 30720, int(protocol["execution"]["arrival_periods"])
        )
        summary = ENDPOINT.endpoint_summary(contributions)
        summary_all = dict(summary)
        summary_all["TOTAL"] = ENDPOINT.aggregate_rate(total_rows(contributions, classes))
        row = {
            "identity": expected,
            "action": int(action),
            "action_profile_pair": list(actions[action]),
            "applied_action_log": {
                "encoding": "constant_run_length",
                "action": int(action),
                "first_epoch": 0,
                "last_epoch": int(protocol["execution"]["arrival_periods"]) + int(protocol["execution"]["drain_periods"]) - 2,
                "online_public_state_used": "none; fixed action",
            },
            "contributions": {name: [list(item) for item in values] for name, values in contributions.items()},
            "summary": summary,
            "summary_all": summary_all,
            "diagnostics": diagnostics,
        }
        atomic_write(path, row)
        print(json.dumps({"completed": key, "elapsed_seconds": time.perf_counter() - started}, ensure_ascii=False), flush=True)
        return row

    stage_rows: dict[str, dict[int, dict[int, dict[str, Any]]]] = {}
    for stage in ("development", "beta_probe", "poisson_control"):
        spec = protocol["data_split"][stage]
        by_tape: dict[int, dict[int, dict[str, Any]]] = {}
        for tape_value in spec["tapes"]:
            tape = int(tape_value)
            by_tape[tape] = {
                action: run_one(stage, str(spec["namespace"]), tape, str(spec["arrival_family"]), action)
                for action in range(len(actions))
            }
            denominators = {
                tuple((name, sum(item[1] for item in row["contributions"][name])) for name in classes)
                for row in by_tape[tape].values()
            }
            if len(denominators) != 1:
                raise AssertionError("actions do not share all-generated denominators")
        stage_rows[stage] = by_tape

    dev_by_action = {
        action: [stage_rows["development"][tape][action] for tape in sorted(stage_rows["development"])]
        for action in range(len(actions))
    }
    anchor_action, anchor_dev_summary = choose_anchor(dev_by_action, classes)
    tolerance = float(protocol["gate"]["maximum_class_rate_loss"])
    rho = {name: max(0.0, float(anchor_dev_summary[name]) - tolerance) for name in classes}

    def analyze(stage: str) -> dict[str, Any]:
        oracle_rows = []
        anchor_rows = []
        selections = []
        for tape in sorted(stage_rows[stage]):
            rows = stage_rows[stage][tape]
            chosen, eligible = choose_tape_oracle(rows, anchor_action, classes, tolerance)
            oracle_rows.append(rows[chosen])
            anchor_rows.append(rows[anchor_action])
            selections.append({
                "tape": tape,
                "chosen_action": chosen,
                "eligible_actions": list(eligible),
                "selection_information": "offline complete endpoint outcomes; noncausal and unavailable to deployment",
            })
        candidate_summary = combined_summary(oracle_rows, classes)
        baseline_summary = combined_summary(anchor_rows, classes)
        candidate_total_tapes = [total_rows(row["contributions"], classes) for row in oracle_rows]
        baseline_total_tapes = [total_rows(row["contributions"], classes) for row in anchor_rows]
        lower = ENDPOINT.paired_moving_block_lower_bound(
            candidate_total_tapes,
            baseline_total_tapes,
            int(protocol["gate"]["bootstrap_block_epochs"]),
            int(protocol["gate"]["bootstrap_resamples"]),
            int(protocol["gate"]["bootstrap_seed"]),
        )
        class_losses = {name: baseline_summary[name] - candidate_summary[name] for name in classes}
        return {
            "oracle_summary": candidate_summary,
            "anchor_summary": baseline_summary,
            "total_delivery_rate_gain": candidate_summary["TOTAL"] - baseline_summary["TOTAL"],
            "relative_total_miss_reduction": relative_miss_reduction(candidate_summary["TOTAL"], baseline_summary["TOTAL"]),
            "class_rate_losses": class_losses,
            "confidence_lower": lower,
            "selections": selections,
            "oracle_action_changed_tapes": sum(item["chosen_action"] != anchor_action for item in selections),
        }

    beta = analyze("beta_probe")
    poisson = analyze("poisson_control")
    transportable = all(beta["anchor_summary"][name] >= rho[name] for name in classes)
    checks = {
        "contract_transportable": transportable,
        "absolute_total_gain": beta["total_delivery_rate_gain"] >= float(protocol["gate"]["absolute_total_delivery_rate_gain"]),
        "positive_confidence": beta["confidence_lower"] > 0.0,
        "paired_class_no_harm": all(loss <= tolerance + 1e-15 for loss in beta["class_rate_losses"].values()),
        "frozen_rho_satisfied": all(beta["oracle_summary"][name] >= rho[name] for name in classes),
    }
    passed = all(checks.values())
    if not transportable:
        decision = "STOP_BOUND_COMPARATIVE_CONTRACT_NOT_TRANSPORTABLE__NO_VQ_NO_LEARNING"
    elif passed:
        decision = "PASS_NO_TRAINING_CONSTRAINED_E2E_ACTION_VALUE_BOUND__AUTHORIZE_SEPARATE_CAUSAL_RULE_PLANNING_PROBE"
    else:
        decision = "STOP_NO_TRAINING_CONSTRAINED_E2E_ACTION_VALUE_BOUND__NO_VQ_NO_LEARNING"
    result = {
        "schema": "jf-r20-constrained-e2e-action-value-bound-v1",
        "decision": decision,
        "objective": protocol["objective"],
        "anchor": {
            "action": anchor_action,
            "profile_pair": list(actions[anchor_action]),
            "development_summary": anchor_dev_summary,
            "rho": rho,
        },
        "beta_probe": {**beta, "gate_checks": checks, "pass": passed},
        "poisson_control": poisson,
        "development": {
            "summaries_by_action": {
                str(action): combined_summary(rows, classes) for action, rows in dev_by_action.items()
            }
        },
        "execution": {
            "complete_replays": sum(len(tapes) * len(actions) for tapes in stage_rows.values()),
            "expected_complete_replays": int(protocol["execution"]["expected_complete_replays"]),
            "elapsed_seconds": time.perf_counter() - started,
            "training_updates": 0,
            "vq_controller_evaluations": 0,
            "evaluation_or_confirmation_accesses": 0,
        },
        "interpretation": {
            "oracle_is_deployable": False,
            "vq_value_established": False,
            "learning_value_established": False,
            "rl_increment_established": False,
        },
        "reproducibility": {
            **identity,
            "authorization_id": authorization["id"],
            "bound_files": authorization["bound_files"],
        },
    }
    output = ROOT / protocol["execution"]["result_path"]
    atomic_write(output, result)
    print(json.dumps({"decision": decision, "checks": checks, "elapsed_seconds": result["execution"]["elapsed_seconds"]}, ensure_ascii=False), flush=True)
    return result


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--authorization", type=Path, default=DEFAULT_AUTHORIZATION)
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    execute(args.protocol, args.authorization)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
