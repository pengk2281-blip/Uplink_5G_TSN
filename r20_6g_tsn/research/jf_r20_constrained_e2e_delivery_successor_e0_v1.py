"""Read-only E0 audit of a Joint-Flow-style constrained delivery objective."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONTRACT = ROOT / "r20_6g_tsn/configs/jf_r20_constrained_e2e_delivery_successor_e0_v1.json"
DEFAULT_PARENT = ROOT / "r20_6g_tsn/artifacts/jf_r20_channel_aware_profile_formal_stage1_v1/results.json"
DEFAULT_OUTPUT = ROOT / "r20_6g_tsn/artifacts/jf_r20_constrained_e2e_delivery_successor_e0_v1/results.json"


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _contribution_totals(row: Mapping[str, Any], classes: Sequence[str]) -> tuple[int, int, dict[str, tuple[int, int]]]:
    by_class: dict[str, tuple[int, int]] = {}
    timely_total = 0
    generated_total = 0
    for class_id in classes:
        pairs = row["contributions"][class_id]
        timely = sum(int(pair[0]) for pair in pairs)
        generated = sum(int(pair[1]) for pair in pairs)
        by_class[class_id] = (timely, generated)
        timely_total += timely
        generated_total += generated
    return timely_total, generated_total, by_class


def aggregate(rows: Iterable[Mapping[str, Any]], classes: Sequence[str]) -> dict[str, Any]:
    timely_total = 0
    generated_total = 0
    by_class = {class_id: [0, 0] for class_id in classes}
    count = 0
    for row in rows:
        count += 1
        timely, generated, local = _contribution_totals(row, classes)
        timely_total += timely
        generated_total += generated
        for class_id, pair in local.items():
            by_class[class_id][0] += pair[0]
            by_class[class_id][1] += pair[1]
    return {
        "replays": count,
        "timely": timely_total,
        "generated": generated_total,
        "timely_rate": timely_total / generated_total,
        "by_class": {
            class_id: {
                "timely": pair[0],
                "generated": pair[1],
                "timely_rate": pair[0] / pair[1],
            }
            for class_id, pair in by_class.items()
        },
    }


def paired_exogenous_equal(candidate: Sequence[Mapping[str, Any]], baseline: Sequence[Mapping[str, Any]]) -> bool:
    keys = ("message_count", "access_attempts", "data_attempts", "srs_observed_ues")
    return len(candidate) == len(baseline) and all(
        all(left["diagnostics"][key] == right["diagnostics"][key] for key in keys)
        for left, right in zip(candidate, baseline)
    )


def audit(contract_path: Path = DEFAULT_CONTRACT, parent_path: Path = DEFAULT_PARENT) -> dict[str, Any]:
    contract = load(contract_path)
    parent = load(parent_path)
    expected = contract["lineage"]["released_parent_result_sha256"]
    actual = sha256(parent_path)
    if actual != expected:
        raise ValueError(f"released parent result hash mismatch: {actual} != {expected}")
    classes = tuple(contract["problem"]["classes"])
    sections = {}
    for section in ("beta_probe", "poisson_control"):
        candidate_rows = parent[section]["mpc"]
        baseline_rows = parent[section]["baseline"]
        candidate = aggregate(candidate_rows, classes)
        baseline = aggregate(baseline_rows, classes)
        if candidate["generated"] != baseline["generated"]:
            raise ValueError(f"{section} generated denominator mismatch")
        sections[section] = {
            "candidate": candidate,
            "baseline": baseline,
            "candidate_minus_baseline_timely": candidate["timely"] - baseline["timely"],
            "candidate_minus_baseline_rate": candidate["timely_rate"] - baseline["timely_rate"],
            "paired_exogenous_equal": paired_exogenous_equal(candidate_rows, baseline_rows),
        }
    current_reversal = any(item["candidate_minus_baseline_timely"] > 0 for item in sections.values())
    return {
        "schema": "jf-r20-constrained-e2e-delivery-successor-e0-v1",
        "decision": "PASS_E0_SOURCE_ALIGNED_CONSTRAINED_E2E_OBJECTIVE__CURRENT_MPC_REMAINS_FAILED__AUTHORIZE_ONLY_PROSPECTIVE_NO_TRAINING_ACTION_VALUE_BOUND",
        "parent_decision_preserved": parent["decision"],
        "joint_flow_alignment": {
            "objective": contract["problem"]["primary_objective"],
            "mixed_flow_extension": contract["problem"]["class_contract_form"],
            "unconstrained_total_count_is_rejected": True,
        },
        "released_evidence_recount": sections,
        "does_joint_flow_recount_reverse_current_result": current_reversal,
        "scientific_limits": {
            "absolute_contract_status": contract["problem"]["absolute_contract_status"],
            "new_business_replays": 0,
            "controller_evaluations": 0,
            "training_updates": 0,
            "rl_value_established": False,
            "vq_increment_established": False,
        },
        "next_gate": contract["next_gate"],
        "reproducibility": {
            "contract_sha256": sha256(contract_path),
            "parent_result_sha256": actual,
        },
    }


def write_result(result: Mapping[str, Any], output_path: Path = DEFAULT_OUTPUT) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(output_path)


def main() -> int:
    result = audit()
    write_result(result)
    print(json.dumps({
        "decision": result["decision"],
        "does_joint_flow_recount_reverse_current_result": result["does_joint_flow_recount_reverse_current_result"],
        "beta_delta": result["released_evidence_recount"]["beta_probe"]["candidate_minus_baseline_timely"],
        "poisson_delta": result["released_evidence_recount"]["poisson_control"]["candidate_minus_baseline_timely"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
