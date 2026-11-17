"""Validation of the v1.5.1 message-kernel and CQF clarification contract."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTRACT = (
    PACKAGE_ROOT / "configs" / "jf_r20_vq_stagea_message_kernel_contract_v1_5_1.json"
)


def load_contract(path: Path = DEFAULT_CONTRACT) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def validate_contract(contract: Dict[str, Any]) -> Tuple[str, ...]:
    checks = []
    cqf = contract["cqf_semantics"]
    kernel = contract["message_kernel"]
    preflight = contract["preflight"]

    assert "strict next CQF boundary" in cqf["external_gateway_injection"]
    assert "do not insert an additional empty cycle" in cqf["internal_pipeline_handoff"]
    assert cqf["uncongested_formula"] == (
        "completion = strict_next_boundary(gateway_entry, phase, C) + hop_count*C"
    )
    assert "at most 3 frames and 12500 bits" in cqf["capacity"]
    assert "Eq.10" in cqf["source_reason"]
    assert "hop_count-1 empty cycles" in cqf["sensitivity_only"]
    checks.append("external_strict_boundary_and_internal_pipeline_reconciled")

    assert "stable id" in kernel["identity"]
    assert "retains the same message" in kernel["event_access"]
    assert "CB end plus" in kernel["reported_event"]
    assert "generation plus" in kernel["periodic_first_attempt"]
    assert kernel["data_categories"] == ["periodic_new", "event_data", "recovery"]
    assert "decode plus feedback plus UE preparation" in kernel["retry"]
    assert "all-ACKed fragments" in kernel["reassembly"]
    assert "arrival denominator" in kernel["endpoint"]
    checks.append("message_access_retry_reassembly_endpoint_close")

    assert preflight["reduced_exact_authorized"]
    assert len(preflight["required_cases"]) == 5
    assert not preflight["full_scale_business_evaluation_authorized"]
    assert not preflight["optimizer_construction_authorized"]
    assert preflight["confirmation_accesses"] == 0
    assert preflight["training_updates"] == 0
    checks.append("only_reduced_target_blind_preflight_authorized")
    return tuple(checks)


def summary(contract: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "status": contract["status"],
        "checks": list(validate_contract(contract)),
        "uncongested_cqf_formula": contract["cqf_semantics"]["uncongested_formula"],
        "formal_business_evaluation_authorized": False,
        "business_objectives_evaluated": 0,
        "controllers_evaluated": 0,
        "optimizer_constructions": 0,
        "training_updates": 0,
        "confirmation_accesses": 0,
    }


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    args = parser.parse_args(list(argv) if argv is not None else None)
    print(json.dumps(summary(load_contract(args.contract)), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
