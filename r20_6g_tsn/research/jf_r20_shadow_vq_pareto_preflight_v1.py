"""Validate the prospective VQ-Pareto contract without business execution."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
from typing import Iterable

from r20_6g_tsn.research import jf_r20_shadow_aware_formal_stage1_v1 as FORMAL
from r20_6g_tsn.research import jf_r20_shadow_aware_locked_runner_preflight_v1 as LOCKED
from r20_6g_tsn.research import jf_r20_vq_stagea_service_contract_v1_2 as SOURCE
from r20_6g_tsn.research.jf_r20_shadow_vq_pareto_comparator_v1 import (
    CLASSES,
    CausalVqH2Selector,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "r20_6g_tsn/configs/jf_r20_shadow_vq_pareto_successor_v1.json"
DEFAULT_OUTPUT = ROOT / "r20_6g_tsn/artifacts/jf_r20_shadow_vq_pareto_preflight_v1/results.json"


def execute(config_path: Path = DEFAULT_CONFIG) -> dict:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config["execution"]["business_authorized"]:
        raise ValueError("technical preflight cannot carry business authorization")
    if config["execution"]["training_updates"] != 0:
        raise ValueError("training must remain closed")
    if tuple(config["debt"]["classes"]) != CLASSES:
        raise ValueError("registered debt classes changed")
    fresh = config["fresh_data"]
    new_tapes = set(fresh["development"]["tapes"]) | set(fresh["beta_primary"]["tapes"]) | set(fresh["poisson_control"]["tapes"])
    old_tapes = set(fresh["v6_tapes_forbidden_for_selection_or_gate"])
    if new_tapes & old_tapes:
        raise ValueError("prospective successor reuses a V6 tape")
    if len(new_tapes) != 8:
        raise ValueError("fresh tape allocation is not unique")
    gate = config["prospective_primary_gate"]
    if float(gate["class_no_harm_vs_fixed"]) != 0.001:
        raise ValueError("class protection changed from the registered contract")
    fixture = config["technical_fixture"]
    if "TECH" not in str(fixture["namespace"]):
        raise PermissionError("technical integration requires a dedicated TECH namespace")
    formal = deepcopy(FORMAL.load(FORMAL.DEFAULT_FORMAL))
    formal["execution"]["arrival_periods"] = int(fixture["arrival_periods"])
    formal["execution"]["drain_periods"] = int(fixture["drain_periods"])
    dependencies = LOCKED._dependencies()
    beta_profile = SOURCE.beta_subframe_probabilities(3, 4, 1000)
    selector = CausalVqH2Selector(
        targets={name: float(value) for name, value in fixture["targets"].items()},
        utility_v=float(fixture["utility_v"]),
        arrival_family=str(fixture["arrival_family"]),
        beta_expected_arrivals=tuple(10000.0 * value for value in beta_profile),
    )
    _, diagnostics = FORMAL.simulate_replay(
        str(fixture["namespace"]), int(fixture["tape"]),
        FORMAL.method_spec("shadow_h2"), str(fixture["arrival_family"]), formal,
        dependencies[0], dependencies[1], dependencies[2], dependencies[3],
        dependencies[4], dependencies[6], dependencies[7], dependencies[8],
        dependencies[9], dependencies[5], shadow_h2_selector=selector,
    )
    if selector.calls < 1 or diagnostics["decision_count"] < 1:
        raise AssertionError("VQ selector was not exercised by the technical runner")
    if diagnostics["actual_cqf_state_reads"] != 0:
        raise AssertionError("technical VQ runner read actual CQF state")
    if not any(any(value > 0.0 for value in row.values()) for row in selector.debt_trace):
        raise AssertionError("technical fixture did not exercise nonzero estimated debt")
    result = {
        "schema": "jf-r20-shadow-vq-pareto-preflight-v1",
        "decision": "PASS_TECHNICAL_CONTRACT_PREFLIGHT__BUSINESS_AND_TRAINING_STILL_LOCKED",
        "v6_reinterpreted": False,
        "fresh_tapes": sorted(new_tapes),
        "v6_tapes_excluded": sorted(old_tapes),
        "online_true_unreported_arrivals": False,
        "actual_cqf_state_input": False,
        "technical_decisions": diagnostics["decision_count"],
        "vq_selector_calls": selector.calls,
        "nonzero_estimated_debt": True,
        "training_updates": 0,
        "business_endpoint_accesses": 0,
    }
    return result


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(list(argv) if argv is not None else None)
    result = execute(args.config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
