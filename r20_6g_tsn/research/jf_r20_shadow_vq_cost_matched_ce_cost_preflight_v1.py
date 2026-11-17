"""Full-length target-blind cost gate for matched non-learning CE arms."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import time
from typing import Any, Iterable, Mapping

from r20_6g_tsn.research import jf_r20_shadow_aware_formal_stage1_v1 as FORMAL
from r20_6g_tsn.research import jf_r20_shadow_aware_locked_runner_preflight_v1 as LOCKED
from r20_6g_tsn.research import jf_r20_vq_stagea_service_contract_v1_2 as SOURCE
from r20_6g_tsn.research.jf_r20_shadow_vq_cost_matched_ce_v1 import CostMatchedCeSelector


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "r20_6g_tsn/configs/jf_r20_shadow_vq_cost_matched_ce_v1.json"
DEFAULT_OUTPUT = ROOT / "r20_6g_tsn/artifacts/jf_r20_shadow_vq_cost_matched_ce_cost_preflight_v1/results.json"


def _formal_fixture(technical: Mapping[str, Any]) -> dict[str, Any]:
    formal = deepcopy(FORMAL.load(FORMAL.DEFAULT_FORMAL))
    formal["execution"]["arrival_periods"] = int(technical["full_periods"])
    formal["execution"]["drain_periods"] = int(technical["drain_periods"])
    # The inherited V6 diagnostic is not part of either successor arm.  It is
    # disabled symmetrically so this gate measures the proposed policy path.
    formal["business_matrix"]["beta_probe"]["mechanism_epoch"] = -1
    formal["business_matrix"]["poisson_control"]["mechanism_epoch"] = -1
    return formal


def execute(config_path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config["execution"]["business_authorized"]:
        raise PermissionError("cost preflight cannot carry business authorization")
    if config["execution"]["business_endpoint_accesses"] != 0:
        raise PermissionError("cost preflight must remain target blind")
    if config["execution"]["training_updates"] != 0:
        raise PermissionError("training must remain closed")
    technical = config["technical"]
    started = time.perf_counter()
    hard_seconds = float(technical["cost_wall_clock_seconds"])
    deadline = started + hard_seconds
    dependencies = LOCKED._dependencies()
    beta_profile = SOURCE.beta_subframe_probabilities(3, 4, 1000)
    beta_expected = tuple(10000.0 * value for value in beta_profile)
    sample_count = int(config["method_contract"]["sample_count"])
    rows = []
    for arrival_family, tape in (("BETA10000", 0), ("POISSON10", 1)):
        namespace = f'{technical["namespace_prefix"]}_FULL_{arrival_family}'
        if "TECH" not in namespace:
            raise PermissionError("a dedicated technical namespace is required")
        for use_vq in (False, True):
            selector = CostMatchedCeSelector(
                targets={name: float(value) for name, value in technical["dummy_targets"].items()},
                utility_v=float(technical["dummy_v"]),
                arrival_family=arrival_family,
                sample_count=sample_count,
                adapter=FORMAL.profile_adapter(),
                payload_bytes=int(dependencies[4]["fixed_model"]["payload_bytes"]),
                use_vq=use_vq,
                beta_expected_arrivals=beta_expected,
            )
            cell_started = time.perf_counter()
            _, diagnostics = FORMAL.simulate_replay(
                namespace,
                tape,
                FORMAL.method_spec("shadow_h2"),
                arrival_family,
                _formal_fixture(technical),
                dependencies[0], dependencies[1], dependencies[2], dependencies[3],
                dependencies[4], dependencies[6], dependencies[7], dependencies[8],
                dependencies[9], dependencies[5],
                shadow_h2_selector=selector,
                deadline_monotonic=deadline,
            )
            rows.append({
                "arrival_family": arrival_family,
                "arm": "vq" if use_vq else "no_vq",
                "elapsed_seconds": time.perf_counter() - cell_started,
                "decision_count": diagnostics["decision_count"],
                "selector_calls": selector.calls,
                "max_debt_seen": selector.max_debt_seen,
                "actual_cqf_state_reads": diagnostics["actual_cqf_state_reads"],
                "business_endpoint_accesses": 0,
            })
    elapsed = time.perf_counter() - started
    expected_decisions = int(technical["full_periods"]) + int(technical["drain_periods"]) - 1
    if elapsed > hard_seconds:
        raise TimeoutError("matched CE cost preflight exceeded its frozen wall clock")
    if any(row["decision_count"] != expected_decisions for row in rows):
        raise AssertionError("full-length decision path was incomplete")
    if any(row["selector_calls"] != expected_decisions for row in rows):
        raise AssertionError("selector calls do not match formal decisions")
    if any(row["actual_cqf_state_reads"] != 0 for row in rows):
        raise AssertionError("cost preflight read actual CQF state")
    return {
        "schema": "jf-r20-shadow-vq-cost-matched-ce-cost-preflight-v1",
        "decision": "PASS_FULL_LENGTH_TARGET_BLIND_MATCHED_CE_COST_GATE__BUSINESS_STILL_LOCKED",
        "sample_count": sample_count,
        "elapsed_seconds": elapsed,
        "hard_wall_clock_seconds": hard_seconds,
        "expected_decisions_per_cell": expected_decisions,
        "inherited_v6_mechanism_diagnostic_disabled_symmetrically": True,
        "business_endpoint_accesses": 0,
        "training_updates": 0,
        "rows": rows,
    }


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        result = execute(args.config)
        exit_code = 0
    except Exception as error:
        failed_config = json.loads(args.config.read_text(encoding="utf-8"))
        result = {
            "schema": "jf-r20-shadow-vq-cost-matched-ce-cost-preflight-v1",
            "decision": "FAIL_TARGET_BLIND_COST_GATE__BUSINESS_STILL_LOCKED",
            "error_type": type(error).__name__,
            "error": str(error),
            "sample_count": int(failed_config["method_contract"]["sample_count"]),
            "hard_wall_clock_seconds": float(failed_config["technical"]["cost_wall_clock_seconds"]),
            "aggregate_cells": ["BETA10000/no_vq", "BETA10000/vq", "POISSON10/no_vq", "POISSON10/vq"],
            "legacy_error_label_note": "shadow H2 is the inherited formal-runner callback label; this run used the matched one-step CE selector",
            "business_endpoint_accesses": 0,
            "training_updates": 0,
        }
        exit_code = 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
