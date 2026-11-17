"""Full-length, target-blind cost gate for the VQ-weighted shadow H2."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import time
from typing import Iterable

from r20_6g_tsn.research import jf_r20_shadow_aware_formal_stage1_v1 as FORMAL
from r20_6g_tsn.research import jf_r20_shadow_aware_locked_runner_preflight_v1 as LOCKED
from r20_6g_tsn.research import jf_r20_vq_stagea_service_contract_v1_2 as SOURCE
from r20_6g_tsn.research.jf_r20_shadow_vq_pareto_comparator_v1 import CausalVqH2Selector


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "r20_6g_tsn/configs/jf_r20_shadow_vq_pareto_successor_v1.json"
DEFAULT_OUTPUT = ROOT / "r20_6g_tsn/artifacts/jf_r20_shadow_vq_pareto_cost_preflight_v1/results.json"


def execute(config_path: Path = DEFAULT_CONFIG) -> dict:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config["execution"]["business_authorized"]:
        raise PermissionError("cost preflight cannot carry business authorization")
    fixture = config["target_blind_cost_fixture"]
    started = time.perf_counter()
    deadline = started + float(fixture["hard_wall_clock_seconds"])
    dependencies = LOCKED._dependencies()
    beta_profile = SOURCE.beta_subframe_probabilities(3, 4, 1000)
    rows = []
    for cell in fixture["cells"]:
        if "TECH" not in str(cell["namespace"]):
            raise PermissionError("cost fixture must use a dedicated TECH namespace")
        formal = deepcopy(FORMAL.load(FORMAL.DEFAULT_FORMAL))
        formal["execution"]["arrival_periods"] = int(fixture["arrival_periods"])
        formal["execution"]["drain_periods"] = int(fixture["drain_periods"])
        selector = CausalVqH2Selector(
            targets={name: float(value) for name, value in config["technical_fixture"]["targets"].items()},
            utility_v=float(config["technical_fixture"]["utility_v"]),
            arrival_family=str(cell["arrival_family"]),
            beta_expected_arrivals=tuple(10000.0 * value for value in beta_profile),
        )
        cell_started = time.perf_counter()
        _, diagnostics = FORMAL.simulate_replay(
            str(cell["namespace"]), int(cell["tape"]), FORMAL.method_spec("shadow_h2"),
            str(cell["arrival_family"]), formal, dependencies[0], dependencies[1],
            dependencies[2], dependencies[3], dependencies[4], dependencies[6],
            dependencies[7], dependencies[8], dependencies[9], dependencies[5],
            shadow_h2_selector=selector, deadline_monotonic=deadline,
        )
        rows.append({
            "arrival_family": cell["arrival_family"],
            "elapsed_seconds": time.perf_counter() - cell_started,
            "decision_count": diagnostics["decision_count"],
            "vq_selector_calls": selector.calls,
            "actual_cqf_state_reads": diagnostics["actual_cqf_state_reads"],
            "endpoint_accesses": 0,
        })
    elapsed = time.perf_counter() - started
    if elapsed > float(fixture["hard_wall_clock_seconds"]):
        raise TimeoutError("VQ-H2 cost preflight exceeded its frozen wall clock")
    if any(row["decision_count"] != 1004 or row["vq_selector_calls"] != 1004 for row in rows):
        raise AssertionError("full-length VQ-H2 decision path was incomplete")
    if any(row["actual_cqf_state_reads"] != 0 for row in rows):
        raise AssertionError("cost preflight read actual CQF state")
    return {
        "schema": "jf-r20-shadow-vq-pareto-cost-preflight-v1",
        "decision": "PASS_FULL_LENGTH_TARGET_BLIND_VQ_H2_COST_PREFLIGHT__BUSINESS_STILL_LOCKED",
        "elapsed_seconds": elapsed,
        "rows": rows,
        "business_endpoint_accesses": 0,
        "training_updates": 0,
    }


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
