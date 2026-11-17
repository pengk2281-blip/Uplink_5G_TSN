"""Target-blind fixed-arm cost closure for the matched VQ CE matrix."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any, Iterable, Mapping

from r20_6g_tsn.research import jf_r20_shadow_aware_formal_stage1_v1 as FORMAL
from r20_6g_tsn.research import jf_r20_shadow_aware_locked_runner_preflight_v1 as LOCKED
from r20_6g_tsn.research.jf_r20_shadow_vq_cost_observability_v1 import (
    atomic_json,
    formal_fixture,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "r20_6g_tsn/configs/jf_r20_shadow_vq_full_matrix_cost_closure_v1.json"
DEFAULT_OUTPUT = ROOT / "r20_6g_tsn/artifacts/jf_r20_shadow_vq_full_matrix_cost_closure_v1/results.json"


def execute(config_path: Path) -> dict[str, Any]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    execution = config["execution"]
    if execution["business_authorized"] or execution["business_endpoint_accesses"] != 0:
        raise PermissionError("fixed cost closure must remain target blind")
    if execution["training_updates"] != 0:
        raise PermissionError("training must remain closed")
    fixed = config["fixed_source_shape"]
    dependencies = LOCKED._dependencies()
    rows = []
    for cell in fixed["cells"]:
        namespace = str(cell["namespace"])
        if "TECH" not in namespace:
            raise PermissionError("fixed cost closure requires technical namespaces")
        started = time.perf_counter()
        _, diagnostics = FORMAL.simulate_replay(
            namespace,
            int(cell["tape"]),
            FORMAL.method_spec("fixed", int(cell["static_action"])),
            str(cell["arrival_family"]),
            formal_fixture(int(fixed["arrival_periods"]), int(fixed["drain_periods"])),
            dependencies[0], dependencies[1], dependencies[2], dependencies[3],
            dependencies[4], dependencies[6], dependencies[7], dependencies[8],
            dependencies[9], dependencies[5],
        )
        elapsed = time.perf_counter() - started
        rows.append({
            "cell_id": cell["id"],
            "arrival_family": cell["arrival_family"],
            "elapsed_seconds": elapsed,
            "within_reporting_limit": elapsed <= float(fixed["per_cell_reporting_limit_seconds"]),
            "decision_count": diagnostics["decision_count"],
            "actual_cqf_state_reads": diagnostics["actual_cqf_state_reads"],
            "business_endpoint_accesses": 0,
            "training_updates": 0,
        })
    dynamic_path = ROOT / config["matrix"]["dynamic_projection_source"]
    dynamic = json.loads(dynamic_path.read_text(encoding="utf-8"))
    dynamic_seconds = dynamic.get("dynamic_serial_projection_seconds")
    if not isinstance(dynamic_seconds, (int, float)):
        raise ValueError("dynamic source has no complete serial projection")
    by_family = {row["arrival_family"]: row for row in rows}
    fixed_seconds = (
        int(config["matrix"]["fixed_beta_replays"])
        * float(by_family["BETA10000"]["elapsed_seconds"])
        + int(config["matrix"]["fixed_poisson_replays"])
        * float(by_family["POISSON10"]["elapsed_seconds"])
    )
    if any(row["actual_cqf_state_reads"] != 0 for row in rows):
        raise AssertionError("fixed cost closure read actual CQF state")
    return {
        "schema": "jf-r20-shadow-vq-full-matrix-cost-closure-v1",
        "decision": "COMPLETE_SERIAL_MATRIX_COST_MEASURED__BUSINESS_BUDGET_AND_AUTHORIZATION_STILL_REQUIRED",
        "dynamic_serial_projection_seconds": float(dynamic_seconds),
        "fixed_serial_projection_seconds": fixed_seconds,
        "complete_31_replay_serial_projection_seconds": float(dynamic_seconds) + fixed_seconds,
        "rows": rows,
        "business_endpoint_accesses": 0,
        "training_updates": 0,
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
        result = {
            "schema": "jf-r20-shadow-vq-full-matrix-cost-closure-v1",
            "decision": "FAIL_FIXED_COST_CLOSURE__NO_SCIENTIFIC_RESULT",
            "error_type": type(error).__name__,
            "error": str(error),
            "business_endpoint_accesses": 0,
            "training_updates": 0,
        }
        exit_code = 1
    atomic_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
