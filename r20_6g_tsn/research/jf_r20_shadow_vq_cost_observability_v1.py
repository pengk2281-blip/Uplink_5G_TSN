"""Target-blind, checkpointed cost attribution for the four-scenario matched CE."""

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
from r20_6g_tsn.research.jf_r20_virtual_gateway_shadow_v2 import (
    IncrementalVirtualGatewayShadow,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "r20_6g_tsn/configs/jf_r20_shadow_vq_cost_observability_v1.json"
DEFAULT_OUTPUT = ROOT / "r20_6g_tsn/artifacts/jf_r20_shadow_vq_cost_observability_v1/results.json"


def atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


class ObservedSelector:
    def __init__(self, base: CostMatchedCeSelector, cell_id: str, progress_path: Path, milestones) -> None:
        self.base = base
        self.cell_id = str(cell_id)
        self.progress_path = progress_path
        self.milestones = frozenset(int(value) for value in milestones)
        self.last_epoch = None

    @property
    def calls(self) -> int:
        return self.base.calls

    def snapshot(self, status: str) -> dict[str, Any]:
        return {
            "schema": "jf-r20-shadow-vq-cost-observability-progress-v1",
            "status": status,
            "cell_id": self.cell_id,
            "completed_decisions": self.base.calls,
            "last_completed_decision_epoch": self.last_epoch,
            "telemetry": dict(self.base.telemetry or {}),
            "business_endpoint_accesses": 0,
            "training_updates": 0,
        }

    def __call__(self, shadow, candidates, **kwargs):
        decision = self.base(shadow, candidates, **kwargs)
        self.last_epoch = int(kwargs["decision_epoch"])
        if self.base.calls in self.milestones:
            atomic_json(self.progress_path, self.snapshot("CHECKPOINT"))
        return decision


def formal_fixture(arrival_periods: int, drain_periods: int) -> dict[str, Any]:
    formal = deepcopy(FORMAL.load(FORMAL.DEFAULT_FORMAL))
    formal["execution"]["arrival_periods"] = int(arrival_periods)
    formal["execution"]["drain_periods"] = int(drain_periods)
    formal["business_matrix"]["beta_probe"]["mechanism_epoch"] = -1
    formal["business_matrix"]["poisson_control"]["mechanism_epoch"] = -1
    return formal


def run_cell(
    config: Mapping[str, Any],
    section: Mapping[str, Any],
    cell: Mapping[str, Any],
    dependencies: tuple,
    beta_expected: tuple[float, ...],
    output_dir: Path,
    overall_deadline: float,
) -> dict[str, Any]:
    namespace = str(cell["namespace"])
    if "TECH" not in namespace:
        raise PermissionError("cost observability requires technical namespaces")
    telemetry: dict[str, float] = {}
    architecture = config.get("architecture", {})
    use_incremental = bool(architecture.get("incremental_shadow", False))
    share_reconstruction = bool(architecture.get("share_reconstruction", False))
    base = CostMatchedCeSelector(
        targets={name: float(value) for name, value in config["method"]["targets"].items()},
        utility_v=float(config["method"]["utility_v"]),
        arrival_family=str(cell["arrival_family"]),
        sample_count=int(config["method"]["sample_count"]),
        adapter=FORMAL.profile_adapter(),
        payload_bytes=int(dependencies[4]["fixed_model"]["payload_bytes"]),
        use_vq=bool(cell["use_vq"]),
        beta_expected_arrivals=beta_expected,
        telemetry=telemetry,
        share_reconstruction=share_reconstruction,
    )
    expected_decisions = int(section["arrival_periods"]) + int(section["drain_periods"]) - 1
    milestones = section.get("checkpoint_decisions", [expected_decisions])
    progress_path = output_dir / "progress" / f'{cell["id"]}.json'
    selector = ObservedSelector(base, str(cell["id"]), progress_path, milestones)
    started = time.perf_counter()
    cell_deadline = min(
        overall_deadline,
        started + float(section["per_cell_hard_seconds"]),
    )
    status = "PASS"
    error = None
    diagnostics = None
    try:
        _, diagnostics = FORMAL.simulate_replay(
            namespace,
            int(cell["tape"]),
            FORMAL.method_spec("shadow_h2"),
            str(cell["arrival_family"]),
            formal_fixture(int(section["arrival_periods"]), int(section["drain_periods"])),
            dependencies[0], dependencies[1], dependencies[2], dependencies[3],
            dependencies[4], dependencies[6], dependencies[7], dependencies[8],
            dependencies[9], dependencies[5],
            shadow_h2_selector=selector,
            **(
                {"shadow_factory": IncrementalVirtualGatewayShadow}
                if use_incremental else {}
            ),
            deadline_monotonic=cell_deadline,
        )
    except Exception as caught:
        status = "TIMEOUT" if isinstance(caught, TimeoutError) else "ERROR"
        error = {"type": type(caught).__name__, "message": str(caught)}
    elapsed = time.perf_counter() - started
    if status == "PASS" and elapsed > float(section["per_cell_hard_seconds"]):
        status = "TIMEOUT_AFTER_RETURN"
        error = {"type": "TimeoutError", "message": "cell returned after its hard wall clock"}
    selector_seconds = float(telemetry.get("selector_total_seconds", 0.0))
    row = {
        "schema": "jf-r20-shadow-vq-cost-observability-cell-v1",
        "cell_id": cell["id"],
        "arrival_family": cell["arrival_family"],
        "use_vq": bool(cell["use_vq"]),
        "status": status,
        "elapsed_seconds": elapsed,
        "expected_decisions": expected_decisions,
        "completed_decisions": selector.calls,
        "outer_and_final_seconds": max(0.0, elapsed - selector_seconds),
        "telemetry": telemetry,
        "architecture": {
            "incremental_shadow": use_incremental,
            "share_reconstruction": share_reconstruction,
        },
        "actual_cqf_state_reads": None if diagnostics is None else diagnostics["actual_cqf_state_reads"],
        "business_endpoint_accesses": 0,
        "training_updates": 0,
        "error": error,
    }
    atomic_json(output_dir / "cells" / f'{cell["id"]}.json', row)
    atomic_json(progress_path, selector.snapshot("CELL_FINAL_" + status))
    return row


def execute(config_path: Path, output_path: Path) -> dict[str, Any]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    execution = config["execution"]
    if execution["business_authorized"] or execution["business_endpoint_accesses"] != 0:
        raise PermissionError("cost observability must remain target blind")
    if execution["training_updates"] != 0:
        raise PermissionError("training must remain closed")
    output_dir = output_path.parent
    started = time.perf_counter()
    overall_deadline = started + float(execution["aggregate_hard_seconds"])
    dependencies = LOCKED._dependencies()
    beta_expected = tuple(
        10000.0 * value for value in SOURCE.beta_subframe_probabilities(3, 4, 1000)
    )
    rows = []
    short = config["short_arm_parity"]
    for cell in short["cells"]:
        rows.append(run_cell(config, short, cell, dependencies, beta_expected, output_dir, overall_deadline))
    short_rows = rows[:]
    short_pass = all(row["status"] == "PASS" for row in short_rows)
    selector_times = [float(row["telemetry"].get("selector_total_seconds", 0.0)) for row in short_rows]
    ratio = (
        max(selector_times) / min(selector_times)
        if short_pass and min(selector_times) > 0.0 else float("inf")
    )
    parity_pass = short_pass and ratio <= float(short["maximum_selector_time_ratio"])
    if parity_pass:
        full = config["full_source_shape"]
        for cell in full["cells"]:
            rows.append(run_cell(config, full, cell, dependencies, beta_expected, output_dir, overall_deadline))
    full_rows = rows[len(short_rows):]
    full_pass = len(full_rows) == 2 and all(row["status"] == "PASS" for row in full_rows)
    projection = None
    if full_pass:
        by_family = {row["arrival_family"]: row for row in full_rows}
        matrix = config["matrix_projection"]
        projection = (
            int(matrix["dynamic_beta_replays"]) * float(by_family["BETA10000"]["elapsed_seconds"])
            + int(matrix["dynamic_poisson_replays"]) * float(by_family["POISSON10"]["elapsed_seconds"])
        )
        decision = (
            "PASS_COST_OBSERVABILITY__DYNAMIC_SERIAL_PROJECTION_WITHIN_BUDGET__FIXED_COST_UNMEASURED"
            if projection <= float(matrix["dynamic_serial_budget_seconds"])
            else "STOP_DYNAMIC_SERIAL_PROJECTION_EXCEEDS_BUDGET__NO_ARCHITECTURE_AUTHORIZED"
        )
    elif not parity_pass:
        decision = "STOP_SHORT_ARM_COST_PARITY_FAILED__NO_FULL_COST_DIAGNOSIS"
    else:
        decision = "PARTIAL_FULL_COST_EVIDENCE__USE_CHECKPOINTS__NO_BUSINESS_AUTHORIZATION"
    result = {
        "schema": "jf-r20-shadow-vq-cost-observability-v1",
        "decision": decision,
        "elapsed_seconds": time.perf_counter() - started,
        "short_selector_time_ratio": ratio,
        "short_parity_pass": parity_pass,
        "dynamic_serial_projection_seconds": projection,
        "fixed_replay_cost_measured": False,
        "business_endpoint_accesses": 0,
        "training_updates": 0,
        "architecture": config.get("architecture", {}),
        "rows": rows,
    }
    return result


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        result = execute(args.config, args.output)
        exit_code = 0
    except Exception as error:
        result = {
            "schema": "jf-r20-shadow-vq-cost-observability-v1",
            "decision": "FAIL_COST_OBSERVABILITY_RUNNER__NO_SCIENTIFIC_RESULT",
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
