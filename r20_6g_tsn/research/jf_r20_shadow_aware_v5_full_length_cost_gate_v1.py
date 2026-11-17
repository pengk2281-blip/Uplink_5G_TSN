"""Background-safe full-length technical cost gate for optimized exact H2."""

from __future__ import annotations

import json
import sys
import time
from copy import deepcopy
from pathlib import Path

from r20_6g_tsn.research import jf_r20_shadow_aware_formal_stage1_v1 as V1
from r20_6g_tsn.research import jf_r20_shadow_aware_formal_stage1_v2 as V2
from r20_6g_tsn.research import jf_r20_shadow_aware_v2_hard_stop_preflight_v1 as P
from r20_6g_tsn.research.jf_r20_shadow_aware_comparators_v4 import select_shadow_h2
from r20_6g_tsn.research.jf_r20_virtual_gateway_shadow_v2 import IncrementalVirtualGatewayShadow


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "r20_6g_tsn/configs/jf_r20_shadow_aware_v5_full_length_cost_gate_v1.json"


def main() -> int:
    config = P.load(CONFIG)
    if "TECH" not in config["technical_namespace"]:
        raise PermissionError("technical namespace required")
    formal = deepcopy(P.load(V2.DEFAULT_FORMAL))
    formal["execution"]["arrival_periods"] = config["source_shape"]["arrival_periods"]
    formal["execution"]["drain_periods"] = config["source_shape"]["drain_periods"]
    formal["business_matrix"]["beta_probe"]["mechanism_epoch"] = config["source_shape"]["beta_mechanism_epoch"]
    formal["business_matrix"]["poisson_control"]["mechanism_epoch"] = config["source_shape"]["poisson_mechanism_epoch"]
    started = time.perf_counter()
    deadline = started + config["execution"]["hard_wall_clock_seconds"] - config["execution"]["shutdown_guard_seconds"]
    checkpoint_dir = ROOT / config["execution"]["checkpoint_directory"]
    identity = {
        "config_sha256": V2.sha256(CONFIG),
        "runner_sha256": V2.sha256(Path(__file__).resolve()),
        "comparator_sha256": V2.sha256(Path(select_shadow_h2.__code__.co_filename)),
        "shadow_sha256": V2.sha256(
            ROOT / "r20_6g_tsn/research/jf_r20_virtual_gateway_shadow_v2.py"
        ),
    }
    rows = []
    try:
        for family, arrival in (("beta10000", "BETA10000"), ("poisson10", "POISSON10")):
            key = f"{family}__shadow_h2"
            path = checkpoint_dir / f"{key}.json"
            expected = {**identity, "case": f"{family}:shadow_h2"}
            if path.exists():
                row = P.load(path)
                if row["identity"] != expected:
                    raise ValueError(f"checkpoint identity mismatch: {path}")
            else:
                case_started = time.perf_counter()
                _, diagnostics = V1.simulate_replay(
                    config["technical_namespace"],
                    config["technical_tapes"][family],
                    V1.method_spec("shadow_h2"),
                    arrival,
                    formal,
                    *P._dependencies(),
                    executor=None,
                    shadow_h2_selector=select_shadow_h2,
                    shadow_factory=IncrementalVirtualGatewayShadow,
                    deadline_monotonic=deadline,
                )
                V2._check_deadline(deadline, f"after {family} H2")
                row = {
                    "identity": expected,
                    "elapsed_seconds": time.perf_counter() - case_started,
                    "diagnostics": {
                        "decision_count": diagnostics["decision_count"],
                        "mechanism_diagnostic_count": len(diagnostics["mechanism"]),
                        "actual_cqf_state_reads": diagnostics["actual_cqf_state_reads"],
                    },
                }
                P.atomic_write(path, row)
            rows.append(row)
            print(json.dumps({"completed": expected["case"], "seconds": row["elapsed_seconds"]}), flush=True)
        costs = config["frozen_nonplanning_cost_seconds"]
        beta_h2, poisson_h2 = (row["elapsed_seconds"] for row in rows)
        raw = (
            costs["beta_development_12_replays"]
            + config["projection"]["formal_beta_pairs"] * (beta_h2 + costs["beta_baseline_max"])
            + config["projection"]["formal_poisson_pairs"] * (poisson_h2 + costs["poisson_baseline_max"])
        )
        projected = raw * config["projection"]["safety_multiplier"]
        passed = projected <= config["projection"]["formal_hard_wall_clock_seconds"]
        result = {
            "schema": "jf-r20-shadow-aware-v5-full-length-cost-gate-v1",
            "decision": (
                "PASS_OPTIMIZED_EXACT_H2_FULL_LENGTH_COST_GATE__BUSINESS_AUTHORIZATION_STILL_SEPARATE"
                if passed else
                "STOP_OPTIMIZED_H2_COST_GATE_EXCEEDS_FORMAL_WALL__NO_BUSINESS_AUTHORIZATION"
            ),
            "case_timings": [
                {"case": row["identity"]["case"], "elapsed_seconds": row["elapsed_seconds"], "diagnostics": row["diagnostics"]}
                for row in rows
            ],
            "projection": {
                "raw_24_replay_seconds": raw,
                "safety_multiplier": config["projection"]["safety_multiplier"],
                "projected_seconds_with_safety": projected,
                "formal_hard_wall_clock_seconds": config["projection"]["formal_hard_wall_clock_seconds"],
                "pass": passed,
            },
            "execution": {
                "elapsed_seconds": time.perf_counter() - started,
                "endpoint_values_persisted": False,
                **config["execution_limits"],
            },
            "reproducibility": identity,
        }
        P.atomic_write(ROOT / config["execution"]["result_path"], result)
        print(json.dumps({"decision": result["decision"], "projection": result["projection"]}, ensure_ascii=False), flush=True)
        return 0
    except TimeoutError as error:
        failure = {
            "schema": "jf-r20-shadow-aware-v5-full-length-cost-gate-v1-failure",
            "decision": "STOP_OPTIMIZED_TECHNICAL_COST_GATE_HARD_DEADLINE__NO_BUSINESS_AUTHORIZATION",
            "reason": str(error),
            "completed_cases": len(rows),
            "elapsed_seconds": time.perf_counter() - started,
            "execution_limits": config["execution_limits"],
            "reproducibility": identity,
        }
        P.atomic_write(ROOT / config["execution"]["failure_path"], failure)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
