"""Technical full-kernel benchmark for incremental virtual-shadow rebuilding."""

from __future__ import annotations

import json
import time
from copy import deepcopy
from pathlib import Path

from r20_6g_tsn.research import jf_r20_shadow_aware_formal_stage1_v1 as V1
from r20_6g_tsn.research import jf_r20_shadow_aware_formal_stage1_v2 as V2
from r20_6g_tsn.research import jf_r20_shadow_aware_v2_hard_stop_preflight_v1 as P
from r20_6g_tsn.research.jf_r20_shadow_aware_comparators_v2 import select_shadow_h2
from r20_6g_tsn.research.jf_r20_virtual_gateway_shadow_v1 import VirtualGatewayShadow
from r20_6g_tsn.research.jf_r20_virtual_gateway_shadow_v2 import IncrementalVirtualGatewayShadow


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "r20_6g_tsn/artifacts/jf_r20_shadow_aware_v4_incremental_benchmark_v1/results.json"


def simulate(factory):
    formal = deepcopy(P.load(V2.DEFAULT_FORMAL))
    formal["execution"]["arrival_periods"] = 128
    formal["execution"]["drain_periods"] = 5
    formal["business_matrix"]["beta_probe"]["mechanism_epoch"] = 64
    deps = P._dependencies()
    return V1.simulate_replay(
        "JF_R20_SHADOW_V4_INCREMENTAL_BENCHMARK_TECH",
        62000,
        V1.method_spec("shadow_h2"),
        "BETA10000",
        formal,
        *deps,
        executor=P.ImmediateExecutor(),
        shadow_h2_selector=select_shadow_h2,
        shadow_factory=factory,
    )


def main() -> int:
    started = time.perf_counter()
    reference_result, reference_diagnostics = simulate(VirtualGatewayShadow)
    reference_seconds = time.perf_counter() - started
    started = time.perf_counter()
    successor_result, successor_diagnostics = simulate(IncrementalVirtualGatewayShadow)
    successor_seconds = time.perf_counter() - started
    exact = (
        reference_result == successor_result
        and reference_diagnostics == successor_diagnostics
    )
    speedup = reference_seconds / successor_seconds
    checks = {
        "technical_namespace_only": True,
        "full_result_and_diagnostics_exact": exact,
        "speedup_at_least_2x_on_128_epoch_full_kernel": speedup >= 2.0,
    }
    result = {
        "schema": "jf-r20-shadow-aware-v4-incremental-benchmark-v1",
        "decision": (
            "PASS_INCREMENTAL_SHADOW_EXACT_AND_MATERIAL__ALLOW_FULL_LENGTH_TECH_COST_GATE"
            if all(checks.values()) else
            "STOP_INCREMENTAL_SHADOW_INSUFFICIENT_OR_INEXACT__NO_FULL_LENGTH_RERUN"
        ),
        "checks": checks,
        "benchmark": {
            "arrival_periods": 128,
            "drain_periods": 5,
            "reference_seconds": reference_seconds,
            "incremental_seconds": successor_seconds,
            "speedup": speedup,
            "decision_count": successor_diagnostics["decision_count"],
        },
        "execution": {
            "business_replays": 0,
            "development_probe_control_tape_accesses": 0,
            "coverage_stress_accesses": 0,
            "evaluation_or_confirmation_accesses": 0,
            "training_updates": 0,
        },
    }
    P.atomic_write(OUTPUT, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
