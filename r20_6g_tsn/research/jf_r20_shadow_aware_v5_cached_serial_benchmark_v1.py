"""Technical full-kernel gate for cached serial shadow H2."""

from __future__ import annotations

import json
import time
from copy import deepcopy
from pathlib import Path

from r20_6g_tsn.research import jf_r20_shadow_aware_formal_stage1_v1 as V1
from r20_6g_tsn.research import jf_r20_shadow_aware_formal_stage1_v2 as V2
from r20_6g_tsn.research import jf_r20_shadow_aware_v2_hard_stop_preflight_v1 as P
from r20_6g_tsn.research.jf_r20_shadow_aware_comparators_v2 import select_shadow_h2 as select_v2
from r20_6g_tsn.research.jf_r20_shadow_aware_comparators_v4 import select_shadow_h2 as select_v4
from r20_6g_tsn.research.jf_r20_virtual_gateway_shadow_v2 import IncrementalVirtualGatewayShadow


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "r20_6g_tsn/artifacts/jf_r20_shadow_aware_v5_cached_serial_benchmark_v1/results.json"


def simulate(selector, executor, shadow_factory=None):
    formal = deepcopy(P.load(V2.DEFAULT_FORMAL))
    formal["execution"]["arrival_periods"] = 128
    formal["execution"]["drain_periods"] = 5
    formal["business_matrix"]["beta_probe"]["mechanism_epoch"] = 64
    kwargs = {}
    if shadow_factory is not None:
        kwargs["shadow_factory"] = shadow_factory
    return V1.simulate_replay(
        "JF_R20_SHADOW_V5_CACHED_SERIAL_BENCHMARK_TECH",
        63000,
        V1.method_spec("shadow_h2"),
        "BETA10000",
        formal,
        *P._dependencies(),
        executor=executor,
        shadow_h2_selector=selector,
        **kwargs,
    )


def main() -> int:
    started = time.perf_counter()
    reference_result, reference_diagnostics = simulate(select_v2, P.ImmediateExecutor())
    reference_seconds = time.perf_counter() - started
    started = time.perf_counter()
    successor_result, successor_diagnostics = simulate(
        select_v4, None, IncrementalVirtualGatewayShadow
    )
    successor_seconds = time.perf_counter() - started
    exact = reference_result == successor_result and reference_diagnostics == successor_diagnostics
    speedup = reference_seconds / successor_seconds
    checks = {
        "technical_namespace_only": True,
        "full_result_and_diagnostics_exact": exact,
        "speedup_at_least_2x": speedup >= 2.0,
        "projected_full_length_h2_at_most_17_seconds": successor_seconds * 1005 / 133 <= 17.0,
    }
    result = {
        "schema": "jf-r20-shadow-aware-v5-cached-serial-benchmark-v1",
        "decision": (
            "PASS_CACHED_SERIAL_EXACT_AND_COST_TARGET__ALLOW_BACKGROUND_FULL_LENGTH_TECH_RERUN"
            if all(checks.values()) else
            "STOP_CACHED_SERIAL_COST_TARGET_NOT_MET__NO_FULL_LENGTH_RERUN"
        ),
        "checks": checks,
        "benchmark": {
            "epochs_including_drain": 133,
            "reference_seconds": reference_seconds,
            "cached_serial_seconds": successor_seconds,
            "speedup": speedup,
            "linear_projected_1005_epoch_seconds": successor_seconds * 1005 / 133,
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
