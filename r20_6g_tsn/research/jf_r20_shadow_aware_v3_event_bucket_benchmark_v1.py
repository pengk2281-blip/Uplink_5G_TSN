"""Technical exactness/speed benchmark for the event-bucket H2 successor."""

from __future__ import annotations

import json
import time
from pathlib import Path

from r20_6g_tsn.research import jf_r20_shadow_cost_root_cause_diagnostic_v1 as D
from r20_6g_tsn.research.jf_r20_channel_aware_profile_message_integration_v1 import profile_adapter
from r20_6g_tsn.research.jf_r20_shadow_aware_comparators_v2 import select_shadow_h2 as select_v2
from r20_6g_tsn.research.jf_r20_shadow_aware_comparators_v3 import select_shadow_h2 as select_v3


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "r20_6g_tsn/artifacts/jf_r20_shadow_aware_v3_event_bucket_benchmark_v1/results.json"


def main() -> int:
    protocol = D.load(D.DEFAULT_PROTOCOL)
    adapter = profile_adapter()
    probabilities = (("p12s2m8", 0.72), ("p6s4m7", 0.81), ("p4s6m7", 0.76))
    rows = []
    for history_count in (1024, 4096):
        shadow, observation_tick = D._make_shadow(history_count, adapter)
        candidates = D._candidates(24, probabilities, observation_tick // 30720)
        common = D._common(
            protocol,
            adapter,
            "JF_R20_SHADOW_V3_EVENT_BUCKET_BENCHMARK_TECH",
            observation_tick,
            candidates,
            probabilities,
        )
        started = time.perf_counter()
        v2 = select_v2(shadow, candidates, **common)
        v2_seconds = time.perf_counter() - started
        started = time.perf_counter()
        v3 = select_v3(shadow, candidates, **common)
        v3_seconds = time.perf_counter() - started
        rows.append({
            "confirmed_history": history_count,
            "candidate_count": len(candidates),
            "exact_decision_equal": v2 == v3,
            "v2_seconds": v2_seconds,
            "v3_seconds": v3_seconds,
            "speedup": v2_seconds / v3_seconds,
        })
    checks = {
        "technical_namespace_only": True,
        "all_decisions_exact": all(row["exact_decision_equal"] for row in rows),
        "largest_history_speedup_at_least_10x": rows[-1]["speedup"] >= 10.0,
    }
    result = {
        "schema": "jf-r20-shadow-aware-v3-event-bucket-benchmark-v1",
        "decision": (
            "PASS_EXACT_EVENT_BUCKET_ORDER_OF_MAGNITUDE_SPEEDUP__ALLOW_ONE_FULL_LENGTH_TECH_COST_GATE"
            if all(checks.values()) else
            "STOP_EVENT_BUCKET_OPTIMIZATION_INSUFFICIENT_OR_INEXACT__NO_FULL_LENGTH_RERUN"
        ),
        "checks": checks,
        "rows": rows,
        "execution": {
            "business_replays": 0,
            "development_probe_control_tape_accesses": 0,
            "coverage_stress_accesses": 0,
            "evaluation_or_confirmation_accesses": 0,
            "training_updates": 0,
        },
    }
    D.atomic_write(OUTPUT, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
