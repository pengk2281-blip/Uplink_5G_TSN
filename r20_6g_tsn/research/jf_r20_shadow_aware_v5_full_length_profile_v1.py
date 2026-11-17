"""Bounded full-length TECH profile for the exact optimized shadow H2 path.

This runner never reads a business tape and never persists endpoint values.  It
profiles one source-shape Beta replay so that an engineering continuation is
allowed only when the full-length cost has a sufficiently large, exact-reuse
target.  The existing scientific and cost-gate decisions are not modified.
"""

from __future__ import annotations

import cProfile
import io
import json
import pstats
import time
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

from r20_6g_tsn.research import jf_r20_shadow_aware_formal_stage1_v1 as V1
from r20_6g_tsn.research import jf_r20_shadow_aware_formal_stage1_v2 as V2
from r20_6g_tsn.research import jf_r20_shadow_aware_v2_hard_stop_preflight_v1 as P
from r20_6g_tsn.research.jf_r20_shadow_aware_comparators_v4 import select_shadow_h2
from r20_6g_tsn.research.jf_r20_virtual_gateway_shadow_v2 import (
    IncrementalVirtualGatewayShadow,
)


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "r20_6g_tsn/configs/jf_r20_shadow_aware_v5_full_length_cost_gate_v1.json"
OUTPUT = ROOT / "r20_6g_tsn/artifacts/jf_r20_shadow_aware_v5_full_length_profile_v1"
TECH_NAMESPACE = "JF_R20_SHADOW_V5_FULL_LENGTH_PROFILE_TECH"
TECH_TAPE = 64002
HARD_SECONDS = 180.0
SHUTDOWN_GUARD_SECONDS = 5.0


def _function_rows(stats: pstats.Stats) -> list[dict[str, object]]:
    rows = []
    for (filename, line, function), (primitive, calls, self_seconds, cumulative, _) in stats.stats.items():
        rows.append(
            {
                "file": Path(filename).name,
                "line": int(line),
                "function": function,
                "primitive_calls": int(primitive),
                "calls": int(calls),
                "self_seconds": float(self_seconds),
                "cumulative_seconds": float(cumulative),
            }
        )
    return rows


def main() -> int:
    config = P.load(CONFIG)
    formal = deepcopy(P.load(V2.DEFAULT_FORMAL))
    formal["execution"]["arrival_periods"] = config["source_shape"]["arrival_periods"]
    formal["execution"]["drain_periods"] = config["source_shape"]["drain_periods"]
    formal["business_matrix"]["beta_probe"]["mechanism_epoch"] = config["source_shape"][
        "beta_mechanism_epoch"
    ]
    formal["business_matrix"]["poisson_control"]["mechanism_epoch"] = config[
        "source_shape"
    ]["poisson_mechanism_epoch"]

    identity = {
        "config_sha256": V2.sha256(CONFIG),
        "runner_sha256": V2.sha256(Path(__file__).resolve()),
        "comparator_sha256": V2.sha256(Path(select_shadow_h2.__code__.co_filename)),
        "shadow_sha256": V2.sha256(
            ROOT / "r20_6g_tsn/research/jf_r20_virtual_gateway_shadow_v2.py"
        ),
        "technical_namespace": TECH_NAMESPACE,
        "technical_tape": TECH_TAPE,
    }

    profiler = cProfile.Profile()
    started = time.perf_counter()
    deadline = started + HARD_SECONDS - SHUTDOWN_GUARD_SECONDS
    profiler.enable()
    try:
        _, diagnostics = V1.simulate_replay(
            TECH_NAMESPACE,
            TECH_TAPE,
            V1.method_spec("shadow_h2"),
            "BETA10000",
            formal,
            *P._dependencies(),
            executor=None,
            shadow_h2_selector=select_shadow_h2,
            shadow_factory=IncrementalVirtualGatewayShadow,
            deadline_monotonic=deadline,
        )
    finally:
        profiler.disable()
    elapsed = time.perf_counter() - started
    V2._check_deadline(deadline, "after profiled beta10000 H2")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    profiler.dump_stats(str(OUTPUT / "profile.pstats"))
    stats = pstats.Stats(profiler)
    rows = _function_rows(stats)
    total_self = sum(float(row["self_seconds"]) for row in rows)
    groups: dict[str, float] = defaultdict(float)
    for row in rows:
        groups[str(row["file"])] += float(row["self_seconds"])

    top_self = sorted(rows, key=lambda row: float(row["self_seconds"]), reverse=True)[:40]
    top_cumulative = sorted(
        rows, key=lambda row: float(row["cumulative_seconds"]), reverse=True
    )[:40]
    group_rows = [
        {
            "file": filename,
            "self_seconds": seconds,
            "self_share": seconds / total_self if total_self else 0.0,
        }
        for filename, seconds in sorted(groups.items(), key=lambda item: item[1], reverse=True)
    ]
    result = {
        "schema": "jf-r20-shadow-aware-v5-full-length-profile-v1",
        "decision_scope": "TECH_COST_ATTRIBUTION_ONLY__NO_BUSINESS_AUTHORIZATION",
        "execution": {
            "arrival_periods": config["source_shape"]["arrival_periods"],
            "drain_periods": config["source_shape"]["drain_periods"],
            "elapsed_seconds": elapsed,
            "profiled_self_seconds": total_self,
            "hard_wall_seconds": HARD_SECONDS,
            "decision_count": diagnostics["decision_count"],
            "mechanism_diagnostic_count": len(diagnostics["mechanism"]),
            "actual_cqf_state_reads": diagnostics["actual_cqf_state_reads"],
            "endpoint_values_persisted": False,
            "business_replays": 0,
            "training_updates": 0,
        },
        "module_self_time": group_rows,
        "top_self_time": top_self,
        "top_cumulative_time": top_cumulative,
        "reproducibility": identity,
    }
    P.atomic_write(OUTPUT / "results.json", result)

    text = io.StringIO()
    pstats.Stats(profiler, stream=text).strip_dirs().sort_stats("tottime").print_stats(80)
    (OUTPUT / "profile_top80.txt").write_text(text.getvalue(), encoding="utf-8")
    print(
        json.dumps(
            {
                "elapsed_seconds": elapsed,
                "decision_count": diagnostics["decision_count"],
                "top_module_self_share": group_rows[0] if group_rows else None,
                "result": str(OUTPUT / "results.json"),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
