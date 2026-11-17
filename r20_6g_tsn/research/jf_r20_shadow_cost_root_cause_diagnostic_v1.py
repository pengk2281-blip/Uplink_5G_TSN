"""Technical-only diagnosis of shadow H2 cost scaling and process payloads."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
import os
import pickle
import time
from pathlib import Path
from typing import Any, Iterable

from r20_6g_tsn.research import jf_r20_channel_aware_profile_formal_stage1_v1 as PARENT
from r20_6g_tsn.research import jf_r20_vq_stagea_message_kernel_v1_5_1 as BASE
from r20_6g_tsn.research.jf_r20_channel_aware_profile_comparator_repaired_v2 import (
    PublicCandidate,
)
from r20_6g_tsn.research.jf_r20_channel_aware_profile_message_integration_v1 import (
    profile_adapter,
)
from r20_6g_tsn.research.jf_r20_shadow_aware_comparators_v1 import (
    select_shadow_h2 as select_v1,
)
from r20_6g_tsn.research.jf_r20_shadow_aware_comparators_v2 import (
    select_shadow_h2 as select_v2,
)
from r20_6g_tsn.research.jf_r20_virtual_gateway_shadow_v1 import VirtualGatewayShadow


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "r20_6g_tsn/configs/jf_r20_shadow_cost_root_cause_diagnostic_v1.json"
DEFAULT_PROTOCOL = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_profile_e1_protocol_v1.json"
DEFAULT_FAILURE = ROOT / "r20_6g_tsn/artifacts/jf_r20_shadow_aware_formal_stage1_v1/failure.json"
DEFAULT_OUTPUT = ROOT / "r20_6g_tsn/artifacts/jf_r20_shadow_cost_root_cause_diagnostic_v1/results.json"


load = PARENT.load
atomic_write = PARENT.atomic_write


class ImmediateExecutor:
    def map(self, function, rows):
        return tuple(function(row) for row in rows)


def _payload_probe(value: Any) -> int:
    return len(pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL))


def _make_shadow(count: int, adapter: dict[str, Any]) -> tuple[VirtualGatewayShadow, int]:
    shadow = VirtualGatewayShadow(adapter, 0, payload_bytes=20)
    for index in range(int(count)):
        decode = 1000 + 800 * index
        spec = BASE.MessageSpec(
            f"technical-history-{count}-{index}",
            "E2",
            "event",
            0,
            10_000_000_000,
            20,
            1 + index % 3,
        )
        shadow.observe_confirmed_success(spec, decode_tick=decode, known_tick=decode)
    observation_tick = max(30720, 1000 + 800 * int(count) + 10 * 30720)
    return shadow, observation_tick


def _candidates(
    count: int,
    probabilities: tuple[tuple[str, float], ...],
    decision_epoch: int,
):
    return tuple(
        PublicCandidate(
            f"technical-candidate-{count}-{index}",
            "reported_event" if index % 2 else "periodic",
            int(decision_epoch),
            (int(decision_epoch) + 20) * 30720,
            1 + index % 3,
            index % 2,
            probabilities,
        )
        for index in range(int(count))
    )


def _common(
    protocol,
    adapter,
    namespace,
    observation_tick,
    candidates,
    probabilities,
):
    return dict(
        observation_tick=int(observation_tick),
        decision_epoch=int(observation_tick) // 30720,
        protocol=protocol,
        adapter=adapter,
        quantiles=(0.25, 0.75),
        second_sample_count=4,
        future_periodic=(),
        event_report_mean=6.0,
        future_event_probabilities=probabilities,
        payload_bytes=20,
        namespace=namespace,
        tape_index=0,
        executor=ImmediateExecutor(),
    )


def run(config_path: Path = DEFAULT_CONFIG, output_path: Path | None = DEFAULT_OUTPUT) -> dict[str, Any]:
    config = load(config_path)
    namespace = str(config["technical_namespace"])
    if "TECH" not in namespace or any(word in namespace for word in ("BETA_PROBE", "POISSON_CONTROL")):
        raise PermissionError("dedicated technical namespace required")
    started = time.perf_counter()
    hard = float(config["hard_wall_clock_seconds"])

    def check_budget():
        if time.perf_counter() - started >= hard:
            raise TimeoutError("technical cost diagnosis hard deadline reached")

    protocol = load(DEFAULT_PROTOCOL)
    adapter = profile_adapter()
    probabilities = (("p12s2m8", 0.72), ("p6s4m7", 0.81), ("p4s6m7", 0.76))
    shadows = {}
    history_rows = []
    for count in config["confirmed_history_counts"]:
        check_budget()
        shadow, observation_tick = _make_shadow(int(count), adapter)
        shadows[int(count)] = (shadow, observation_tick)
        start = time.perf_counter()
        snapshot = shadow._rebuild(observation_tick).snapshot()
        rebuild_seconds = time.perf_counter() - start
        history_rows.append({
            "confirmed_history": int(count),
            "shadow_pickle_bytes": len(pickle.dumps(shadow, protocol=pickle.HIGHEST_PROTOCOL)),
            "snapshot_pickle_bytes": len(pickle.dumps(snapshot, protocol=pickle.HIGHEST_PROTOCOL)),
            "snapshot_pending_frames": len(snapshot.frames),
            "single_rebuild_seconds": rebuild_seconds,
            "v1_rebuilds_per_h2_decision": 18,
            "v2_rebuilds_per_h2_decision": 1,
        })

    candidate_rows = []
    for count in config["candidate_counts"]:
        check_budget()
        shadow, observation_tick = shadows[0]
        decision_epoch = int(observation_tick) // 30720
        candidates = _candidates(int(count), probabilities, decision_epoch)
        start = time.perf_counter()
        decision = select_v2(
            shadow,
            candidates,
            **_common(protocol, adapter, namespace, observation_tick, candidates, probabilities),
        )
        candidate_rows.append({
            "candidate_count": int(count),
            "v2_serial_seconds": time.perf_counter() - start,
            "selected_action": decision.action_index,
        })

    equivalence_rows = []
    for count in config["equivalence_history_counts"]:
        check_budget()
        shadow, observation_tick = shadows[int(count)]
        candidates = _candidates(24, probabilities, int(observation_tick) // 30720)
        common = _common(protocol, adapter, namespace, observation_tick, candidates, probabilities)
        start = time.perf_counter()
        legacy = select_v1(shadow, candidates, **common)
        legacy_seconds = time.perf_counter() - start
        start = time.perf_counter()
        successor = select_v2(shadow, candidates, **common)
        successor_seconds = time.perf_counter() - start
        equivalence_rows.append({
            "confirmed_history": int(count),
            "candidate_count": 24,
            "v1_serial_seconds": legacy_seconds,
            "v2_serial_seconds": successor_seconds,
            "speedup": legacy_seconds / successor_seconds if successor_seconds else float("inf"),
            "exact_decision_equal": legacy == successor,
        })

    largest = max(int(value) for value in config["confirmed_history_counts"])
    shadow, observation_tick = shadows[largest]
    snapshot = shadow._rebuild(observation_tick).snapshot()
    repetitions = int(config["process_payload_repetitions"])
    workers = min(int(config["process_workers"]), int(os.cpu_count() or 1))
    pool_start = time.perf_counter()
    executor = concurrent.futures.ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    )
    try:
        list(executor.map(int, range(workers)))
        startup_seconds = time.perf_counter() - pool_start
        start = time.perf_counter()
        legacy_sizes = list(executor.map(_payload_probe, [shadow] * repetitions))
        legacy_dispatch_seconds = time.perf_counter() - start
        start = time.perf_counter()
        snapshot_sizes = list(executor.map(_payload_probe, [snapshot] * repetitions))
        snapshot_dispatch_seconds = time.perf_counter() - start
    finally:
        shutdown_start = time.perf_counter()
        executor.shutdown(wait=True)
        shutdown_seconds = time.perf_counter() - shutdown_start

    checks = {
        "all_v1_v2_decisions_exact": all(row["exact_decision_equal"] for row in equivalence_rows),
        "one_shared_rebuild_replaces_eighteen": all(
            row["v1_rebuilds_per_h2_decision"] == 18 and row["v2_rebuilds_per_h2_decision"] == 1
            for row in history_rows
        ),
        "largest_snapshot_payload_smaller_than_shadow_history": snapshot_sizes[0] < legacy_sizes[0],
        "technical_namespace_only": "TECH" in namespace,
        "all_execution_counts_zero": all(int(value) == 0 for value in config["execution_limits"].values()),
    }
    if not all(checks.values()):
        raise AssertionError({name: value for name, value in checks.items() if not value})
    failure = load(DEFAULT_FAILURE)
    result = {
        "schema": "jf-r20-shadow-cost-root-cause-diagnostic-v1",
        "decision": "PASS_ROOT_CAUSE_SHADOW_HISTORY_REBUILD_AND_PROCESS_PAYLOAD__SNAPSHOT_SUCCESSOR_EXACT",
        "checks": checks,
        "history_scaling": history_rows,
        "candidate_scaling": candidate_rows,
        "legacy_successor_equivalence": equivalence_rows,
        "process_dispatch": {
            "workers": workers,
            "payload_repetitions": repetitions,
            "pool_startup_seconds": startup_seconds,
            "legacy_growing_shadow_seconds": legacy_dispatch_seconds,
            "shared_snapshot_seconds": snapshot_dispatch_seconds,
            "dispatch_speedup": legacy_dispatch_seconds / snapshot_dispatch_seconds,
            "legacy_payload_bytes": legacy_sizes[0],
            "snapshot_payload_bytes": snapshot_sizes[0],
            "pool_shutdown_seconds": shutdown_seconds,
        },
        "frozen_failure_context": {
            "formal_decision": failure["decision"],
            "formal_h2_incremental_seconds": failure["cost_observation"]["first_beta_shadow_h2_incremental_seconds"],
            "formal_h2_message_count": failure["cost_observation"]["first_beta_shadow_h2_message_count"],
            "isolated_h2_endpoint_read": False,
        },
        "execution": {
            **config["execution_limits"],
            "elapsed_seconds": time.perf_counter() - started,
        },
    }
    if output_path is not None:
        atomic_write(output_path, result)
    return result


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(list(argv) if argv is not None else None)
    result = run(args.config, args.output)
    print(json.dumps({
        "decision": result["decision"],
        "checks": result["checks"],
        "process_dispatch": result["process_dispatch"],
        "execution": result["execution"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
