"""Technical proof that the v2 deadline stops inside an atomic replay."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
import time
from copy import deepcopy
from pathlib import Path
from typing import Any, Iterable

from r20_6g_tsn.research import jf_r20_channel_aware_profile_formal_stage1_v1 as PARENT
from r20_6g_tsn.research import jf_r20_shadow_aware_formal_stage1_v1 as V1
from r20_6g_tsn.research import jf_r20_shadow_aware_formal_stage1_v2 as V2
from r20_6g_tsn.research.jf_r20_shadow_aware_comparators_v2 import select_shadow_h2


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "r20_6g_tsn/configs/jf_r20_shadow_aware_v2_hard_stop_preflight_v1.json"
DEFAULT_OUTPUT = ROOT / "r20_6g_tsn/artifacts/jf_r20_shadow_aware_v2_hard_stop_preflight_v1/results.json"


load = PARENT.load
atomic_write = PARENT.atomic_write


class ImmediateExecutor:
    def map(self, function, rows):
        return tuple(function(row) for row in rows)


def _dependencies():
    protocol = load(PARENT.DEFAULT_PROTOCOL)
    amendment = load(PARENT.DEFAULT_AMENDMENT)
    srs_population = load(PARENT.DEFAULT_SRS_POPULATION)
    link = load(PARENT.DEFAULT_LINK)
    recurrent = load(PARENT.DEFAULT_RECURRENT)
    separability = load(PARENT.DEFAULT_SEPARABILITY)
    deployment = load(V1.DEFAULT_SUCCESSOR)
    metadata = V1.profile_metadata(separability, protocol)
    curves = V1.load_floor_curves(metadata)
    prior_sinr, prior_probabilities = PARENT.fixed_population_prior(
        amendment, protocol, link, metadata, curves
    )
    return (
        protocol, amendment, srs_population, link, recurrent, metadata, curves,
        prior_sinr, prior_probabilities, deployment,
    )


def _formal(config: dict[str, Any], fixture_name: str) -> dict[str, Any]:
    formal = deepcopy(load(V2.DEFAULT_FORMAL))
    fixture = config[fixture_name]
    formal["execution"]["arrival_periods"] = int(fixture["arrival_periods"])
    formal["execution"]["drain_periods"] = int(fixture["drain_periods"])
    formal["business_matrix"]["poisson_control"]["mechanism_epoch"] = 1
    return formal


def _simulate(config, fixture_name, tape_index, deadline, executor=None):
    dependencies = _dependencies()
    return V1.simulate_replay(
        str(config["technical_namespace"]),
        int(tape_index),
        V1.method_spec("shadow_h2"),
        str(config[fixture_name]["arrival_family"]),
        _formal(config, fixture_name),
        dependencies[0],
        dependencies[1],
        dependencies[2],
        dependencies[3],
        dependencies[4],
        dependencies[5],
        dependencies[6],
        dependencies[7],
        dependencies[8],
        dependencies[9],
        executor=executor if executor is not None else ImmediateExecutor(),
        shadow_h2_selector=select_shadow_h2,
        deadline_monotonic=deadline,
    )


def run(config_path: Path = DEFAULT_CONFIG, output_path: Path | None = DEFAULT_OUTPUT):
    config = load(config_path)
    namespace = str(config["technical_namespace"])
    if "TECH" not in namespace:
        raise PermissionError("technical namespace required")
    complete_start = time.perf_counter()
    complete_deadline = complete_start + float(config["complete_fixture"]["deadline_seconds"])
    result, diagnostics = _simulate(config, "complete_fixture", 51, complete_deadline)
    complete_seconds = time.perf_counter() - complete_start

    checkpoint_dir = ROOT / "r20_6g_tsn/artifacts/jf_r20_shadow_aware_v2_hard_stop_preflight_v1/checkpoints"
    checkpoint_key = "technical-timeout-replay"
    checkpoint_path = checkpoint_dir / f"{checkpoint_key}.json"
    if checkpoint_path.exists():
        raise AssertionError("reserved timeout checkpoint unexpectedly exists")
    timeout_start = time.perf_counter()
    timeout_deadline = timeout_start + float(config["timeout_fixture"]["deadline_seconds"])
    timeout_raised = False
    try:
        V2.checkpointed_replay(
            checkpoint_dir,
            {"technical": config["id"]},
            checkpoint_key,
            timeout_deadline,
            lambda: _simulate(config, "timeout_fixture", 52, timeout_deadline),
        )
    except TimeoutError:
        timeout_raised = True
    timeout_seconds = time.perf_counter() - timeout_start

    # Exercise the same spawn/process-pool and cleanup path used by the formal
    # runner.  The measurement includes cancel_futures plus worker shutdown, so
    # a cooperative exception that leaves workers running cannot pass.
    process_timeout_start = time.perf_counter()
    process_timeout_deadline = process_timeout_start + float(
        config["process_timeout_fixture"]["deadline_seconds"]
    )
    process_timeout_raised = False
    process_executor = concurrent.futures.ProcessPoolExecutor(
        max_workers=int(config["process_timeout_fixture"]["workers"]),
        mp_context=multiprocessing.get_context("spawn"),
    )
    try:
        list(process_executor.map(
            int, range(int(config["process_timeout_fixture"]["workers"]))
        ))
        process_timeout_deadline = time.perf_counter() + float(
            config["process_timeout_fixture"]["deadline_seconds"]
        )
        _simulate(
            config,
            "timeout_fixture",
            53,
            process_timeout_deadline,
            executor=process_executor,
        )
    except TimeoutError:
        process_timeout_raised = True
    finally:
        process_handles = tuple(
            (getattr(process_executor, "_processes", None) or {}).values()
        )
        V2.hard_stop_process_pool(process_executor)
    process_timeout_seconds = time.perf_counter() - process_timeout_start
    process_survivors = sum(process.is_alive() for process in process_handles)

    checks = {
        "short_replay_completes_before_deadline": complete_seconds < float(
            config["complete_fixture"]["deadline_seconds"]
        ),
        "short_replay_exercised_h2": diagnostics["decision_count"] > 0,
        "timeout_raised_inside_atomic_replay": timeout_raised,
        "timeout_did_not_commit_partial_checkpoint": not checkpoint_path.exists(),
        "timeout_stop_is_bounded": timeout_seconds <= float(
            config["timeout_fixture"]["maximum_observed_stop_seconds"]
        ),
        "process_pool_timeout_raised": process_timeout_raised,
        "process_pool_cleanup_is_bounded": process_timeout_seconds <= float(
            config["process_timeout_fixture"]["maximum_observed_stop_seconds"]
        ),
        "process_pool_has_no_survivors": process_survivors == 0,
        "actual_cqf_state_reads_zero": diagnostics["actual_cqf_state_reads"] == 0,
        "new_business_authorization_absent": not V2.DEFAULT_AUTHORIZATION.exists(),
        "all_execution_counts_zero": all(
            int(value) == 0 for value in config["execution_limits"].values()
        ),
    }
    if not all(checks.values()):
        raise AssertionError({name: value for name, value in checks.items() if not value})
    output = {
        "schema": "jf-r20-shadow-aware-v2-hard-stop-preflight-v1",
        "decision": "PASS_COOPERATIVE_IN_REPLAY_HARD_STOP__NO_PARTIAL_CHECKPOINT__BUSINESS_STILL_LOCKED",
        "checks": checks,
        "complete_fixture": {
            "elapsed_seconds": complete_seconds,
            "message_count": len(result.messages),
            "decision_count": diagnostics["decision_count"],
        },
        "timeout_fixture": {
            "registered_deadline_seconds": config["timeout_fixture"]["deadline_seconds"],
            "observed_stop_seconds": timeout_seconds,
            "partial_checkpoint_written": checkpoint_path.exists(),
        },
        "process_timeout_fixture": {
            "registered_deadline_seconds": config["process_timeout_fixture"]["deadline_seconds"],
            "workers": config["process_timeout_fixture"]["workers"],
            "observed_stop_including_pool_cleanup_seconds": process_timeout_seconds,
            "surviving_workers": process_survivors,
        },
        "execution": config["execution_limits"],
    }
    if output_path is not None:
        atomic_write(output_path, output)
    return output


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(list(argv) if argv is not None else None)
    result = run(args.config, args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
