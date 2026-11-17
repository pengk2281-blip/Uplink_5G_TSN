"""Full-length technical cost gate for the snapshot-sharing shadow H2 v2."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
import sys
import time
from copy import deepcopy
from pathlib import Path
from typing import Any, Iterable

from r20_6g_tsn.research import jf_r20_channel_aware_profile_formal_stage1_v1 as PARENT
from r20_6g_tsn.research import jf_r20_shadow_aware_formal_stage1_v1 as V1
from r20_6g_tsn.research import jf_r20_shadow_aware_formal_stage1_v2 as V2
from r20_6g_tsn.research.jf_r20_shadow_aware_comparators_v2 import select_shadow_h2


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "r20_6g_tsn/configs/jf_r20_shadow_aware_v2_source_shape_cost_gate_v1.json"

load = PARENT.load
atomic_write = PARENT.atomic_write
sha256 = PARENT.sha256


def dependencies():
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


def method_from_label(label: str):
    if label.startswith("fixed_"):
        return V1.method_spec("fixed", int(label.split("_", 1)[1]))
    return V1.method_spec(label)


def project_matrix(case_seconds: dict[str, float], config: dict[str, Any]) -> dict[str, float]:
    beta_development_labels = list(config["measured_cases"]["beta10000"][:-1])
    beta_baseline_labels = [
        *(f"fixed_{index}" for index in range(9)), "ce", "olla_0.01", "olla_0.10"
    ]
    poisson_baseline_labels = ["fixed_0", "ce", "olla_0.01", "olla_0.10"]
    development = sum(case_seconds[f"beta10000:{label}"] for label in beta_development_labels)
    beta_baseline = max(case_seconds[f"beta10000:{label}"] for label in beta_baseline_labels)
    poisson_baseline = max(case_seconds[f"poisson10:{label}"] for label in poisson_baseline_labels)
    beta_pairs = int(config["projection"]["formal_beta_pairs"]) * (
        case_seconds["beta10000:shadow_h2"] + beta_baseline
    )
    poisson_pairs = int(config["projection"]["formal_poisson_pairs"]) * (
        case_seconds["poisson10:shadow_h2"] + poisson_baseline
    )
    raw = development + beta_pairs + poisson_pairs
    projected = raw * float(config["projection"]["safety_multiplier"])
    return {
        "development_seconds": development,
        "beta_baseline_max_seconds": beta_baseline,
        "poisson_baseline_max_seconds": poisson_baseline,
        "beta_pairs_seconds": beta_pairs,
        "poisson_pairs_seconds": poisson_pairs,
        "raw_24_replay_seconds": raw,
        "projected_seconds_with_safety": projected,
    }


def execute(config_path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config = load(config_path)
    namespace = str(config["technical_namespace"])
    if "TECH" not in namespace:
        raise PermissionError("technical namespace required")
    formal = deepcopy(load(ROOT / config["formal_protocol"]))
    formal["execution"]["arrival_periods"] = int(config["source_shape"]["arrival_periods"])
    formal["execution"]["drain_periods"] = int(config["source_shape"]["drain_periods"])
    formal["business_matrix"]["beta_probe"]["mechanism_epoch"] = int(
        config["source_shape"]["beta_mechanism_epoch"]
    )
    formal["business_matrix"]["poisson_control"]["mechanism_epoch"] = int(
        config["source_shape"]["poisson_mechanism_epoch"]
    )
    deps = dependencies()
    started = time.perf_counter()
    hard_deadline = started + float(config["execution"]["cost_gate_wall_clock_seconds"])
    work_deadline = hard_deadline - float(config["execution"]["shutdown_guard_seconds"])
    checkpoint_dir = ROOT / config["execution"]["checkpoint_directory"]
    result_path = ROOT / config["execution"]["result_path"]
    failure_path = ROOT / config["execution"]["failure_path"]
    identity = {
        "config_sha256": sha256(config_path),
        "runner_sha256": sha256(Path(__file__).resolve()),
        "formal_v2_sha256": sha256(ROOT / config["formal_protocol"]),
        "comparator_v2_sha256": sha256(Path(select_shadow_h2.__code__.co_filename)),
    }
    cases = [
        (family, label)
        for family in ("beta10000", "poisson10")
        for label in config["measured_cases"][family]
    ]
    executor = concurrent.futures.ProcessPoolExecutor(
        max_workers=int(config["source_shape"]["parallel_workers"]),
        mp_context=multiprocessing.get_context("spawn"),
    )
    deadline_breached = False
    rows: list[dict[str, Any]] = []
    try:
        pool_start = time.perf_counter()
        list(executor.map(int, range(int(config["source_shape"]["parallel_workers"]))))
        pool_start_seconds = time.perf_counter() - pool_start
        for family, label in cases:
            V2._check_deadline(work_deadline, f"before technical cost case {family}:{label}")
            key = f"{family}__{label.replace('.', '_')}"
            checkpoint_path = checkpoint_dir / f"{key}.json"
            expected_identity = {**identity, "case": f"{family}:{label}"}
            if checkpoint_path.exists():
                row = load(checkpoint_path)
                if row.get("identity") != expected_identity:
                    raise ValueError(f"cost checkpoint identity mismatch: {checkpoint_path}")
            else:
                case_start = time.perf_counter()
                _, diagnostics = V1.simulate_replay(
                    namespace,
                    int(config["technical_tapes"][family]),
                    method_from_label(label),
                    "BETA10000" if family == "beta10000" else "POISSON10",
                    formal,
                    *deps,
                    executor=executor if label == "shadow_h2" else None,
                    shadow_h2_selector=select_shadow_h2,
                    deadline_monotonic=work_deadline,
                )
                V2._check_deadline(work_deadline, f"after technical cost case {family}:{label}")
                row = {
                    "identity": expected_identity,
                    "elapsed_seconds": time.perf_counter() - case_start,
                    "diagnostics": {
                        "decision_count": diagnostics["decision_count"],
                        "mechanism_diagnostic_count": len(diagnostics["mechanism"]),
                        "actual_cqf_state_reads": diagnostics["actual_cqf_state_reads"],
                    },
                }
                atomic_write(checkpoint_path, row)
            rows.append(row)
            print(json.dumps({
                "completed": f"{family}:{label}",
                "case_seconds": row["elapsed_seconds"],
                "total_seconds": time.perf_counter() - started,
            }), flush=True)
        case_seconds = {
            row["identity"]["case"]: float(row["elapsed_seconds"]) for row in rows
        }
        projection = project_matrix(case_seconds, config)
        threshold = float(config["projection"]["formal_hard_wall_clock_seconds"])
        passed = projection["projected_seconds_with_safety"] <= threshold
        result = {
            "schema": "jf-r20-shadow-aware-v2-source-shape-cost-gate-v1",
            "decision": (
                "PASS_V2_SOURCE_SHAPE_FULL_LENGTH_COST_GATE__BUSINESS_AUTHORIZATION_STILL_SEPARATE"
                if passed else
                "STOP_V2_SOURCE_SHAPE_COST_PROJECTION_EXCEEDS_FORMAL_HARD_WALL__NO_BUSINESS_AUTHORIZATION"
            ),
            "scope": {
                "technical_namespace": namespace,
                "arrival_periods": formal["execution"]["arrival_periods"],
                "drain_periods": formal["execution"]["drain_periods"],
                "parallel_workers": config["source_shape"]["parallel_workers"],
                "pool_start_seconds": pool_start_seconds,
                **config["execution_limits"],
            },
            "case_timings": [
                {
                    "case": row["identity"]["case"],
                    "elapsed_seconds": row["elapsed_seconds"],
                    "diagnostics": row["diagnostics"],
                }
                for row in rows
            ],
            "projection": {
                **projection,
                "safety_multiplier": config["projection"]["safety_multiplier"],
                "formal_hard_wall_clock_seconds": threshold,
                "pass": passed,
            },
            "execution": {
                "measured_cases": len(rows),
                "elapsed_before_pool_shutdown_seconds": time.perf_counter() - started,
                "endpoint_values_persisted": False,
            },
            "reproducibility": identity,
        }
        atomic_write(result_path, result)
        return result
    except TimeoutError as error:
        deadline_breached = True
        failure = {
            "schema": "jf-r20-shadow-aware-v2-source-shape-cost-gate-v1-failure",
            "decision": "STOP_TECHNICAL_COST_GATE_HARD_DEADLINE__NO_BUSINESS_AUTHORIZATION",
            "reason": str(error),
            "completed_cases": len(rows),
            "elapsed_seconds": time.perf_counter() - started,
            "execution_limits": config["execution_limits"],
            "reproducibility": identity,
        }
        atomic_write(failure_path, failure)
        raise
    finally:
        if deadline_breached:
            V2.hard_stop_process_pool(executor)
        else:
            executor.shutdown(wait=True, cancel_futures=True)


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args(list(argv) if argv is not None else None)
    result = execute(args.config)
    print(json.dumps({"decision": result["decision"], "projection": result["projection"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
