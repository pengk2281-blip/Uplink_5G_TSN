"""Deadline-aware snapshot-sharing successor to incomplete formal Stage 1 v1.

This module is inert without a new v2-specific hash-bound authorization.  It
does not treat the consumed v1 authorization as reusable.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Mapping

from r20_6g_tsn.research import jf_r20_channel_aware_profile_formal_stage1_v1 as PARENT
from r20_6g_tsn.research import jf_r20_shadow_aware_formal_stage1_v1 as V1
from r20_6g_tsn.research.jf_r20_shadow_aware_comparators_v2 import select_shadow_h2


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FORMAL = ROOT / "r20_6g_tsn/configs/jf_r20_shadow_aware_formal_stage1_v2.json"
DEFAULT_AUTHORIZATION = ROOT / "r20_6g_tsn/configs/jf_r20_shadow_aware_stage1_execution_authorization_v2.json"


load = PARENT.load
sha256 = PARENT.sha256
atomic_write = PARENT.atomic_write


def validate_authorization(formal_path: Path, authorization_path: Path) -> dict[str, Any]:
    if not authorization_path.is_file():
        raise PermissionError("new v2 business authorization is absent")
    authorization = load(authorization_path)
    if not authorization.get("authorized") or authorization.get("scope") != "single_no_training_shadow_stage1_v2":
        raise PermissionError("v2 shadow Stage 1 authorization is absent or has the wrong scope")
    if authorization.get("formal_protocol_sha256") != sha256(formal_path):
        raise PermissionError("v2 formal protocol hash mismatch")
    for relative, expected in authorization.get("bound_files", {}).items():
        path = ROOT / relative
        if not path.is_file() or sha256(path) != expected:
            raise PermissionError(f"v2 bound file hash mismatch: {relative}")
    return authorization


def _check_deadline(deadline_monotonic: float, label: str) -> None:
    if time.perf_counter() >= float(deadline_monotonic):
        raise TimeoutError(f"v2 hard deadline reached {label}")


def hard_stop_process_pool(executor: concurrent.futures.ProcessPoolExecutor) -> None:
    """Terminate this runner's exact worker set after a deadline breach.

    Python 3.12 has no public ``terminate_workers`` API.  Capture only the
    processes owned by this executor, cancel work that has not started, then
    terminate/kill any survivor.  This path is reserved for deadline failure;
    successful runs keep the documented graceful shutdown path.
    """

    processes = tuple((getattr(executor, "_processes", None) or {}).values())
    executor.shutdown(wait=False, cancel_futures=True)
    for process in processes:
        if process.is_alive():
            process.terminate()
    for process in processes:
        process.join(timeout=1.0)
    for process in processes:
        if process.is_alive():
            process.kill()
            process.join(timeout=1.0)
    if any(process.is_alive() for process in processes):
        raise RuntimeError("v2 hard stop could not terminate all owned workers")


def checkpointed_replay(
    checkpoint_dir: Path,
    identity: Mapping[str, Any],
    key: str,
    deadline_monotonic: float,
    run_function,
) -> dict[str, Any]:
    """Commit only a complete replay that finishes before the work deadline."""

    path = checkpoint_dir / f"{key}.json"
    expected = {**identity, "replay_key": key}
    if path.exists():
        row = load(path)
        if row.get("identity") != expected:
            raise ValueError(f"v2 checkpoint identity mismatch: {path}")
        return row
    _check_deadline(deadline_monotonic, "before replay")
    result, diagnostics = run_function()
    _check_deadline(deadline_monotonic, "before checkpoint commit")
    contributions = V1.ENDPOINT.generation_epoch_contributions(result, 30720, 1000)
    row = {
        "identity": expected,
        "contributions": {
            name: [list(item) for item in values] for name, values in contributions.items()
        },
        "summary": V1.ENDPOINT.endpoint_summary(contributions),
        "diagnostics": diagnostics,
    }
    atomic_write(path, row)
    return row


def execute(
    formal_path: Path = DEFAULT_FORMAL,
    authorization_path: Path = DEFAULT_AUTHORIZATION,
) -> dict[str, Any]:
    formal = load(formal_path)
    authorization = validate_authorization(formal_path, authorization_path)
    started = time.perf_counter()
    hard_deadline = started + float(formal["execution"]["hard_wall_clock_seconds"])
    work_deadline = hard_deadline - float(
        formal["execution"]["cooperative_shutdown_guard_seconds"]
    )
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
    checkpoint_dir = ROOT / formal["execution"]["checkpoint_directory"]
    identity = {
        "formal_sha256": sha256(formal_path),
        "authorization_sha256": sha256(authorization_path),
        "runner_sha256": sha256(Path(__file__).resolve()),
        "comparator_sha256": sha256(Path(select_shadow_h2.__code__.co_filename)),
    }

    executor = concurrent.futures.ProcessPoolExecutor(
        max_workers=int(formal["shadow_h2"]["parallel_workers"]),
        mp_context=multiprocessing.get_context("spawn"),
    )
    deadline_breached = False
    try:
        list(executor.map(int, range(int(formal["shadow_h2"]["parallel_workers"]))))

        def run_one(stage, namespace, tape, name, family, static_action=None):
            _check_deadline(work_deadline, "before next atomic replay")
            key = PARENT.replay_key(stage, name, tape, static_action)
            row = checkpointed_replay(
                checkpoint_dir,
                identity,
                key,
                work_deadline,
                lambda: V1.simulate_replay(
                    namespace,
                    tape,
                    V1.method_spec(name, static_action),
                    family,
                    formal,
                    protocol,
                    amendment,
                    srs_population,
                    link,
                    recurrent,
                    metadata,
                    curves,
                    prior_sinr,
                    prior_probabilities,
                    deployment,
                    executor=executor if name == "shadow_h2" else None,
                    shadow_h2_selector=select_shadow_h2,
                    deadline_monotonic=work_deadline,
                ),
            )
            print(json.dumps({
                "completed": key,
                "elapsed_seconds": time.perf_counter() - started,
            }), flush=True)
            return row

        dev = formal["business_matrix"]["development"]
        development = []
        for action in range(9):
            row = run_one(
                "development", dev["namespace"], int(dev["tapes"][0]),
                "fixed", "BETA10000", action,
            )
            development.append({"method": "fixed", "static_action": action, **row})
        for name in ("ce", "olla_0.01", "olla_0.10"):
            row = run_one(
                "development", dev["namespace"], int(dev["tapes"][0]),
                name, "BETA10000",
            )
            development.append({"method": name, **row})
        fixed_index = V1.select_development_baseline(
            development[:9], formal["gates"]["classes"]
        )
        nonplanning = [development[fixed_index], *development[9:]]
        baseline = nonplanning[
            V1.select_development_baseline(nonplanning, formal["gates"]["classes"])
        ]
        baseline_name = str(baseline["method"])
        baseline_action = baseline.get("static_action")

        stage_rows = {}
        for stage, family in (("beta_probe", "BETA10000"), ("poisson_control", "POISSON10")):
            cfg = formal["business_matrix"][stage]
            candidates, baselines = [], []
            for tape in cfg["tapes"]:
                candidates.append(run_one(
                    stage, cfg["namespace"], int(tape), "shadow_h2", family
                ))
                baselines.append(run_one(
                    stage,
                    cfg["namespace"],
                    int(tape),
                    baseline_name,
                    family,
                    int(baseline_action) if baseline_action is not None else None,
                ))
            stage_rows[stage] = {"shadow_h2": candidates, "baseline": baselines}
        _check_deadline(work_deadline, "before final gate")
        gate = V1.constrained_total_gate(
            stage_rows["beta_probe"]["shadow_h2"],
            stage_rows["beta_probe"]["baseline"],
            formal,
            [
                *stage_rows["beta_probe"]["shadow_h2"],
                *stage_rows["poisson_control"]["shadow_h2"],
            ],
        )
        decision = (
            "PASS_SHADOW_STAGE1_ADAPTIVE_VALUE__AUTHORIZE_SEPARATE_VQ_STAGE2_DESIGN"
            if gate["pass"]
            else "STOP_SHADOW_STAGE1_NO_PREREGISTERED_ADAPTIVE_VALUE__NO_VQ_NO_LEARNING"
        )
        _check_deadline(work_deadline, "before result commit")
        result = {
            "schema": "jf-r20-shadow-aware-formal-stage1-v2",
            "decision": decision,
            "development": development,
            "frozen_primary_comparator": {
                "method": baseline_name,
                "static_action": baseline_action,
                "development_summary": baseline["summary"],
            },
            **stage_rows,
            "primary_gate": gate,
            "execution": {
                "complete_replays": 24,
                "elapsed_seconds": time.perf_counter() - started,
                "hard_wall_clock_seconds": formal["execution"]["hard_wall_clock_seconds"],
                "training_updates": 0,
                "evaluation_or_confirmation_accesses": 0,
            },
            "reproducibility": {
                **identity,
                "authorization_id": authorization["id"],
                "bound_files": authorization["bound_files"],
            },
        }
        atomic_write(ROOT / formal["execution"]["result_path"], result)
        return result
    except TimeoutError as error:
        deadline_breached = True
        failure = {
            "schema": "jf-r20-shadow-aware-formal-stage1-v2-runtime-stop",
            "decision": "STOP_V2_HARD_DEADLINE__NO_PARTIAL_REPLAY_COMMIT__NO_SCIENTIFIC_RESULT",
            "reason": str(error),
            "elapsed_seconds": time.perf_counter() - started,
            "hard_wall_clock_seconds": formal["execution"]["hard_wall_clock_seconds"],
            "training_updates": 0,
            "evaluation_or_confirmation_accesses": 0,
        }
        atomic_write(ROOT / formal["execution"]["failure_path"], failure)
        raise
    finally:
        if deadline_breached:
            hard_stop_process_pool(executor)
        else:
            executor.shutdown(wait=True, cancel_futures=True)


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--formal", type=Path, default=DEFAULT_FORMAL)
    parser.add_argument("--authorization", type=Path, default=DEFAULT_AUTHORIZATION)
    args = parser.parse_args(list(argv) if argv is not None else None)
    result = execute(args.formal, args.authorization)
    print(json.dumps({"decision": result["decision"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
