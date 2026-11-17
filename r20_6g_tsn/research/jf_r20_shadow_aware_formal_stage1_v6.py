"""One-time 1800-second no-training Stage 1 budget successor.

The scientific matrix, endpoints and gates are inherited unchanged.  Only the
prospectively frozen engineering wall clock and the previously verified exact
v5 execution path differ.  The module is inert without a v6-specific,
hash-bound user authorization.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Iterable

from r20_6g_tsn.research import jf_r20_channel_aware_profile_formal_stage1_v1 as PARENT
from r20_6g_tsn.research import jf_r20_shadow_aware_formal_stage1_v1 as V1
from r20_6g_tsn.research import jf_r20_shadow_aware_formal_stage1_v2 as V2
from r20_6g_tsn.research.jf_r20_shadow_aware_comparators_v4 import select_shadow_h2
from r20_6g_tsn.research.jf_r20_virtual_gateway_shadow_v2 import (
    IncrementalVirtualGatewayShadow,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FORMAL = ROOT / "r20_6g_tsn/configs/jf_r20_shadow_aware_formal_stage1_v6.json"
DEFAULT_AUTHORIZATION = ROOT / "r20_6g_tsn/configs/jf_r20_shadow_aware_stage1_execution_authorization_v6.json"

load = PARENT.load
sha256 = PARENT.sha256
atomic_write = PARENT.atomic_write


def validate_authorization(formal_path: Path, authorization_path: Path) -> dict[str, Any]:
    if not authorization_path.is_file():
        raise PermissionError("new v6 business authorization is absent")
    authorization = load(authorization_path)
    if not authorization.get("authorized") or authorization.get("scope") != "single_no_training_shadow_stage1_v6_1800s":
        raise PermissionError("v6 shadow Stage 1 authorization is absent or has the wrong scope")
    if authorization.get("formal_protocol_sha256") != sha256(formal_path):
        raise PermissionError("v6 formal protocol hash mismatch")
    for relative, expected in authorization.get("bound_files", {}).items():
        path = ROOT / relative
        if not path.is_file() or sha256(path) != expected:
            raise PermissionError(f"v6 bound file hash mismatch: {relative}")
    allowed = authorization.get("allowed", {})
    if int(allowed.get("hard_wall_clock_seconds", -1)) != 1800:
        raise PermissionError("v6 authorization must bind the 1800 second wall")
    if int(allowed.get("complete_replays", -1)) != 24:
        raise PermissionError("v6 authorization must bind exactly 24 complete replays")
    if int(allowed.get("training_updates", -1)) != 0:
        raise PermissionError("v6 authorization forbids training")
    return authorization


def _check_deadline(deadline_monotonic: float, label: str) -> None:
    if time.perf_counter() >= float(deadline_monotonic):
        raise TimeoutError(f"v6 hard deadline reached {label}")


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
        "shadow_sha256": sha256(ROOT / "r20_6g_tsn/research/jf_r20_virtual_gateway_shadow_v2.py"),
        "cqf_sha256": sha256(ROOT / "r20_6g_tsn/research/jf_r20_causal_cqf_projection_v2.py"),
    }

    def run_one(stage, namespace, tape, name, family, static_action=None):
        _check_deadline(work_deadline, "before next atomic replay")
        key = PARENT.replay_key(stage, name, tape, static_action)
        row = V2.checkpointed_replay(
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
                executor=None,
                shadow_h2_selector=select_shadow_h2,
                shadow_factory=IncrementalVirtualGatewayShadow,
                deadline_monotonic=work_deadline,
            ),
        )
        print(
            json.dumps(
                {"completed": key, "elapsed_seconds": time.perf_counter() - started}
            ),
            flush=True,
        )
        return row

    try:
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
                candidates.append(
                    run_one(stage, cfg["namespace"], int(tape), "shadow_h2", family)
                )
                baselines.append(
                    run_one(
                        stage,
                        cfg["namespace"],
                        int(tape),
                        baseline_name,
                        family,
                        int(baseline_action) if baseline_action is not None else None,
                    )
                )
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
            "schema": "jf-r20-shadow-aware-formal-stage1-v6",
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
        failure = {
            "schema": "jf-r20-shadow-aware-formal-stage1-v6-runtime-stop",
            "decision": "STOP_V6_HARD_DEADLINE__NO_PARTIAL_REPLAY_COMMIT__NO_SCIENTIFIC_RESULT",
            "reason": str(error),
            "elapsed_seconds": time.perf_counter() - started,
            "hard_wall_clock_seconds": formal["execution"]["hard_wall_clock_seconds"],
            "training_updates": 0,
            "evaluation_or_confirmation_accesses": 0,
        }
        atomic_write(ROOT / formal["execution"]["failure_path"], failure)
        raise


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--formal", type=Path, default=DEFAULT_FORMAL)
    parser.add_argument("--authorization", type=Path, default=DEFAULT_AUTHORIZATION)
    args = parser.parse_args(list(argv) if argv is not None else None)
    result = execute(args.formal, args.authorization)
    print(json.dumps({"decision": result["decision"]}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
