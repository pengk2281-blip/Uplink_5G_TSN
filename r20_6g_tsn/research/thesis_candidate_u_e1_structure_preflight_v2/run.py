"""Minimal-sufficient, no-training structure preflight for candidate U."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import copy
import json
import platform
import time

from r20_6g_tsn.research.thesis_candidate_s_e1a_v1 import run as S
from r20_6g_tsn.research.thesis_candidate_u_e1_structure_preflight_v1 import run as V1


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "r20_6g_tsn" / "artifacts" / "thesis_candidate_u_e1_structure_preflight_v2"
PROTOCOL = ROOT / "r20_6g_tsn" / "docs" / "THESIS_CANDIDATE_U_E1_STRUCTURE_PREFLIGHT_V2_PROTOCOL_20261020.md"
FREEZE = ROOT / "r20_6g_tsn" / "configs" / "thesis_candidate_u_e1_structure_preflight_v2.json"
SCRIPT = Path(__file__).resolve()
SPEC = json.loads(FREEZE.read_text(encoding="utf-8"))
UES = tuple(SPEC["technical_witness_only"]["candidate_ues"])


def sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def validate_bindings():
    paths = {
        "parent_config_sha256": ROOT / "r20_6g_tsn" / "configs" / "thesis_message_service_v1.json",
        "m0_adapter_sha256": ROOT / "r20_6g_tsn" / "research" / "thesis_m0_l1_contract_v1.py",
        "registered_effective_root_module_sha256": Path(S.__file__),
        "engine_sha256": Path(V1.E.__file__),
        "controls_sha256": Path(V1.Ctl.__file__),
        "e0_card_sha256": ROOT / "r20_6g_tsn" / "docs" / "THESIS_B_LAYER_E0_SCREEN_ROUND3_20261020.md",
        "v1_results_sha256": ROOT / "r20_6g_tsn" / "artifacts" / "thesis_candidate_u_e1_structure_preflight_v1" / "results.json",
        "v1_1_results_sha256": ROOT / "r20_6g_tsn" / "artifacts" / "thesis_candidate_u_e1_structure_preflight_v1_1" / "results.json",
        "candidate_t_exact_endpoint_results_sha256": ROOT / "r20_6g_tsn" / "artifacts" / "thesis_candidate_t_e1a_horizon_repair_preflight_v1" / "results.json",
    }
    actual = {key: sha(path) for key, path in paths.items()}
    if actual != SPEC["bindings"]:
        raise AssertionError(f"binding mismatch: {actual}")
    return actual


def profiles():
    return tuple((first, second) for first in UES for second in UES)


def check_action(action, excluded=None):
    if len(action) > SPEC["fixed_invariants"]["lanes_per_window"]:
        raise AssertionError("lane limit")
    action_ues = [command.ue for command in action]
    if len(action_ues) != len(set(action_ues)):
        raise AssertionError("per-UE command limit")
    if excluded is not None and excluded in action_ues:
        raise AssertionError("conservative action used excluded UE")


def run_path(root, profile, boundary):
    env = copy.deepcopy(root)
    trace = []
    for excluded in profile:
        action = V1.boundary_action(env.observation, excluded, boundary)
        check_action(action, excluded if boundary == "conservative" else None)
        if boundary == "optimistic":
            expected = V1.Ctl.simple_control(
                env.observation, V1.E.legal_actions(env.observation), "window_work")
            if V1.action_repr(action) != V1.action_repr(expected):
                raise AssertionError("optimistic mapping mismatch")
        trace.append((env.observation.index, excluded, V1.action_repr(action)))
        S.force_step(env, action, (True,) * len(action))
    for _ in SPEC["technical_witness_only"]["common_causal_continuation_indices"]:
        action = V1.Ctl.simple_control(
            env.observation, V1.E.legal_actions(env.observation), "window_work")
        check_action(action)
        trace.append((env.observation.index, "continuation", V1.action_repr(action)))
        S.force_step(env, action, (True,) * len(action))
    while not env.done:
        env.step(())
    event_complete = "g0/E1:event" in env.completed
    return event_complete, sha256(repr(tuple(trace)).encode()).hexdigest()


def main():
    if OUT.exists():
        raise FileExistsError(f"exclusive artifact already exists: {OUT}")
    OUT.mkdir(parents=True)
    started = time.monotonic()
    result = {
        "stage": SPEC["stage"],
        "scientific_values_persisted": False,
        "training_updates": 0,
        "optimizer_constructions": 0,
        "bindings": validate_bindings(),
        "roots": {},
    }
    paths = 0
    distinct_roots = 0
    try:
        for signature in SPEC["technical_witness_only"]["effective_root_signatures"]:
            for critical_group in SPEC["technical_witness_only"]["critical_groups"]:
                name = f"{signature}/g{critical_group}"
                root = S.build_root(signature, critical_group)
                if root.observation.index != SPEC["technical_witness_only"]["effective_indices"][0]:
                    raise AssertionError("effective root index")
                root_ues = sorted({command.ue for action in V1.E.legal_actions(root.observation)
                                    for command in action})
                if root_ues != sorted(UES):
                    raise AssertionError("candidate UE set")
                action_distinct = any(
                    V1.action_repr(V1.conservative_action(root.observation, excluded))
                    != V1.action_repr(V1.optimistic_action(root.observation, excluded))
                    for excluded in UES)
                distinct_roots += int(action_distinct)
                boundary_result = {}
                for boundary in ("conservative", "optimistic"):
                    reachable = False
                    trace_digests = []
                    for profile in profiles():
                        complete, digest = run_path(root, profile, boundary)
                        reachable = reachable or complete
                        trace_digests.append((profile, complete, digest))
                        paths += 1
                        if paths > SPEC["hard_budget"]["deterministic_paths"]:
                            raise RuntimeError("path cap")
                        if time.monotonic() - started > SPEC["hard_budget"]["wall_seconds"]:
                            raise RuntimeError("wall-clock cap")
                    boundary_result[boundary] = {
                        "profiles_checked": len(trace_digests),
                        "positive_probability_event_witness_exists": reachable,
                        "trace_table_sha256": sha256(repr(tuple(trace_digests)).encode()).hexdigest(),
                    }
                result["roots"][name] = {
                    "candidate_ues": root_ues,
                    "reclaim_bounds_have_distinct_effective_action": action_distinct,
                    "boundaries": boundary_result,
                }
        observable = {
            boundary: sum(root["boundaries"][boundary]["positive_probability_event_witness_exists"]
                          for root in result["roots"].values())
            for boundary in ("conservative", "optimistic")
        }
        required = SPEC["hard_budget"]["event_endpoint_observable_roots_per_boundary"]
        if len(result["roots"]) != SPEC["hard_budget"]["complete_effective_roots"]:
            decision = "STOP_PREFLIGHT_INCOMPLETE_ROOTS"
        elif distinct_roots == 0:
            decision = "STOP_PREFLIGHT_RECLAIM_BOUNDS_EQUIVALENT"
        elif any(count != required for count in observable.values()):
            decision = "STOP_PREFLIGHT_ENDPOINT_UNREACHABLE"
        else:
            decision = "PASS_U_E1_STRUCTURE_PREFLIGHT"
        error = None
    except Exception as exc:
        decision = "STOP_PREFLIGHT_ERROR"
        error = f"{type(exc).__name__}: {exc}"
        observable = {"conservative": 0, "optimistic": 0}
    result.update({
        "decision": decision,
        "error": error,
        "completed_roots": len(result["roots"]),
        "deterministic_paths": paths,
        "event_witness_roots_by_boundary": observable,
        "roots_with_distinct_reclaim_actions": distinct_roots,
        "wall_seconds": time.monotonic() - started,
        "next_authority": SPEC["after_pass"] if decision == "PASS_U_E1_STRUCTURE_PREFLIGHT" else "none",
    })
    write_json(OUT / "results.json", result)
    write_json(OUT / "decision.json", {
        "decision": decision,
        "scientific_value_gate": "NOT_RUN",
        "training_authorized": False,
        "formal_e1a_protocol_authorized": decision == "PASS_U_E1_STRUCTURE_PREFLIGHT",
        "formal_e1a_execution_authorized": False,
    })
    write_json(OUT / "manifest.json", {
        "protocol": str(PROTOCOL.relative_to(ROOT)), "protocol_sha256": sha(PROTOCOL),
        "freeze": str(FREEZE.relative_to(ROOT)), "freeze_sha256": sha(FREEZE),
        "script": str(SCRIPT.relative_to(ROOT)), "script_sha256": sha(SCRIPT),
        "python": platform.python_version(),
    })
    print(json.dumps({
        "decision": decision, "completed_roots": len(result["roots"]),
        "deterministic_paths": paths, "event_witness_roots_by_boundary": observable,
        "wall_seconds": result["wall_seconds"],
    }, ensure_ascii=False), flush=True)
    return 0 if decision == "PASS_U_E1_STRUCTURE_PREFLIGHT" else 2


if __name__ == "__main__":
    raise SystemExit(main())
