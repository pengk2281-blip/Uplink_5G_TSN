"""Exact protected-feasibility successor for candidate U E1-A.

The frozen parent result is preserved.  This successor changes only the
adjudication order: component protection is imposed before profile selection.
"""
from __future__ import annotations

from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
import json
import os
import platform
import sys
import time

from r20_6g_tsn.research.thesis_candidate_u_e1a_causal_activation_v1 import run as BASE


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "r20_6g_tsn" / "artifacts" / "thesis_candidate_u_e1a_protected_feasibility_v1"
PROTOCOL = ROOT / "r20_6g_tsn" / "docs" / "THESIS_CANDIDATE_U_E1A_PROTECTED_FEASIBILITY_V1_PROTOCOL_20261020.md"
FREEZE = ROOT / "r20_6g_tsn" / "configs" / "thesis_candidate_u_e1a_protected_feasibility_v1.json"
PARENT_OUT = ROOT / "r20_6g_tsn" / "artifacts" / "thesis_candidate_u_e1a_causal_activation_v1"
SCRIPT = Path(__file__).resolve()


def sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def load_spec():
    return json.loads(FREEZE.read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def write_progress_atomic(value):
    temporary = OUT / "progress.json.tmp"
    write_json(temporary, value)
    os.replace(temporary, OUT / "progress.json")


def validate_bindings():
    spec = load_spec()
    paths = {
        "parent_results_sha256": PARENT_OUT / "results.json",
        "parent_decision_sha256": PARENT_OUT / "decision.json",
        "parent_manifest_sha256": PARENT_OUT / "manifest.json",
        "parent_runner_sha256": Path(BASE.__file__),
        "parent_freeze_sha256": BASE.FORMAL_FREEZE,
        "parent_protocol_sha256": BASE.PROTOCOL,
        "successor_protocol_sha256": PROTOCOL,
        "successor_runner_sha256": SCRIPT,
    }
    actual = {key: sha(path) for key, path in paths.items()}
    if actual != spec["bindings"]:
        raise AssertionError(f"binding mismatch: {actual}")
    parent = json.loads((PARENT_OUT / "results.json").read_text(encoding="utf-8"))
    if parent.get("decision") != "STOP_UNPROTECTED_FLOW_TRADEOFF":
        raise AssertionError("unexpected parent decision")
    return actual


def choose(table, candidates):
    candidates = tuple(candidates)
    if not candidates:
        raise AssertionError("empty candidate set")
    return max(candidates, key=lambda profile: (
        BASE.business_key(table[profile]), BASE.profile_tie_key(profile)))


def primary(values):
    return sum(values[:4], F(0))


def protected_feasible(table, static_value):
    return tuple(profile for profile in BASE.profiles()
                 if all(table[profile][i] >= static_value[i] for i in range(4)))


def adjudicate_protected(root_tables):
    root_names = tuple(sorted(root_tables))
    static_values = {
        profile: BASE.aggregate(root_tables[root][profile] for root in root_names)
        for profile in BASE.profiles()
    }
    static_profile = choose(static_values, BASE.profiles())
    static_aggregate = static_values[static_profile]
    static_by_root = {root: root_tables[root][static_profile] for root in root_names}

    unconstrained_profiles = {
        root: choose(root_tables[root], BASE.profiles()) for root in root_names}
    unconstrained_by_root = {
        root: root_tables[root][unconstrained_profiles[root]] for root in root_names}
    unconstrained_aggregate = BASE.aggregate(unconstrained_by_root.values())

    feasible = {
        root: protected_feasible(root_tables[root], static_by_root[root])
        for root in root_names
    }
    if any(static_profile not in feasible[root] for root in root_names):
        raise AssertionError("static profile missing from protected set")
    protected_profiles = {
        root: choose(root_tables[root], feasible[root]) for root in root_names}
    protected_by_root = {
        root: root_tables[root][protected_profiles[root]] for root in root_names}
    protected_aggregate = BASE.aggregate(protected_by_root.values())
    protected_gap = primary(protected_aggregate) - primary(static_aggregate)
    if protected_gap < 0:
        raise AssertionError("protected selector is worse than its feasible static profile")
    protection = {
        root: tuple(protected_by_root[root][i] >= static_by_root[root][i]
                    for i in range(4))
        for root in root_names
    }
    if not all(all(flags) for flags in protection.values()):
        raise AssertionError("protected selector violated component feasibility")
    if protected_gap == 0:
        decision = "STOP_NO_PROTECTED_CAUSAL_PROFILE"
    else:
        if len(set(protected_profiles.values())) < 2:
            raise AssertionError("positive protected gap without root adaptation")
        decision = "CONDITIONAL_PASS_PROTECTED_PROFILE_EXISTS"
    return {
        "decision": decision,
        "optimized_static_profile": static_profile,
        "optimized_static_by_root": static_by_root,
        "optimized_static_aggregate": static_aggregate,
        "unconstrained_profiles": unconstrained_profiles,
        "unconstrained_by_root": unconstrained_by_root,
        "unconstrained_aggregate": unconstrained_aggregate,
        "unconstrained_primary_gap": primary(unconstrained_aggregate) - primary(static_aggregate),
        "protected_feasible_counts": {root: len(feasible[root]) for root in root_names},
        "protected_profiles": protected_profiles,
        "protected_by_root": protected_by_root,
        "protected_aggregate": protected_aggregate,
        "protected_primary_gap": protected_gap,
        "rootwise_component_protection": protection,
    }


def serialize_table(table):
    return [
        {"profile": list(profile), "value": BASE.encode(table[profile])}
        for profile in BASE.profiles()
    ]


def assert_parent_reproduction(root_tables, effective_values):
    parent = json.loads((PARENT_OUT / "results.json").read_text(encoding="utf-8"))
    for root, table in root_tables.items():
        digest = BASE.COST.table_digest(table)
        if digest != parent["roots"][root]["aggregate_table_sha256"]:
            raise AssertionError(f"parent table mismatch: {root}")
    reproduced = BASE.adjudicate(root_tables, effective_values)
    decision = reproduced.pop("decision")
    if decision != parent["decision"]:
        raise AssertionError("parent decision was not reproduced")
    if BASE.encode(reproduced) != parent["selection"]:
        raise AssertionError("parent selection was not reproduced")
    return decision


def main():
    if "--execute-authorized" not in sys.argv[1:]:
        raise PermissionError(
            "protected-feasibility execution requires explicit --execute-authorized")
    bindings = validate_bindings()
    if OUT.exists():
        raise FileExistsError(f"exclusive successor artifact already exists: {OUT}")
    OUT.mkdir(parents=True)
    spec = load_spec()
    limits = spec["hard_budget"]
    started = time.monotonic()
    budget = BASE.Budget(started, float(limits["wall_seconds"]),
                         int(limits["exact_transitions"]))
    result = {
        "stage": "E1A_PROTECTED_FEASIBILITY_SUCCESSOR",
        "repair_scope": "component protection before profile optimization only",
        "bindings": bindings,
        "roots": {},
        "training_updates": 0,
        "optimizer_constructions": 0,
    }
    root_tables = {}
    effective_values = {}
    decision = "PROTECTED_QUERY_INCOMPLETE"
    error = None
    try:
        for signature in ("EV_FRESH", "EV_RETRY"):
            for critical_group in (0, 1):
                budget.check()
                name = f"{signature}/g{critical_group}"
                root_started = time.monotonic()
                before = budget.transitions
                evaluated = BASE.evaluate_root(
                    BASE.build_root26(signature, critical_group), critical_group, budget)
                table = evaluated.pop("aggregate_table")
                root_tables[name] = table
                effective_values[name] = evaluated.pop("effective_value")
                result["roots"][name] = {
                    "aggregate_table_sha256": BASE.COST.table_digest(table),
                    "profile_table": serialize_table(table),
                    "lead_probability_mass": evaluated["lead_probability_mass"],
                    "lead_states": evaluated["lead_states"],
                    "root_transitions": budget.transitions - before,
                    "root_seconds": time.monotonic() - root_started,
                }
                write_progress_atomic({
                    "phase": "protected_feasibility_exact_tables",
                    "completed_roots": len(root_tables),
                    "transitions": budget.transitions,
                    "elapsed_seconds": time.monotonic() - started,
                })
        result["parent_decision_reproduced"] = assert_parent_reproduction(
            root_tables, effective_values)
        selected = adjudicate_protected(root_tables)
        decision = selected.pop("decision")
        result["selection"] = BASE.encode(selected)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        decision = ("PROTECTED_QUERY_INCOMPLETE_BUDGET"
                    if isinstance(exc, BASE.BudgetStop) else "SETUP_FAILURE")
    result.update({
        "decision": decision,
        "error": error,
        "completed_roots": len(root_tables),
        "exact_transitions": budget.transitions,
        "wall_seconds": time.monotonic() - started,
    })
    write_json(OUT / "results.json", result)
    write_json(OUT / "decision.json", {
        "decision": decision,
        "error": error,
        "completed_roots": len(root_tables),
        "exact_transitions": budget.transitions,
        "wall_seconds": result["wall_seconds"],
        "parent_result_changed": False,
        "training_authorized": False,
        "e1b_authorized": False,
    })
    write_json(OUT / "manifest.json", {
        "protocol": str(PROTOCOL.relative_to(ROOT)),
        "protocol_sha256": sha(PROTOCOL),
        "freeze": str(FREEZE.relative_to(ROOT)),
        "freeze_sha256": sha(FREEZE),
        "script": str(SCRIPT.relative_to(ROOT)),
        "script_sha256": sha(SCRIPT),
        "parent_artifact": str(PARENT_OUT.relative_to(ROOT)),
        "python": platform.python_version(),
        "formal_runs": 1,
    })
    print(json.dumps({
        "decision": decision,
        "completed_roots": len(root_tables),
        "exact_transitions": budget.transitions,
        "wall_seconds": result["wall_seconds"],
    }, ensure_ascii=False), flush=True)
    return 0 if decision in (
        "STOP_NO_PROTECTED_CAUSAL_PROFILE",
        "CONDITIONAL_PASS_PROTECTED_PROFILE_EXISTS",
    ) else 2


if __name__ == "__main__":
    raise SystemExit(main())
