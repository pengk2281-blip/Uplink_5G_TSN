"""Formal exact E1-A evaluator for candidate U.

Importing this module is read-only.  ``main`` is the exclusive formal entry
point and must not be called without separate user authorization.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
import copy
import json
import os
import platform
import sys
import time

from r20_6g_tsn.research import thesis_m0_l1_contract_v1 as M0
from r20_6g_tsn.research.thesis_candidate_s_e1a_v1 import run as S
from r20_6g_tsn.research.thesis_candidate_u_e1_structure_preflight_v1 import run as U
from r20_6g_tsn.research.thesis_candidate_u_e1a_cost_preflight_v1 import run as COST


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "r20_6g_tsn" / "artifacts" / "thesis_candidate_u_e1a_causal_activation_v1"
PROTOCOL = ROOT / "r20_6g_tsn" / "docs" / "THESIS_CANDIDATE_U_E1A_CAUSAL_ACTIVATION_V1_PROTOCOL_20261020.md"
FORMAL_FREEZE = ROOT / "r20_6g_tsn" / "configs" / "thesis_candidate_u_e1a_causal_activation_v1.json"
ADDENDUM = ROOT / "r20_6g_tsn" / "configs" / "thesis_candidate_u_e1a_execution_addendum_v1.json"
RUN_FREEZE = ROOT / "r20_6g_tsn" / "configs" / "thesis_candidate_u_e1a_execution_ready_v1.json"
READINESS = ROOT / "r20_6g_tsn" / "docs" / "THESIS_CANDIDATE_U_E1A_EXECUTION_READY_V1_20261020.md"
SCRIPT = Path(__file__).resolve()


class BudgetStop(RuntimeError):
    pass


@dataclass
class Budget:
    started: float
    max_seconds: float
    max_transitions: int
    transitions: int = 0

    def charge(self, n=1):
        if self.transitions + n > self.max_transitions:
            raise BudgetStop("transition cap")
        if time.monotonic() - self.started > self.max_seconds:
            raise BudgetStop("wall-clock cap")
        self.transitions += n

    def check(self):
        self.charge(0)


def sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def load_run_spec():
    return json.loads(RUN_FREEZE.read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def write_progress_atomic(value):
    temporary = OUT / "progress.json.tmp"
    write_json(temporary, value)
    os.replace(temporary, OUT / "progress.json")


def encode(value):
    if isinstance(value, F):
        return [value.numerator, value.denominator]
    if isinstance(value, tuple):
        return [encode(item) for item in value]
    if isinstance(value, list):
        return [encode(item) for item in value]
    if isinstance(value, dict):
        return {str(key): encode(item) for key, item in value.items()}
    return value


def validate_bindings():
    spec = load_run_spec()
    paths = {
        "formal_freeze_sha256": FORMAL_FREEZE,
        "formal_protocol_sha256": PROTOCOL,
        "execution_addendum_sha256": ADDENDUM,
        "cost_preflight_results_sha256": ROOT / "r20_6g_tsn" / "artifacts" / "thesis_candidate_u_e1a_cost_preflight_v1_1" / "results.json",
        "cost_preflight_decision_sha256": ROOT / "r20_6g_tsn" / "artifacts" / "thesis_candidate_u_e1a_cost_preflight_v1_1" / "decision.json",
        "cost_evaluator_sha256": Path(COST.__file__),
        "formal_runner_sha256": SCRIPT,
    }
    actual = {key: sha(path) for key, path in paths.items()}
    if actual != spec["bindings"]:
        raise AssertionError(f"binding mismatch: {actual}")
    addendum = json.loads(ADDENDUM.read_text(encoding="utf-8"))
    if addendum["formal_limits"] != spec["formal_limits"]:
        raise AssertionError("formal limit mismatch")
    cost = json.loads(paths["cost_preflight_results_sha256"].read_text(encoding="utf-8"))
    if cost.get("decision") != "PASS_U_E1A_COST_PREFLIGHT":
        raise AssertionError("cost preflight did not pass")
    return actual


def build_root26(signature, critical_group):
    if signature not in ("EV_FRESH", "EV_RETRY") or critical_group not in (0, 1):
        raise ValueError("unregistered root")
    env = M0.environment(S.messages(), key=f"candidate-u/e1a/{signature}/g{critical_group}")
    S.advance_to(env, 22)
    if signature == "EV_RETRY":
        action = S.find_single(env.observation, "g0/E1:event", 0)
        S.force_step(env, action, (True,))
        action = S.find_single(env.observation, "g0/E1:event", 31)
        S.force_step(env, action, (False,))
    else:
        env.step(())
        env.step(())
    S.advance_to(env, 24)
    normal_group = 1 - critical_group
    action = S.find_single(env.observation, f"g{normal_group}/A0:old", 0)
    S.force_step(env, action, (True,))
    S.advance_to(env, 26)
    obs = env.observation
    if obs.tick != U.E.decision(26) or obs.reports:
        raise AssertionError("decision-root time or report visibility")
    allocated, confirmed, _, _, live = U.E.knowledge(obs)
    del allocated
    event_tbs = [tb for tb in obs.tbs
                 if any(part.mid == "g0/E1:event" for part in tb.parts)]
    event_confirmed = len(confirmed.get("g0/E1:event", ()))
    if signature == "EV_FRESH" and (event_tbs or event_confirmed != 0):
        raise AssertionError("fresh event root")
    if signature == "EV_RETRY":
        failed = sum(tb.outcomes == (False,) for tb in event_tbs)
        if event_confirmed != 31 or failed != 1:
            raise AssertionError("retry event root")
    if "g0/E1:event" not in live:
        raise AssertionError("event not live")
    normal_mid = f"g{normal_group}/A0:old"
    critical_mid = f"g{critical_group}/A0:old"
    if not any(any(part.mid == normal_mid for part in tb.parts) and tb.outcomes == (True,)
               for tb in obs.tbs):
        raise AssertionError("normal group ACK")
    if any(any(part.mid == critical_mid for part in tb.parts) for tb in obs.tbs):
        raise AssertionError("critical group unexpectedly transmitted")
    return env


def profiles():
    return COST.profiles()


def add(a, b, scale=F(1)):
    return tuple(x + scale * y for x, y in zip(a, b))


def aggregate(rows):
    result = (F(0),) * 5
    for row in rows:
        result = add(result, row)
    return result


def normalized_floor(values):
    critical, other, b1sum, event, _ = values
    return min(critical, other, b1sum / 2, event)


def business_key(values):
    critical, other, b1sum, event, attempts = values
    return (critical + other + b1sum + event, normalized_floor(values),
            event, critical, other, b1sum, -attempts)


def profile_tie_key(profile):
    order = {ue: index for index, ue in enumerate(COST.UES)}
    return tuple(-order[excluded] for excluded in profile)


def best_profile(table):
    return max(profiles(), key=lambda profile: (business_key(table[profile]),
                                                 profile_tie_key(profile)))


def evaluate_root(root, critical_group, budget):
    lead_states = COST.expand_lead(root, budget)
    entries = sorted(lead_states.values(), key=lambda item: repr(U.state_key(item[0])))
    aggregate_table = {profile: (F(0),) * 5 for profile in profiles()}
    effective_value = (F(0),) * 5
    state_records = []
    for state_id, (env, probability) in enumerate(entries):
        before = budget.transitions
        state_started = time.monotonic()
        table, diagnostics = COST.evaluate_profiles(env, critical_group, budget)
        chosen = best_profile(table)
        effective_value = add(effective_value, table[chosen], probability)
        for profile in profiles():
            aggregate_table[profile] = add(
                aggregate_table[profile], table[profile], probability)
        optimistic = {U.action_repr(U.optimistic_action(env.observation, excluded))
                      for excluded in COST.UES}
        if len(optimistic) != 1:
            raise AssertionError("ideal full override depends on profile")
        state_records.append({
            "state_id": state_id,
            "probability": encode(probability),
            "effective_state_oracle_profile": list(chosen),
            "exact_table_sha256": COST.table_digest(table),
            "transitions": budget.transitions - before,
            "seconds": time.monotonic() - state_started,
            **diagnostics,
        })
    decision_profile = best_profile(aggregate_table)
    return {
        "aggregate_table": aggregate_table,
        "aggregate_table_sha256": COST.table_digest(aggregate_table),
        "decision_profile": decision_profile,
        "decision_value": aggregate_table[decision_profile],
        "effective_value": effective_value,
        "lead_states": state_records,
        "lead_probability_mass": encode(sum(mass for _, mass in lead_states.values())),
    }


def adjudicate(root_tables, effective_values):
    root_names = tuple(sorted(root_tables))
    static_values = {profile: aggregate(root_tables[root][profile] for root in root_names)
                     for profile in profiles()}
    static_profile = best_profile(static_values)
    static_aggregate = static_values[static_profile]
    decision_profiles = {root: best_profile(root_tables[root]) for root in root_names}
    decision_by_root = {root: root_tables[root][decision_profiles[root]] for root in root_names}
    decision_aggregate = aggregate(decision_by_root.values())
    effective_aggregate = aggregate(effective_values[root] for root in root_names)
    primary = lambda values: sum(values[:4], F(0))
    effective_gap = primary(effective_aggregate) - primary(static_aggregate)
    decision_gap = primary(decision_aggregate) - primary(static_aggregate)
    protection = {
        root: tuple(decision_by_root[root][i] >= root_tables[root][static_profile][i]
                    for i in range(4))
        for root in root_names
    }
    protected = all(all(flags) for flags in protection.values())
    all_equivalent = all(len(set(table.values())) == 1 for table in root_tables.values())
    if all_equivalent:
        decision = "STOP_PROFILE_OUTCOME_EQUIVALENT"
    elif effective_gap == 0:
        decision = "STOP_NO_ACTIVATION_VALUE_UPPER_BOUND"
    elif decision_gap == 0:
        decision = "STOP_GAP_AFTER_ACTIVATION_DEADLINE"
    elif not protected:
        decision = "STOP_UNPROTECTED_FLOW_TRADEOFF"
    elif decision_gap > 0:
        if len(set(decision_profiles.values())) < 2:
            raise AssertionError("positive decision-time gap without root adaptation")
        decision = "CONDITIONAL_PASS_E1A_RECLAIM_TIMING_UNRESOLVED"
    else:
        raise AssertionError("non-exhaustive scientific decision")
    return {
        "decision": decision,
        "optimized_static_profile": static_profile,
        "optimized_static_aggregate": static_aggregate,
        "decision_time_oracle_profiles": decision_profiles,
        "decision_time_oracle_by_root": decision_by_root,
        "decision_time_oracle_aggregate": decision_aggregate,
        "effective_state_oracle_aggregate": effective_aggregate,
        "effective_state_primary_gap": effective_gap,
        "decision_time_primary_gap": decision_gap,
        "rootwise_component_protection": protection,
        "all_profiles_equivalent": all_equivalent,
    }


def main():
    if "--execute-authorized" not in sys.argv[1:]:
        raise PermissionError(
            "formal E1-A execution requires explicit --execute-authorized")
    spec = load_run_spec()
    if OUT.exists():
        raise FileExistsError(f"exclusive formal artifact already exists: {OUT}")
    OUT.mkdir(parents=True)
    started = time.monotonic()
    limits = spec["formal_limits"]
    budget = Budget(started, float(limits["wall_seconds"]),
                    int(limits["exact_transitions"]))
    result = {
        "stage": "FORMAL_NO_TRAINING_E1A_STRUCTURAL_VALUE",
        "bindings": validate_bindings(),
        "roots": {},
        "training_updates": 0,
        "optimizer_constructions": 0,
        "ideal_full_override_profile_equivalent_by_construction": True,
    }
    root_tables = {}
    effective_values = {}
    decision = "E1A_INCOMPLETE"
    error = None
    try:
        for signature in ("EV_FRESH", "EV_RETRY"):
            for critical_group in (0, 1):
                budget.check()
                name = f"{signature}/g{critical_group}"
                root_started = time.monotonic()
                before = budget.transitions
                evaluated = evaluate_root(build_root26(signature, critical_group),
                                          critical_group, budget)
                root_tables[name] = evaluated.pop("aggregate_table")
                effective_values[name] = evaluated.pop("effective_value")
                result["roots"][name] = {
                    **evaluated,
                    "decision_value": encode(evaluated["decision_value"]),
                    "decision_profile": list(evaluated["decision_profile"]),
                    "root_transitions": budget.transitions - before,
                    "root_seconds": time.monotonic() - root_started,
                }
                write_progress_atomic({
                    "phase": "formal_exact_tables",
                    "completed_roots": len(root_tables),
                    "transitions": budget.transitions,
                    "elapsed_seconds": time.monotonic() - started,
                })
        selected = adjudicate(root_tables, effective_values)
        decision = selected.pop("decision")
        result["selection"] = encode(selected)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        decision = "E1A_INCOMPLETE_BUDGET" if isinstance(exc, BudgetStop) else "SETUP_FAILURE"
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
        "training_authorized": False,
        "e1b_authorized": False,
    })
    write_json(OUT / "manifest.json", {
        "protocol": str(PROTOCOL.relative_to(ROOT)), "protocol_sha256": sha(PROTOCOL),
        "formal_freeze": str(FORMAL_FREEZE.relative_to(ROOT)), "formal_freeze_sha256": sha(FORMAL_FREEZE),
        "execution_addendum": str(ADDENDUM.relative_to(ROOT)), "execution_addendum_sha256": sha(ADDENDUM),
        "run_freeze": str(RUN_FREEZE.relative_to(ROOT)), "run_freeze_sha256": sha(RUN_FREEZE),
        "script": str(SCRIPT.relative_to(ROOT)), "script_sha256": sha(SCRIPT),
        "python": platform.python_version(), "formal_runs": 1,
    })
    print(json.dumps({
        "decision": decision, "completed_roots": len(root_tables),
        "exact_transitions": budget.transitions, "wall_seconds": result["wall_seconds"],
    }, ensure_ascii=False), flush=True)
    return 0 if decision not in ("SETUP_FAILURE", "E1A_INCOMPLETE_BUDGET", "E1A_INCOMPLETE") else 2


if __name__ == "__main__":
    raise SystemExit(main())
