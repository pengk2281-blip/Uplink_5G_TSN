"""No-training structure preflight for candidate U overlapping-CG activation."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
from pathlib import Path
import copy
import json
import platform
import time

from r20_6g_tsn.research.thesis_candidate_s_e1a_v1 import run as S
from r20_6g_tsn.research.thesis_message_service_v1 import controls as Ctl
from r20_6g_tsn.research.thesis_message_service_v1 import engine as E


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "r20_6g_tsn" / "artifacts" / "thesis_candidate_u_e1_structure_preflight_v1"
PROTOCOL = ROOT / "r20_6g_tsn" / "docs" / "THESIS_CANDIDATE_U_E1_STRUCTURE_PREFLIGHT_PROTOCOL_20261020.md"
FREEZE = ROOT / "r20_6g_tsn" / "configs" / "thesis_candidate_u_e1_structure_preflight_v1.json"
SCRIPT = Path(__file__).resolve()
SPEC = json.loads(FREEZE.read_text(encoding="utf-8"))
MAX_SECONDS = float(SPEC["hard_budget"]["wall_seconds"])
MAX_TRANSITIONS = int(SPEC["hard_budget"]["exact_transitions"])
UES = tuple(SPEC["technical_witness_only"]["candidate_ues"])
CONTINUATION_WINDOWS = len(SPEC["technical_witness_only"]["common_causal_continuation_indices"])


class BudgetStop(RuntimeError):
    pass


@dataclass
class Budget:
    started: float
    transitions: int = 0

    def charge(self, n=1):
        if self.transitions + n > MAX_TRANSITIONS:
            raise BudgetStop("transition cap")
        if time.monotonic() - self.started > MAX_SECONDS:
            raise BudgetStop("wall-clock cap")
        self.transitions += n


def sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def action_repr(action):
    return repr(tuple((c.ue, c.tbid, tuple((p.mid, p.offset, p.size) for p in c.parts))
                      for c in action))


def state_key(env):
    return env.observation, S.hidden_fingerprint(env)


def add(a, b, scale=F(1)):
    return tuple(x + scale * y for x, y in zip(a, b))


def profiles():
    return tuple((first, second) for first in UES for second in UES)


def active_ues(excluded):
    if excluded not in UES:
        raise ValueError("unregistered excluded UE")
    return frozenset(ue for ue in UES if ue != excluded)


def conservative_action(obs, excluded):
    active = active_ues(excluded)
    actions = tuple(action for action in E.legal_actions(obs)
                    if all(command.ue in active for command in action))
    if not actions:
        raise AssertionError("empty conservative action grammar")
    action = Ctl.simple_control(obs, actions, "window_work")
    if any(command.ue not in active for command in action):
        raise AssertionError("conservative action used excluded UE")
    return action


def optimistic_action(obs, excluded):
    del excluded
    return Ctl.simple_control(obs, E.legal_actions(obs), "window_work")


def boundary_action(obs, excluded, boundary):
    if boundary == "conservative":
        return conservative_action(obs, excluded)
    if boundary == "optimistic":
        return optimistic_action(obs, excluded)
    raise ValueError("unknown reclaim boundary")


def table_digest(rows):
    serial = tuple(sorted((profile, tuple((x.numerator, x.denominator) for x in values))
                          for profile, values in rows.items()))
    return sha256(repr(serial).encode()).hexdigest()


def evaluate_profiles(root, critical_group, boundary, budget):
    terminal_cache = {}
    recursion_cache = {}

    def terminal(env):
        key = state_key(env)
        if key not in terminal_cache:
            terminal_cache[key] = S.terminal_values(env, critical_group)
        return terminal_cache[key]

    def recurse(env, excluded_rows, continuation):
        key = (state_key(env), excluded_rows, continuation, boundary)
        if key in recursion_cache:
            return recursion_cache[key]
        if excluded_rows:
            action = boundary_action(env.observation, excluded_rows[0], boundary)
            tail_rows = excluded_rows[1:]
            tail_continuation = continuation
        elif continuation:
            action = Ctl.simple_control(env.observation, E.legal_actions(env.observation),
                                        "window_work")
            tail_rows = ()
            tail_continuation = continuation - 1
        else:
            value = terminal(env)
            recursion_cache[key] = value
            return value

        value = (F(0),) * 5
        mass = F(0)
        for outcomes, probability in S.outcome_rows(action):
            budget.charge()
            successor = copy.deepcopy(env)
            S.force_step(successor, action, outcomes)
            value = add(value, recurse(successor, tail_rows, tail_continuation), probability)
            mass += probability
        if mass != 1:
            raise AssertionError("probability mass mismatch")
        value = value[:4] + (value[4] + len(action),)
        recursion_cache[key] = value
        return value

    rows = {profile: recurse(copy.deepcopy(root), profile, CONTINUATION_WINDOWS)
            for profile in profiles()}
    return rows, {
        "recursion_cache_entries": len(recursion_cache),
        "terminal_cache_entries": len(terminal_cache),
    }


def validate_bindings():
    paths = {
        "parent_config_sha256": ROOT / "r20_6g_tsn" / "configs" / "thesis_message_service_v1.json",
        "m0_adapter_sha256": ROOT / "r20_6g_tsn" / "research" / "thesis_m0_l1_contract_v1.py",
        "registered_effective_root_module_sha256": Path(S.__file__),
        "engine_sha256": Path(E.__file__),
        "controls_sha256": Path(Ctl.__file__),
        "e0_card_sha256": ROOT / "r20_6g_tsn" / "docs" / "THESIS_B_LAYER_E0_SCREEN_ROUND3_20261020.md",
    }
    actual = {key: sha(path) for key, path in paths.items()}
    if actual != SPEC["bindings"]:
        raise AssertionError(f"binding mismatch: {actual}")
    return actual


def structural_checks():
    expected = int(SPEC["technical_witness_only"]["profile_count"])
    if len(profiles()) != expected or len(set(profiles())) != expected:
        raise AssertionError("profile count")
    for profile in profiles():
        if len(profile) != 2:
            raise AssertionError("profile horizon")
        for excluded in profile:
            active = active_ues(excluded)
            if len(active) != SPEC["technical_witness_only"]["active_ues_per_window"]:
                raise AssertionError("active UE count")
    decision_index = SPEC["technical_witness_only"]["activation_decision_index"]
    effective = SPEC["technical_witness_only"]["effective_indices"]
    if E.decision(effective[0]) - E.decision(decision_index) != SPEC["technical_witness_only"]["activation_lead_ticks"]:
        raise AssertionError("activation lead arithmetic")
    return {
        "profiles": len(profiles()),
        "active_ues_per_window": len(active_ues(UES[0])),
        "activation_decision_index": decision_index,
        "effective_indices": effective,
        "activation_lead_ticks": E.decision(effective[0]) - E.decision(decision_index),
    }


def run():
    if OUT.exists():
        raise FileExistsError(f"exclusive artifact already exists: {OUT}")
    OUT.mkdir(parents=True)
    started = time.monotonic()
    budget = Budget(started)
    result = {
        "stage": SPEC["stage"],
        "scientific_values_persisted": False,
        "training_updates": 0,
        "optimizer_constructions": 0,
        "bindings": validate_bindings(),
        "structure": structural_checks(),
        "roots": {},
    }
    completed = 0
    observable = 0
    distinct_action_witnesses = 0
    decision = "STOP_PREFLIGHT_INCOMPLETE"
    error = None
    try:
        for signature in SPEC["technical_witness_only"]["effective_root_signatures"]:
            for critical_group in SPEC["technical_witness_only"]["critical_groups"]:
                name = f"{signature}/g{critical_group}"
                root = S.build_root(signature, critical_group)
                if root.observation.index != SPEC["technical_witness_only"]["effective_indices"][0]:
                    raise AssertionError("effective root index")
                root_ues = sorted({command.ue for action in E.legal_actions(root.observation)
                                    for command in action})
                if root_ues != sorted(UES):
                    raise AssertionError(f"registered UE set mismatch: {name}")

                action_difference = any(
                    action_repr(conservative_action(root.observation, excluded))
                    != action_repr(optimistic_action(root.observation, excluded))
                    for excluded in UES
                )
                distinct_action_witnesses += int(action_difference)
                before = budget.transitions
                conservative, conservative_meta = evaluate_profiles(
                    root, critical_group, "conservative", budget)
                optimistic, optimistic_meta = evaluate_profiles(
                    root, critical_group, "optimistic", budget)
                endpoint_observable = any(value[3] > 0 for value in conservative.values())
                observable += int(endpoint_observable)
                completed += 1
                result["roots"][name] = {
                    "candidate_ues": root_ues,
                    "profile_count": len(conservative),
                    "conservative_table_sha256": table_digest(conservative),
                    "optimistic_table_sha256": table_digest(optimistic),
                    "reclaim_bounds_have_distinct_effective_action": action_difference,
                    "event_endpoint_observable": endpoint_observable,
                    "exact_transitions": budget.transitions - before,
                    "conservative_cache": conservative_meta,
                    "optimistic_cache": optimistic_meta,
                }

        required_roots = SPEC["hard_budget"]["complete_effective_roots"]
        required_observable = SPEC["hard_budget"]["event_endpoint_observable_roots"]
        if completed != required_roots:
            decision = "STOP_PREFLIGHT_INCOMPLETE_ROOTS"
        elif observable != required_observable:
            decision = "STOP_PREFLIGHT_ENDPOINT_UNOBSERVABLE"
        elif distinct_action_witnesses == 0:
            decision = "STOP_PREFLIGHT_RECLAIM_BOUNDS_EQUIVALENT"
        else:
            decision = "PASS_U_E1_STRUCTURE_PREFLIGHT"
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        if isinstance(exc, BudgetStop):
            decision = "STOP_PREFLIGHT_BUDGET"
        else:
            decision = "STOP_PREFLIGHT_ERROR"

    elapsed = time.monotonic() - started
    result.update({
        "decision": decision,
        "error": error,
        "completed_roots": completed,
        "event_endpoint_observable_roots": observable,
        "roots_with_distinct_reclaim_actions": distinct_action_witnesses,
        "exact_transitions": budget.transitions,
        "wall_seconds": elapsed,
        "next_authority": SPEC["after_pass"] if decision == "PASS_U_E1_STRUCTURE_PREFLIGHT" else "none",
    })
    write_json(OUT / "results.json", result)
    write_json(OUT / "decision.json", {
        "decision": decision,
        "scientific_value_gate": "NOT_RUN",
        "training_authorized": False,
        "formal_e1a_authorized": False,
        "reason": "structure-only preflight; no business values or best profile persisted",
    })
    write_json(OUT / "manifest.json", {
        "protocol": str(PROTOCOL.relative_to(ROOT)),
        "protocol_sha256": sha(PROTOCOL),
        "freeze": str(FREEZE.relative_to(ROOT)),
        "freeze_sha256": sha(FREEZE),
        "script": str(SCRIPT.relative_to(ROOT)),
        "script_sha256": sha(SCRIPT),
        "python": platform.python_version(),
    })
    print(json.dumps({
        "decision": decision,
        "completed_roots": completed,
        "event_endpoint_observable_roots": observable,
        "exact_transitions": budget.transitions,
        "wall_seconds": elapsed,
    }, ensure_ascii=False), flush=True)
    return 0 if decision == "PASS_U_E1_STRUCTURE_PREFLIGHT" else 2


if __name__ == "__main__":
    raise SystemExit(run())
