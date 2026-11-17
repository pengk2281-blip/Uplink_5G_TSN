"""Exact cost-only preflight for candidate U causal activation E1-A."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
import copy
import json
import math
import platform
import time

from r20_6g_tsn.research import thesis_m0_l1_contract_v1 as M0
from r20_6g_tsn.research.thesis_candidate_s_e1a_v1 import run as S
from r20_6g_tsn.research.thesis_candidate_u_e1_structure_preflight_v1 import run as U


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "r20_6g_tsn" / "artifacts" / "thesis_candidate_u_e1a_cost_preflight_v1"
PROTOCOL = ROOT / "r20_6g_tsn" / "docs" / "THESIS_CANDIDATE_U_E1A_COST_PREFLIGHT_V1_PROTOCOL_20261020.md"
FREEZE = ROOT / "r20_6g_tsn" / "configs" / "thesis_candidate_u_e1a_cost_preflight_v1.json"
FORMAL_FREEZE = ROOT / "r20_6g_tsn" / "configs" / "thesis_candidate_u_e1a_causal_activation_v1.json"
SCRIPT = Path(__file__).resolve()
SPEC = json.loads(FREEZE.read_text(encoding="utf-8"))
UES = tuple(SPEC["candidate_ues"])
MAX_SECONDS = float(SPEC["hard_budget"]["wall_seconds"])
MAX_TRANSITIONS = int(SPEC["hard_budget"]["exact_transitions"])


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


def validate_bindings():
    paths = {
        "formal_freeze_sha256": FORMAL_FREEZE,
        "formal_protocol_sha256": ROOT / "r20_6g_tsn" / "docs" / "THESIS_CANDIDATE_U_E1A_CAUSAL_ACTIVATION_V1_PROTOCOL_20261020.md",
        "parent_config_sha256": ROOT / "r20_6g_tsn" / "configs" / "thesis_message_service_v1.json",
        "m0_adapter_sha256": Path(M0.__file__),
        "registered_prefix_module_sha256": Path(S.__file__),
        "engine_sha256": Path(U.E.__file__),
        "controls_sha256": Path(U.Ctl.__file__),
    }
    actual = {key: sha(path) for key, path in paths.items()}
    if actual != SPEC["bindings"]:
        raise AssertionError(f"binding mismatch: {actual}")
    return actual


def build_root26():
    env = M0.environment(S.messages(), key="candidate-u/e1a-cost/EV_FRESH/g0")
    S.advance_to(env, 22)
    env.step(())
    env.step(())
    S.advance_to(env, 24)
    action = S.find_single(env.observation, "g1/A0:old", 0)
    S.force_step(env, action, (True,))
    S.advance_to(env, SPEC["decision_index"])
    obs = env.observation
    if obs.tick != U.E.decision(SPEC["decision_index"]):
        raise AssertionError("decision tick")
    if obs.reports:
        raise AssertionError("service report released at registered decision root")
    visible = {message.mid for message in obs.messages}
    if visible != {"g0/E1:event", "g0/A0:old", "g1/A0:old"}:
        raise AssertionError(f"unexpected public messages: {visible}")
    if sorted({command.ue for action in U.E.legal_actions(obs) for command in action}) != ["g0/A1"]:
        raise AssertionError("unexpected decision-root legal UE set")
    return env


def profiles():
    return tuple((first, second) for first in UES for second in UES)


def group_conservative_actions(obs):
    groups = {}
    for excluded in UES:
        action = U.conservative_action(obs, excluded)
        key = U.action_repr(action)
        groups.setdefault(key, {"action": action, "exclusions": []})["exclusions"].append(excluded)
    return tuple(groups[key] for key in sorted(groups))


def expand_lead(root, budget):
    states = {U.state_key(root): (copy.deepcopy(root), F(1))}
    for expected_index in SPEC["lead_interval_indices"]:
        successors = {}
        for env, state_mass in states.values():
            if env.observation.index != expected_index:
                raise AssertionError("lead index")
            action = U.Ctl.simple_control(
                env.observation, U.E.legal_actions(env.observation), "window_work")
            for outcomes, probability in S.outcome_rows(action):
                budget.charge()
                nxt = copy.deepcopy(env)
                S.force_step(nxt, action, outcomes)
                key = U.state_key(nxt)
                if key in successors:
                    old_env, old_mass = successors[key]
                    successors[key] = (old_env, old_mass + state_mass * probability)
                else:
                    successors[key] = (nxt, state_mass * probability)
        states = successors
    if sum(mass for _, mass in states.values()) != 1:
        raise AssertionError("lead probability mass")
    if any(env.observation.index != SPEC["effective_indices"][0]
           for env, _ in states.values()):
        raise AssertionError("lead terminal index")
    return states


def evaluate_profiles(root, critical_group, budget):
    terminal_cache = {}
    continuation_cache = {}
    second_cache = {}
    second_group_counts = []
    results = {}

    def add(a, b, scale=F(1)):
        return tuple(x + scale * y for x, y in zip(a, b))

    def terminal(env):
        key = U.state_key(env)
        if key not in terminal_cache:
            terminal_cache[key] = S.terminal_values(env, critical_group)
        return terminal_cache[key]

    def continuation(env, remaining):
        key = (remaining, U.state_key(env))
        if key in continuation_cache:
            return continuation_cache[key]
        if remaining == 0:
            value = terminal(env)
        else:
            action = U.Ctl.simple_control(
                env.observation, U.E.legal_actions(env.observation), "window_work")
            value = (F(0),) * 5
            mass = F(0)
            for outcomes, probability in S.outcome_rows(action):
                budget.charge()
                nxt = copy.deepcopy(env)
                S.force_step(nxt, action, outcomes)
                value = add(value, continuation(nxt, remaining - 1), probability)
                mass += probability
            if mass != 1:
                raise AssertionError("continuation probability mass")
            value = value[:4] + (value[4] + len(action),)
        continuation_cache[key] = value
        return value

    def all_second_rows(env):
        key = U.state_key(env)
        if key in second_cache:
            return second_cache[key]
        rows = {}
        groups = group_conservative_actions(env.observation)
        second_group_counts.append(len(groups))
        for group in groups:
            action = group["action"]
            total = (F(0),) * 5
            mass = F(0)
            for outcomes, probability in S.outcome_rows(action):
                budget.charge()
                nxt = copy.deepcopy(env)
                S.force_step(nxt, action, outcomes)
                total = add(total, continuation(
                    nxt, len(SPEC["common_continuation_indices"])), probability)
                mass += probability
            if mass != 1:
                raise AssertionError("second-window probability mass")
            total = total[:4] + (total[4] + len(action),)
            for excluded in group["exclusions"]:
                rows[excluded] = total
        if set(rows) != set(UES):
            raise AssertionError("second-window coverage")
        second_cache[key] = rows
        return rows

    first_groups = group_conservative_actions(root.observation)
    for group in first_groups:
        action = group["action"]
        totals = {excluded: (F(0),) * 5 for excluded in UES}
        mass = F(0)
        for outcomes, probability in S.outcome_rows(action):
            budget.charge()
            nxt = copy.deepcopy(root)
            S.force_step(nxt, action, outcomes)
            second = all_second_rows(nxt)
            for excluded in UES:
                totals[excluded] = add(totals[excluded], second[excluded], probability)
            mass += probability
        if mass != 1:
            raise AssertionError("first-window probability mass")
        for first_excluded in group["exclusions"]:
            for second_excluded in UES:
                value = totals[second_excluded]
                results[(first_excluded, second_excluded)] = (
                    value[:4] + (value[4] + len(action),))
    if set(results) != set(profiles()):
        raise AssertionError("profile coverage")
    return results, {
        "first_action_groups": len(first_groups),
        "unique_first_successor_states": len(second_cache),
        "second_action_groups_total": sum(second_group_counts),
        "continuation_cache_entries": len(continuation_cache),
        "terminal_cache_entries": len(terminal_cache),
    }


def table_digest(table):
    serial = tuple(sorted((profile, tuple((x.numerator, x.denominator) for x in values))
                          for profile, values in table.items()))
    return sha256(repr(serial).encode()).hexdigest()


def rounded_caps(seconds, transitions):
    rule = SPEC["formal_budget_rule"]
    multiplier = int(rule["multiplier_over_representative_root"])
    wall_unit = int(rule["wall_round_up_seconds"])
    transition_unit = int(rule["transition_round_up"])
    wall = math.ceil(seconds * multiplier / wall_unit) * wall_unit
    trans = math.ceil(transitions * multiplier / transition_unit) * transition_unit
    return {"wall_seconds": wall, "exact_transitions": trans,
            "derivation": "representative root measured cost times 8, rounded upward"}


def main():
    if OUT.exists():
        raise FileExistsError(f"exclusive artifact already exists: {OUT}")
    OUT.mkdir(parents=True)
    started = time.monotonic()
    budget = Budget(started)
    result = {
        "stage": SPEC["stage"],
        "scientific_values_persisted": False,
        "profile_selection_performed": False,
        "scientific_decision_performed": False,
        "training_updates": 0,
        "optimizer_constructions": 0,
        "bindings": validate_bindings(),
        "representative_root": SPEC["representative_root"],
    }
    decision = "STOP_COST_PREFLIGHT_INCOMPLETE"
    error = None
    try:
        root = build_root26()
        lead_states = expand_lead(root, budget)
        entries = sorted(lead_states.values(), key=lambda item: U.state_key(item[0]))
        weighted_tables = []
        state_rows = []
        for index, (env, probability) in enumerate(entries):
            state_started = time.monotonic()
            before = budget.transitions
            table, diagnostics = evaluate_profiles(env, 0, budget)
            optimistic_actions = {
                U.action_repr(U.optimistic_action(env.observation, excluded)) for excluded in UES}
            if len(optimistic_actions) != 1:
                raise AssertionError("ideal full override depends on profile")
            weighted_tables.append((probability, table))
            state_rows.append({
                "state_id": index,
                "probability": [probability.numerator, probability.denominator],
                "profiles": len(table),
                "table_sha256": table_digest(table),
                "exact_transitions": budget.transitions - before,
                "wall_seconds": time.monotonic() - state_started,
                **diagnostics,
            })
        aggregate = {profile: (F(0),) * 5 for profile in profiles()}
        for probability, table in weighted_tables:
            for profile in profiles():
                aggregate[profile] = tuple(
                    x + probability * y for x, y in zip(aggregate[profile], table[profile]))
        elapsed = time.monotonic() - started
        caps = rounded_caps(elapsed, budget.transitions)
        result.update({
            "lead_probability_mass": [1, 1],
            "unique_lead_states": len(entries),
            "lead_state_table_sha256": sha256(repr(tuple(
                (row["state_id"], row["probability"], row["table_sha256"])
                for row in state_rows)).encode()).hexdigest(),
            "decision_time_aggregate_table_sha256": table_digest(aggregate),
            "lead_states": state_rows,
            "representative_exact_transitions": budget.transitions,
            "representative_wall_seconds": elapsed,
            "derived_formal_caps": caps,
        })
        decision = "PASS_U_E1A_COST_PREFLIGHT"
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        decision = "STOP_COST_PREFLIGHT_BUDGET" if isinstance(exc, BudgetStop) else "STOP_COST_PREFLIGHT_ERROR"
    result.update({"decision": decision, "error": error,
                   "wall_seconds": time.monotonic() - started,
                   "exact_transitions": budget.transitions,
                   "next_authority": SPEC["after_pass"] if decision == "PASS_U_E1A_COST_PREFLIGHT" else "none"})
    write_json(OUT / "results.json", result)
    write_json(OUT / "decision.json", {
        "decision": decision,
        "scientific_value_gate": "NOT_RUN",
        "formal_e1a_execution_authorized": False,
        "training_authorized": False,
    })
    write_json(OUT / "manifest.json", {
        "protocol": str(PROTOCOL.relative_to(ROOT)), "protocol_sha256": sha(PROTOCOL),
        "freeze": str(FREEZE.relative_to(ROOT)), "freeze_sha256": sha(FREEZE),
        "script": str(SCRIPT.relative_to(ROOT)), "script_sha256": sha(SCRIPT),
        "python": platform.python_version(),
    })
    print(json.dumps({
        "decision": decision,
        "unique_lead_states": result.get("unique_lead_states"),
        "exact_transitions": budget.transitions,
        "wall_seconds": result["wall_seconds"],
        "derived_formal_caps": result.get("derived_formal_caps"),
    }, ensure_ascii=False), flush=True)
    return 0 if decision == "PASS_U_E1A_COST_PREFLIGHT" else 2


if __name__ == "__main__":
    raise SystemExit(main())
