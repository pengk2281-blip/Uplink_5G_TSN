"""Exact, deterministic, causal targeted certificate on one registered root."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
import copy
import json
import platform
import sys
import time

from r20_6g_tsn.research.thesis_candidate_s_e1a_v1 import run as V1
from r20_6g_tsn.research.thesis_message_service_v1 import engine as E


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "r20_6g_tsn" / "artifacts" / "thesis_candidate_s_e1a_v2_targeted_v1"
PROTOCOL = ROOT / "r20_6g_tsn" / "docs" / "THESIS_CANDIDATE_S_E1A_V2_TARGETED_CERTIFICATE_PROTOCOL_20261020.md"
SCRIPT = Path(__file__).resolve()
MAX_SECONDS = 1800.0
MAX_TRANSITIONS = 1_000_000


class BudgetStop(RuntimeError):
    pass


@dataclass
class Budget:
    started: float
    transitions: int = 0
    states: int = 0
    actions: int = 0
    cache_hits: int = 0

    def check(self, extra=0):
        if time.monotonic() - self.started > MAX_SECONDS:
            raise BudgetStop("wall-clock cap")
        if self.transitions + extra > MAX_TRANSITIONS:
            raise BudgetStop("transition cap")
        self.transitions += extra


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def trusted_force_step(env, action, outcomes):
    """Environment.step without its duplicate legal-actions membership scan."""
    if len(action) != len(outcomes):
        raise AssertionError("outcome arity")
    obs = env.observation
    index = obs.index
    for command, outcome in zip(action, outcomes):
        env.forced[(index, command.ue)] = bool(outcome)
    env.commands.append((obs.tick, obs.index, action))
    for command in action:
        if command.tbid not in env.tbs:
            env.tbs[command.tbid] = {
                "ue": command.ue, "parts": command.parts, "ends": [], "outcomes": []}
        else:
            tb = env.tbs[command.tbid]
            if tb["parts"] != command.parts or tb["ue"] != command.ue:
                raise ValueError("TB identity changed")
        env.schedule(E.window(obs.index)[0], "tx", (command, obs.index))
    return env._advance()


def fast_branch(env, action, outcomes, budget):
    budget.check(1)
    nxt = copy.deepcopy(env)
    trusted_force_step(nxt, action, outcomes)
    return nxt


def business_key(values):
    recovery, other, b1sum, event, attempts = values
    return (recovery, event, recovery + other + b1sum + event,
            other, b1sum, -attempts)


def encode_values(values):
    return [V1.encode_fraction(x) for x in values]


def equivalence_preflight():
    root = V1.build_root("EV_FRESH", 0)
    checked = 0
    dummy = V1.RunBudget(time.monotonic())
    for action in E.legal_actions(root.observation):
        for outcomes, _ in V1.outcome_rows(action):
            expected = V1.branch(root, action, outcomes, dummy)
            actual = copy.deepcopy(root)
            trusted_force_step(actual, action, outcomes)
            if expected.observation != actual.observation:
                raise AssertionError("optimized branch observation mismatch")
            if V1.hidden_fingerprint(expected) != V1.hidden_fingerprint(actual):
                raise AssertionError("optimized branch hidden-state mismatch")
            if expected.attempts != actual.attempts or expected.commands != actual.commands:
                raise AssertionError("optimized branch ledger mismatch")
            checked += 1
    if checked != 211:
        raise AssertionError(f"unexpected branch count: {checked}")
    return checked


class LexSolver:
    def __init__(self, critical_group, budget):
        self.critical_group = critical_group
        self.budget = budget
        self.hidden = {}
        self.cache = {}
        self.policy = {}

    def register(self, env):
        obs = env.observation
        fp = V1.hidden_fingerprint(env)
        old = self.hidden.get(obs)
        if old is not None and old != fp:
            raise RuntimeError("same public observation has distinct hidden continuation")
        if old is None:
            self.hidden[obs] = fp
            self.budget.states += 1
        return obs

    def solve(self, env):
        self.budget.check()
        obs = self.register(env)
        if obs in self.cache:
            self.budget.cache_hits += 1
            return self.cache[obs]
        if obs.index > V1.LAST_INDEX:
            result = V1.terminal_values(env, self.critical_group)
            self.cache[obs] = result
            return result
        best = None
        for action in E.legal_actions(obs):
            self.budget.actions += 1
            self.budget.check()
            value = (F(0),) * 5
            for outcomes, probability in V1.outcome_rows(action):
                successor = fast_branch(env, action, outcomes, self.budget)
                value = V1.add_values(value, self.solve(successor), probability)
            value = value[:4] + (value[4] + len(action),)
            item = (business_key(value), V1.action_repr(action), value, action)
            if (best is None or item[0] > best[0]
                    or (item[0] == best[0] and item[1] < best[1])):
                best = item
        self.cache[obs] = best[2]
        self.policy[obs] = best[3]
        return best[2]


def baseline_value(root, budget):
    solver = V1.Solver(copy.deepcopy(root), 0, budget)
    selector = lambda env: solver.completion_action(env, False)
    value = solver.evaluate_from(copy.deepcopy(root), selector, "completion_marginal")
    return value, selector(copy.deepcopy(root))


def main():
    if OUT.exists():
        raise SystemExit(f"exclusive targeted output already exists: {OUT}")
    OUT.mkdir(parents=True)
    started = time.monotonic()
    budget = Budget(started)
    result = {
        "scope": "one-sided exact certificate; never a positive E1-A pass",
        "root": "EV_FRESH/g0",
        "lex_order": ["recovery_A0", "E1", "business_sum", "other_A0", "B1", "minus_attempts"],
    }
    decision = "running"
    error = None
    try:
        checked = equivalence_preflight()
        result["optimized_branch_equivalence_cases"] = checked
        root = V1.build_root("EV_FRESH", 0)
        baseline_budget = V1.RunBudget(time.monotonic())
        baseline, first = baseline_value(root, baseline_budget)
        result["baseline"] = {
            "name": "completion_marginal",
            "values": encode_values(baseline),
            "first_action": V1.action_repr(first),
            "transitions": baseline_budget.transitions,
        }
        write_json(OUT / "progress.json", {
            **result, "phase": "exact_lex_dp", "elapsed_seconds": time.monotonic() - started})
        solver = LexSolver(0, budget)
        optimum = solver.solve(copy.deepcopy(root))
        result["lex_optimum"] = {
            "values": encode_values(optimum),
            "first_action": V1.action_repr(solver.policy[root.observation]),
            "policy_digest": sha256(repr(tuple(sorted(
                (sha256(repr(obs).encode()).hexdigest(), V1.action_repr(action))
                for obs, action in solver.policy.items()))).encode()).hexdigest(),
        }
        same_business = optimum[:4] == baseline[:4]
        result["baseline_matches_lex_optimum_business"] = same_business
        decision = ("STOP_STRONG_METHOD_ON_EXACT_FRONTIER"
                    if same_business else "TARGETED_CERTIFICATE_INCONCLUSIVE")
    except (BudgetStop, V1.BudgetStop) as exc:
        decision = "TARGETED_CERTIFICATE_INCOMPLETE_BUDGET"
        error = str(exc)
    except Exception as exc:
        decision = "SETUP_FAILURE"
        error = repr(exc)
    result.update({
        "decision": decision,
        "error": error,
        "elapsed_seconds": time.monotonic() - started,
        "budget": vars(budget),
    })
    # dataclass contains the monotonic origin, which is diagnostic only.
    result["budget"]["started"] = "monotonic_origin_omitted"
    write_json(OUT / "results.json", result)
    write_json(OUT / "decision.json", {
        "decision": decision,
        "error": error,
        "elapsed_seconds": result["elapsed_seconds"],
        "transitions": budget.transitions,
        "states": budget.states,
        "actions": budget.actions,
    })
    write_json(OUT / "manifest.json", {
        "protocol": str(PROTOCOL.relative_to(ROOT)),
        "protocol_sha256": sha(PROTOCOL),
        "script": str(SCRIPT.relative_to(ROOT)),
        "script_sha256": sha(SCRIPT),
        "v1_script_sha256": sha(Path(V1.__file__)),
        "engine_sha256": sha(Path(E.__file__)),
        "python": platform.python_version(),
        "formal_runs": 1,
        "limits": {"seconds": MAX_SECONDS, "transitions": MAX_TRANSITIONS,
                   "roots": 1, "training": False, "random_seeds": 0},
    })
    print(json.dumps({"decision": decision,
                      "elapsed_seconds": result["elapsed_seconds"],
                      "transitions": budget.transitions,
                      "states": budget.states}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
