"""Bounded compute calibration; never emits an E1-A scientific decision."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
import copy
import json
import platform
import time

from r20_6g_tsn.research.thesis_candidate_s_e1a_v1 import run as V1
from r20_6g_tsn.research.thesis_message_service_v1 import engine as E
from r20_6g_tsn.research.thesis_message_service_v1 import projection as Proj


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "r20_6g_tsn" / "artifacts" / "thesis_candidate_s_e1a_v2_compute_preflight"
PROTOCOL = ROOT / "r20_6g_tsn" / "docs" / "THESIS_CANDIDATE_S_E1A_V2_COMPUTE_PREFLIGHT_20261020.md"
SCRIPT = Path(__file__).resolve()
STAGE_SECONDS = 45.0
FRONTIER_SECONDS = 180.0
TOTAL_SECONDS = 600.0


class StageStop(RuntimeError):
    pass


@dataclass
class Counters:
    transitions: int = 0
    register_calls: int = 0
    stored_env_copies: int = 0
    legal_action_calls: int = 0
    legal_actions_total: int = 0
    projection_calls: int = 0
    prune_calls: int = 0
    prune_input_total: int = 0
    prune_input_max: int = 0
    dominance_comparisons: int = 0


@dataclass
class DiagnosticBudget:
    total_started: float
    stage_started: float
    stage_seconds: float
    counters: Counters = field(default_factory=Counters)

    def check(self, extra=0):
        now = time.monotonic()
        if now - self.total_started > TOTAL_SECONDS:
            raise StageStop("total wall-clock cap")
        if now - self.stage_started > self.stage_seconds:
            raise StageStop("stage wall-clock cap")
        self.counters.transitions += extra


class DiagnosticSolver(V1.Solver):
    """V1 semantics with lazy environment retention and observable counters."""

    def register(self, env):
        self.budget.counters.register_calls += 1
        obs = env.observation
        if obs is None:
            raise AssertionError("terminal state cannot be registered")
        fp = V1.hidden_fingerprint(env)
        if obs in self.hidden and self.hidden[obs] != fp:
            raise RuntimeError("same public observation has distinct hidden continuation")
        self.hidden[obs] = fp
        if obs not in self.envs:
            self.envs[obs] = copy.deepcopy(env)
            self.budget.counters.stored_env_copies += 1
        return obs


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def instrumented_prune(points, budget):
    c = budget.counters
    c.prune_calls += 1
    c.prune_input_total += len(points)
    c.prune_input_max = max(c.prune_input_max, len(points))
    unique = {}
    for p in points:
        old = unique.get(p.values)
        if old is None or (p.first_action, p.digest) < (old.first_action, old.digest):
            unique[p.values] = p
    rows = list(unique.values())
    keep = []
    for i, p in enumerate(rows):
        dominated = False
        for j, q in enumerate(rows):
            if i == j:
                continue
            c.dominance_comparisons += 1
            if c.dominance_comparisons % 1024 == 0:
                budget.check()
            if V1.dominates(q.values, p.values):
                dominated = True
                break
        if not dominated:
            keep.append(p)
    return tuple(sorted(keep, key=lambda p: (p.values, p.first_action, p.digest)))


class Instrumentation:
    def __init__(self, budget):
        self.budget = budget
        self.old_legal = E.legal_actions
        self.old_projection = Proj.transition
        self.old_prune = V1.prune

    def __enter__(self):
        def legal(obs):
            actions = self.old_legal(obs)
            self.budget.counters.legal_action_calls += 1
            self.budget.counters.legal_actions_total += len(actions)
            self.budget.check()
            return actions

        def projection(*args, **kwargs):
            self.budget.counters.projection_calls += 1
            self.budget.check()
            return self.old_projection(*args, **kwargs)

        E.legal_actions = legal
        Proj.transition = projection
        V1.prune = lambda points: instrumented_prune(points, self.budget)
        return self

    def __exit__(self, exc_type, exc, tb):
        E.legal_actions = self.old_legal
        Proj.transition = self.old_projection
        V1.prune = self.old_prune


def root_structure():
    rows = {}
    for signature in ("EV_FRESH", "EV_RETRY"):
        for group in (0, 1):
            env = V1.build_root(signature, group)
            actions = E.legal_actions(env.observation)
            rows[f"{signature}/g{group}"] = {
                "actions": len(actions),
                "by_tb_count": dict(sorted(Counter(map(len, actions)).items())),
                "outcome_branches_sum": sum(2 ** len(a) for a in actions),
                "observation_sha256": sha256(repr(env.observation).encode()).hexdigest(),
            }
    return rows


def selectors(solver):
    return {
        "window_work": solver.window_action,
        "survival_slack": lambda x: solver.ranked_action(x, True),
        "dual_mode": lambda x: solver.ranked_action(x, True),
        "completion_marginal": lambda x: solver.completion_action(x, False),
        "debt_maxweight": lambda x: solver.completion_action(x, True),
        "MPC-1": solver.mpc_selector("MPC-1"),
        "MPC-2": solver.mpc_selector("MPC-2"),
        "MPC-survival": solver.mpc_selector("MPC-survival"),
    }


def snapshot(name, completed, elapsed, budget, solver, value=None, first_action=None, error=None):
    row = {
        "stage": name,
        "completed": completed,
        "elapsed_seconds": elapsed,
        "error": error,
        "counters": vars(budget.counters),
        "unique_states": len(solver.envs),
        "frontier_cache_states": len(solver.frontier_cache),
        "policy_cache_entries": len(solver.policy_cache),
        "tail_cache_entries": len(solver.tail_cache),
    }
    if value is not None:
        row["value"] = [V1.encode_fraction(x) for x in value]
    if first_action is not None:
        row["first_action"] = V1.action_repr(first_action)
    return row


def run_policy(root, critical_group, name, total_started):
    started = time.monotonic()
    budget = DiagnosticBudget(total_started, started, STAGE_SECONDS)
    solver = DiagnosticSolver(copy.deepcopy(root), critical_group, budget)
    value = first = None
    error = None
    completed = False
    try:
        with Instrumentation(budget):
            selector = selectors(solver)[name]
            value = solver.evaluate_from(copy.deepcopy(root), selector, name)
            first = selector(copy.deepcopy(root))
        completed = True
    except (StageStop, V1.BudgetStop) as exc:
        error = str(exc)
    except Exception as exc:
        error = repr(exc)
    return snapshot(name, completed, time.monotonic() - started, budget, solver,
                    value=value, first_action=first, error=error)


def run_frontier(root, critical_group, total_started):
    started = time.monotonic()
    budget = DiagnosticBudget(total_started, started, FRONTIER_SECONDS)
    solver = DiagnosticSolver(copy.deepcopy(root), critical_group, budget)
    frontier = None
    error = None
    completed = False
    try:
        with Instrumentation(budget):
            frontier = solver.exact_frontier(copy.deepcopy(root))
        completed = True
    except (StageStop, V1.BudgetStop) as exc:
        error = str(exc)
    except Exception as exc:
        error = repr(exc)
    row = snapshot("DP-frontier", completed, time.monotonic() - started,
                   budget, solver, error=error)
    if frontier is not None:
        row["frontier_size"] = len(frontier)
        row["frontier_digest"] = sha256(repr(frontier).encode()).hexdigest()
    return row


def main():
    if OUT.exists():
        raise SystemExit(f"exclusive preflight output already exists: {OUT}")
    OUT.mkdir(parents=True)
    total_started = time.monotonic()
    result = {
        "scope": "compute calibration only; no E1-A scientific decision",
        "root_structure": root_structure(),
        "representative_root": "EV_FRESH/g0",
        "stages": [],
    }
    write_json(OUT / "progress.json", result)
    try:
        root = V1.build_root("EV_FRESH", 0)
        for name in ("window_work", "survival_slack", "dual_mode",
                     "completion_marginal", "debt_maxweight",
                     "MPC-1", "MPC-2", "MPC-survival"):
            result["stages"].append(run_policy(root, 0, name, total_started))
            write_json(OUT / "progress.json", result)
        result["stages"].append(run_frontier(root, 0, total_started))
        baseline_ok = all(x["completed"] for x in result["stages"][:-1])
        frontier_ok = result["stages"][-1]["completed"]
        if baseline_ok and frontier_ok:
            decision = "PREFLIGHT_FULL_FRONTIER_COMPLETED"
        elif baseline_ok:
            decision = "PREFLIGHT_TARGETED_QUERY_REQUIRED"
        else:
            decision = "PREFLIGHT_BASELINE_OR_SOLVER_OPTIMIZATION_REQUIRED"
    except Exception as exc:
        decision = "PREFLIGHT_SETUP_FAILURE"
        result["fatal_error"] = repr(exc)
    result["decision"] = decision
    result["elapsed_seconds"] = time.monotonic() - total_started
    write_json(OUT / "results.json", result)
    write_json(OUT / "decision.json", {
        "decision": decision,
        "elapsed_seconds": result["elapsed_seconds"],
        "completed_stages": sum(x["completed"] for x in result["stages"]),
        "total_stages": len(result["stages"]),
    })
    write_json(OUT / "manifest.json", {
        "protocol": str(PROTOCOL.relative_to(ROOT)),
        "protocol_sha256": sha(PROTOCOL),
        "script": str(SCRIPT.relative_to(ROOT)),
        "script_sha256": sha(SCRIPT),
        "v1_script_sha256": sha(Path(V1.__file__)),
        "engine_sha256": sha(Path(E.__file__)),
        "python": platform.python_version(),
        "limits": {"policy_stage_seconds": STAGE_SECONDS,
                   "frontier_stage_seconds": FRONTIER_SECONDS,
                   "total_seconds": TOTAL_SECONDS},
        "formal_scientific_run": False,
        "training": False,
    })
    print(json.dumps({"decision": decision,
                      "elapsed_seconds": result["elapsed_seconds"],
                      "completed_stages": sum(x["completed"] for x in result["stages"]),
                      "total_stages": len(result["stages"])}, ensure_ascii=False))


if __name__ == "__main__":
    main()
