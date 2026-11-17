"""Exact two-sided sentinel for candidate S; not a complete E1-A gate."""
from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import copy
import json
import os
import platform
import sys
import time

from r20_6g_tsn.research.thesis_candidate_s_e1a_v1 import run as V1
from r20_6g_tsn.research.thesis_candidate_s_e1a_v2_targeted_v1 import run as V2
from r20_6g_tsn.research.thesis_message_service_v1 import engine as E


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "r20_6g_tsn" / "artifacts" / "thesis_candidate_s_e1a_v3_two_sided_sentinel"
PROTOCOL = (ROOT / "r20_6g_tsn" / "docs"
            / "THESIS_CANDIDATE_S_E1A_V3_TWO_SIDED_SENTINEL_PROTOCOL_20261020.md")
SCRIPT = Path(__file__).resolve()
MAX_SECONDS = 1800.0
MAX_TRANSITIONS = 1_000_000

STOP_EXACT_FRONTIER = "STOP_STRONG_METHOD_ON_EXACT_FRONTIER"
POSITIVE_ONE_ROOT = "PROTECTED_WITNESS_ONE_ROOT_ONLY"
CLOSE_INCOMPARABLE = "S_OPERATIONAL_CLOSE_INCOMPARABLE_SENTINEL"
CLOSE_INCOMPLETE = "S_OPERATIONAL_CLOSE_SENTINEL_INCOMPLETE"


def sha(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def classify_vectors(baseline, optimum) -> str:
    """Apply the frozen business-only three-way sentinel decision."""
    if optimum[:4] == baseline[:4]:
        return STOP_EXACT_FRONTIER
    if V1.dominates(optimum, baseline, strict_j=True):
        return POSITIVE_ONE_ROOT
    return CLOSE_INCOMPARABLE


def exact_policy_replay(root, policy, budget):
    """Re-evaluate the returned policy through the original v1 branch path."""
    replay_solver = V1.Solver(copy.deepcopy(root), 0, budget)

    def selector(env):
        try:
            return policy[env.observation]
        except KeyError as exc:
            raise AssertionError("optimized policy missing a reachable public state") from exc

    return replay_solver.evaluate_from(copy.deepcopy(root), selector, "v3-exact-policy-replay")


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"exclusive v3 output already exists: {OUT}")
    OUT.mkdir(parents=True)
    started = time.monotonic()
    budget = V2.Budget(started)
    launch = {
        "status": "entered_main",
        "pid": os.getpid(),
        "utc": datetime.now(timezone.utc).isoformat(),
        "cwd": str(Path.cwd()),
        "argv": sys.argv,
        "protocol_sha256": sha(PROTOCOL),
        "script_sha256": sha(SCRIPT),
    }
    write_json(OUT / "launch.json", launch)

    result = {
        "scope": "two-sided one-root sentinel; never a complete E1-A pass",
        "root": "EV_FRESH/g0",
        "baseline_name": "completion_marginal",
        "lex_order": ["recovery_A0", "E1", "business_sum", "other_A0", "B1",
                      "minus_attempts"],
    }
    decision = "running"
    error = None
    baseline_budget_start = 0
    replay_transition_start = None
    solver = None
    try:
        checked = V2.equivalence_preflight()
        budget.check(checked)
        result["optimized_branch_equivalence_cases"] = checked
        write_json(OUT / "progress.json", {
            **result,
            "phase": "baseline",
            "elapsed_seconds": time.monotonic() - started,
            "transitions": budget.transitions,
        })

        root = V1.build_root("EV_FRESH", 0)
        baseline_budget_start = budget.transitions
        baseline, baseline_first = V2.baseline_value(root, budget)
        result["baseline"] = {
            "values": V2.encode_values(baseline),
            "first_action": V1.action_repr(baseline_first),
            "transitions": budget.transitions - baseline_budget_start,
        }
        write_json(OUT / "progress.json", {
            **result,
            "phase": "exact_lex_dp",
            "elapsed_seconds": time.monotonic() - started,
            "transitions": budget.transitions,
        })

        solver = V2.LexSolver(0, budget)
        optimum = solver.solve(copy.deepcopy(root))
        optimum_first = solver.policy[root.observation]
        result["lex_optimum"] = {
            "values": V2.encode_values(optimum),
            "first_action": V1.action_repr(optimum_first),
            "policy_digest": sha256(repr(tuple(sorted(
                (sha256(repr(obs).encode()).hexdigest(), V1.action_repr(action))
                for obs, action in solver.policy.items()))).encode()).hexdigest(),
        }

        replay_transition_start = budget.transitions
        replay = exact_policy_replay(root, solver.policy, budget)
        if replay != optimum:
            raise AssertionError("v1 exact replay does not reproduce lex optimum")
        result["exact_policy_replay"] = {
            "values": V2.encode_values(replay),
            "matches_lex_optimum": True,
            "transitions": budget.transitions - replay_transition_start,
        }

        decision = classify_vectors(baseline, optimum)
        result["business_component_delta"] = [
            V1.encode_fraction(x - y) for x, y in zip(optimum[:4], baseline[:4])
        ]
        result["business_sum_delta"] = V1.encode_fraction(
            sum(optimum[:4]) - sum(baseline[:4]))
        result["strictly_dominates_baseline"] = (
            decision == POSITIVE_ONE_ROOT
        )
    except (V2.BudgetStop, V1.BudgetStop) as exc:
        decision = CLOSE_INCOMPLETE
        error = str(exc)
    except Exception as exc:
        decision = "SETUP_FAILURE"
        error = repr(exc)

    result.update({
        "decision": decision,
        "error": error,
        "elapsed_seconds": time.monotonic() - started,
        "budget": {
            "transitions": budget.transitions,
            "states": budget.states,
            "actions": budget.actions,
            "cache_hits": budget.cache_hits,
        },
    })
    write_json(OUT / "results.json", result)
    write_json(OUT / "decision.json", {
        "decision": decision,
        "error": error,
        "elapsed_seconds": result["elapsed_seconds"],
        **result["budget"],
    })
    write_json(OUT / "manifest.json", {
        "protocol": str(PROTOCOL.relative_to(ROOT)),
        "protocol_sha256": sha(PROTOCOL),
        "script": str(SCRIPT.relative_to(ROOT)),
        "script_sha256": sha(SCRIPT),
        "v1_script_sha256": sha(Path(V1.__file__)),
        "v2_script_sha256": sha(Path(V2.__file__)),
        "engine_sha256": sha(Path(E.__file__)),
        "python": platform.python_version(),
        "formal_runs": 1,
        "limits": {
            "seconds": MAX_SECONDS,
            "transitions": MAX_TRANSITIONS,
            "roots": 1,
            "training": False,
            "random_seeds": 0,
        },
    })
    print(json.dumps({
        "decision": decision,
        "elapsed_seconds": result["elapsed_seconds"],
        "transitions": budget.transitions,
        "states": budget.states,
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

