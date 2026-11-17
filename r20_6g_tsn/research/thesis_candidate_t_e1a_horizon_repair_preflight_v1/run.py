"""Four-window endpoint-observability and cost preflight; no scientific selection."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
import copy
import json
import platform
import time

from r20_6g_tsn.research.thesis_candidate_s_e1a_v1 import run as S
from r20_6g_tsn.research.thesis_candidate_t_e1a_activation_screen_v1_1 import run as CLOSED
from r20_6g_tsn.research.thesis_candidate_t_e1a_cache_preflight_v1 import run as P
from r20_6g_tsn.research.thesis_candidate_t_resource_profiles_v1 import config as T
from r20_6g_tsn.research.thesis_message_service_v1 import controls as Ctl
from r20_6g_tsn.research.thesis_message_service_v1 import engine as E


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "r20_6g_tsn" / "artifacts" / "thesis_candidate_t_e1a_horizon_repair_preflight_v1"
PROTOCOL = ROOT / "r20_6g_tsn" / "docs" / "THESIS_CANDIDATE_T_E1A_HORIZON_REPAIR_PREFLIGHT_PROTOCOL_20261020.md"
FREEZE = ROOT / "r20_6g_tsn" / "configs" / "thesis_candidate_t_e1a_horizon_repair_preflight_v1.json"
CLOSED_RESULTS = ROOT / "r20_6g_tsn" / "artifacts" / "thesis_candidate_t_e1a_activation_screen_v1_1" / "results.json"
SCRIPT = Path(__file__).resolve()
SPEC = json.loads(FREEZE.read_text(encoding="utf-8"))
MAX_SECONDS = SPEC["hard_budget"]["wall_seconds"]
MAX_TRANSITIONS = SPEC["hard_budget"]["exact_transitions"]
CONTINUATION_WINDOWS = 2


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
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def continuation_action(obs):
    return Ctl.simple_control(obs, E.legal_actions(obs), "window_work")


def evaluate_all_profiles(root, critical_group, budget):
    rows = T.window_quotas()
    results = {}
    second_cache = {}
    continuation_cache = {}
    terminal_cache = {}
    first_groups = P.grouped_actions(root.observation, rows)
    second_group_counts = []

    def terminal(env):
        key = P.state_key(env)
        if key not in terminal_cache:
            terminal_cache[key] = S.terminal_values(env, critical_group)
        return terminal_cache[key]

    def continuation(env, remaining):
        key = (remaining, P.state_key(env))
        if key in continuation_cache:
            return continuation_cache[key]
        if remaining == 0:
            if env.observation.index != 32:
                raise AssertionError("repaired horizon must stop after index 31")
            value = terminal(env)
        else:
            action = continuation_action(env.observation)
            value = (F(0),) * 5
            mass = F(0)
            for outcomes, probability in S.outcome_rows(action):
                budget.charge()
                successor = copy.deepcopy(env)
                S.force_step(successor, action, outcomes)
                value = P.add(value, continuation(successor, remaining - 1), probability)
                mass += probability
            if mass != 1:
                raise AssertionError("continuation probability mass mismatch")
            value = value[:4] + (value[4] + len(action),)
        continuation_cache[key] = value
        return value

    def all_second_rows(env):
        key = P.state_key(env)
        if key in second_cache:
            return second_cache[key]
        values_by_row = {}
        groups = P.grouped_actions(env.observation, rows)
        second_group_counts.append(len(groups))
        for group in groups:
            action = group["action"]
            total = (F(0),) * 5
            mass = F(0)
            for outcomes, probability in S.outcome_rows(action):
                budget.charge()
                successor = copy.deepcopy(env)
                S.force_step(successor, action, outcomes)
                total = P.add(total, continuation(successor, CONTINUATION_WINDOWS), probability)
                mass += probability
            if mass != 1:
                raise AssertionError("second-window probability mass mismatch")
            total = total[:4] + (total[4] + len(action),)
            for quota in group["quotas"]:
                values_by_row[quota] = total
        second_cache[key] = values_by_row
        return values_by_row

    for group in first_groups:
        action = group["action"]
        totals = {row: (F(0),) * 5 for row in rows}
        mass = F(0)
        for outcomes, probability in S.outcome_rows(action):
            budget.charge()
            successor = copy.deepcopy(root)
            S.force_step(successor, action, outcomes)
            second = all_second_rows(successor)
            for row in rows:
                totals[row] = P.add(totals[row], second[row], probability)
            mass += probability
        if mass != 1:
            raise AssertionError("first-window probability mass mismatch")
        for first_row in group["quotas"]:
            for second_row in rows:
                value = totals[second_row]
                results[(first_row, second_row)] = value[:4] + (value[4] + len(action),)
    if set(results) != set(T.profiles()):
        raise AssertionError("complete profile coverage mismatch")
    return results, {
        "profiles": len(results),
        "unique_first_actions": len(first_groups),
        "unique_first_successor_states": len(second_cache),
        "second_action_groups_total": sum(second_group_counts),
        "continuation_cache_entries": len(continuation_cache),
        "unique_terminal_states": len(terminal_cache),
    }


def direct_continuation(env, critical_group, remaining, budget):
    if remaining == 0:
        return S.terminal_values(env, critical_group)
    action = continuation_action(env.observation)
    value = (F(0),) * 5
    for outcomes, probability in S.outcome_rows(action):
        budget.charge()
        successor = copy.deepcopy(env)
        S.force_step(successor, action, outcomes)
        value = P.add(value, direct_continuation(
            successor, critical_group, remaining - 1, budget), probability)
    return value[:4] + (value[4] + len(action),)


def validate_bindings():
    paths = {
        "closed_v1_1_freeze_sha256": CLOSED.FREEZE,
        "closed_v1_1_script_sha256": Path(CLOSED.__file__),
        "closed_v1_1_results_sha256": CLOSED_RESULTS,
        "cache_preflight_freeze_sha256": P.FREEZE,
        "cache_preflight_script_sha256": Path(P.__file__),
        "resource_profile_config_sha256": T.CONFIG_PATH,
        "registered_root_module_sha256": Path(S.__file__),
        "controls_sha256": Path(Ctl.__file__),
    }
    actual = {key: sha(path) for key, path in paths.items()}
    if actual != SPEC["bindings"]:
        raise AssertionError({"expected": SPEC["bindings"], "actual": actual})
    return actual


def main():
    if OUT.exists():
        raise SystemExit(f"exclusive repair preflight output already exists: {OUT}")
    OUT.mkdir(parents=True)
    started = time.monotonic()
    budget = Budget(started)
    result = {"scope": "model-repair preflight only",
              "scientific_values_emitted": False,
              "scientific_selection_performed": False,
              "roots": {}}
    decision = "running"
    error = None
    try:
        bindings = validate_bindings()
        witness = tuple(tuple(row) for row in SPEC["setup_witness"]["profile"])
        tables = {}
        observable = 0
        for signature in ("EV_FRESH", "EV_RETRY"):
            for critical_group in (0, 1):
                root_name = f"{signature}/g{critical_group}"
                root_started = time.monotonic()
                before = budget.transitions
                table, diagnostics = evaluate_all_profiles(
                    S.build_root(signature, critical_group), critical_group, budget)
                tables[root_name] = table
                event_observable = table[witness][3] > 0
                observable += int(event_observable)
                result["roots"][root_name] = {
                    **diagnostics,
                    "event_endpoint_observable": event_observable,
                    "exact_table_sha256": P.table_digest(table),
                    "transitions": budget.transitions - before,
                    "seconds": time.monotonic() - root_started,
                }
                write_json(OUT / "progress.json", {
                    "phase": "four_window_cost_probe", "completed_roots": len(tables),
                    "observable_roots": observable, "transitions": budget.transitions,
                    "elapsed_seconds": time.monotonic() - started})

        check_env = S.build_root("EV_FRESH", 0)
        check_env.step(())
        check_env.step(())
        if check_env.observation.index != 30:
            raise AssertionError("continuation equivalence root index")
        direct_budget = Budget(time.monotonic())
        direct = direct_continuation(check_env, 0, CONTINUATION_WINDOWS, direct_budget)
        cached_budget = Budget(time.monotonic())
        # A one-profile table reaches the same continuation semantics indirectly;
        # here cache the direct root result using the exact same state identity.
        cache = {}
        def cached(env, remaining):
            key = (remaining, P.state_key(env))
            if key not in cache:
                if remaining == 0:
                    cache[key] = S.terminal_values(env, 0)
                else:
                    action = continuation_action(env.observation)
                    value = (F(0),) * 5
                    for outcomes, probability in S.outcome_rows(action):
                        cached_budget.charge()
                        successor = copy.deepcopy(env)
                        S.force_step(successor, action, outcomes)
                        value = P.add(value, cached(successor, remaining - 1), probability)
                    cache[key] = value[:4] + (value[4] + len(action),)
            return cache[key]
        equivalent = direct == cached(check_env, CONTINUATION_WINDOWS)
        elapsed = time.monotonic() - started
        passed = SPEC["pass"]
        if not equivalent:
            decision = "STOP_NON_EQUIVALENT_CONTINUATION_CACHE"
        elif observable != passed["event_endpoint_observable_roots"]:
            decision = "STOP_EVENT_ENDPOINT_NOT_OBSERVABLE"
        elif (len(tables) == passed["complete_roots"]
              and elapsed <= passed["maximum_total_seconds"]
              and budget.transitions <= passed["maximum_exact_transitions"]):
            decision = "PASS_HORIZON_REPAIR_PREFLIGHT"
        else:
            decision = "STOP_INSUFFICIENT_FORMAL_HEADROOM"
        result.update({
            "event_endpoint_observable_roots": observable,
            "continuation_cache_exact_match": equivalent,
            "direct_continuation_transitions": direct_budget.transitions,
            "cached_continuation_transitions": cached_budget.transitions,
            "bindings": bindings,
        })
    except BudgetStop as exc:
        decision = "STOP_PREFLIGHT_BUDGET"
        error = str(exc)
    except Exception as exc:
        decision = "SETUP_FAILURE"
        error = repr(exc)
    result.update({"decision": decision, "error": error,
                   "elapsed_seconds": time.monotonic() - started,
                   "transitions": budget.transitions})
    write_json(OUT / "results.json", result)
    write_json(OUT / "decision.json", {
        "decision": decision, "error": error,
        "elapsed_seconds": result["elapsed_seconds"],
        "transitions": budget.transitions,
        "complete_roots": len(result["roots"])})
    write_json(OUT / "manifest.json", {
        "protocol": str(PROTOCOL.relative_to(ROOT)), "protocol_sha256": sha(PROTOCOL),
        "freeze": str(FREEZE.relative_to(ROOT)), "freeze_sha256": sha(FREEZE),
        "script": str(SCRIPT.relative_to(ROOT)), "script_sha256": sha(SCRIPT),
        "python": platform.python_version(), "formal_runs": 0, "preflight_runs": 1,
        "limits": SPEC["hard_budget"]})
    print(json.dumps({"decision": decision,
                      "elapsed_seconds": result["elapsed_seconds"],
                      "transitions": budget.transitions,
                      "complete_roots": len(result["roots"])}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
