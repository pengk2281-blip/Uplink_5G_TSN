"""Verify grouped exact suffix reuse without emitting or ranking business values."""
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
from r20_6g_tsn.research.thesis_candidate_t_e1a_activation_screen_v1 import run as OLD
from r20_6g_tsn.research.thesis_candidate_t_resource_profiles_v1 import config as T
from r20_6g_tsn.research.thesis_message_service_v1 import engine as E


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "r20_6g_tsn" / "artifacts" / "thesis_candidate_t_e1a_cache_preflight_v1"
PROTOCOL = ROOT / "r20_6g_tsn" / "docs" / "THESIS_CANDIDATE_T_E1A_CACHE_PREFLIGHT_PROTOCOL_20261020.md"
FREEZE = ROOT / "r20_6g_tsn" / "configs" / "thesis_candidate_t_e1a_cache_preflight_v1.json"
SCRIPT = Path(__file__).resolve()
SPEC = json.loads(FREEZE.read_text(encoding="utf-8"))
MAX_SECONDS = SPEC["hard_budget"]["wall_seconds"]
MAX_TRANSITIONS = SPEC["hard_budget"]["exact_transitions"]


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


def add(a, b, scale=F(1)):
    return tuple(x + scale * y for x, y in zip(a, b))


def state_key(env):
    return (env.observation, S.hidden_fingerprint(env))


def table_digest(rows):
    serial = tuple(sorted((profile, tuple((x.numerator, x.denominator) for x in values))
                          for profile, values in rows.items()))
    return sha256(repr(serial).encode()).hexdigest()


def grouped_actions(obs, quota_rows):
    groups = {}
    for quota in quota_rows:
        action = OLD.profile_action(obs, quota)
        groups.setdefault(OLD.action_repr(action), {"action": action, "quotas": []})["quotas"].append(quota)
    return tuple(groups[key] for key in sorted(groups))


def evaluate_all_profiles(root, critical_group, budget):
    """Return all 15x15 exact values while executing each shared suffix once."""
    rows = T.window_quotas()
    results = {}
    second_cache = {}
    terminal_cache = {}
    first_groups = grouped_actions(root.observation, rows)
    second_group_counts = []

    def terminal(env):
        key = state_key(env)
        if key not in terminal_cache:
            terminal_cache[key] = S.terminal_values(env, critical_group)
        return terminal_cache[key]

    def all_second_rows(env):
        key = state_key(env)
        if key in second_cache:
            return second_cache[key]
        values_by_row = {}
        groups = grouped_actions(env.observation, rows)
        second_group_counts.append(len(groups))
        for group in groups:
            action = group["action"]
            total = (F(0),) * 5
            mass = F(0)
            for outcomes, probability in S.outcome_rows(action):
                budget.charge()
                successor = copy.deepcopy(env)
                S.force_step(successor, action, outcomes)
                total = add(total, terminal(successor), probability)
                mass += probability
            if mass != 1:
                raise AssertionError("second-window probability mass mismatch")
            total = total[:4] + (total[4] + len(action),)
            for quota in group["quotas"]:
                values_by_row[quota] = total
        if set(values_by_row) != set(rows):
            raise AssertionError("second-window row coverage mismatch")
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
                totals[row] = add(totals[row], second[row], probability)
            mass += probability
        if mass != 1:
            raise AssertionError("first-window probability mass mismatch")
        for first_row in group["quotas"]:
            for second_row in rows:
                value = totals[second_row]
                results[(first_row, second_row)] = value[:4] + (value[4] + len(action),)
    if set(results) != set(T.profiles()):
        raise AssertionError("complete profile coverage mismatch")
    diagnostics = {
        "profiles": len(results),
        "unique_first_actions": len(first_groups),
        "unique_first_successor_states": len(second_cache),
        "second_action_groups_total": sum(second_group_counts),
        "unique_terminal_states": len(terminal_cache),
    }
    return results, diagnostics


def representative_profiles():
    rows = T.window_quotas()
    return tuple((rows[i], rows[(7 * i + 3) % len(rows)]) for i in range(len(rows)))


def validate_bindings():
    paths = {
        "closed_e1a_freeze_sha256": OLD.FREEZE,
        "closed_e1a_script_sha256": Path(OLD.__file__),
        "resource_profile_config_sha256": T.CONFIG_PATH,
        "resource_profile_module_sha256": Path(T.__file__),
        "registered_root_module_sha256": Path(S.__file__),
        "engine_sha256": Path(E.__file__),
    }
    actual = {key: sha(path) for key, path in paths.items()}
    if actual != SPEC["bindings"]:
        raise AssertionError({"expected": SPEC["bindings"], "actual": actual})
    return actual


def main():
    if OUT.exists():
        raise SystemExit(f"exclusive preflight output already exists: {OUT}")
    OUT.mkdir(parents=True)
    started = time.monotonic()
    budget = Budget(started)
    result = {"scope": "compute preflight only", "scientific_values_emitted": False,
              "scientific_selection_performed": False, "roots": {}}
    decision = "running"
    error = None
    try:
        bindings = validate_bindings()
        tables = {}
        for signature in ("EV_FRESH", "EV_RETRY"):
            for critical_group in (0, 1):
                root_name = f"{signature}/g{critical_group}"
                root_started = time.monotonic()
                before = budget.transitions
                table, diagnostics = evaluate_all_profiles(
                    S.build_root(signature, critical_group), critical_group, budget)
                tables[root_name] = table
                result["roots"][root_name] = {
                    **diagnostics,
                    "exact_table_sha256": table_digest(table),
                    "transitions": budget.transitions - before,
                    "seconds": time.monotonic() - root_started,
                }
                write_json(OUT / "progress.json", {
                    "phase": "complete_cost_probe", "completed_roots": len(tables),
                    "transitions": budget.transitions,
                    "elapsed_seconds": time.monotonic() - started})

        representatives = representative_profiles()
        if len({p[0] for p in representatives}) != 15 or len({p[1] for p in representatives}) != 15:
            raise AssertionError("representative row coverage")
        reference_started = time.monotonic()
        old_budget = OLD.Budget(reference_started)
        reference_root = S.build_root("EV_FRESH", 0)
        matched = 0
        for profile in representatives:
            expected = OLD.evaluate_profile(reference_root, profile, 0, old_budget)
            if expected != tables["EV_FRESH/g0"][profile]:
                decision = "STOP_NON_EQUIVALENT_OPTIMIZATION"
                error = f"exact mismatch at representative index {matched}"
                break
            matched += 1
        elapsed = time.monotonic() - started
        if decision == "running":
            passed = SPEC["pass"]
            if (matched == passed["exact_equivalence_profiles"]
                    and len(tables) == passed["complete_roots"]
                    and elapsed <= passed["maximum_total_seconds"]
                    and budget.transitions <= passed["maximum_exact_transitions"]):
                decision = "PASS_COMPUTE_PREFLIGHT"
            else:
                decision = "STOP_INSUFFICIENT_FORMAL_HEADROOM"
        result.update({
            "representative_equivalence": {
                "matched": matched, "required": len(representatives),
                "old_evaluator_transitions": old_budget.transitions,
                "seconds": time.monotonic() - reference_started,
            },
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
