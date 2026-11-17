"""Equivalent-action grouped repair of candidate U structure preflight v1."""
from __future__ import annotations

from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
import copy
import json

from r20_6g_tsn.research.thesis_candidate_u_e1_structure_preflight_v1 import run as V1


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "r20_6g_tsn" / "artifacts" / "thesis_candidate_u_e1_structure_preflight_v1_1"
PROTOCOL = ROOT / "r20_6g_tsn" / "docs" / "THESIS_CANDIDATE_U_E1_STRUCTURE_PREFLIGHT_V1_1_PROTOCOL_20261020.md"
FREEZE = ROOT / "r20_6g_tsn" / "configs" / "thesis_candidate_u_e1_structure_preflight_v1_1.json"
SCRIPT = Path(__file__).resolve()
SPEC = json.loads(FREEZE.read_text(encoding="utf-8"))
BASE_VALIDATE_BINDINGS = V1.validate_bindings


def grouped_actions(obs, boundary):
    groups = {}
    for excluded in V1.UES:
        action = V1.boundary_action(obs, excluded, boundary)
        key = V1.action_repr(action)
        groups.setdefault(key, {"action": action, "exclusions": []})["exclusions"].append(excluded)
    return tuple(groups[key] for key in sorted(groups))


def root_name(root, critical_group):
    event_tbs = [tb for tb in root.observation.tbs
                 if any(part.mid == "g0/E1:event" for part in tb.parts)]
    signature = "EV_RETRY" if event_tbs else "EV_FRESH"
    return f"{signature}/g{critical_group}"


def evaluate_profiles(root, critical_group, boundary, budget):
    terminal_cache = {}
    continuation_cache = {}
    second_cache = {}
    results = {}
    second_group_counts = []

    def terminal(env):
        key = V1.state_key(env)
        if key not in terminal_cache:
            terminal_cache[key] = V1.S.terminal_values(env, critical_group)
        return terminal_cache[key]

    def continuation(env, remaining):
        key = (remaining, V1.state_key(env))
        if key in continuation_cache:
            return continuation_cache[key]
        if remaining == 0:
            value = terminal(env)
        else:
            action = V1.Ctl.simple_control(
                env.observation, V1.E.legal_actions(env.observation), "window_work")
            value = (F(0),) * 5
            mass = F(0)
            for outcomes, probability in V1.S.outcome_rows(action):
                budget.charge()
                successor = copy.deepcopy(env)
                V1.S.force_step(successor, action, outcomes)
                value = V1.add(value, continuation(successor, remaining - 1), probability)
                mass += probability
            if mass != 1:
                raise AssertionError("continuation probability mass mismatch")
            value = value[:4] + (value[4] + len(action),)
        continuation_cache[key] = value
        return value

    def all_second_rows(env):
        key = V1.state_key(env)
        if key in second_cache:
            return second_cache[key]
        rows = {}
        groups = grouped_actions(env.observation, boundary)
        second_group_counts.append(len(groups))
        for group in groups:
            action = group["action"]
            total = (F(0),) * 5
            mass = F(0)
            for outcomes, probability in V1.S.outcome_rows(action):
                budget.charge()
                successor = copy.deepcopy(env)
                V1.S.force_step(successor, action, outcomes)
                total = V1.add(
                    total, continuation(successor, V1.CONTINUATION_WINDOWS), probability)
                mass += probability
            if mass != 1:
                raise AssertionError("second-window probability mass mismatch")
            total = total[:4] + (total[4] + len(action),)
            for excluded in group["exclusions"]:
                rows[excluded] = total
        if set(rows) != set(V1.UES):
            raise AssertionError("second-window exclusion coverage")
        second_cache[key] = rows
        return rows

    first_groups = grouped_actions(root.observation, boundary)
    for group in first_groups:
        action = group["action"]
        totals = {excluded: (F(0),) * 5 for excluded in V1.UES}
        mass = F(0)
        for outcomes, probability in V1.S.outcome_rows(action):
            budget.charge()
            successor = copy.deepcopy(root)
            V1.S.force_step(successor, action, outcomes)
            second = all_second_rows(successor)
            for excluded in V1.UES:
                totals[excluded] = V1.add(totals[excluded], second[excluded], probability)
            mass += probability
        if mass != 1:
            raise AssertionError("first-window probability mass mismatch")
        for first_excluded in group["exclusions"]:
            for second_excluded in V1.UES:
                value = totals[second_excluded]
                results[(first_excluded, second_excluded)] = (
                    value[:4] + (value[4] + len(action),))

    if set(results) != set(V1.profiles()):
        raise AssertionError("complete profile coverage mismatch")
    name = root_name(root, critical_group)
    expected = SPEC["repair_checks"]["v1_completed_root_digests"].get(name, {}).get(boundary)
    if expected and V1.table_digest(results) != expected:
        raise AssertionError(f"v1 exact-table digest mismatch: {name}/{boundary}")
    return results, {
        "first_action_groups": len(first_groups),
        "unique_first_successor_states": len(second_cache),
        "second_action_groups_total": sum(second_group_counts),
        "continuation_cache_entries": len(continuation_cache),
        "terminal_cache_entries": len(terminal_cache),
    }


def validate_bindings():
    actual = BASE_VALIDATE_BINDINGS()
    paths = {
        "v1_freeze_sha256": ROOT / "r20_6g_tsn" / "configs" / "thesis_candidate_u_e1_structure_preflight_v1.json",
        "v1_protocol_sha256": ROOT / "r20_6g_tsn" / "docs" / "THESIS_CANDIDATE_U_E1_STRUCTURE_PREFLIGHT_PROTOCOL_20261020.md",
        "v1_script_sha256": Path(V1.__file__),
        "v1_results_sha256": ROOT / "r20_6g_tsn" / "artifacts" / "thesis_candidate_u_e1_structure_preflight_v1" / "results.json",
    }
    repair_actual = {key: sha256(path.read_bytes()).hexdigest() for key, path in paths.items()}
    if repair_actual != SPEC["repair_bindings"]:
        raise AssertionError(f"repair binding mismatch: {repair_actual}")
    return {**actual, **repair_actual}


def configure_v1_runner():
    V1.OUT = OUT
    V1.PROTOCOL = PROTOCOL
    V1.FREEZE = FREEZE
    V1.SCRIPT = SCRIPT
    V1.SPEC = SPEC
    V1.MAX_SECONDS = float(SPEC["hard_budget"]["wall_seconds"])
    V1.MAX_TRANSITIONS = int(SPEC["hard_budget"]["exact_transitions"])
    V1.UES = tuple(SPEC["technical_witness_only"]["candidate_ues"])
    V1.CONTINUATION_WINDOWS = len(
        SPEC["technical_witness_only"]["common_causal_continuation_indices"])
    V1.evaluate_profiles = evaluate_profiles
    V1.validate_bindings = validate_bindings


def main():
    configure_v1_runner()
    return V1.run()


if __name__ == "__main__":
    raise SystemExit(main())
