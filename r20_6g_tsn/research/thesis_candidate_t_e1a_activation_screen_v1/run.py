"""Exact fixed-resource profile screen; no learner and no confirmation data."""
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
from r20_6g_tsn.research.thesis_candidate_t_resource_profiles_v1 import config as T
from r20_6g_tsn.research.thesis_message_service_v1 import controls as Ctl
from r20_6g_tsn.research.thesis_message_service_v1 import engine as E
from r20_6g_tsn.research import thesis_m0_l1_contract_v1 as M0


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "r20_6g_tsn" / "artifacts" / "thesis_candidate_t_e1a_activation_screen_v1"
PROTOCOL = ROOT / "r20_6g_tsn" / "docs" / "THESIS_CANDIDATE_T_E1A_ACTIVATION_SCREEN_PROTOCOL_20261020.md"
FREEZE = ROOT / "r20_6g_tsn" / "configs" / "thesis_candidate_t_e1a_activation_screen_v1.json"
SCRIPT = Path(__file__).resolve()
SPEC = json.loads(FREEZE.read_text(encoding="utf-8"))
MAX_SECONDS = SPEC["budget"]["wall_seconds"]
MAX_TRANSITIONS = SPEC["budget"]["exact_transitions"]
POOLS = tuple(T.CONFIG["slow_control"]["service_pool_order"])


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


def encode(value):
    if isinstance(value, F):
        return {"numerator": value.numerator, "denominator": value.denominator,
                "decimal": float(value)}
    if isinstance(value, tuple):
        return [encode(item) for item in value]
    return value


def action_repr(action):
    return S.action_repr(action)


def pool_counts(obs, action):
    counts = {pool: 0 for pool in POOLS}
    for command in action:
        counts[T.command_pool(obs, command)] += 1
    return tuple(counts[pool] for pool in POOLS)


def profile_action(obs, quota):
    """Frozen protected-quota stage, borrowing stage, then common f-EDF."""
    actions = E.legal_actions(obs)
    scored = []
    for action in actions:
        counts = pool_counts(obs, action)
        protected = tuple(min(count, limit) for count, limit in zip(counts, quota))
        scored.append((protected + (len(action),), action))
    best = max(score for score, _ in scored)
    tied = tuple(action for score, action in scored if score == best)
    chosen = Ctl.simple_control(obs, tied, "window_work")
    if chosen not in actions:
        raise AssertionError("profile scheduler produced a noncanonical action")
    return chosen


def add(a, b, scale=F(1)):
    return tuple(x + scale * y for x, y in zip(a, b))


def evaluate_profile(root, profile, critical_group, budget):
    def recurse(env, depth):
        if depth == len(profile):
            return S.terminal_values(env, critical_group)
        action = profile_action(env.observation, profile[depth])
        result = (F(0),) * 5
        mass = F(0)
        for outcomes, probability in S.outcome_rows(action):
            budget.charge()
            successor = copy.deepcopy(env)
            S.force_step(successor, action, outcomes)
            result = add(result, recurse(successor, depth + 1), probability)
            mass += probability
        if mass != 1:
            raise AssertionError("wireless probability mass mismatch")
        return result[:4] + (result[4] + len(action),)

    return recurse(copy.deepcopy(root), 0)


def normalized_floor(values):
    critical, other, b1sum, event, _ = values
    return min(critical, other, b1sum / 2, event)


def business_key(values):
    critical, other, b1sum, event, attempts = values
    return (critical + other + b1sum + event, normalized_floor(values),
            event, critical, other, b1sum, -attempts)


def aggregate(rows):
    total = (F(0),) * 5
    for values in rows:
        total = add(total, values)
    return total


def validate_bindings():
    paths = {
        "resource_profile_config_sha256": T.CONFIG_PATH,
        "resource_profile_module_sha256": Path(T.__file__),
        "registered_root_module_sha256": Path(S.__file__),
        "engine_sha256": Path(E.__file__),
        "m0_adapter_sha256": Path(M0.__file__),
    }
    actual = {key: sha(path) for key, path in paths.items()}
    if actual != SPEC["bindings"]:
        raise AssertionError({"expected": SPEC["bindings"], "actual": actual})
    if T.validate()["profile_count"] != 225:
        raise AssertionError("resource profile E0 validation drift")
    return actual


def main():
    if OUT.exists():
        raise SystemExit(f"exclusive E1-A output already exists: {OUT}")
    OUT.mkdir(parents=True)
    started = time.monotonic()
    budget = Budget(started)
    result = {"scope": SPEC["question"], "roots": {},
              "oracle_is_noncausal_upper_bound": True}
    decision = "running"
    error = None
    try:
        bindings = validate_bindings()
        profiles = T.profiles()
        all_rows = {}
        for signature in ("EV_FRESH", "EV_RETRY"):
            for critical_group in (0, 1):
                root_name = f"{signature}/g{critical_group}"
                root = S.build_root(signature, critical_group)
                rows = {profile: evaluate_profile(root, profile, critical_group, budget)
                        for profile in profiles}
                all_rows[root_name] = rows
                best_profile = max(profiles,
                                   key=lambda p: (business_key(rows[p]), tuple(-x for row in p for x in row)))
                result["roots"][root_name] = {
                    "distinct_exact_business_vectors": len(set(rows.values())),
                    "best_profile": encode(best_profile),
                    "best_values": encode(rows[best_profile]),
                    "best_primary": encode(business_key(rows[best_profile])[0]),
                }
                write_json(OUT / "progress.json", {
                    "phase": "profile_screen", "completed_roots": len(all_rows),
                    "transitions": budget.transitions,
                    "elapsed_seconds": time.monotonic() - started})

        def static_key(profile):
            values = aggregate(all_rows[root][profile] for root in sorted(all_rows))
            root_totals = tuple(business_key(all_rows[root][profile])[0]
                                for root in sorted(all_rows))
            return (business_key(values)[0], min(root_totals), normalized_floor(values),
                    values[3], values[0], values[1], values[2], -values[4],
                    tuple(-x for row in profile for x in row))

        static_profile = max(profiles, key=static_key)
        static_values = aggregate(all_rows[root][static_profile] for root in sorted(all_rows))
        oracle_profiles = {root: max(profiles,
                            key=lambda p: (business_key(all_rows[root][p]),
                                           tuple(-x for row in p for x in row)))
                           for root in sorted(all_rows)}
        oracle_values = aggregate(all_rows[root][oracle_profiles[root]]
                                  for root in sorted(all_rows))
        primary_gap = business_key(oracle_values)[0] - business_key(static_values)[0]
        all_equivalent = all(row["distinct_exact_business_vectors"] == 1
                             for row in result["roots"].values())
        selected_count = len(set(oracle_profiles.values()))
        if all_equivalent:
            decision = "STOP_PROFILE_OUTCOME_EQUIVALENT"
        elif primary_gap == 0:
            decision = "STOP_NO_ROOTWISE_PRIMARY_ADAPTATION_GAP"
        elif primary_gap > 0 and selected_count >= 2:
            decision = "PASS_E1A_STRUCTURAL_GAP_ONLY"
        else:
            decision = "SETUP_FAILURE"
            error = "decision predicates are not exhaustive"
        result.update({
            "optimized_static": {"profile": encode(static_profile),
                                 "aggregate_values": encode(static_values)},
            "activation_oracle": {
                "profiles": {root: encode(profile) for root, profile in oracle_profiles.items()},
                "distinct_selected_profiles": selected_count,
                "aggregate_values": encode(oracle_values),
                "primary_gap_over_static": encode(primary_gap),
            },
            "all_profiles_outcome_equivalent": all_equivalent,
            "decision": decision,
            "bindings": bindings,
        })
    except BudgetStop as exc:
        decision = "E1A_INCOMPLETE_BUDGET"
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
        "transitions": budget.transitions})
    write_json(OUT / "manifest.json", {
        "protocol": str(PROTOCOL.relative_to(ROOT)), "protocol_sha256": sha(PROTOCOL),
        "freeze": str(FREEZE.relative_to(ROOT)), "freeze_sha256": sha(FREEZE),
        "script": str(SCRIPT.relative_to(ROOT)), "script_sha256": sha(SCRIPT),
        "python": platform.python_version(), "formal_runs": 1,
        "limits": SPEC["budget"]})
    print(json.dumps({"decision": decision,
                      "elapsed_seconds": result["elapsed_seconds"],
                      "transitions": budget.transitions}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
