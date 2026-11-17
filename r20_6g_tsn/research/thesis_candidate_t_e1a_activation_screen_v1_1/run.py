"""Formal E1-A successor using preflight-verified exact suffix reuse."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
import json
import platform
import time

from r20_6g_tsn.research.thesis_candidate_s_e1a_v1 import run as S
from r20_6g_tsn.research.thesis_candidate_t_e1a_activation_screen_v1 import run as OLD
from r20_6g_tsn.research.thesis_candidate_t_e1a_cache_preflight_v1 import run as P
from r20_6g_tsn.research.thesis_candidate_t_resource_profiles_v1 import config as T
from r20_6g_tsn.research.thesis_message_service_v1 import engine as E


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "r20_6g_tsn" / "artifacts" / "thesis_candidate_t_e1a_activation_screen_v1_1"
PROTOCOL = ROOT / "r20_6g_tsn" / "docs" / "THESIS_CANDIDATE_T_E1A_ACTIVATION_SCREEN_V1_1_PROTOCOL_20261020.md"
FREEZE = ROOT / "r20_6g_tsn" / "configs" / "thesis_candidate_t_e1a_activation_screen_v1_1.json"
PREFLIGHT_RESULTS = ROOT / "r20_6g_tsn" / "artifacts" / "thesis_candidate_t_e1a_cache_preflight_v1" / "results.json"
SCRIPT = Path(__file__).resolve()
SPEC = json.loads(FREEZE.read_text(encoding="utf-8"))
MAX_SECONDS = SPEC["limits"]["wall_seconds"]
MAX_TRANSITIONS = SPEC["limits"]["exact_transitions"]


class BudgetStop(RuntimeError):
    pass


@dataclass
class Budget:
    started: float
    transitions: int = 0

    def check(self, n=0):
        if self.transitions + n > MAX_TRANSITIONS:
            raise BudgetStop("transition cap")
        if time.monotonic() - self.started > MAX_SECONDS:
            raise BudgetStop("wall-clock cap")

    def charge(self, n=1):
        self.check(n)
        self.transitions += n


def sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def encode(value):
    return OLD.encode(value)


def aggregate(rows):
    total = (F(0),) * 5
    for values in rows:
        total = P.add(total, values)
    return total


def select_results(all_rows):
    profiles = T.profiles()
    roots = tuple(sorted(all_rows))

    def static_key(profile):
        values = aggregate(all_rows[root][profile] for root in roots)
        root_totals = tuple(OLD.business_key(all_rows[root][profile])[0] for root in roots)
        return (OLD.business_key(values)[0], min(root_totals), OLD.normalized_floor(values),
                values[3], values[0], values[1], values[2], -values[4],
                tuple(-x for row in profile for x in row))

    static_profile = max(profiles, key=static_key)
    static_values = aggregate(all_rows[root][static_profile] for root in roots)
    oracle_profiles = {
        root: max(profiles,
                  key=lambda profile: (OLD.business_key(all_rows[root][profile]),
                                       tuple(-x for row in profile for x in row)))
        for root in roots
    }
    oracle_values = aggregate(all_rows[root][oracle_profiles[root]] for root in roots)
    primary_gap = OLD.business_key(oracle_values)[0] - OLD.business_key(static_values)[0]
    all_equivalent = all(len(set(all_rows[root].values())) == 1 for root in roots)
    selected_count = len(set(oracle_profiles.values()))
    if all_equivalent:
        decision = "STOP_PROFILE_OUTCOME_EQUIVALENT"
    elif primary_gap == 0:
        decision = "STOP_NO_ROOTWISE_PRIMARY_ADAPTATION_GAP"
    elif primary_gap > 0 and selected_count >= 2:
        decision = "PASS_E1A_STRUCTURAL_GAP_ONLY"
    else:
        raise AssertionError("scientific decision predicates are not exhaustive")
    return {
        "decision": decision,
        "static_profile": static_profile,
        "static_values": static_values,
        "oracle_profiles": oracle_profiles,
        "oracle_values": oracle_values,
        "primary_gap": primary_gap,
        "all_equivalent": all_equivalent,
        "distinct_oracle_profiles": selected_count,
    }


def validate_bindings():
    paths = {
        "closed_e1a_freeze_sha256": OLD.FREEZE,
        "closed_e1a_script_sha256": Path(OLD.__file__),
        "cache_preflight_freeze_sha256": P.FREEZE,
        "cache_preflight_script_sha256": Path(P.__file__),
        "cache_preflight_results_sha256": PREFLIGHT_RESULTS,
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
        raise SystemExit(f"exclusive formal output already exists: {OUT}")
    OUT.mkdir(parents=True)
    started = time.monotonic()
    budget = Budget(started)
    result = {"scope": SPEC["scientific_contract"], "roots": {},
              "activation_oracle_is_noncausal": True}
    decision = "running"
    error = None
    try:
        bindings = validate_bindings()
        tables = {}
        for signature in ("EV_FRESH", "EV_RETRY"):
            for critical_group in (0, 1):
                budget.check()
                root_name = f"{signature}/g{critical_group}"
                root_started = time.monotonic()
                before = budget.transitions
                table, diagnostics = P.evaluate_all_profiles(
                    S.build_root(signature, critical_group), critical_group, budget)
                digest = P.table_digest(table)
                if digest != SPEC["preflight_table_sha256"][root_name]:
                    raise AssertionError(f"preflight table digest mismatch: {root_name}")
                tables[root_name] = table
                result["roots"][root_name] = {
                    **diagnostics,
                    "distinct_exact_business_vectors": len(set(table.values())),
                    "exact_table_sha256": digest,
                    "transitions": budget.transitions - before,
                    "seconds": time.monotonic() - root_started,
                }
                write_json(OUT / "progress.json", {
                    "phase": "formal_exact_tables", "completed_roots": len(tables),
                    "transitions": budget.transitions,
                    "elapsed_seconds": time.monotonic() - started})

        representatives = P.representative_profiles()
        old_budget = OLD.Budget(time.monotonic())
        reference_root = S.build_root("EV_FRESH", 0)
        matched = 0
        for profile in representatives:
            budget.check()
            expected = OLD.evaluate_profile(reference_root, profile, 0, old_budget)
            if expected != tables["EV_FRESH/g0"][profile]:
                raise AssertionError(f"old/new exact mismatch at representative {matched}")
            matched += 1
        if matched != SPEC["representative_old_new_checks"]:
            raise AssertionError("representative exact-check count")

        selected = select_results(tables)
        decision = selected["decision"]
        for root, profile in selected["oracle_profiles"].items():
            result["roots"][root].update({
                "oracle_profile": encode(profile),
                "oracle_values": encode(tables[root][profile]),
            })
        result.update({
            "optimized_static": {
                "profile": encode(selected["static_profile"]),
                "aggregate_values": encode(selected["static_values"]),
                "per_root_values": {
                    root: encode(tables[root][selected["static_profile"]])
                    for root in sorted(tables)},
            },
            "activation_oracle": {
                "profiles": {root: encode(profile)
                             for root, profile in selected["oracle_profiles"].items()},
                "aggregate_values": encode(selected["oracle_values"]),
                "primary_gap_over_static": encode(selected["primary_gap"]),
                "distinct_selected_profiles": selected["distinct_oracle_profiles"],
            },
            "all_profiles_outcome_equivalent": selected["all_equivalent"],
            "representative_old_new_exact_matches": matched,
            "old_evaluator_check_transitions": old_budget.transitions,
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
        "transitions": budget.transitions,
        "complete_roots": len(result["roots"])})
    write_json(OUT / "manifest.json", {
        "protocol": str(PROTOCOL.relative_to(ROOT)), "protocol_sha256": sha(PROTOCOL),
        "freeze": str(FREEZE.relative_to(ROOT)), "freeze_sha256": sha(FREEZE),
        "script": str(SCRIPT.relative_to(ROOT)), "script_sha256": sha(SCRIPT),
        "python": platform.python_version(), "formal_runs": 1,
        "limits": SPEC["limits"]})
    print(json.dumps({"decision": decision,
                      "elapsed_seconds": result["elapsed_seconds"],
                      "transitions": budget.transitions,
                      "complete_roots": len(result["roots"])}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
