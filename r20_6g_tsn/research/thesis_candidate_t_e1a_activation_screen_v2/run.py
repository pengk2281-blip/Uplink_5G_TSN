"""Formal candidate T E1-A with the reachable four-window event horizon."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import json
import platform
import time

from r20_6g_tsn.research.thesis_candidate_s_e1a_v1 import run as S
from r20_6g_tsn.research.thesis_candidate_t_e1a_activation_screen_v1_1 import run as OLD
from r20_6g_tsn.research.thesis_candidate_t_e1a_horizon_repair_preflight_v1 import run as H
from r20_6g_tsn.research.thesis_candidate_t_resource_profiles_v1 import config as T


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "r20_6g_tsn" / "artifacts" / "thesis_candidate_t_e1a_activation_screen_v2"
PROTOCOL = ROOT / "r20_6g_tsn" / "docs" / "THESIS_CANDIDATE_T_E1A_ACTIVATION_SCREEN_V2_PROTOCOL_20261020.md"
FREEZE = ROOT / "r20_6g_tsn" / "configs" / "thesis_candidate_t_e1a_activation_screen_v2.json"
PREFLIGHT_RESULTS = ROOT / "r20_6g_tsn" / "artifacts" / "thesis_candidate_t_e1a_horizon_repair_preflight_v1" / "results.json"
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


def validate_bindings():
    paths = {
        "repair_preflight_freeze_sha256": H.FREEZE,
        "repair_preflight_script_sha256": Path(H.__file__),
        "repair_preflight_results_sha256": PREFLIGHT_RESULTS,
        "closed_v1_1_freeze_sha256": OLD.FREEZE,
        "closed_v1_1_script_sha256": Path(OLD.__file__),
        "resource_profile_config_sha256": T.CONFIG_PATH,
    }
    actual = {key: sha(path) for key, path in paths.items()}
    if actual != SPEC["bindings"]:
        raise AssertionError({"expected": SPEC["bindings"], "actual": actual})
    preflight = json.loads(PREFLIGHT_RESULTS.read_text(encoding="utf-8"))
    if (preflight.get("decision") != "PASS_HORIZON_REPAIR_PREFLIGHT"
            or preflight.get("event_endpoint_observable_roots") != 4):
        raise AssertionError("horizon repair preflight did not pass")
    return actual


def main():
    if OUT.exists():
        raise SystemExit(f"exclusive formal v2 output already exists: {OUT}")
    OUT.mkdir(parents=True)
    started = time.monotonic()
    budget = Budget(started)
    result = {"scope": SPEC["scientific_question"], "roots": {},
              "activation_oracle_is_noncausal": True,
              "profile_windows": [28, 29], "common_continuation_windows": [30, 31]}
    decision = "running"
    error = None
    try:
        bindings = validate_bindings()
        tables = {}
        witness = tuple(tuple(row) for row in H.SPEC["setup_witness"]["profile"])
        for signature in ("EV_FRESH", "EV_RETRY"):
            for critical_group in (0, 1):
                root_name = f"{signature}/g{critical_group}"
                root_started = time.monotonic()
                before = budget.transitions
                table, diagnostics = H.evaluate_all_profiles(
                    S.build_root(signature, critical_group), critical_group, budget)
                digest = H.P.table_digest(table)
                if digest != SPEC["preflight_table_sha256"][root_name]:
                    raise AssertionError(f"repair preflight table digest mismatch: {root_name}")
                if table[witness][3] <= 0:
                    raise AssertionError(f"event endpoint not observable: {root_name}")
                tables[root_name] = table
                result["roots"][root_name] = {
                    **diagnostics,
                    "distinct_exact_business_vectors": len(set(table.values())),
                    "exact_table_sha256": digest,
                    "transitions": budget.transitions - before,
                    "seconds": time.monotonic() - root_started,
                }
                write_json(OUT / "progress.json", {
                    "phase": "formal_repaired_tables", "completed_roots": len(tables),
                    "transitions": budget.transitions,
                    "elapsed_seconds": time.monotonic() - started})

        selected = OLD.select_results(tables)
        decision = selected["decision"]
        for root, profile in selected["oracle_profiles"].items():
            result["roots"][root].update({
                "oracle_profile": OLD.encode(profile),
                "oracle_values": OLD.encode(tables[root][profile]),
            })
        result.update({
            "optimized_static": {
                "profile": OLD.encode(selected["static_profile"]),
                "aggregate_values": OLD.encode(selected["static_values"]),
                "per_root_values": {
                    root: OLD.encode(tables[root][selected["static_profile"]])
                    for root in sorted(tables)},
            },
            "activation_oracle": {
                "profiles": {root: OLD.encode(profile)
                             for root, profile in selected["oracle_profiles"].items()},
                "aggregate_values": OLD.encode(selected["oracle_values"]),
                "primary_gap_over_static": OLD.encode(selected["primary_gap"]),
                "distinct_selected_profiles": selected["distinct_oracle_profiles"],
            },
            "all_profiles_outcome_equivalent": selected["all_equivalent"],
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
