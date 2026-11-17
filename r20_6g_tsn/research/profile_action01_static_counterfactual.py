"""Paired fixed-action 0/1 endpoint decomposition on the released probe tape."""

from __future__ import annotations

import json
import time
from collections import Counter

from r20_6g_tsn.research import jf_r20_channel_aware_profile_runtime_repaired_v2 as R
from r20_6g_tsn.research import jf_r20_constrained_e2e_action_value_bound_v1 as B


OUT = R.ROOT / "r20_6g_tsn/artifacts/profile_action01_calibration_diagnostic/static_counterfactual.json"
CLASSES = ("A0", "A1", "B0", "B1", "E2")


def main() -> None:
    if OUT.exists():
        raise RuntimeError("paired static counterfactual is single-execution")
    started = time.perf_counter()
    formal, protocol, amendment, srs_population, link, recurrent, separability = [
        R.load(path)
        for path in (
            R.DEFAULT_FORMAL,
            R.DEFAULT_PROTOCOL,
            R.DEFAULT_AMENDMENT,
            R.DEFAULT_SRS_POPULATION,
            R.DEFAULT_LINK,
            R.DEFAULT_RECURRENT,
            R.DEFAULT_SEPARABILITY,
        )
    ]
    metadata = R.profile_metadata(separability, protocol)
    curves = R.load_floor_curves(metadata)
    prior_sinr, prior_probabilities = R.fixed_population_prior(
        amendment, protocol, link, metadata, curves
    )
    rows = {}
    for action in (0, 1):
        result, diagnostics = R.simulate_replay(
            "PRED_REPAIR_V2_PROBE", 2951100, R.method_spec("fixed", action),
            "BETA10000", formal, protocol, amendment, srs_population, link,
            recurrent, metadata, curves, prior_sinr, prior_probabilities,
        )
        contributions = R.ENDPOINT.generation_epoch_contributions(result, 30720, 1000)
        summary = B.combined_summary([{"contributions": contributions}], CLASSES)
        by_class = {}
        for class_id in CLASSES:
            states = [state for state in result.messages.values() if state.spec.class_id == class_id]
            attempts = [
                row for row in result.data_log
                if result.messages[str(row["message_id"])].spec.class_id == class_id
            ]
            by_class[class_id] = {
                "generated": len(states),
                "data_attempts": len(attempts),
                "radio_successes": sum(bool(row["success"]) for row in attempts),
                "gateway_entries": sum(state.gateway_entry_tick is not None for state in states),
                "cqf_deliveries": sum(state.delivery_tick is not None for state in states),
                "timely_deliveries": sum(
                    state.delivery_tick is not None and state.delivery_tick <= state.spec.deadline_tick
                    for state in states
                ),
                "profile_histogram": dict(sorted(Counter(str(row["profile_id"]) for row in attempts).items())),
            }
        rows[str(action)] = {
            "profiles": list(R.action_vectors(protocol)[action]),
            "summary": summary,
            "by_class": by_class,
            "diagnostics_without_decision_log": {
                key: value for key, value in diagnostics.items() if key != "decision_log"
            },
        }
    preserved = R.load(R.ROOT / "r20_6g_tsn/artifacts/profile_prediction_repair_probe_v2/fixed.json")
    if rows["0"]["summary"] != preserved["summary"]:
        raise AssertionError("fixed action 0 does not reproduce the preserved probe")
    differences = {}
    for class_id in CLASSES:
        differences[class_id] = {
            key: rows["1"]["by_class"][class_id][key] - rows["0"]["by_class"][class_id][key]
            for key in ("radio_successes", "gateway_entries", "cqf_deliveries", "timely_deliveries")
        }
    output = {
        "schema": "profile-action01-static-counterfactual-v1",
        "scope": {
            "namespace": "PRED_REPAIR_V2_PROBE",
            "tape": 2951100,
            "actions": [0, 1],
            "replays": 2,
            "training_updates": 0,
            "new_seed_or_tape_selection": False,
            "interpretation": "paired whole-policy counterfactual, not a per-state dynamic-action effect",
        },
        "actions": rows,
        "action1_minus_action0_counts": differences,
        "elapsed_seconds": time.perf_counter() - started,
    }
    R.atomic_write(OUT, output)
    print(json.dumps({
        "output": str(OUT),
        "action0": rows["0"]["summary"],
        "action1": rows["1"]["summary"],
        "differences": differences,
        "elapsed_seconds": output["elapsed_seconds"],
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
