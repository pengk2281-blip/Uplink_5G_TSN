"""Analytic expected-value upper bound for the frozen Stage 1C witness."""
from __future__ import annotations

from fractions import Fraction as F
from math import comb, ceil
from pathlib import Path
import json


ROOT = Path(__file__).resolve().parents[3]
ART = ROOT / "r20_6g_tsn" / "artifacts" / "thesis_candidate_v_e1a_stage1c_endpoint_class_witness_v1"
RESULTS = ART / "results.json"
OUTPUT = ART / "expected_upper_bound.json"
P_RADIO = F(9, 10)
PERIODIC_LOSS = P_RADIO


def completion_probability(size, ready_index):
    k = ceil(size / 31)
    windows = 32 - ready_index
    if windows < k:
        return F(0)
    second_attempts = min(k, windows - k)
    # Each mandatory TB succeeds on attempt 1 or, after exactly one failure,
    # on attempt 2.  Per-UE transmissions are serial and the two UEs parallel.
    return P_RADIO ** k * sum(F(comb(k, j), 1) * (F(1, 10) ** j)
                              for j in range(second_attempts + 1))


def encode(value):
    if isinstance(value, F):
        return [value.numerator, value.denominator]
    if isinstance(value, dict):
        return {str(key): encode(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode(item) for item in value]
    return value


def main():
    if OUTPUT.exists():
        raise RuntimeError(f"analysis output already exists: {OUTPUT}")
    result = json.loads(RESULTS.read_text(encoding="utf-8"))
    if result["decision"] != "PASS_ENDPOINT_STRUCTURAL_REGION__THEORY_ONLY_PHYSICAL_SCALE_UNCLOSED":
        raise AssertionError("unexpected parent decision")
    rows = []
    for size in (100, 150, 200):
        for ready in range(22, 32):
            probability = completion_probability(size, ready)
            # For n=2,q=2, the two UEs choose distinct resources with probability
            # 1/2.  Conditional on that, two singleton detections give expected
            # admitted completions 2*p_det*P.  Hence the unconditional coefficient
            # of p_det is P, not 2P.
            positive_at_perfect_detection = probability > PERIODIC_LOSS
            min_detection = PERIODIC_LOSS / probability if probability else None
            min_high_root_weight = min_detection  # at p_det=1
            rows.append({
                "event_size_bytes": size,
                "ready_index": ready,
                "required_successful_tbs_per_ue": ceil(size / 31),
                "useful_windows_per_ue": 32 - ready,
                "per_ue_completion_probability": probability,
                "high_root_gain": "p_det*P_complete - 0.9",
                "positive_at_p_det_1": positive_at_perfect_detection,
                "minimum_p_det_for_positive_high_root_gain": min_detection,
                "minimum_high_root_weight_at_p_det_1": min_high_root_weight,
            })
    mixture = []
    for ready in range(22, 32):
        mean_probability = sum((completion_probability(size, ready)
                                for size in (100, 150, 200)), F(0)) / 3
        mixture.append({
            "ready_index": ready,
            "equal_size_mixture_completion_probability": mean_probability,
            "positive_at_p_det_1": mean_probability > PERIODIC_LOSS,
            "minimum_p_det_for_positive_high_root_gain": (
                PERIODIC_LOSS / mean_probability if mean_probability else None),
            "minimum_high_root_weight_at_p_det_1": (
                PERIODIC_LOSS / mean_probability if mean_probability else None),
        })
    positive = [row for row in rows if row["positive_at_p_det_1"]]
    mixture_positive = [row for row in mixture if row["positive_at_p_det_1"]]
    minimum_weight = min(row["minimum_high_root_weight_at_p_det_1"] for row in positive)
    mixture_minimum_weight = min(row["minimum_high_root_weight_at_p_det_1"]
                                 for row in mixture_positive)
    output = {
        "decision": "THEORY_ONLY_EXTREME_HIGH_ROOT_WEIGHT__NO_E1A_EMPIRICAL_PASS",
        "parent_results": str(RESULTS.relative_to(ROOT)),
        "registered_radio_success_probability": P_RADIO,
        "registered_periodic_loss_for_capacity_2_to_1": PERIODIC_LOSS,
        "access_expectation": "E[completed events | n=2,q=2] = p_det * P_complete",
        "static_q2_condition": "p_high > 0.9 / (p_det * P_complete)",
        "positive_single_size_cells_at_p_det_1": len(positive),
        "minimum_high_root_weight_any_single_size_at_p_det_1": minimum_weight,
        "positive_equal_mixture_ready_indices_at_p_det_1": [row["ready_index"] for row in mixture_positive],
        "minimum_high_root_weight_equal_mixture_at_p_det_1": mixture_minimum_weight,
        "rows": rows,
        "equal_size_mixture": mixture,
        "not_claimed": [
            "measured CB detection probability",
            "measured simultaneous-event prevalence",
            "deployment-representative expected gain",
            "VQ or RL value",
        ],
    }
    OUTPUT.write_text(json.dumps(encode(output), ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(encode({
        "decision": output["decision"],
        "positive_single_size_cells_at_p_det_1": len(positive),
        "minimum_high_root_weight_any_single_size_at_p_det_1": minimum_weight,
        "positive_equal_mixture_ready_indices_at_p_det_1": output["positive_equal_mixture_ready_indices_at_p_det_1"],
        "minimum_high_root_weight_equal_mixture_at_p_det_1": mixture_minimum_weight,
    }), ensure_ascii=False))


if __name__ == "__main__":
    main()
