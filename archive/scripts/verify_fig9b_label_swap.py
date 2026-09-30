"""Definitive verification of Fig.9(b) Beta/Poisson label swap hypothesis.

Paper claim (docs/literature/original_paper.md line 2181):
  "Fig. 9(b) shows that the AoS-enhanced CQF scheduling can significantly
   improve the number of successfully transmitted flows with Beta distribution
   and Poisson distribution by 82.22% and 70.29%, respectively"

This script exhaustively tests:
  - Both distributions (Beta, Poisson)
  - All injection points (5k-60k)
  - All improvement ratio formulas (success count, forwarding_only, queue_occupied)
  - ES70/CL30 flow mix (current implementation)
  - 1000 subframes, 3 trials

Output: A clear YES/NO on whether labels are swapped.
"""

import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from reproduction.core.system_model_v3 import create_system
from reproduction.fig910 import (
    _build_tsn_arrivals, _simulate_tsn_scheduler,
    TSN_GROUPS, UTILIZATION_MODE_IDS,
)

NUM_SF = 1000
NUM_TRIALS = 3
INJ = list(range(5000, 65000, 5000))  # 5k to 60k

PAPER_BETA = 82.22
PAPER_POISSON = 70.29
TOLERANCE = 5.0  # percentage points


def main():
    np.random.seed(42)
    params, _, _, _ = create_system()
    flow_types = TSN_GROUPS["es_cl"]

    print("=" * 100)
    print("  FIG.9(b) LABEL SWAP VERIFICATION")
    print("=" * 100)
    print(f"  Paper claim: Beta=82.22%, Poisson=70.29%")
    print(f"  Scenario: es_cl (emergency stop + closed-loop control)")
    print(f"  Config: {NUM_SF}sf, {NUM_TRIALS}trials, ES70/CL30 mix")
    print(f"  Tolerance: ±{TOLERANCE}pp")
    print("=" * 100)

    # Collect all results
    all_data = {}

    for dist in ("beta", "poisson"):
        print(f"\n  Distribution: {dist.upper()}")
        print(f"  {'Inj':>6s} | {'suc_r':>7s} {'fwd_r':>7s} {'qocc_r':>7s}")
        print(f"  {'-'*45}")

        for count in INJ:
            trial_suc_aos, trial_suc_cqf = [], []
            trial_modes_aos = {m: [] for m in UTILIZATION_MODE_IDS}
            trial_modes_cqf = {m: [] for m in UTILIZATION_MODE_IDS}

            for _ in range(NUM_TRIALS):
                arrivals = _build_tsn_arrivals(
                    params, count, dist, flow_types, NUM_SF, "stratified_frame"
                )
                aos = _simulate_tsn_scheduler(
                    params, arrivals, "aos_cqf",
                    preserve_arrival_slot=True, aos_priority_order=False
                )
                cqf = _simulate_tsn_scheduler(
                    params, arrivals, "cqf",
                    preserve_arrival_slot=True
                )
                trial_suc_aos.append(aos["success"])
                trial_suc_cqf.append(cqf["success"])
                for m in UTILIZATION_MODE_IDS:
                    trial_modes_aos[m].append(aos["utilization_modes"][m])
                    trial_modes_cqf[m].append(cqf["utilization_modes"][m])

            aa = np.mean(trial_suc_aos)
            ac = np.mean(trial_suc_cqf)
            ma = {m: np.mean(trial_modes_aos[m]) for m in UTILIZATION_MODE_IDS}
            mc = {m: np.mean(trial_modes_cqf[m]) for m in UTILIZATION_MODE_IDS}

            sr = (aa - ac) / ac * 100 if ac > 0 else 0
            fr = (ma["forwarding_only"] - mc["forwarding_only"]) / mc["forwarding_only"] * 100 if mc["forwarding_only"] > 0 else 0
            qr = (ma["queue_occupied"] - mc["queue_occupied"]) / mc["queue_occupied"] * 100 if mc["queue_occupied"] > 0 else 0

            all_data[(dist, count)] = {"suc_r": sr, "fwd_r": fr, "qocc_r": qr}

            # Mark matches
            marks = []
            for fn, v in [("suc", sr), ("fwd", fr), ("qocc", qr)]:
                if abs(v - PAPER_BETA) <= TOLERANCE:
                    marks.append(f"{fn}≈B{PAPER_BETA}")
                if abs(v - PAPER_POISSON) <= TOLERANCE:
                    marks.append(f"{fn}≈P{PAPER_POISSON}")
            mark_str = " ".join(marks) if marks else ""

            print(f"  {count:>6d} | {sr:>6.1f}% {fr:>6.1f}% {qr:>6.1f}%  {mark_str}")

    # Systematic cross-reference
    print(f"\n\n{'='*100}")
    print(f"  SYSTEMATIC CROSS-REFERENCE")
    print(f"{'='*100}")

    # Find best matches for each paper target
    print(f"\n  Paper target 82.22% (labeled 'Beta'):")
    best_82 = []
    for dist in ("beta", "poisson"):
        for count in INJ:
            for fn in ("suc_r", "fwd_r", "qocc_r"):
                v = all_data[(dist, count)][fn]
                err = abs(v - PAPER_BETA)
                if err <= TOLERANCE:
                    best_82.append((dist, count, fn, v, err))
                    print(f"    MATCH: {dist}@{count} {fn}={v:.2f}% (err={err:.2f}pp)")

    if not best_82:
        print(f"    NO MATCH within ±{TOLERANCE}pp")

    print(f"\n  Paper target 70.29% (labeled 'Poisson'):")
    best_70 = []
    for dist in ("beta", "poisson"):
        for count in INJ:
            for fn in ("suc_r", "fwd_r", "qocc_r"):
                v = all_data[(dist, count)][fn]
                err = abs(v - PAPER_POISSON)
                if err <= TOLERANCE:
                    best_70.append((dist, count, fn, v, err))
                    print(f"    MATCH: {dist}@{count} {fn}={v:.2f}% (err={err:.2f}pp)")

    if not best_70:
        print(f"    NO MATCH within ±{TOLERANCE}pp")

    # Verdict
    print(f"\n\n{'='*100}")
    print(f"  VERDICT")
    print(f"{'='*100}")

    # Check: does Beta match 82.22%? (paper's claim)
    beta_matches_82 = [b for b in best_82 if b[0] == "beta"]
    poisson_matches_70 = [b for b in best_70 if b[0] == "poisson"]

    # Check: does Poisson match 82.22%? (swap hypothesis)
    poisson_matches_82 = [b for b in best_82 if b[0] == "poisson"]
    beta_matches_70 = [b for b in best_70 if b[0] == "beta"]

    print(f"\n  Paper's claim: Beta→82.22%, Poisson→70.29%")
    print(f"    Beta matches 82.22%?    {'YES' if beta_matches_82 else 'NO'} ({len(beta_matches_82)} hits)")
    print(f"    Poisson matches 70.29%? {'YES' if poisson_matches_70 else 'NO'} ({len(poisson_matches_70)} hits)")

    print(f"\n  Swap hypothesis: Poisson→82.22%, Beta→70.29%")
    print(f"    Poisson matches 82.22%? {'YES' if poisson_matches_82 else 'NO'} ({len(poisson_matches_82)} hits)")
    print(f"    Beta matches 70.29%?    {'YES' if beta_matches_70 else 'NO'} ({len(beta_matches_70)} hits)")

    # Score
    paper_score = len(beta_matches_82) + len(poisson_matches_70)
    swap_score = len(poisson_matches_82) + len(beta_matches_70)

    print(f"\n  Paper claim total matches: {paper_score}")
    print(f"  Swap hypothesis matches:   {swap_score}")

    if swap_score > paper_score:
        print(f"\n  *** LABEL SWAP CONFIRMED ***")
        print(f"  Swap hypothesis ({swap_score} matches) strongly outperforms paper claim ({paper_score} matches)")
        if poisson_matches_82:
            print(f"  Best 82.22% match: {poisson_matches_82[0][0]}@{poisson_matches_82[0][1]} "
                  f"{poisson_matches_82[0][2]}={poisson_matches_82[0][3]:.2f}%")
        if beta_matches_70:
            print(f"  Best 70.29% match: {beta_matches_70[0][0]}@{beta_matches_70[0][1]} "
                  f"{beta_matches_70[0][2]}={beta_matches_70[0][3]:.2f}%")
    elif paper_score > swap_score:
        print(f"\n  *** PAPER CLAIM SUPPORTED ***")
        print(f"  Paper claim ({paper_score} matches) outperforms swap hypothesis ({swap_score} matches)")
    else:
        print(f"\n  *** INCONCLUSIVE ***")
        print(f"  Both hypotheses have {paper_score} matches")


if __name__ == "__main__":
    main()
