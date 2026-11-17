"""Conservative strict-myopic-off audit of the frozen Candidate X grid."""
from __future__ import annotations

from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
import json


ROOT = Path(__file__).resolve().parents[3]
ART = ROOT / "r20_6g_tsn" / "artifacts" / "thesis_candidate_x_e1a_two_epoch_information_value_v1"
RESULTS = ART / "results.json"
OUTPUT = ART / "strict_information_value.json"
SCRIPT = Path(__file__).resolve()


def fraction(value) -> F:
    return F(value["numerator"], value["denominator"])


def sha(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise RuntimeError(f"analysis output already exists: {OUTPUT}")
    result = json.loads(RESULTS.read_text(encoding="utf-8"))
    if result["decision"] != "PASS_INFORMATION_VALUE__STOP_TWO_EPOCH_RL_CLAIM":
        raise AssertionError("unexpected parent decision")
    flips = [row for row in result["rows"] if row["information_value_flip"]]
    strict = [row for row in flips
              if fraction(row["prior_mean"]) < fraction(row["r_K_over_G"])]
    strict_interior = [row for row in strict if row["interior"]]
    ties = [row for row in flips
            if fraction(row["prior_mean"]) == fraction(row["r_K_over_G"])]
    if not strict_interior:
        raise AssertionError("parent conclusion depended only on equality boundary")
    positive_beta_min = [fraction(row["beta_min_for_strict_flip"])
                         for row in strict
                         if fraction(row["beta_min_for_strict_flip"]) > 0]
    output = {
        "decision": "PASS_STRICT_INFORMATION_VALUE__STOP_EXACT_BAYES_INDEX_COVERS",
        "parent_results_sha256": sha(RESULTS),
        "analysis_script_sha256": sha(SCRIPT),
        "parent_flip_cells_including_ties": len(flips),
        "tie_boundary_flip_cells": len(ties),
        "strict_myopic_negative_flip_cells": len(strict),
        "strict_interior_flip_cells": len(strict_interior),
        "minimum_positive_beta_min": {
            "numerator": min(positive_beta_min).numerator,
            "denominator": min(positive_beta_min).denominator,
            "decimal": float(min(positive_beta_min)),
        },
        "strict_interior_witness": strict_interior[0],
        "interpretation": (
            "The information-value conclusion survives the conservative m<r check. "
            "The two-epoch action is nevertheless exactly covered by the registered closed-form Bayes index."
        ),
        "not_claimed": [
            "grid-cell prevalence",
            "industrial reliability dynamics",
            "VQ usefulness",
            "RL incremental value or necessity",
        ],
    }
    OUTPUT.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: output[key] for key in (
        "decision", "parent_flip_cells_including_ties", "tie_boundary_flip_cells",
        "strict_myopic_negative_flip_cells", "strict_interior_flip_cells",
        "minimum_positive_beta_min")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

