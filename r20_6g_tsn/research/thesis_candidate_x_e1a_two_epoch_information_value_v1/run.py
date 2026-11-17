"""Exact Candidate X two-epoch Bayes value-of-information phase diagram."""
from __future__ import annotations

from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
import json
import time


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "r20_6g_tsn" / "artifacts" / "thesis_candidate_x_e1a_two_epoch_information_value_v1"
PROTOCOL = ROOT / "r20_6g_tsn" / "docs" / "THESIS_CANDIDATE_X_E1A_TWO_EPOCH_INFORMATION_VALUE_PROTOCOL_20261021.md"
E1S = ROOT / "r20_6g_tsn" / "docs" / "THESIS_CANDIDATE_X_E1S_SELECTIVE_LABEL_CONTRACT_20261021.md"
CONFIG = ROOT / "r20_6g_tsn" / "configs" / "thesis_candidate_x_e1a_two_epoch_information_value_v1.json"
SCRIPT = Path(__file__).resolve()
SPEC = json.loads(CONFIG.read_text(encoding="utf-8"))


def frac(pair) -> F:
    return F(pair[0], pair[1])


def sha(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def encode(value):
    if isinstance(value, F):
        return {"numerator": value.numerator, "denominator": value.denominator,
                "decimal": float(value)}
    if isinstance(value, dict):
        return {str(key): encode(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode(item) for item in value]
    return value


def bayes_cell(theta_low: F, theta_high: F, prior_high: F, r: F, beta: F):
    if not 0 < theta_low < theta_high < 1:
        raise ValueError("reliability hypotheses")
    if not 0 < prior_high < 1 or not 0 < r < 1 or not 0 <= beta <= 1:
        raise ValueError("phase coordinate")
    m = prior_high * theta_high + (1 - prior_high) * theta_low
    m1 = (prior_high * theta_high ** 2
          + (1 - prior_high) * theta_low ** 2) / m
    m0 = (prior_high * theta_high * (1 - theta_high)
          + (1 - prior_high) * theta_low * (1 - theta_low)) / (1 - m)
    if m * m1 + (1 - m) * m0 != m:
        raise AssertionError("Bayes martingale")
    h = m * max(F(0), m1 - r) + (1 - m) * max(F(0), m0 - r)
    v_off = beta * max(F(0), m - r)
    v_on = m - r + beta * h
    immediate_off = m <= r
    flip = immediate_off and v_on > v_off
    beta_min = ((r - m) / h) if immediate_off and h > 0 else None
    return {
        "theta_low": theta_low,
        "theta_high": theta_high,
        "prior_high": prior_high,
        "r_K_over_G": r,
        "beta": beta,
        "prior_mean": m,
        "posterior_mean_after_correct": m1,
        "posterior_mean_after_incorrect": m0,
        "future_option_value_H": h,
        "V_off": v_off,
        "V_on": v_on,
        "myopic_action": "fallback" if immediate_off else "enable",
        "bayes_action": "enable" if v_on > v_off else "fallback",
        "information_value_flip": flip,
        "beta_min_for_strict_flip": beta_min,
    }


def main() -> int:
    started = time.monotonic()
    if OUT.exists():
        raise RuntimeError(f"artifact directory already exists: {OUT}")
    OUT.mkdir(parents=True)
    lows = tuple(map(frac, SPEC["theta_low"]))
    highs = tuple(map(frac, SPEC["theta_high"]))
    priors = tuple(map(frac, SPEC["prior_high"]))
    costs = tuple(map(frac, SPEC["cost_ratio_K_over_G"]))
    betas = tuple(map(frac, SPEC["future_weight_beta"]))
    interior_low, interior_high = map(frac, SPEC["interior_interval"])

    rows = []
    for low in lows:
        for high in highs:
            for prior in priors:
                for cost in costs:
                    for beta in betas:
                        row = bayes_cell(low, high, prior, cost, beta)
                        row["interior"] = all(
                            interior_low <= value <= interior_high
                            for value in (low, high, prior, cost, beta)
                        )
                        rows.append(row)
                        if time.monotonic() - started > SPEC["hard_budget_seconds"]:
                            raise TimeoutError("hard wall-clock budget")

    flips = [row for row in rows if row["information_value_flip"]]
    interior_flips = [row for row in flips if row["interior"]]
    decision = (
        "PASS_INFORMATION_VALUE__STOP_TWO_EPOCH_RL_CLAIM"
        if interior_flips else
        "THEORY_ONLY_EXTREME_INFORMATION_VALUE" if flips else
        "STOP_NO_TWO_EPOCH_INFORMATION_VALUE"
    )
    result = {
        "decision": decision,
        "scope": SPEC["scope"],
        "cells": len(rows),
        "myopic_fallback_cells": sum(row["myopic_action"] == "fallback" for row in rows),
        "information_value_flip_cells": len(flips),
        "interior_information_value_flip_cells": len(interior_flips),
        "minimum_beta_min_any_flip_family": min(
            row["beta_min_for_strict_flip"] for row in flips
            if row["beta_min_for_strict_flip"] is not None
        ) if flips else None,
        "interior_witness": interior_flips[0] if interior_flips else None,
        "closed_form_policy": (
            "enable iff m-r + beta*[m*max(0,m1-r)+(1-m)*max(0,m0-r)] "
            "> beta*max(0,m-r)"
        ),
        "rows": rows,
        "elapsed_seconds": time.monotonic() - started,
        "bindings": {
            "protocol_sha256": sha(PROTOCOL),
            "e1s_sha256": sha(E1S),
            "config_sha256": sha(CONFIG),
            "script_sha256": sha(SCRIPT),
        },
        "not_claimed": [
            "a distribution over grid cells",
            "industrial prediction reliability or persistence",
            "deployment monitoring cost or future weight",
            "VQ usefulness",
            "RL incremental value or necessity",
        ],
    }
    encoded = encode(result)
    (OUT / "results.json").write_text(json.dumps(encoded, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {
        key: encoded[key] for key in (
            "decision", "cells", "myopic_fallback_cells",
            "information_value_flip_cells", "interior_information_value_flip_cells",
            "minimum_beta_min_any_flip_family", "interior_witness", "elapsed_seconds"
        )
    }
    (OUT / "decision.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

