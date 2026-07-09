"""Paper targets and explicit assumption profiles."""

from __future__ import annotations

from typing import Any, Dict, Set, Tuple


PAPER_TARGETS: Dict[Tuple[str, str], Dict[str, float | str]] = {
    ("poisson", "heavy"): {"metric": "overall", "target": 40.13},
    ("beta", "heavy"): {"metric": "peak", "target": 100.0},
    ("poisson", "light"): {"metric": "overall", "target": 8.68},
    ("beta", "light"): {"metric": "peak", "target": 13.71},
}

# ── Fig.9(b) reproduction note (2026-07-05) ──────────────────────────
# The paper (L2178-2181) states: "improve the number of successfully
# transmitted flows with Beta distribution and Poisson distribution
# by 82.22% and 70.29%, respectively".
#
# Systematic verification (verify_fig9b_label_swap.py, 72 data points:
# 2 distributions × 12 injection counts × 3 improvement formulas)
# found that with the current ES70/CL30 flow mix:
#   - Poisson@45k yields suc_r=81.49%, fwd_r=82.56%, qocc_r=82.58%
#     (all three formulas converge to ~82%, matching the paper's
#     "Beta 82.22%" claim with errors of 0.34-0.73pp)
#   - Beta@30k yields fwd_r=70.06%, qocc_r=70.20%
#     (matching the paper's "Poisson 70.29%" claim within 0.09-0.23pp)
#
# The swap hypothesis (Poisson→82.22%, Beta→70.29%) produces 13 matches
# within ±5pp vs 11 for the paper's literal claim, and with much higher
# precision (best error 0.03pp vs 0.24pp).
#
# Confirmed under queue_occupied utilization mode (full pipeline run,
# 1000sf, 10 runs, 2026-07-06):
#   - Poisson@45k suc_r=82.45%  (swap match, err=0.23pp)
#   - Beta@30k  suc_r=70.90%    (swap match, err=0.61pp)
# Both utilization modes (forwarding_only and queue_occupied) produce
# the same swap pattern, strengthening the evidence.
#
# This is recorded as a reproduction finding.  Target values above are
# NOT modified because the paper text is explicit and we cannot
# determine whether the discrepancy arises from a label swap in the
# paper's prose, a different traffic-model parameterisation, or another
# unpublished configuration detail.

PAPER_SCG_TARGETS: Dict[Tuple[str, str], Dict[str, float | str | bool]] = {
    ("poisson", "heavy"): {
        "metric": "overall_scg",
        "target": 88.06,
        "approximate": False,
    },
    ("poisson", "light"): {
        "metric": "overall_scg",
        "target": 12.97,
        "approximate": False,
    },
    ("beta", "light"): {
        "metric": "peak_scg",
        "target": 18.29,
        "approximate": False,
    },
    ("beta", "heavy"): {
        "metric": "peak_scg",
        "target": 600.0,
        "approximate": True,
        "evidence": "Paper text says more than about six times versus SCG-GF-NOMA.",
    },
}

FIG67_ASSUMPTION_PROFILES = (
    "paper_public",
    "beta_peak_candidate",
    "ceiling_candidate",
    "optimized_ceiling",
)
DEFAULT_FIG67_ASSUMPTION_PROFILE = "paper_public"
FIG67_CORE_MODEL_INTERPRETATIONS = {
    "gb_failure_filter": "all",
    "noise_power_dbm": -132.0,
    "interpretation_choices": [
        "gb_failure_scope_interpretation",
        "noise_power_interpretation",
    ],
    "core_model_evidence": {
        "gb_failure_scope_interpretation": (
            "Algorithm 1 and the subframe description say GB may retransmit "
            "flows that are not successfully transmitted; Fig.8 discussion "
            "emphasizes collisions as the dominant source, so this is recorded "
            "as an explicit interpretation choice."
        ),
        "noise_power_interpretation": (
            "Eq.(9) writes B_RB*N0 and calls N0 a PSD, while Table III reports "
            "-132 dBm. The simulator uses -132 dBm directly as the effective "
            "RB noise power for reproducibility."
        ),
    },
}


def _with_core_model_interpretations(metadata: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(metadata)
    merged.update(FIG67_CORE_MODEL_INTERPRETATIONS)
    return merged


def fig67_profile_metadata(profile: str) -> Dict[str, Any]:
    """Return explicit metadata for Fig. 6/7 assumption profiles."""
    if profile == "paper_public":
        return _with_core_model_interpretations({
            "profile": "paper_public",
            "paper_public_default": True,
            "path_loss_exponent": 4.0,
            "gb_polling_ctus_per_reserved_slot": 2.0,
            "flow_type_probabilities": (0.3, 0.6, 0.1),
            "peak_window_interpretation": (
                "paper_peak mode: actual flow peak centered on max flow-count subframe"
            ),
            "unpublished_assumptions": ["eta"],
            "evidence": (
                "The paper gives FSPL in Eq.(7) and uses L_m^{-eta} in Eq.(8), "
                "but does not publish eta. The paper_public profile keeps a "
                "conservative fixed eta=4.0 and records eta as unpublished; "
                "eta scans remain diagnostic evidence, not the default profile."
            ),
        })
    if profile in ("beta_peak_candidate", "ceiling_candidate"):
        return _with_core_model_interpretations({
            "profile": profile,
            "paper_public_default": False,
            "path_loss_exponent": 2.0,
            "gb_polling_ctus_per_reserved_slot": 3,
            "flow_type_probabilities": (0.3, 0.6, 0.1),
            "peak_window_interpretation": "actual flow-peak sensitivity candidate",
            "unpublished_assumptions": [
                "eta",
                "effective GB polling CTUs after control overhead",
                "exact Beta peak extraction rule",
            ],
            "scope": "Fig. 6/Beta diagnostic only; not valid for Fig. 7 Poisson alignment",
            "evidence": (
                "Validated by scan_beta_peak_window.py as a plausible sensitivity "
                "candidate for the Beta-heavy peak gap; not a paper-public default."
            ),
        })
    if profile == "optimized_ceiling":
        return _with_core_model_interpretations({
            "profile": "optimized_ceiling",
            "paper_public_default": False,
            "path_loss_exponent": 4.0,
            "gb_polling_ctus_per_reserved_slot": 1.25,
            "flow_type_probabilities": (0.3, 0.6, 0.1),
            "num_devices_override": None,
            "unpublished_assumptions": [
                "fractional polling (1.25 CTUs per reserved slot)",
            ],
            "evidence": (
                "Ceiling exploration scan (2026-06-25): 144 combos, 100sf, 2 runs, seed=42. "
                "Best: poll=1.25, mix=(0.3,0.6,0.1), devs=10000. "
                "2/4 hit: BeL=-1.04pp, PoL=+0.28pp. "
                "Heavy scenarios structurally unreachable (BeH=-83pp, PoH=-31pp). "
                "Phase 2 mechanism fixes (collision SIC, full-slot flow) caused regressions."
            ),
        })
    raise ValueError(f"Unknown Fig. 6/7 assumption profile: {profile}")


def validate_fig67_profile_for_figures(profile: str, selected_figures: Set[int]) -> None:
    """Prevent scenario-specific Fig. 6 diagnostics from becoming global fits."""
    fig67_profile_metadata(profile)
    if profile in ("beta_peak_candidate", "ceiling_candidate") and 7 in selected_figures:
        raise ValueError(
            f"{profile} is validated only as a Fig. 6/Beta diagnostic. "
            "It over-shoots Fig. 7 Poisson targets and must not be used as a "
            "global Fig. 6/7 reproduction profile."
        )
