"""Target-blind interface and sample-stability preflight for matched CE arms."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

from r20_6g_tsn.research import jf_r20_shadow_aware_formal_stage1_v1 as FORMAL
from r20_6g_tsn.research import jf_r20_shadow_aware_locked_runner_preflight_v1 as LOCKED
from r20_6g_tsn.research import jf_r20_vq_stagea_service_contract_v1_2 as SOURCE
from r20_6g_tsn.research.jf_r20_shadow_vq_cost_matched_ce_v1 import (
    CLASSES,
    CostMatchedCeSelector,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "r20_6g_tsn/configs/jf_r20_shadow_vq_cost_matched_ce_v1.json"
DEFAULT_OUTPUT = ROOT / "r20_6g_tsn/artifacts/jf_r20_shadow_vq_cost_matched_ce_preflight_v1/results.json"


def _run(
    config: Mapping[str, Any],
    dependencies: tuple,
    beta_expected: tuple[float, ...],
    *,
    use_vq: bool,
    sample_count: int,
) -> tuple[dict[str, Any], CostMatchedCeSelector]:
    technical = config["technical"]
    formal = deepcopy(FORMAL.load(FORMAL.DEFAULT_FORMAL))
    formal["execution"]["arrival_periods"] = int(technical["short_periods"])
    formal["execution"]["drain_periods"] = 0
    selector = CostMatchedCeSelector(
        targets={name: float(value) for name, value in technical["dummy_targets"].items()},
        utility_v=float(technical["dummy_v"]),
        arrival_family="BETA10000",
        sample_count=int(sample_count),
        adapter=FORMAL.profile_adapter(),
        payload_bytes=int(dependencies[4]["fixed_model"]["payload_bytes"]),
        use_vq=bool(use_vq),
        beta_expected_arrivals=beta_expected,
    )
    # Sample-count stability must hold the complete stochastic world fixed.
    # The namespace seeds arrivals, channels and the shifted quadrature itself,
    # so it must not encode the arm or sample count under comparison.
    namespace = f'{technical["namespace_prefix"]}_SHORT_COMMON'
    if "TECH" not in namespace:
        raise PermissionError("a dedicated technical namespace is required")
    _, diagnostics = FORMAL.simulate_replay(
        namespace,
        0,
        FORMAL.method_spec("shadow_h2"),
        "BETA10000",
        formal,
        dependencies[0], dependencies[1], dependencies[2], dependencies[3],
        dependencies[4], dependencies[6], dependencies[7], dependencies[8],
        dependencies[9], dependencies[5],
        shadow_h2_selector=selector,
    )
    return diagnostics, selector


def _agreement(left: list[int], right: list[int]) -> float:
    if len(left) != len(right) or not left:
        raise AssertionError("sample-stability traces are incomplete")
    return sum(a == b for a, b in zip(left, right)) / len(left)


def execute(config_path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config["execution"]["business_authorized"]:
        raise PermissionError("technical preflight cannot carry business authorization")
    if config["execution"]["training_updates"] != 0:
        raise ValueError("training must remain closed")
    if set(config["technical"]["dummy_targets"]) != set(CLASSES):
        raise ValueError("technical targets do not cover the registered classes")
    fresh = config["fresh_data"]
    allocated = (
        set(fresh["development"]["tapes"])
        | set(fresh["beta_primary"]["tapes"])
        | set(fresh["poisson_control"]["tapes"])
        | set(fresh["unused_reserve"])
    )
    forbidden = set(fresh["forbidden_previous_tapes"])
    if allocated & forbidden:
        raise ValueError("prospective allocation reuses a forbidden predecessor tape")
    dependencies = LOCKED._dependencies()
    beta_profile = SOURCE.beta_subframe_probabilities(3, 4, 1000)
    beta_expected = tuple(10000.0 * value for value in beta_profile)
    nominal = int(config["method_contract"]["sample_count"])
    reference = int(config["method_contract"]["stability_reference_sample_count"])
    rows: dict[str, Any] = {}
    selectors: dict[str, CostMatchedCeSelector] = {}
    for use_vq in (False, True):
        for samples in (nominal, reference):
            key = f'{"vq" if use_vq else "no_vq"}_{samples}'
            diagnostics, selector = _run(
                config, dependencies, beta_expected,
                use_vq=use_vq, sample_count=samples,
            )
            if selector.calls != diagnostics["decision_count"] or selector.calls < 1:
                raise AssertionError("selector call count does not match formal decisions")
            if diagnostics["actual_cqf_state_reads"] != 0:
                raise AssertionError("matched comparator read actual CQF state")
            rows[key] = {
                "decisions": diagnostics["decision_count"],
                "selected_action_trace": diagnostics["selected_action_trace"],
                "zero_primary_margin_fraction": sum(
                    margin <= 1e-12 for margin in selector.weighted_margin_trace
                ) / selector.calls,
                "multiple_primary_optima_fraction": sum(
                    count > 1 for count in selector.primary_tie_count_trace
                ) / selector.calls,
                "minimum_positive_primary_margin": min(
                    (margin for margin in selector.weighted_margin_trace if margin > 1e-12),
                    default=None,
                ),
                "actual_cqf_state_reads": diagnostics["actual_cqf_state_reads"],
                "business_endpoint_accesses": 0,
            }
            selectors[key] = selector
    no_vq_agreement = _agreement(
        rows[f"no_vq_{nominal}"]["selected_action_trace"],
        rows[f"no_vq_{reference}"]["selected_action_trace"],
    )
    vq_agreement = _agreement(
        rows[f"vq_{nominal}"]["selected_action_trace"],
        rows[f"vq_{reference}"]["selected_action_trace"],
    )
    threshold = float(config["technical"]["sample_stability_minimum_action_agreement"])
    stability_passed = min(no_vq_agreement, vq_agreement) >= threshold
    if selectors[f"vq_{nominal}"].max_debt_seen <= 0.0:
        raise AssertionError("technical fixture did not exercise nonzero estimated debt")
    return {
        "schema": "jf-r20-shadow-vq-cost-matched-ce-preflight-v1",
        "decision": (
            "PASS_MATCHED_CE_INTERFACE_AND_SAMPLE_STABILITY__BUSINESS_STILL_LOCKED"
            if stability_passed else
            "FAIL_SAMPLE_STABILITY__BUSINESS_STILL_LOCKED"
        ),
        "nominal_sample_count": nominal,
        "reference_sample_count": reference,
        "minimum_action_agreement": threshold,
        "no_vq_action_agreement": no_vq_agreement,
        "vq_action_agreement": vq_agreement,
        "sample_stability_passed": stability_passed,
        "nonzero_estimated_debt": True,
        "same_action_bank_state_projection_and_public_draw_family": True,
        "difference_between_arms": "estimated service debt weights only",
        "online_true_unreported_arrivals": False,
        "actual_cqf_state_input": False,
        "business_endpoint_accesses": 0,
        "training_updates": 0,
        "rows": rows,
    }


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(list(argv) if argv is not None else None)
    result = execute(args.config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
