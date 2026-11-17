"""Technical preflight for the common causal aggregate-budget reclaim branch."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable

from r20_6g_tsn.research import jf_r20_vq_su_aggregate_resource_action_v1 as A
from r20_6g_tsn.research import jf_r20_vq_su_message_kernel_v1 as K


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTRACT = ROOT / "configs" / "jf_r20_vq_su_causal_reclaim_v1.json"


def load_contract(path: Path = DEFAULT_CONTRACT) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def preflight_summary(contract: Dict[str, Any] | None = None) -> Dict[str, Any]:
    contract = load_contract() if contract is None else contract
    action = A.SuAggregateAction(1, 1, (31, 0, 0))
    event = K.MessageSpec("e", "emergency_stop", "event", 0, 30720, 20, 2)
    outcomes = K.ExplicitOutcomes(
        access_units={("e", 0): 0},
        detections={("e", 0): True},
        data_success={("e", 0, 0): True},
    )
    fixed = A.simulate_episode(
        (event,),
        (action,),
        outcomes,
        response_delay_ticks=2208,
        reclaim_mode="no_cross_category_reclaim",
    )
    reclaim = A.simulate_episode(
        (event,),
        (action,),
        outcomes,
        response_delay_ticks=2208,
        reclaim_mode="causal_work_conserving_reclaim",
    )
    controls = {
        "no_reclaim_respects_zero_event_budget": len(fixed.data_log) == 0,
        "reclaim_only_uses_causally_ready_event": (
            len(reclaim.data_log) == 1
            and reclaim.data_log[0]["message_id"] == "e"
            and reclaim.data_log[0]["window"] == 2
            and reclaim.data_log[0]["reclaimed"] is True
        ),
        "reclaim_does_not_change_physical_capacity": (
            len(reclaim.data_log) <= A.data_lane_capacity(action, 2208, K.load_contract())
        ),
        "reclaim_branch_can_close_otherwise_idle_service": (
            fixed.timely_by_class() == {"emergency_stop": (0, 1)}
            and reclaim.timely_by_class() == {"emergency_stop": (1, 1)}
        ),
        "no_business_execution": all(
            value == 0 for value in contract["execution_bounds"].values()
        ),
    }
    assert all(controls.values())
    return {
        "status": "PASS_SU_COMMON_CAUSAL_RECLAIM_PREFLIGHT__ALLOW_TARGET_BLIND_OPTIMIZER_COST_PREFLIGHT",
        "controls": controls,
        "witness": {
            "aggregate_budgets": action.budgets,
            "response_delay_ticks": 2208,
            "no_reclaim_data_transmissions": len(fixed.data_log),
            "reclaim_data_transmissions": len(reclaim.data_log),
            "reclaim_first_window": reclaim.data_log[0]["window"],
        },
        "interpretation": {
            "established": "A common work-conserving branch reuses only a currently idle physical lane with currently eligible information and preserves the geometric lane cap.",
            "not_established": "The witness is a semantics test, not evidence that reclaim or adaptation improves the registered business objective.",
            "next_step": "Benchmark target-blind S0 and one-coordinate S1 primitives to freeze static-optimizer budgets before business evaluation.",
        },
        **contract["execution_bounds"],
    }


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(list(argv) if argv is not None else None)
    rendered = json.dumps(
        preflight_summary(load_contract(args.contract)), ensure_ascii=False, indent=2
    ) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
