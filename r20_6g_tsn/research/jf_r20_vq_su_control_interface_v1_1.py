"""Policy-facing SU control interface with exogenous response timing."""

from __future__ import annotations

import argparse
import json
import math
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Mapping, Sequence, Tuple

from r20_6g_tsn.research import jf_r20_vq_su_causal_runtime_v1 as RUNTIME
from r20_6g_tsn.research import jf_r20_vq_su_message_kernel_v1 as K


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTRACT = ROOT / "configs" / "jf_r20_vq_su_control_interface_v1_1.json"


@dataclass(frozen=True)
class SuControlAction:
    n_rb: int
    g: int
    quotas: Tuple[Tuple[int, int, int], ...]


def load_contract(path: Path = DEFAULT_CONTRACT) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def bind_response_delay(
    action: SuControlAction,
    response_delay_ticks: int,
    service_contract: Dict[str, Any],
) -> K.SuSlowAction:
    bound = K.SuSlowAction(
        action.n_rb,
        action.g,
        response_delay_ticks,
        action.quotas,
    )
    K.validate_action(bound, service_contract)
    return bound


def strip_exogenous(bound: K.SuSlowAction) -> SuControlAction:
    return SuControlAction(bound.n_rb, bound.g, bound.quotas)


def _public_control_observation(
    observation: Mapping[str, Any], response_delay_ticks: int
) -> Dict[str, Any]:
    public = deepcopy(dict(observation))
    committed = dict(public["current_committed_action"])
    committed.pop("response_delay_ticks")
    public["current_committed_action"] = committed
    previous = public["previous_applied_action"]
    if previous is not None:
        previous = dict(previous)
        previous.pop("response_delay_ticks")
        public["previous_applied_action"] = previous
    public["fixed_response_delay_ticks"] = response_delay_ticks
    public["response_delay_is_policy_action"] = False
    return public


def run_causal_episode(
    specs: Sequence[K.MessageSpec],
    period_count: int,
    outcomes: K.ExplicitOutcomes,
    initial_action: SuControlAction,
    policy: Callable[[Mapping[str, Any]], SuControlAction],
    *,
    response_delay_ticks: int,
    phase_tick: int = 0,
    service_contract: Dict[str, Any] | None = None,
) -> Tuple[
    K.SimulationResult,
    Tuple[Dict[str, Any], ...],
    Tuple[SuControlAction, ...],
    Tuple[SuControlAction, ...],
]:
    service_contract = K.load_contract() if service_contract is None else service_contract
    initial_bound = bind_response_delay(
        initial_action, response_delay_ticks, service_contract
    )
    public_observations = []

    def bound_policy(observation: Mapping[str, Any]) -> K.SuSlowAction:
        public = _public_control_observation(observation, response_delay_ticks)
        public_observations.append(public)
        selected = policy(public)
        if not isinstance(selected, SuControlAction):
            raise TypeError("policy must return SuControlAction")
        return bind_response_delay(selected, response_delay_ticks, service_contract)

    result, _, applied, decided = RUNTIME.run_causal_episode(
        specs,
        period_count,
        outcomes,
        initial_bound,
        bound_policy,
        phase_tick=phase_tick,
        service_contract=service_contract,
    )
    if any(action.response_delay_ticks != response_delay_ticks for action in (*applied, *decided)):
        raise AssertionError("policy altered the fixed response-delay coordinate")
    return (
        result,
        tuple(public_observations),
        tuple(strip_exogenous(action) for action in applied),
        tuple(strip_exogenous(action) for action in decided),
    )


def quota_calendar_count(caps: Sequence[int]) -> int:
    """Raw P/E/R quota calendars; no endpoint or objective is inspected."""

    return math.prod(math.comb(cap + 3, 3) for cap in caps)


def raw_control_action_count(service_contract: Dict[str, Any]) -> int:
    resource = service_contract["resource_ledger"]
    total = 0
    for n_rb in resource["cb_n_rb_options"]:
        for g in range(1, resource["controlled_rbs"] // n_rb + 1):
            probe = K.SuSlowAction(
                n_rb,
                g,
                service_contract["response_delay_coordinate"]["minimum_ticks"],
                tuple((0, 0, 0) for _ in range(8)),
            )
            total += quota_calendar_count(K.lane_caps(probe, service_contract))
    return total


def _quotas(*, periodic_s: int = 0, event_s: int = 0, event_u: int = 0) -> Tuple[Tuple[int, int, int], ...]:
    return ((periodic_s, event_s, 0), *((0, event_u, 0) for _ in range(7)))


def preflight_summary(interface_contract: Dict[str, Any] | None = None) -> Dict[str, Any]:
    interface_contract = load_contract() if interface_contract is None else interface_contract
    service = K.load_contract()
    conservative = deepcopy(service)
    conservative["resource_ledger"]["implemented_s_residual_branch"] = (
        "conservative_cb_exclusive"
    )

    initial = SuControlAction(1, 1, _quotas(periodic_s=1))
    next_action = SuControlAction(1, 2, _quotas(event_s=1, event_u=1))
    specs = (
        K.MessageSpec("p", "A0", "periodic", 0, 30720, 20, 1),
        K.MessageSpec("e", "level_alarm", "event", 0, 153600, 20, 1),
    )
    outcomes = K.ExplicitOutcomes(
        access_units={("e", 0): 0},
        detections={("e", 0): True},
        data_success={("p", 0, 0): True, ("e", 0, 0): True},
    )
    result, observations, applied, decided = run_causal_episode(
        specs,
        2,
        outcomes,
        initial,
        lambda observation: next_action,
        response_delay_ticks=2208,
        service_contract=service,
    )

    boundary_action = SuControlAction(
        1,
        1,
        ((0, 0, 0), *((0, 1, 0) for _ in range(7))),
    )
    emergency = K.MessageSpec("b", "emergency_stop", "event", 0, 30720, 20, 2)
    boundary_outcomes = K.ExplicitOutcomes(
        access_units={("b", 0): 0},
        detections={("b", 0): True},
        data_success={("b", 0, 0): True},
    )
    at_boundary = K.simulate_episode(
        (emergency,),
        (bind_response_delay(boundary_action, 2208, service),),
        boundary_outcomes,
        contract=service,
    )
    past_boundary = K.simulate_episode(
        (emergency,),
        (bind_response_delay(boundary_action, 2209, service),),
        K.ExplicitOutcomes({}, {}, {}),
        contract=service,
    )

    coexistence_count = raw_control_action_count(service)
    conservative_count = raw_control_action_count(conservative)
    response_classes = len(K.response_equivalence_classes(service))
    controls = {
        "policy_action_has_only_registered_control_fields": (
            tuple(SuControlAction.__dataclass_fields__) == ("n_rb", "g", "quotas")
        ),
        "runtime_binds_one_fixed_response_coordinate": all(
            observation["fixed_response_delay_ticks"] == 2208
            and observation["response_delay_is_policy_action"] is False
            and "response_delay_ticks" not in observation["current_committed_action"]
            for observation in observations
        ),
        "one_period_lead_and_complete_endpoint_survive_interface": (
            applied == (initial, next_action)
            and decided == (next_action, next_action)
            and result.timely_by_class() == {"A0": (1, 1), "level_alarm": (1, 1)}
        ),
        "same_control_action_has_exogenous_timing_sensitivity": (
            at_boundary.messages["b"].delivery_tick == 30720
            and past_boundary.messages["b"].delivery_tick is None
        ),
        "response_cells_do_not_multiply_policy_action_count": response_classes == 40,
        "raw_action_space_requires_a_fair_proposal_protocol": (
            coexistence_count > 10**12 and conservative_count > 10**12
        ),
        "no_business_execution": all(
            value == 0 for value in interface_contract["execution_bounds"].values()
        ),
    }
    assert all(controls.values())
    return {
        "status": "PASS_SU_CONTROL_EXOGENOUS_SEPARATION__REQUIRE_TARGET_BLIND_PROPOSAL_PROTOCOL",
        "controls": controls,
        "raw_control_action_count": {
            "frequency_disjoint_coexistence": coexistence_count,
            "conservative_cb_exclusive": conservative_count,
        },
        "response_equivalence_classes_are_exogenous": response_classes,
        "incorrect_action_cell_product_avoided": {
            "frequency_disjoint_coexistence": coexistence_count * response_classes,
            "conservative_cb_exclusive": conservative_count * response_classes,
        },
        "interpretation": {
            "established": "A policy cannot select response timing or the physical 28/31 branch; the same resource action may have different outcomes across fixed response cells.",
            "not_established": "The raw quota space is too large for exhaustive static calendars, and no target-blind proposal family or optimizer fairness result has yet been frozen.",
            "next_step": "Define a shared target-blind action proposal generator with coverage and challenger checks before evaluating any business objective.",
        },
        **interface_contract["execution_bounds"],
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
