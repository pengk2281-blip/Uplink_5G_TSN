"""Target-blind tape, exact Pareto archive, and replay-ledger preflight."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, Iterable, Sequence, Tuple

from r20_6g_tsn.research import jf_r20_vq_su_bounded_static_protocol_v1 as B
from r20_6g_tsn.research import jf_r20_vq_su_factorized_static_evaluator_preflight_v1 as F


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTRACT = ROOT / "configs" / "jf_r20_vq_su_tape_archive_preflight_v1.json"


def load_contract(path: Path = DEFAULT_CONTRACT) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def tape_key(namespace: str, index: int) -> str:
    if not namespace or index < 0:
        raise ValueError("a nonempty namespace and nonnegative tape index are required")
    payload = f"{namespace}|{index}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def probability_grid(contract: Dict[str, Any]) -> Tuple[Tuple[Fraction, Fraction], ...]:
    axis = tuple(Fraction(value) for value in contract["probability_coordinates"]["axis_fractions"])
    if axis != tuple(sorted(set(axis))) or axis[0] != 0 or axis[-1] != 1:
        raise ValueError("probability coordinates must be unique, ordered, and span [0,1]")
    return tuple((p_det, p_data) for p_det in axis for p_data in axis)


@dataclass(frozen=True)
class ExactMetricVector:
    delivered: Tuple[int, int, int, int, int]
    arrived: Tuple[int, int, int, int, int]

    def __post_init__(self) -> None:
        if len(self.delivered) != 5 or len(self.arrived) != 5:
            raise ValueError("exact metric vector requires event,A0,A1,B0,B1 counts")
        if any(total <= 0 for total in self.arrived):
            raise ValueError("every component needs a positive arrival denominator")
        if any(done < 0 or done > total for done, total in zip(self.delivered, self.arrived)):
            raise ValueError("delivered counts must lie in [0, arrived]")

    def rates(self) -> Tuple[Fraction, ...]:
        return tuple(Fraction(done, total) for done, total in zip(self.delivered, self.arrived))


def dominates(left: ExactMetricVector, right: ExactMetricVector) -> bool:
    left_rates = left.rates()
    right_rates = right.rates()
    return all(x >= y for x, y in zip(left_rates, right_rates)) and any(
        x > y for x, y in zip(left_rates, right_rates)
    )


class ParetoArchive:
    def __init__(self) -> None:
        self._entries: Dict[str, ExactMetricVector] = {}

    def add(self, calendar_id: str, vector: ExactMetricVector) -> bool:
        if not calendar_id:
            raise ValueError("calendar id must be nonempty")
        if calendar_id in self._entries:
            if self._entries[calendar_id].rates() != vector.rates():
                raise ValueError("an immutable calendar id cannot acquire a different metric vector")
            return False
        equal = [label for label, old in self._entries.items() if old.rates() == vector.rates()]
        if equal:
            winner = min(equal + [calendar_id])
            if winner != calendar_id:
                return False
            for label in equal:
                del self._entries[label]
        if any(dominates(old, vector) for old in self._entries.values()):
            return False
        for label in tuple(self._entries):
            if dominates(vector, self._entries[label]):
                del self._entries[label]
        self._entries[calendar_id] = vector
        return True

    def entries(self) -> Tuple[Tuple[str, ExactMetricVector], ...]:
        return tuple(sorted(self._entries.items()))


class ReplayLedger:
    def __init__(self, caps: Dict[str, int], development_tapes: Sequence[str]) -> None:
        self.caps = dict(caps)
        self.development_tapes = tuple(development_tapes)
        self.spent = {stage: 0 for stage in self.caps if stage != "total"}
        self._charges = set()

    def charge_calendar(self, stage: str, calendar_id: str, tapes: Sequence[str]) -> None:
        tapes = tuple(tapes)
        if stage not in self.spent:
            raise ValueError(f"unknown budget stage: {stage}")
        if tapes != self.development_tapes:
            raise ValueError("calendar evaluation must use every frozen development tape in order")
        charges = {(stage, calendar_id, tape) for tape in tapes}
        if self._charges.intersection(charges):
            raise ValueError("duplicate candidate-tape replay charge")
        amount = len(tapes)
        if self.spent[stage] + amount > self.caps[stage]:
            raise OverflowError(f"{stage} replay cap exceeded")
        if sum(self.spent.values()) + amount > self.caps["total"]:
            raise OverflowError("total replay cap exceeded")
        self._charges.update(charges)
        self.spent[stage] += amount

    @property
    def total_spent(self) -> int:
        return sum(self.spent.values())


def _archive_fixture() -> Tuple[Tuple[str, ExactMetricVector], ...]:
    denominator = (100, 100, 100, 100, 100)
    return (
        ("balanced", ExactMetricVector((80, 80, 80, 80, 80), denominator)),
        ("event", ExactMetricVector((90, 70, 70, 70, 70), denominator)),
        ("periodic", ExactMetricVector((70, 90, 90, 90, 90), denominator)),
        ("dominated", ExactMetricVector((60, 60, 60, 60, 60), denominator)),
        ("balanced_duplicate_z", ExactMetricVector((8, 8, 8, 8, 8), (10, 10, 10, 10, 10))),
        ("a0_tradeoff", ExactMetricVector((79, 91, 79, 79, 79), denominator)),
        ("event_dominated", ExactMetricVector((89, 69, 69, 69, 69), denominator)),
        ("balanced_duplicate_a", ExactMetricVector((16, 16, 16, 16, 16), (20, 20, 20, 20, 20))),
    )


def _archive_labels(rows: Sequence[Tuple[str, ExactMetricVector]]) -> Tuple[str, ...]:
    archive = ParetoArchive()
    for label, vector in rows:
        archive.add(label, vector)
    return tuple(label for label, _ in archive.entries())


def preflight_summary(contract: Dict[str, Any] | None = None) -> Dict[str, Any]:
    contract = load_contract() if contract is None else contract
    development = contract["development_tapes"]
    evaluation = contract["evaluation_tapes"]
    dev_keys = tuple(tape_key(development["namespace"], i) for i in development["indices"])
    eval_range = range(
        evaluation["reserved_indices"]["first"],
        evaluation["reserved_indices"]["last"] + 1,
    )
    eval_keys = tuple(tape_key(evaluation["namespace"], i) for i in eval_range)
    grid = probability_grid(contract)

    rows = _archive_fixture()
    forward = _archive_labels(rows)
    reverse = _archive_labels(tuple(reversed(rows)))

    caps = contract["budget_accounting"]["caps"]
    ledger = ReplayLedger(caps, dev_keys)
    for index in range(caps["primary"] // len(dev_keys)):
        ledger.charge_calendar("primary", f"p{index:03d}", dev_keys)
    for index in range(caps["challenger_seed"] // len(dev_keys)):
        ledger.charge_calendar("challenger_seed", f"cs{index:03d}", dev_keys)
    for index in range(caps["challenger_local"] // len(dev_keys)):
        ledger.charge_calendar("challenger_local", f"cl{index:03d}", dev_keys)
    overflow_rejected = False
    try:
        ledger.charge_calendar("primary", "primary_overflow", dev_keys)
    except OverflowError:
        overflow_rejected = True

    seed_counts = {}
    for branch in ("frequency_disjoint_coexistence", "conservative_cb_exclusive"):
        service = F._service_contract(branch)
        seed_counts[branch] = len(B.primary_seed_actions(service))

    challenger_calendars = (
        caps["challenger_seed"] + caps["challenger_local"]
    ) // len(dev_keys)
    late_count = math.ceil(challenger_calendars * 0.20)
    late_start = challenger_calendars - late_count + 1
    controls = {
        "four_development_tapes_are_unique": len(dev_keys) == len(set(dev_keys)) == 4,
        "development_and_evaluation_namespaces_are_disjoint": set(dev_keys).isdisjoint(eval_keys),
        "all_reserved_evaluation_tapes_are_unique": len(eval_keys) == len(set(eval_keys)) == 4096,
        "probability_grid_is_fixed_full_domain_quarter_lattice": len(grid) == 25 and grid[0] == (0, 0) and grid[-1] == (1, 1),
        "probability_grid_has_no_calibrated_primary_point": contract["probability_coordinates"]["no_primary_point"],
        "archive_is_insertion_order_invariant_and_exact": forward == reverse == ("a0_tradeoff", "balanced", "event", "periodic"),
        "whole_calendar_budget_never_exceeds_partitions": ledger.spent == {"primary": 592, "challenger_seed": 296, "challenger_local": 300},
        "overall_whole_calendar_spend_fits_common_cap": ledger.total_spent == 1188 < caps["total"],
        "partition_overflow_is_rejected": overflow_rejected,
        "mandatory_seed_stage_fits_and_leaves_coordinate_budget": seed_counts == {"frequency_disjoint_coexistence": 72, "conservative_cb_exclusive": 54} and 72 * 4 <= caps["primary"] // 2,
        "late_challenger_window_is_last_thirty_calendars": (late_start, challenger_calendars) == (120, 149),
        "business_execution_remains_closed": all(
            contract["execution_bounds"][key] == 0
            for key in (
                "business_traffic_samples",
                "business_objectives_evaluated",
                "static_calendars_evaluated",
                "controllers_evaluated",
                "training_updates",
                "confirmation_accesses",
            )
        ),
    }
    assert all(controls.values())
    return {
        "status": "PASS_TAPE_ARCHIVE_ACCOUNTING_PREFLIGHT__CONDITIONAL_GRID_FROZEN__BUSINESS_STILL_CLOSED",
        "controls": controls,
        "development_tape_ids": list(dev_keys),
        "evaluation_tape_reservation": {
            "count": len(eval_keys),
            "first_id": eval_keys[0],
            "last_id": eval_keys[-1],
            "accesses": 0,
        },
        "probability_grid": [[str(p_det), str(p_data)] for p_det, p_data in grid],
        "archive_fixture_frontier": list(forward),
        "budget_fixture": {
            "spent": ledger.spent,
            "total_spent": ledger.total_spent,
            "common_cap": caps["total"],
            "unspendable_primary_residue": caps["primary"] - ledger.spent["primary"],
            "primary_seed_cost": {branch: count * len(dev_keys) for branch, count in seed_counts.items()},
            "late_challenger_calendar_ordinals": [late_start, challenger_calendars],
        },
        "decision": {
            "established": "The dev/eval split, neutral conditional probability lattice, exact Pareto semantics, and indivisible replay ledger are frozen and mechanically consistent.",
            "not_established": "No business endpoint, static calendar, adaptive controller, VQ benefit, RL benefit, calibrated radio probability, or continuous probability interval has been evaluated.",
            "next_step": "Implement keyed stochastic outcome tapes against the SU service kernel and prove reduced replay/order invariance before authorizing the bounded development static search.",
        },
        **contract["execution_bounds"],
    }


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(list(argv) if argv is not None else None)
    rendered = json.dumps(preflight_summary(load_contract(args.contract)), ensure_ascii=False, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
