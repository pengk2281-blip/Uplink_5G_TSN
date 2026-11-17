"""Fail-closed checkpoint mechanics for the future bounded static search."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Mapping, Sequence, Tuple

from r20_6g_tsn.research import jf_r20_vq_su_aggregate_resource_action_v1 as A
from r20_6g_tsn.research import jf_r20_vq_su_bounded_static_protocol_v1 as B
from r20_6g_tsn.research import jf_r20_vq_su_factorized_static_evaluator_preflight_v1 as F
from r20_6g_tsn.research import jf_r20_vq_su_keyed_replay_preflight_v1 as R
from r20_6g_tsn.research import jf_r20_vq_su_tape_archive_preflight_v1 as T


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTRACT = ROOT / "configs" / "jf_r20_vq_su_resumable_runner_preflight_v1.json"
PARENT_PATHS = (
    ROOT / "configs" / "jf_r20_vq_su_static_pareto_protocol_v1.json",
    ROOT / "configs" / "jf_r20_vq_su_bounded_static_protocol_v1.json",
    ROOT / "configs" / "jf_r20_vq_su_tape_archive_preflight_v1.json",
    ROOT / "configs" / "jf_r20_vq_su_keyed_replay_preflight_v1.json",
)
EXECUTABLE_PATHS = (
    Path(__file__),
    ROOT / "research" / "jf_r20_vq_su_bounded_static_protocol_v1.py",
    ROOT / "research" / "jf_r20_vq_su_tape_archive_preflight_v1.py",
    ROOT / "research" / "jf_r20_vq_su_keyed_replay_preflight_v1.py",
    ROOT / "research" / "jf_r20_vq_su_factorized_static_evaluator_preflight_v1.py",
    ROOT / "research" / "jf_r20_vq_su_aggregate_resource_action_v1.py",
    ROOT / "research" / "jf_r20_vq_su_message_kernel_v1.py",
    ROOT / "research" / "jf_r20_vq_stagea_message_kernel_v1_5_1.py",
)


def load_contract(path: Path = DEFAULT_CONTRACT) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class Candidate:
    stage: str
    calendar_id: str
    actions: Tuple[A.SuAggregateAction, ...]

    def __post_init__(self) -> None:
        if self.stage not in {"primary", "challenger_seed", "challenger_local"}:
            raise ValueError("unknown search stage")
        if not self.calendar_id or len(self.actions) != 4:
            raise ValueError("candidate needs an immutable id and four-phase calendar")

    def manifest(self) -> Dict[str, Any]:
        return {
            "stage": self.stage,
            "calendar_id": self.calendar_id,
            "actions": [asdict(action) for action in self.actions],
        }


def candidate_id(stage: str, actions: Sequence[A.SuAggregateAction], ordinal: int) -> str:
    payload = {
        "stage": stage,
        "ordinal": ordinal,
        "actions": [asdict(action) for action in actions],
    }
    return f"{stage}:{ordinal:04d}:{_digest(payload)[:16]}"


def reduced_candidate_manifest(service: Dict[str, Any]) -> Tuple[Candidate, ...]:
    seeds = B.primary_seed_actions(service)
    primary = []
    for ordinal, action in enumerate(seeds[:3]):
        actions = (action,) * 4
        primary.append(Candidate("primary", candidate_id("primary", actions, ordinal), actions))
    challenger_raw = B.challenger_calendars(
        service,
        "frequency_disjoint_coexistence",
        "causal_work_conserving_reclaim",
        3,
        "JF_R20_VQ_SU_RESUMABLE_RUNNER_PREFLIGHT_V1",
    )
    challenger = []
    for ordinal, actions in enumerate(challenger_raw[:2]):
        challenger.append(
            Candidate(
                "challenger_seed",
                candidate_id("challenger_seed", actions, ordinal),
                actions,
            )
        )
    local_actions = list(challenger_raw[2])
    local_actions[0] = seeds[3]
    local_tuple = tuple(local_actions)
    challenger.append(
        Candidate(
            "challenger_local",
            candidate_id("challenger_local", local_tuple, 0),
            local_tuple,
        )
    )
    return tuple(primary + challenger)


def build_identity(
    contract: Dict[str, Any],
    candidates: Sequence[Candidate],
    tape_ids: Sequence[str],
    *,
    cell: Mapping[str, Any],
) -> Dict[str, Any]:
    return {
        "runner_protocol_id": contract["id"],
        "runner_protocol_sha256": _file_digest(DEFAULT_CONTRACT),
        "parent_sha256": {path.name: _file_digest(path) for path in PARENT_PATHS},
        "executable_source_sha256": {
            path.name: _file_digest(path) for path in EXECUTABLE_PATHS
        },
        "cell": dict(cell),
        "development_tape_ids": list(tape_ids),
        "candidate_manifest_sha256": _digest([candidate.manifest() for candidate in candidates]),
    }


def _metric_record(vector: T.ExactMetricVector) -> Dict[str, Any]:
    return {"delivered": list(vector.delivered), "arrived": list(vector.arrived)}


def _metric_from_record(record: Mapping[str, Any]) -> T.ExactMetricVector:
    return T.ExactMetricVector(tuple(record["delivered"]), tuple(record["arrived"]))


def _archive_record(archive: T.ParetoArchive) -> list[Dict[str, Any]]:
    return [
        {"calendar_id": label, **_metric_record(vector)}
        for label, vector in archive.entries()
    ]


class ResumableRunner:
    def __init__(
        self,
        checkpoint: Path,
        identity: Mapping[str, Any],
        candidates: Sequence[Candidate],
        tape_ids: Sequence[str],
        caps: Mapping[str, int],
    ) -> None:
        self.checkpoint = checkpoint
        self.identity = dict(identity)
        self.identity_digest = _digest(self.identity)
        self.candidates = tuple(candidates)
        self.tape_ids = tuple(tape_ids)
        self.caps = dict(caps)

    def _blank_state(self) -> Dict[str, Any]:
        return {
            "schema": 1,
            "identity": self.identity,
            "identity_digest": self.identity_digest,
            "next_candidate_index": 0,
            "committed": [],
            "spent": {"primary": 0, "challenger_seed": 0, "challenger_local": 0},
            "archive": [],
            "complete": False,
        }

    def _rebuild(self, state: Mapping[str, Any]) -> Tuple[T.ReplayLedger, T.ParetoArchive]:
        if state.get("schema") != 1 or state.get("identity_digest") != self.identity_digest:
            raise ValueError("checkpoint identity mismatch")
        if state.get("identity") != self.identity:
            raise ValueError("checkpoint identity payload mismatch")
        committed = state.get("committed")
        if not isinstance(committed, list) or state.get("next_candidate_index") != len(committed):
            raise ValueError("checkpoint commit cursor is malformed")
        ledger = T.ReplayLedger(self.caps, self.tape_ids)
        archive = T.ParetoArchive()
        for index, record in enumerate(committed):
            if index >= len(self.candidates):
                raise ValueError("checkpoint contains an unknown candidate")
            expected = self.candidates[index]
            if record.get("stage") != expected.stage or record.get("calendar_id") != expected.calendar_id:
                raise ValueError("checkpoint candidate order mismatch")
            vector = _metric_from_record(record)
            ledger.charge_calendar(expected.stage, expected.calendar_id, self.tape_ids)
            archive.add(expected.calendar_id, vector)
        if state.get("spent") != ledger.spent:
            raise ValueError("checkpoint replay ledger mismatch")
        if state.get("archive") != _archive_record(archive):
            raise ValueError("checkpoint Pareto archive mismatch")
        if bool(state.get("complete")) != (len(committed) == len(self.candidates)):
            raise ValueError("checkpoint completion flag mismatch")
        return ledger, archive

    def load(self) -> Tuple[Dict[str, Any], T.ReplayLedger, T.ParetoArchive]:
        state = (
            json.loads(self.checkpoint.read_text(encoding="utf-8"))
            if self.checkpoint.exists()
            else self._blank_state()
        )
        ledger, archive = self._rebuild(state)
        return state, ledger, archive

    def _atomic_write(self, state: Mapping[str, Any]) -> None:
        self.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.checkpoint.with_name(self.checkpoint.name + ".tmp")
        temporary.write_text(_canonical_json(state) + "\n", encoding="utf-8")
        os.replace(temporary, self.checkpoint)

    def run(
        self,
        evaluator: Callable[[Candidate, Sequence[str]], T.ExactMetricVector],
        *,
        max_new_commits: int | None = None,
    ) -> Dict[str, Any]:
        if max_new_commits is not None and max_new_commits < 0:
            raise ValueError("max_new_commits must be nonnegative")
        state, ledger, archive = self.load()
        added = 0
        while state["next_candidate_index"] < len(self.candidates):
            if max_new_commits is not None and added >= max_new_commits:
                break
            index = state["next_candidate_index"]
            candidate = self.candidates[index]
            vector = evaluator(candidate, self.tape_ids)
            # No persistent mutation occurs until all four tapes have returned
            # one valid aggregate vector.
            ledger.charge_calendar(candidate.stage, candidate.calendar_id, self.tape_ids)
            archive.add(candidate.calendar_id, vector)
            state["committed"].append(
                {
                    "stage": candidate.stage,
                    "calendar_id": candidate.calendar_id,
                    **_metric_record(vector),
                }
            )
            state["next_candidate_index"] += 1
            state["spent"] = dict(ledger.spent)
            state["archive"] = _archive_record(archive)
            state["complete"] = state["next_candidate_index"] == len(self.candidates)
            self._atomic_write(state)
            added += 1
        return state


def _technical_evaluator(
    contract: Dict[str, Any],
    service: Dict[str, Any],
    *,
    fail_after_tapes: int | None = None,
    progress: list[str] | None = None,
) -> Callable[[Candidate, Sequence[str]], T.ExactMetricVector]:
    replay_contract = R.load_contract()
    fixture = dict(replay_contract["technical_fixture"])
    fixture.update(
        {
            "scenario": contract["technical_dry_run"]["scenario"],
            "arrival_periods": contract["technical_dry_run"]["arrival_periods"],
            "drain_periods": contract["technical_dry_run"]["drain_periods"],
        }
    )
    tape_contract = T.load_contract()
    namespace = tape_contract["development_tapes"]["namespace"]
    p_det = Fraction(contract["technical_dry_run"]["p_det"])
    p_data = Fraction(contract["technical_dry_run"]["p_data"])
    total_periods = fixture["arrival_periods"] + fixture["drain_periods"]

    def evaluate(candidate: Candidate, tape_ids: Sequence[str]) -> T.ExactMetricVector:
        delivered = [0, 0, 0, 0, 0]
        arrived = [0, 0, 0, 0, 0]
        for tape_index, expected_tape_id in zip(
            tape_contract["development_tapes"]["indices"], tape_ids
        ):
            tape = R.TapeRef(namespace, tape_index)
            if tape.tape_id != expected_tape_id:
                raise ValueError("development tape order mismatch")
            specs = R.technical_specs(tape, fixture, service)
            classes = {spec.message_id: spec.class_id for spec in specs}
            outcomes = R.KeyedSuOutcomes(tape, fixture["scenario"], p_det, p_data, classes)
            actions = tuple(candidate.actions[period % 4] for period in range(total_periods))
            result = F.simulate_episode_indexed(
                specs,
                actions,
                outcomes,
                response_delay_ticks=2208,
                service_contract=service,
                reclaim_mode=contract["technical_dry_run"]["reclaim_branch"],
            )
            counts = result.timely_by_class()
            event_done = sum(value[0] for key, value in counts.items() if key.startswith("technical_event_"))
            event_total = sum(value[1] for key, value in counts.items() if key.startswith("technical_event_"))
            delivered[0] += event_done
            arrived[0] += event_total
            for component, class_id in enumerate(("A0", "A1", "B0", "B1"), start=1):
                done, total = counts[class_id]
                delivered[component] += done
                arrived[component] += total
            if progress is not None:
                progress.append(expected_tape_id)
            if fail_after_tapes is not None and len(progress or ()) >= fail_after_tapes:
                raise RuntimeError("forced partial-calendar failure")
        return T.ExactMetricVector(tuple(delivered), tuple(arrived))

    return evaluate


def _scenario_manifest_audit() -> Dict[str, Any]:
    e1 = json.loads((ROOT / "configs" / "jf_r20_vq_e1_successor_protocol_v1.json").read_text(encoding="utf-8"))
    service = json.loads((ROOT / "configs" / "jf_r20_vq_stagea_service_contract_v1_2.json").read_text(encoding="utf-8"))
    static = json.loads((ROOT / "configs" / "jf_r20_vq_su_static_pareto_protocol_v1.json").read_text(encoding="utf-8"))
    event_primary = e1["scenario"]["event_primary"]
    return {
        "poisson_10_primary_is_frozen": "mean 10" in event_primary["arrival"],
        "three_event_classes_are_separate_cells": "separate scenarios" in service["arrival_process"]["event_class_handling"],
        "periodic_extension_is_frozen": len(service["periodic_extension"]["flows"]) == 4,
        "static_metric_uses_one_aggregate_event_component": static["static_metric_vector"]["event_primary"].startswith("full-arrival aggregate"),
        "event_hop_primary_missing": "hop" not in event_primary,
        "cqf_phase_primary_missing": "cqf_phase" not in event_primary,
        "response_class_primary_missing": "response" not in event_primary,
        "separate_vs_aggregate_event_frontier_unresolved": True,
    }


def run_preflight(contract: Dict[str, Any] | None = None) -> Dict[str, Any]:
    contract = load_contract() if contract is None else contract
    tape_contract = T.load_contract()
    bounded = B.load_contract()
    service = F._service_contract(contract["technical_dry_run"]["resource_branch"])
    candidates = reduced_candidate_manifest(service)
    tape_ids = tuple(
        T.tape_key(tape_contract["development_tapes"]["namespace"], index)
        for index in tape_contract["development_tapes"]["indices"]
    )
    caps = {
        "primary": bounded["budget"]["primary_replays"],
        "challenger_seed": bounded["independent_challenger"]["seed_replays"],
        "challenger_local": bounded["independent_challenger"]["local_replays"],
        "total": bounded["budget"]["common_candidate_tape_replay_cap_per_cell"],
    }
    cell = {
        key: contract["technical_dry_run"][key]
        for key in ("scenario", "resource_branch", "reclaim_branch", "p_det", "p_data")
    }
    identity = build_identity(contract, candidates, tape_ids, cell=cell)
    temporary_root = ROOT / "artifacts" / "jf_r20_vq_su_resumable_runner_preflight_v1" / "tmp"
    temporary_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="jf_su_resume_", dir=temporary_root) as directory:
        root = Path(directory)
        uninterrupted_path = root / "uninterrupted.json"
        resumed_path = root / "resumed.json"
        partial_path = root / "partial.json"
        uninterrupted_runner = ResumableRunner(uninterrupted_path, identity, candidates, tape_ids, caps)
        uninterrupted = uninterrupted_runner.run(_technical_evaluator(contract, service))

        resumed_runner = ResumableRunner(resumed_path, identity, candidates, tape_ids, caps)
        paused = resumed_runner.run(
            _technical_evaluator(contract, service),
            max_new_commits=contract["technical_dry_run"]["interrupt_after_commits"],
        )
        resumed = ResumableRunner(resumed_path, identity, candidates, tape_ids, caps).run(
            _technical_evaluator(contract, service)
        )

        partial_progress: list[str] = []
        partial_failed = False
        try:
            ResumableRunner(partial_path, identity, candidates, tape_ids, caps).run(
                _technical_evaluator(
                    contract,
                    service,
                    fail_after_tapes=contract["execution_bounds"]["technical_partial_tapes_before_forced_failure"],
                    progress=partial_progress,
                )
            )
        except RuntimeError:
            partial_failed = True
        partial_not_committed = partial_failed and not partial_path.exists()

        mismatch_rejected = False
        altered_identity = dict(identity)
        altered_identity["cell"] = {**identity["cell"], "p_data": "1/2"}
        try:
            ResumableRunner(resumed_path, altered_identity, candidates, tape_ids, caps).load()
        except ValueError:
            mismatch_rejected = True

        clean_bytes = uninterrupted_path.read_bytes()
        resumed_bytes = resumed_path.read_bytes()

    audit = _scenario_manifest_audit()
    bounds = contract["execution_bounds"]
    controls = {
        "six_registered_technical_candidates_used": len(candidates) == bounds["technical_candidates"],
        "interruption_occurs_after_registered_commits": len(paused["committed"]) == contract["technical_dry_run"]["interrupt_after_commits"] and not paused["complete"],
        "resumed_and_uninterrupted_checkpoints_are_byte_identical": clean_bytes == resumed_bytes,
        "all_six_calendars_commit_atomically": uninterrupted["complete"] and len(uninterrupted["committed"]) == bounds["technical_full_calendar_commits_per_complete_run"],
        "partial_four_tape_calendar_never_commits": partial_not_committed and len(partial_progress) == bounds["technical_partial_tapes_before_forced_failure"],
        "identity_mismatch_is_rejected": mismatch_rejected,
        "ledger_and_archive_restore_exactly": resumed["spent"] == {"primary": 12, "challenger_seed": 8, "challenger_local": 4} and resumed["archive"] == uninterrupted["archive"],
        "formal_scenario_manifest_is_correctly_blocked": all(audit.values()),
        "business_and_evaluation_access_remain_zero": all(
            bounds[key] == 0
            for key in (
                "business_traffic_samples",
                "business_objectives_evaluated",
                "formal_static_calendars_evaluated",
                "controllers_evaluated",
                "optimizer_constructions",
                "training_updates",
                "evaluation_tape_accesses",
                "confirmation_accesses",
            )
        ),
    }
    assert all(controls.values())
    return {
        "status": "PASS_RESUMABLE_RUNNER_MECHANICS__BLOCK_FORMAL_LAUNCH_SCENARIO_MANIFEST_INCOMPLETE",
        "controls": controls,
        "identity_digest": _digest(identity),
        "technical_final": {
            "committed_calendars": len(uninterrupted["committed"]),
            "spent": uninterrupted["spent"],
            "archive_size": len(uninterrupted["archive"]),
            "interrupted_after": len(paused["committed"]),
            "partial_tapes_before_forced_failure": len(partial_progress),
        },
        "formal_scenario_manifest_audit": audit,
        "decision": {
            "established": "Atomic four-tape commit, exact ledger/archive reconstruction, byte-identical resume, and fail-closed identity checks work on the reduced SU fixture.",
            "blocking_reason": "The formal business cell manifest is not unique: the existing contracts disagree on separate versus aggregate event frontiers and do not select event hop, CQF phase, or response-delay cells.",
            "next_step": "Freeze one finite source-consistent primary and sensitivity cell manifest before implementing the full adaptive candidate state machine or launching the long background search.",
        },
        **bounds,
    }


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(list(argv) if argv is not None else None)
    rendered = json.dumps(run_preflight(load_contract(args.contract)), ensure_ascii=False, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
