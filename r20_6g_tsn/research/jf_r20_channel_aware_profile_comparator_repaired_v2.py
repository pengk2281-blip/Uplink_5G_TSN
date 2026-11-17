"""Executable strong-comparator contract and target-blind cost preflight.

The module selects actions on synthetic public states.  It never executes or
summarizes a business traffic tape and never consumes true current/future
channel values, realized future ACKs, or business endpoints.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from functools import lru_cache
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from r20_6g_tsn.research import jf_r20_vq_stagea_message_kernel_v1_5_1 as BASE
from r20_6g_tsn.research import jf_r20_vq_stagea_mc_kernel_preflight_v1_5 as MC
from r20_6g_tsn.research.jf_r20_channel_aware_channel_srs_kernel_v1 import (
    KeyedChannelSrsKernel,
    keyed_uniform,
    load,
)
from r20_6g_tsn.research.jf_r20_channel_aware_profile_e1_cost_preflight_v1 import (
    Request,
    action_vectors,
    pack_requests,
)
from r20_6g_tsn.research.jf_r20_channel_aware_profile_message_integration_v1 import (
    load_floor_curves,
    profile_adapter,
    profile_metadata,
)
from r20_6g_tsn.research.jf_r20_channel_aware_profile_separability_v1 import tb_success
from r20_6g_tsn.research.jf_r20_recurrent_multi_cg_e1_comparators_v1 import beta_expected_counts


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROTOCOL = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_profile_e1_protocol_v1.json"
DEFAULT_AMENDMENT = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_profile_comparator_amendment_v1.json"
DEFAULT_LINK = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_link_srs_ledger_v1.json"
DEFAULT_SEPARABILITY = ROOT / "r20_6g_tsn/artifacts/jf_r20_channel_aware_profile_separability_v1/results.json"
DEFAULT_RECURRENT = ROOT / "r20_6g_tsn/configs/jf_r20_recurrent_multi_cg_e1_v1.json"
DEFAULT_INTEGRATION_RESULT = ROOT / "r20_6g_tsn/artifacts/jf_r20_channel_aware_profile_message_integration_v1/results.json"
DEFAULT_OUTPUT = ROOT / "r20_6g_tsn/artifacts/jf_r20_channel_aware_profile_comparator_cost_v1/results.json"


@dataclass(frozen=True)
class PublicCandidate:
    candidate_id: str
    pool: str
    generation_epoch: int
    deadline_tick: int
    hop_count: int
    attempt: int
    success_by_profile: tuple[tuple[str, float], ...]

    def probability(self, profile_id: str) -> float:
        return dict(self.success_by_profile)[profile_id]


@dataclass(frozen=True)
class ActionScore:
    timely_mass: float
    radio_success_mass: float
    placed: int
    finish_tick_sum: int

    def key(self, action_index: int) -> tuple[float, float, int, int, int]:
        return (
            self.timely_mass,
            self.radio_success_mass,
            self.placed,
            -self.finish_tick_sum,
            -action_index,
        )


@lru_cache(maxsize=1)
def _retained_processing_ticks() -> dict[str, int]:
    """Cache profile-invariant processing terms used by every score call."""
    return {
        str(key): int(value)
        for key, value in profile_adapter()["time_adapter"][
            "retained_m0_processing_ticks"
        ].items()
        if isinstance(value, (int, float))
    }


def _success_tuple(
    estimated_sinr_db: float,
    metadata: Mapping[str, Mapping],
    curves: Mapping[str, tuple],
    correction_db: float = 0.0,
) -> tuple[tuple[str, float], ...]:
    corrected = estimated_sinr_db - correction_db
    return tuple(sorted(
        (
            profile_id,
            tb_success(curves[profile_id], corrected, int(item["code_blocks"])),
        )
        for profile_id, item in metadata.items()
    ))


def _candidate_requests(candidates: Sequence[PublicCandidate]) -> tuple[Request, ...]:
    return tuple(
        Request(candidate.pool, candidate.deadline_tick, index)
        for index, candidate in enumerate(candidates)
    )


def score_action(
    candidates: Sequence[PublicCandidate],
    action: Sequence[str],
    application_epoch: int,
    protocol: Mapping,
) -> ActionScore:
    placements = pack_requests(_candidate_requests(candidates), action, protocol)
    by_ordinal = {index: item for index, item in enumerate(candidates)}
    pair_ends = protocol["resource_and_time_geometry"]["pair_end_ticks"]
    cycle = int(protocol["resource_and_time_geometry"]["cqf_cycle_ticks"])
    phase = int(protocol["resource_and_time_geometry"]["cqf_phase_tick"])
    processing = _retained_processing_ticks()
    epoch_ticks = 30720
    timely = 0.0
    success = 0.0
    finish_sum = 0
    for placement in placements:
        candidate = by_ordinal[int(placement["ordinal"])]
        profile_id = placement["profile_id"]
        probability = candidate.probability(profile_id)
        tx_end = application_epoch * epoch_ticks + int(pair_ends[int(placement["pair_end_exclusive"]) - 1])
        gateway_entry = tx_end + int(processing["decode"]) + int(processing["radio_to_gateway_forward"])
        delivery = BASE.strict_next_boundary(gateway_entry, phase, cycle) + candidate.hop_count * cycle
        success += probability
        timely += probability if delivery <= candidate.deadline_tick else 0.0
        finish_sum += tx_end
    return ActionScore(timely, success, len(placements), finish_sum)


def select_certainty_equivalent(
    candidates: Sequence[PublicCandidate],
    application_epoch: int,
    protocol: Mapping,
) -> tuple[int, tuple[str, str], ActionScore]:
    actions = action_vectors(protocol)
    scores = [score_action(candidates, action, application_epoch, protocol) for action in actions]
    index = max(range(len(actions)), key=lambda item: scores[item].key(item))
    return index, actions[index], scores[index]


@dataclass
class OllaSelector:
    target: float
    backoff_by_pool: dict[str, float]

    @classmethod
    def create(cls, target: float, pools: Sequence[str]) -> "OllaSelector":
        if not 0.0 < target < 1.0:
            raise ValueError("OLLA target must lie in (0,1)")
        return cls(target, {pool: 0.0 for pool in pools})

    @property
    def nack_increment_db(self) -> float:
        return 1.0

    @property
    def ack_release_db(self) -> float:
        return self.target / (1.0 - self.target)

    def update(self, feedback: Sequence[Mapping[str, object]]) -> None:
        ordered = sorted(
            feedback,
            key=lambda row: (
                int(row["release_tick"]), str(row["message_id"]),
                int(row["fragment"]), int(row["attempt"]),
            ),
        )
        for row in ordered:
            pool = str(row["pool"])
            self.backoff_by_pool[pool] += (
                -self.ack_release_db if bool(row["success"]) else self.nack_increment_db
            )

    def corrected(self, candidates: Sequence[PublicCandidate]) -> tuple[PublicCandidate, ...]:
        result = []
        for candidate in candidates:
            # The candidate already stores probabilities, so cost fixtures
            # rebuild corrected probabilities before calling this method.
            result.append(candidate)
        return tuple(result)


def _placed_ordinals(candidates: Sequence[PublicCandidate], action: Sequence[str], protocol: Mapping) -> dict[int, str]:
    return {
        int(item["ordinal"]): str(item["profile_id"])
        for item in pack_requests(_candidate_requests(candidates), action, protocol)
    }


def _sample_transition(
    candidates: Sequence[PublicCandidate],
    first_action: Sequence[str],
    sample_quantile: float,
    epoch: int,
    protocol: Mapping,
    namespace: str,
    tape_index: int,
    future_periodic: Sequence[PublicCandidate],
    event_report_mean: float,
    future_event_probabilities: tuple[tuple[str, float], ...],
) -> tuple[PublicCandidate, ...]:
    placed = _placed_ordinals(candidates, first_action, protocol)
    next_candidates = []
    for ordinal, candidate in enumerate(candidates):
        if ordinal not in placed:
            next_candidates.append(candidate)
            continue
        probability = candidate.probability(placed[ordinal])
        draw = keyed_uniform(
            namespace, tape_index, "belief", epoch, sample_quantile,
            candidate.candidate_id, candidate.attempt,
        )
        if draw >= probability and candidate.attempt == 0:
            next_candidates.append(replace(candidate, attempt=1))
    next_candidates.extend(future_periodic)
    event_count = MC.poisson_from_uniform(event_report_mean, sample_quantile)
    for ordinal in range(event_count):
        next_candidates.append(PublicCandidate(
            candidate_id=f"belief-event:{epoch + 2}:{sample_quantile}:{ordinal}",
            pool="reported_event",
            generation_epoch=epoch + 1,
            deadline_tick=(epoch + 3) * 30720,
            hop_count=2,
            attempt=0,
            success_by_profile=future_event_probabilities,
        ))
    return tuple(sorted((c for c in next_candidates if c.deadline_tick > (epoch + 2) * 30720 + 17568), key=lambda c: (c.deadline_tick, c.generation_epoch, c.candidate_id)))


def select_short_belief_mpc(
    candidates: Sequence[PublicCandidate],
    decision_epoch: int,
    protocol: Mapping,
    namespace: str,
    tape_index: int,
    quantiles: Sequence[float],
    future_periodic: Sequence[PublicCandidate],
    event_report_mean: float,
    future_event_probabilities: tuple[tuple[str, float], ...],
) -> tuple[int, tuple[str, str], float, int]:
    actions = action_vectors(protocol)
    first_scores = [score_action(candidates, action, decision_epoch + 1, protocol) for action in actions]
    best_values = []
    branches = 0
    for first_index, first_action in enumerate(actions):
        sample_values = []
        for quantile in quantiles:
            transitioned = _sample_transition(
                candidates, first_action, float(quantile), decision_epoch, protocol,
                namespace, tape_index, future_periodic, event_report_mean,
                future_event_probabilities,
            )
            second_scores = [
                score_action(transitioned, second_action, decision_epoch + 2, protocol)
                for second_action in actions
            ]
            branches += len(actions)
            sample_values.append(max(score.timely_mass for score in second_scores))
        best_values.append(first_scores[first_index].timely_mass + sum(sample_values) / len(sample_values))
    selected = max(range(len(actions)), key=lambda index: (best_values[index], -index))
    return selected, actions[selected], best_values[selected], branches


def _source_event_report_mean(beta_profile: Sequence[float], target_epoch: int) -> float:
    if not beta_profile:
        return 0.0
    lam = float(beta_profile[target_epoch]) if target_epoch < len(beta_profile) else 0.0
    return lam * math.exp(-lam / 40.0) * 0.75


def _technical_candidates(
    epoch: int,
    amendment: Mapping,
    protocol: Mapping,
    kernel: KeyedChannelSrsKernel,
    metadata: Mapping[str, Mapping],
    curves: Mapping[str, tuple],
    backoff_by_pool: Mapping[str, float] | None = None,
) -> tuple[PublicCandidate, ...]:
    count = int(amendment["technical_cost_fixture"]["current_candidates_per_pool"])
    pools = tuple(protocol["profile_action"]["service_pools"])
    result = []
    for pool in pools:
        for ordinal in range(count):
            ue_id = f"{pool}-cost-ue-{ordinal}"
            observation = kernel.public_observation(ue_id, epoch)
            correction = 0.0 if backoff_by_pool is None else float(backoff_by_pool[pool])
            result.append(PublicCandidate(
                candidate_id=f"{pool}:{epoch}:{ordinal}",
                pool=pool,
                generation_epoch=epoch,
                deadline_tick=(epoch + 10) * 30720,
                hop_count=1 + ordinal % 3,
                attempt=ordinal % 2,
                success_by_profile=_success_tuple(
                    observation.estimated_sinr_db, metadata, curves, correction
                ),
            ))
    return tuple(result)


def _future_periodic(
    decision_epoch: int,
    kernel: KeyedChannelSrsKernel,
    metadata: Mapping[str, Mapping],
    curves: Mapping[str, tuple],
) -> tuple[PublicCandidate, ...]:
    target = decision_epoch + 2
    releases = []
    calendars = (("A0", 2, 0), ("A1", 2, 1), ("B0", 4, 0), ("B1", 4, 2))
    for flow_id, period, phase in calendars:
        if target % period != phase:
            continue
        observation = kernel.public_observation(f"periodic-flow-{flow_id}", decision_epoch)
        releases.append(PublicCandidate(
            candidate_id=f"periodic-release:{flow_id}:{target}",
            pool="periodic",
            generation_epoch=target,
            deadline_tick=(target + 1) * 30720,
            hop_count=1,
            attempt=0,
            success_by_profile=_success_tuple(observation.estimated_sinr_db, metadata, curves),
        ))
    return tuple(releases)


def _population_event_probabilities(
    amendment: Mapping,
    kernel: KeyedChannelSrsKernel,
    metadata: Mapping[str, Mapping],
    curves: Mapping[str, tuple],
) -> tuple[tuple[str, float], ...]:
    count = int(amendment["technical_cost_fixture"]["population_average_event_ues"])
    sums = {profile_id: 0.0 for profile_id in metadata}
    for index in range(count):
        observation = kernel.public_observation(f"population-event-ue-{index}", 0)
        for profile_id, probability in _success_tuple(observation.estimated_sinr_db, metadata, curves):
            sums[profile_id] += probability
    return tuple(sorted((profile_id, total / count) for profile_id, total in sums.items()))
