"""Cost-matched exhaustive one-step shadow comparators for the VQ successor."""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Mapping, Sequence

from r20_6g_tsn.research.jf_r20_causal_cqf_projection_v2 import (
    EventBucketCqfService as CausalCqfService,
)
from r20_6g_tsn.research.jf_r20_channel_aware_channel_srs_kernel_v1 import keyed_uniform
from r20_6g_tsn.research.jf_r20_channel_aware_profile_comparator_repaired_v2 import PublicCandidate
from r20_6g_tsn.research.jf_r20_channel_aware_profile_e1_cost_preflight_v1 import (
    action_vectors,
)
from r20_6g_tsn.research.jf_r20_shadow_aware_comparators_v1 import _placements
from r20_6g_tsn.research.jf_r20_shadow_aware_comparators_v2 import _check_deadline
from r20_6g_tsn.research.jf_r20_shadow_vq_pareto_comparator_v1 import (
    CLASSES,
    EstimatedServiceDebt,
    _projected_addition,
)
from r20_6g_tsn.research.jf_r20_virtual_gateway_shadow_v1 import VirtualGatewayShadow


@dataclass(frozen=True)
class WeightedCeActionScore:
    weighted_timely: float
    total_timely: float
    timely_by_class: tuple[tuple[str, float], ...]
    mean_drops: float
    placed: int
    samples: int

    def key(self, action_index: int) -> tuple[float, int]:
        """Registered objective, then a deterministic non-stochastic tie break."""

        return (self.weighted_timely, -int(action_index))


@dataclass(frozen=True)
class WeightedCeDecision:
    action_index: int
    action: tuple[str, ...]
    score: WeightedCeActionScore
    action_scores: tuple[WeightedCeActionScore, ...]


def _telemetry_add(telemetry: dict[str, float] | None, key: str, value: float) -> None:
    if telemetry is not None:
        telemetry[key] = float(telemetry.get(key, 0.0)) + float(value)


def _stratified_draw(
    namespace: str,
    tape_index: int,
    decision_epoch: int,
    candidate: PublicCandidate,
    sample: int,
    sample_count: int,
) -> float:
    rotation = keyed_uniform(
        namespace, tape_index, "vq-ce-stratified-v1", int(decision_epoch),
        candidate.candidate_id, int(candidate.attempt),
    )
    return (rotation + (int(sample) + 0.5) / int(sample_count)) % 1.0


def select_weighted_shadow_ce(
    shadow: VirtualGatewayShadow,
    candidates: Sequence[PublicCandidate],
    *,
    observation_tick: int,
    application_epoch: int,
    decision_epoch: int,
    protocol: Mapping[str, Any],
    adapter: Mapping[str, Any],
    payload_bytes: int,
    sample_count: int,
    namespace: str,
    tape_index: int,
    class_weights: Mapping[str, float],
    deadline_monotonic: float | None = None,
    telemetry: dict[str, float] | None = None,
    reconstructed_service: Any | None = None,
) -> WeightedCeDecision:
    function_started = time.perf_counter()
    if sample_count < 1:
        raise ValueError("sample_count must be positive")
    if set(class_weights) != set(CLASSES) or any(float(v) <= 0.0 for v in class_weights.values()):
        raise ValueError("positive weights for exactly five registered classes are required")
    _check_deadline(deadline_monotonic)
    phase_started = time.perf_counter()
    service = (
        reconstructed_service
        if reconstructed_service is not None
        else shadow._rebuild(int(observation_tick))
    )
    snapshot = service.snapshot()
    _telemetry_add(
        telemetry,
        "shadow_rebuild_seconds",
        0.0 if reconstructed_service is not None else time.perf_counter() - phase_started,
    )
    phase_started = time.perf_counter()
    actions = action_vectors(protocol)
    placements_by_action = tuple(_placements(candidates, action, protocol) for action in actions)
    draws = {
        (candidate.candidate_id, int(candidate.attempt), sample): _stratified_draw(
            namespace, tape_index, decision_epoch, candidate, sample, sample_count,
        )
        for candidate in candidates
        for sample in range(sample_count)
    }
    _telemetry_add(telemetry, "placement_and_draw_seconds", time.perf_counter() - phase_started)
    _telemetry_add(telemetry, "decision_calls", 1)
    _telemetry_add(telemetry, "candidate_count_sum", len(candidates))
    _telemetry_add(telemetry, "snapshot_frame_count_sum", len(snapshot.frames))
    _telemetry_add(telemetry, "theoretical_scenario_count", len(actions) * sample_count)
    base_classes = {frame.message_id: frame.class_id for frame in snapshot.frames}
    base_deadlines = {frame.message_id: frame.deadline_tick for frame in snapshot.frames}
    scenario_cache: dict[tuple, tuple[float, float, tuple[tuple[str, float], ...], float]] = {}
    scores = []
    for placements in placements_by_action:
        _check_deadline(deadline_monotonic)
        phase_started = time.perf_counter()
        prepared = tuple(
            (
                candidates[int(placement["ordinal"])],
                placement,
                _projected_addition(
                    candidates[int(placement["ordinal"])], placement, 1,
                    application_epoch, protocol, adapter, payload_bytes,
                ),
            )
            for placement in placements
        )
        _telemetry_add(telemetry, "scenario_prepare_seconds", time.perf_counter() - phase_started)
        _telemetry_add(telemetry, "placement_count_sum", len(placements))
        weighted_rows = []
        total_rows = []
        class_rows = []
        drop_rows = []
        for sample in range(sample_count):
            phase_started = time.perf_counter()
            additions = tuple(
                addition
                for candidate, placement, addition in prepared
                if draws[(candidate.candidate_id, int(candidate.attempt), sample)]
                < candidate.probability(str(placement["profile_id"]))
            )
            signature = tuple((spec.message_id, entry, deadline) for spec, entry, deadline in additions)
            cached = scenario_cache.get(signature)
            _telemetry_add(telemetry, "scenario_signature_seconds", time.perf_counter() - phase_started)
            if cached is None:
                _telemetry_add(telemetry, "scenario_cache_misses", 1)
                phase_started = time.perf_counter()
                service = CausalCqfService(
                    adapter, int(protocol["resource_and_time_geometry"]["cqf_phase_tick"]), snapshot
                )
                classes = dict(base_classes)
                deadlines = dict(base_deadlines)
                for spec, entry, deadline in additions:
                    service.add(spec, entry)
                    classes[spec.message_id] = spec.class_id
                    deadlines[spec.message_id] = deadline
                _telemetry_add(telemetry, "service_construct_and_add_seconds", time.perf_counter() - phase_started)
                _telemetry_add(telemetry, "addition_frame_count_sum", len(additions))
                phase_started = time.perf_counter()
                service.drain()
                _telemetry_add(telemetry, "cqf_drain_seconds", time.perf_counter() - phase_started)
                phase_started = time.perf_counter()
                counts = {name: 0.0 for name in CLASSES}
                for message_id, delivery in service.deliveries.items():
                    if delivery <= deadlines[message_id]:
                        counts[classes[message_id]] += 1.0
                by_class = tuple((name, counts[name]) for name in CLASSES)
                total = sum(counts.values())
                weighted = sum(float(class_weights[name]) * value for name, value in by_class)
                cached = (weighted, total, by_class, float(len(service.dropped)))
                scenario_cache[signature] = cached
                _telemetry_add(telemetry, "outcome_aggregate_seconds", time.perf_counter() - phase_started)
            else:
                _telemetry_add(telemetry, "scenario_cache_hits", 1)
            weighted_rows.append(cached[0])
            total_rows.append(cached[1])
            class_rows.append(dict(cached[2]))
            drop_rows.append(cached[3])
        phase_started = time.perf_counter()
        scores.append(WeightedCeActionScore(
            sum(weighted_rows) / sample_count,
            sum(total_rows) / sample_count,
            tuple((name, sum(row[name] for row in class_rows) / sample_count) for name in CLASSES),
            sum(drop_rows) / sample_count,
            len(placements),
            sample_count,
        ))
        _telemetry_add(telemetry, "score_aggregate_seconds", time.perf_counter() - phase_started)
    selected = max(range(len(actions)), key=lambda index: scores[index].key(index))
    _telemetry_add(telemetry, "projection_total_seconds", time.perf_counter() - function_started)
    return WeightedCeDecision(selected, actions[selected], scores[selected], tuple(scores))


@dataclass
class CostMatchedCeSelector:
    targets: Mapping[str, float]
    utility_v: float
    arrival_family: str
    sample_count: int
    adapter: Mapping[str, Any]
    payload_bytes: int
    use_vq: bool
    beta_expected_arrivals: Sequence[float] = ()
    poisson_expected_arrivals: float = 10.0
    debt: EstimatedServiceDebt = field(init=False)
    calls: int = 0
    max_debt_seen: float = 0.0
    weighted_margin_trace: list[float] = field(default_factory=list)
    primary_tie_count_trace: list[int] = field(default_factory=list)
    debt_ranking_change_trace: list[bool] = field(default_factory=list)
    telemetry: dict[str, float] | None = None
    share_reconstruction: bool = False

    def __post_init__(self) -> None:
        self.debt = EstimatedServiceDebt(self.targets)
        if self.arrival_family not in ("BETA10000", "POISSON10"):
            raise ValueError("unsupported registered arrival family")
        if self.arrival_family == "BETA10000" and not self.beta_expected_arrivals:
            raise ValueError("Beta selector requires a source-known expected profile")

    @staticmethod
    def _periodic_expected(epoch: int) -> dict[str, float]:
        return {
            "A0": float(epoch % 2 == 0), "A1": float(epoch % 2 == 1),
            "B0": float(epoch % 4 == 0), "B1": float(epoch % 4 == 2),
        }

    def _expected(self, epoch: int) -> dict[str, float]:
        result = self._periodic_expected(epoch)
        result["E2"] = (
            float(self.beta_expected_arrivals[epoch])
            if self.arrival_family == "BETA10000" and epoch < len(self.beta_expected_arrivals)
            else float(self.poisson_expected_arrivals) if self.arrival_family == "POISSON10" else 0.0
        )
        return result

    def __call__(self, shadow: VirtualGatewayShadow, candidates, **kwargs) -> WeightedCeDecision:
        selector_started = time.perf_counter()
        epoch = int(kwargs["decision_epoch"])
        reconstructed_service = None
        if self.share_reconstruction:
            phase_started = time.perf_counter()
            reconstructed_service = shadow._rebuild(int(kwargs["observation_tick"]))
            _telemetry_add(
                self.telemetry,
                "shared_shadow_rebuild_seconds",
                time.perf_counter() - phase_started,
            )
        phase_started = time.perf_counter()
        debts = self.debt.update(
            shadow,
            observation_tick=int(kwargs["observation_tick"]),
            expected_arrivals=self._expected(epoch),
            reconstructed_service=reconstructed_service,
        )
        _telemetry_add(self.telemetry, "debt_update_seconds", time.perf_counter() - phase_started)
        self.max_debt_seen = max(self.max_debt_seen, *(float(value) for value in debts.values()))
        base_weights = {name: float(self.utility_v) for name in CLASSES}
        weights = (
            {name: float(self.utility_v) + debts[name] for name in CLASSES}
            if self.use_vq else base_weights
        )
        common = dict(
            observation_tick=int(kwargs["observation_tick"]),
            application_epoch=epoch + 1,
            decision_epoch=epoch,
            protocol=kwargs["protocol"], adapter=self.adapter,
            payload_bytes=self.payload_bytes, sample_count=self.sample_count,
            namespace=kwargs["namespace"], tape_index=int(kwargs["tape_index"]),
            deadline_monotonic=kwargs.get("deadline_monotonic"),
        )
        decision = select_weighted_shadow_ce(
            shadow,
            candidates,
            class_weights=weights,
            telemetry=self.telemetry,
            reconstructed_service=reconstructed_service,
            **common,
        )
        best_weighted = max(score.weighted_timely for score in decision.action_scores)
        ordered_weighted = sorted(
            (score.weighted_timely for score in decision.action_scores), reverse=True
        )
        self.weighted_margin_trace.append(
            float(ordered_weighted[0] - ordered_weighted[1])
        )
        self.primary_tie_count_trace.append(
            sum(abs(score.weighted_timely - best_weighted) <= 1e-12 for score in decision.action_scores)
        )
        weighted_ranking = tuple(sorted(
            range(len(decision.action_scores)),
            key=lambda index: (decision.action_scores[index].weighted_timely, -index),
            reverse=True,
        ))
        equal_ranking = tuple(sorted(
            range(len(decision.action_scores)),
            key=lambda index: (
                decision.action_scores[index].total_timely,
                -index,
            ),
            reverse=True,
        ))
        self.debt_ranking_change_trace.append(weighted_ranking != equal_ranking)
        self.calls += 1
        _telemetry_add(self.telemetry, "selector_total_seconds", time.perf_counter() - selector_started)
        return decision
