"""Parametric source timing and a gateway without private deadline information.

Independent successor to frozen V3. No empirical timing defaults, source draws,
training, legacy posterior reuse or EDF equivalence claim. See the protocol.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import hashlib
import json
from typing import Mapping

from r20_6g_tsn.research import standard_nr_kj1_explicit_timing_v3 as V3
from r20_6g_tsn.research.standard_nr_kj1_minimal_preflight_v1 import CQF_ADAPTER

R = V3.R
IDENTITY = 'KJ1_PARAMETRIC_TIMING_CAUSAL_GATEWAY_V1'
CLASSES = ('A0', 'A1', 'B0', 'B1', 'E2')
PERIODIC = {'A0': (0, 2, 0), 'A1': (1, 2, 1),
            'B0': (2, 4, 0), 'B1': (3, 4, 2)}


def nonnegative_tick(value):
    R.require(type(value) is int and value >= 0, 'nonnegative_integer_tick_required')
    return value


@dataclass(frozen=True, init=False)
class TimingLaw:
    """One exogenous law for all sources/actions; numbers are never inferred.

    Fixed class delays and a fixed assembly lead define a conditional model
    family, not a claim about measured processing distributions.
    """
    delays: tuple[tuple[str, int], ...]
    assembly_lead_ticks: int
    evidence_kind: str
    reference: str

    def __init__(self, *, delays: Mapping[str, int], assembly_lead_ticks: int,
                 evidence_kind: str, reference: str):
        R.require(isinstance(delays, Mapping) and set(delays) == set(CLASSES),
                  'complete_five_class_availability_law_required')
        values = tuple((cls, nonnegative_tick(delays[cls])) for cls in CLASSES)
        lead = nonnegative_tick(assembly_lead_ticks)
        # This kernel starts with CG installed at tick 0, not a negative-time PDU.
        R.require(lead <= R.span(0, 1, 2)[0], 'assembly_before_initial_CG_configuration')
        R.require(evidence_kind in ('technical_fixture', 'conditional_analysis'),
                  'no_automatic_measurement_or_standard_default_claim')
        R.require(isinstance(reference, str) and bool(reference.strip()), 'timing_basis_required')
        object.__setattr__(self, 'delays', values)
        object.__setattr__(self, 'assembly_lead_ticks', lead)
        object.__setattr__(self, 'evidence_kind', evidence_kind)
        object.__setattr__(self, 'reference', reference)

    def export(self):
        return dict(delays=dict(self.delays), assembly_lead_ticks=self.assembly_lead_ticks,
                    evidence_kind=self.evidence_kind, reference=self.reference,
                    field_calibrated=False)

    @property
    def digest(self):
        return hashlib.sha256(json.dumps(self.export(), sort_keys=True).encode()).hexdigest()

    def _point(self, tick):
        kind = 'technical_fixture' if self.evidence_kind == 'technical_fixture' else 'declared_model_boundary'
        return V3.TimingPoint(tick, kind, self.reference + '; law=' + self.digest)

    def availability(self, class_id, generation):
        R.require(class_id in CLASSES, 'fixed_class')
        return self._point(nonnegative_tick(generation) + dict(self.delays)[class_id])

    def assembly(self, transmit_start):
        return self._point(nonnegative_tick(transmit_start) - self.assembly_lead_ticks)


@dataclass(frozen=True)
class SourceMessage:
    ue: int
    class_id: str
    generation_tick: int
    token: str
    application: bytes

    def __post_init__(self):
        R.require(type(self.ue) is int and 0 <= self.ue < 10000, 'integer_UE_required')
        R.require(self.class_id in CLASSES, 'fixed_class')
        nonnegative_tick(self.generation_tick)
        R.require(self.generation_tick % R.MS == 0, 'inherited_source_grid_required')
        R.require(type(self.token) is str and bool(self.token), 'nonempty_source_token_required')
        R.require(isinstance(self.application, (bytes, bytearray, memoryview)), 'bytes_payload_required')
        payload = bytes(self.application)
        R.require(len(payload) == 20, 'fixed_20B_application_required')
        object.__setattr__(self, 'application', payload)
        if self.class_id != 'E2':
            owner, period, phase = PERIODIC[self.class_id]
            epoch = self.generation_tick // R.MS
            R.require(self.ue == owner and epoch >= phase and (epoch-phase) % period == 0,
                      'periodic_binding')

    @property
    def deadline_tick(self):
        return self.generation_tick + (2 if self.class_id == 'E2' else 1) * R.MS


@dataclass(frozen=True)
class _GatewayFrame:
    protocol_key: tuple[int, int, int]
    arrival: int
    eligible: int
    wire_bytes: int

    @property
    def order(self):
        return self.arrival, self.protocol_key


class CausalFifoGateway:
    """Finite cyclic FIFO service, not a full IEEE bridge implementation.

    Scheduling uses only received protocol identity, arrival and frame size.
    Token bindings exist solely to return evaluator results. They never rank
    frames, identify expired traffic or free resources on private deadlines.
    """
    def __init__(self):
        config = CQF_ADAPTER['tsn_adapter']
        self.cycle = config['cycle_ticks']
        self.frame_cap = config['per_switch_frame_count_cap']
        self.bit_cap = config['cycle_bit_budget']
        self.waiting_frames, self.waiting_bytes = 48, 4032
        self.core = self  # Narrow compatibility with the frozen dispatcher.
        self._by_token, self._by_key, self._sizes = {}, {}, {}
        self._pending, self._finishes, self._drops = {}, {}, {}
        self._arrived = set()
        self.service_log = []
        self._last_time, self._last_boundary = 0, -self.cycle

    def bind_decoded(self, token, protocol_key, application_bytes):
        R.require(type(token) is str and token and token not in self._by_token,
                  'duplicate_or_invalid_evaluator_binding')
        R.require(type(protocol_key) is tuple and len(protocol_key) == 3 and
                  all(type(x) is int and x >= 0 for x in protocol_key), 'decoded_protocol_identity_required')
        R.require(protocol_key not in self._by_key, 'duplicate_protocol_binding')
        R.require(type(application_bytes) is int and application_bytes == 20, 'fixed_payload_changed')
        self._by_token[token] = protocol_key
        self._by_key[protocol_key] = token
        self._sizes[protocol_key] = application_bytes + 64

    def add(self, evaluator_spec, gateway):
        # Do not read generation, deadline, class or anything encoded in token.
        token = evaluator_spec.message_id
        R.require(token in self._by_token, 'gateway_requires_actual_complete_decode')
        key = self._by_token[token]
        R.require(key not in self._arrived, 'duplicate_gateway_message')
        nonnegative_tick(gateway)
        R.require(gateway >= self._last_time, 'gateway_arrival_in_past')
        self.advance_to(gateway)  # Existing batch opens before same-tick arrivals.
        self._arrived.add(key)
        eligible = (gateway // self.cycle + 1) * self.cycle
        frame = _GatewayFrame(key, gateway, eligible, self._sizes[key])
        self._pending[key] = frame
        if (len(self._pending) > self.waiting_frames or
                sum(x.wire_bytes for x in self._pending.values()) > self.waiting_bytes):
            # Public key fixes simultaneous-arrival order without private IDs.
            victim = max(self._pending.values(), key=lambda x: x.order)
            self._pending.pop(victim.protocol_key)
            self._drops[victim.protocol_key] = (gateway, 'finite_FIFO_buffer_overflow')

    def advance_to(self, cutoff):
        nonnegative_tick(cutoff)
        R.require(cutoff >= self._last_time, 'gateway_time_reversal')
        while self._pending:
            boundary = max(min(x.eligible for x in self._pending.values()),
                           self._last_boundary + self.cycle)
            if boundary > cutoff:
                break
            active = sorted((x for x in self._pending.values() if x.eligible <= boundary),
                            key=lambda x: x.order)
            count = bits = 0
            for frame in active:
                if count == self.frame_cap or bits + frame.wire_bytes * 8 > self.bit_cap:
                    break
                self._pending.pop(frame.protocol_key)
                finish = boundary + self.cycle
                self._finishes[frame.protocol_key] = finish
                self.service_log.append((frame.protocol_key, boundary, finish))
                count += 1
                bits += frame.wire_bytes * 8
            self._last_boundary = boundary
        self._last_time = cutoff

    @property
    def pending(self):
        return dict(self._pending)

    @property
    def deliveries(self):
        # Frozen runtime validation filters planned finishes by actual time.
        return {self._by_key[k]: tick for k, tick in self._finishes.items()}

    @property
    def dropped(self):
        return {self._by_key[k]: value for k, value in self._drops.items()}


class _GatewayRx(V3.RxBearer):
    def __init__(self, timer_ticks, gateway):
        super().__init__(timer_ticks)
        self._gateway = gateway

    def receive(self, *args, **kwargs):
        result = super().receive(*args, **kwargs)
        for completed in result.private_completed:
            self._gateway.bind_decoded(completed.token,
                (completed.ue, completed.lcid, completed.pdcp_sn), len(completed.application_bytes))
        return result


class CausalContractRuntime(V3.ExplicitTimingRuntime):
    def __init__(self, *, law: TimingLaw, horizon_end_tick: int,
                 gateway_policy: str, mode: str, outcomes=None):
        R.require(isinstance(law, TimingLaw), 'explicit_complete_timing_law_required')
        R.require(gateway_policy == 'causal_fifo', 'explicit_causal_gateway_successor_required')
        nonnegative_tick(horizon_end_tick)
        R.require(horizon_end_tick > 0 and horizon_end_tick % R.MS == 0, 'integer_ms_horizon_required')
        plans = {f'CG:{e}:{cls}': law.assembly(R.span(e, 1, 2)[0])
                 for e in range(horizon_end_tick // R.MS) for _, cls, _ in R.periodic_owner(e)}
        super().__init__(horizon_end_tick=horizon_end_tick, cg_configuration=law._point(0),
                         cg_assemblies=plans, mode=mode, outcomes=outcomes)
        self.law = law
        self.profile['successor_identity'] = IDENTITY
        self.profile['gateway_service'] = 'causal_FIFO_no_private_deadline_pruning'
        self._cqf = CausalFifoGateway()
        self._rx = _GatewayRx(self.profile['mac_and_bearer']['t_reassembly_ticks'], self._cqf)
        self._event_sources, self._source_slots = set(), set()

    def register_sources(self, sources):
        self._ensure_live()
        R.require(not self._started, 'source_registration_after_execution_started')
        sources = tuple(sources)
        tokens, events, slots = set(self._messages), set(self._event_sources), set(self._source_slots)
        # Validate the whole supplied batch before registering any event.
        for source in sources:
            R.require(isinstance(source, SourceMessage), 'typed_source_required')
            R.require(source.token not in tokens, 'duplicate_source_token')
            R.require(source.generation_tick < self.horizon_end_tick, 'source_outside_horizon')
            slot = source.ue, source.class_id, source.generation_tick
            R.require(slot not in slots, 'duplicate_source_slot')
            if source.class_id == 'E2':
                R.require(source.ue not in events, 'one_event_per_UE_contract')
                events.add(source.ue)
            tokens.add(source.token)
            slots.add(slot)
        for source in sources:
            super().inject_message(source.ue, source.class_id, source.generation_tick, source.token,
                availability=self.law.availability(source.class_id, source.generation_tick),
                application=source.application)
        self._event_sources, self._source_slots = events, slots

    def inject_message(self, *args, **kwargs):
        raise ValueError('use_register_sources__per_message_timing_override_prohibited')

    def issue(self, grant, *, mode='new', rv=0, rnti='C'):
        R.require(isinstance(grant, R.Grant), 'typed_grant_required')
        return super().issue(grant, assembly=self.law.assembly(grant.interval[0]),
                             mode=mode, rv=rv, rnti=rnti)

    def commit_action(self, *args, **kwargs):
        # The inherited adapter supplies an arbitrary assembly keyword and was
        # built for a different observation/action model. It is not migrated.
        raise ValueError('legacy_action_adapter_unqualified__use_ControllerPort')

    def qualification(self):
        result = super().qualification()
        result.update(identity=IDENTITY, complete_parametric_timing_law=True,
                      timing_law_sha256=self.law.digest, gateway_needs_private_deadlines=False,
                      common_causal_interface_available=True, field_timing_calibrated=False,
                      full_business_comparison_ready=False,
                      business_point_and_policy_comparison_executed=False,
                      gateway='explicit independent cyclic_FIFO_successor')
        return result

    def terminal_summary(self, *, require_complete=False):
        result = super().terminal_summary(require_complete=require_complete)
        result['identity'] = IDENTITY
        return result


@dataclass(frozen=True)
class PublicTimingModel:
    law: TimingLaw
    identity: str = IDENTITY

    def birth_hypothesis(self, *, class_id, generation_tick, grant):
        """Given a HYPOTHETICAL birth, not an inferred/private source timestamp.

        Ignoring competing LCG, existing TBs and gateway queues gives earliest
        possible service, never guaranteed delivery or an exact posterior.
        """
        R.require(isinstance(grant, R.Grant), 'typed_grant_required')
        available = self.law.availability(class_id, generation_tick).tick
        assembly = self.law.assembly(grant.interval[0]).tick
        deadline = generation_tick + (2 if class_id == 'E2' else 1) * R.MS
        gateway = grant.interval[1] + R.DECODE + R.FORWARD
        cycle = CQF_ADAPTER['tsn_adapter']['cycle_ticks']
        finish = (gateway // cycle + 2) * cycle
        fresh_fits = grant.tbs >= 26  # Includes the minimum SDAP/PDCP/RLC/MAC bytes.
        time_legal = (grant.control[1] <= assembly and
                      grant.interval[0] - grant.control[1] >= R.PREP)
        return dict(hypothetical_availability=available, assembly_tick=assembly,
                    original_deadline_tick=deadline, temporal_constraints_met=time_legal,
                    ready_for_new_data=available <= assembly < deadline,
                    fresh_complete_message_fits=fresh_fits,
                    earliest_empty_gateway_completion=finish if fresh_fits else None,
                    possibly_timely=fresh_fits and time_legal and available <= assembly < deadline and finish <= deadline,
                    guaranteed_delivery=False, inferred_birth=False)


@dataclass(frozen=True)
class GrantDecision:
    grant: R.Grant
    mode: str = 'new'
    rv: int = 0


class ControllerPort:
    """Shared API isolation, not a hostile-Python security sandbox.

    No source registration/evaluator methods, private gateway queue or private
    generation fields are passed to a policy. Both rules and learners use the
    same law and feedback. Their algorithm implementations remain separate.
    """
    def __init__(self, runtime: CausalContractRuntime):
        R.require(isinstance(runtime, CausalContractRuntime), 'matching_runtime_required')
        self.__runtime = runtime
        self.model = PublicTimingModel(runtime.law)

    def observation(self):
        runtime = self.__runtime
        runtime._ensure_live()
        return copy.deepcopy(dict(identity=IDENTITY, tick=runtime.tick,
            timing_law=runtime.law.export(), reception_model=runtime.mode,
            feedback=runtime.public_records(),
            issued_grants=tuple((asdict(g), mode, rv, rnti)
                                for g, mode, rv, rnti in runtime.public_grant_history()),
            commitments=tuple((asdict(g), mode, rv, rnti)
                              for g, mode, rv, rnti in runtime.public_commitments())))

    def submit(self, grant, *, mode='new', rv=0):
        runtime = self.__runtime
        R.require(isinstance(grant, R.Grant) and grant.control[0] == runtime.tick,
                  'decision_at_actual_DCI_start_required')
        return runtime.issue(grant, mode=mode, rv=rv)

    def decide(self, policy):
        R.require(getattr(policy, 'model_identity', None) == IDENTITY,
                  'legacy_or_unbound_controller_model')
        decision = policy.decide(self.observation(), self.model)
        if isinstance(decision, GrantDecision):
            self.submit(decision.grant, mode=decision.mode, rv=decision.rv)
        elif decision is not None:
            self.submit(decision)
        return decision

