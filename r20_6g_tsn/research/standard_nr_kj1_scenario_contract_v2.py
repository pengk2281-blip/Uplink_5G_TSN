"""Explicit endpoint/source contracts for the conditional K-J1 successor.

No calibrated business point, source sampling, old-policy migration or training.
The frozen predecessor remains an independently reproducible reference.
"""
from __future__ import annotations

import copy
from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import json

from r20_6g_tsn.research import standard_nr_kj1_causal_contract_v1 as C

R, B = C.R, C.V3.B
IDENTITY = 'KJ1_EXPLICIT_ENDPOINT_AND_SOURCE_CONTRACT_V2'
CYCLE = C.CQF_ADAPTER['tsn_adapter']['cycle_ticks']
PDCP_REORDERING_MS = (0, 1, 2, 4, 5, 8, 10, 15, 20, 30, 40, 50, 60, 80, 100,
                      120, 140, 160, 180, 200, 220, 240, 260, 280, 300, 500, 750,
                      1000, 1250, 1500, 1750, 2000, 2250, 2500, 2750, 3000)
EXPECTED_COUNTS = dict(A0=500, A1=500, B0=250, B1=250, E2=10000)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def ethernet_record_cost(application_bytes):
    """Untagged Ethernet client record, no added IP/UDP/application headers.

    Byte-times include preamble/SFD and IFG; this is not a serialized codec.
    Changing encapsulation requires a different contract and byte accounting.
    """
    R.require(type(application_bytes) is int and 0 < application_bytes <= 1500,
              'Ethernet_client_record_size')
    frame = max(64, 14 + application_bytes + 4)
    return dict(client_bytes=application_bytes, mac_header_bytes=14, fcs_bytes=4,
                padding_bytes=frame-14-application_bytes-4, frame_bytes=frame,
                preamble_sfd_bytes=8, ifg_byte_times=12, wire_byte_times=frame+20)


@dataclass(frozen=True)
class EndpointContract:
    source_scope: str
    initial_state: str
    clock_model: str
    gateway_phase_ticks: int
    completion_semantics: str
    encapsulation: str
    pdcp_delivery: str
    pdcp_reordering_ms: int | None  # Explicit None means infinity, not unknown.
    reference: str

    def __post_init__(self):
        R.require(self.source_scope in ('technical_subset', 'complete_finite_burst'), 'explicit_source_scope')
        R.require(self.initial_state == 'connected_empty_preconfigured', 'unsupported_initial_state')
        R.require(self.clock_model == 'single_reference_clock', 'unmodelled_clock_error')
        R.require(type(self.gateway_phase_ticks) is int and 0 <= self.gateway_phase_ticks < CYCLE,
                  'explicit_phase_within_cycle')
        R.require(self.completion_semantics == 'cycle_end_accounting', 'exact_wire_completion_not_implemented')
        R.require(self.encapsulation == 'untagged_ethernet_record', 'unmodelled_encapsulation')
        R.require(self.pdcp_delivery == 'out_of_order', 'in_order_PDCP_not_implemented')
        R.require(self.pdcp_reordering_ms is None or
                  type(self.pdcp_reordering_ms) is int and self.pdcp_reordering_ms in PDCP_REORDERING_MS,
                  'standard_enumerated_PDCP_reordering_timer_required')
        R.require(isinstance(self.reference, str) and self.reference.strip(), 'endpoint_basis_required')

    def export(self):
        return asdict(self)

    @property
    def digest(self):
        return fingerprint(self.export())


def complete_source_receipt(sources, horizon_end_tick):
    """Offline structural validation, not proof of random sampling or calibration."""
    sources = tuple(sources)
    R.require(len(sources) == 11500, 'complete_11500_source_denominator_required')
    R.require(all(isinstance(s, C.SourceMessage) for s in sources), 'typed_source_required')
    R.require(len({s.token for s in sources}) == len(sources), 'duplicate_source_token')
    counts = Counter(s.class_id for s in sources)
    R.require(dict(counts) == EXPECTED_COUNTS, 'complete_five_class_counts_required')
    events = [s for s in sources if s.class_id == 'E2']
    R.require({s.ue for s in events} == set(range(10000)), 'complete_event_UE_coverage_required')
    # The inherited normalized Beta grid has EXACTLY zero endpoint weights.
    R.require(all(1 <= s.generation_tick // R.MS <= 998 for s in events), 'outside_positive_Beta_grid_support')
    for cls, (owner, period, phase) in C.PERIODIC.items():
        actual = {(s.ue, s.generation_tick) for s in sources if s.class_id == cls}
        expected = {(owner, epoch*R.MS) for epoch in range(phase, 1000, period)}
        R.require(actual == expected, 'complete_periodic_schedule_required:' + cls)
    last_deadline = max(s.deadline_tick for s in sources)
    R.require(type(horizon_end_tick) is int and horizon_end_tick >= last_deadline,
              'horizon_before_original_deadline')
    rows = [dict(ue=s.ue, class_id=s.class_id, generation=s.generation_tick,
                 deadline=s.deadline_tick, token=s.token, application=s.application.hex())
            for s in sorted(sources, key=lambda x: (x.ue, x.class_id, x.generation_tick))]
    return dict(counts=dict(counts), messages=11500, source_sha256=fingerprint(rows),
                last_original_deadline_tick=last_deadline, stochastic_origin_verified=False,
                meaning='complete structural source contract only; not a business performance result')


class PdcpOutOfOrderWindow:
    """TS38.323 5.2.2.1/.2 in the declared initial COUNT=0, no-wrap domain.

    Each bearer has at most 2048 registered messages, hence SN == COUNT and
    no HFN ambiguity can occur. Crypto/header compression are outside scope.
    """
    def __init__(self, timer_ticks):
        R.require(timer_ticks is None or type(timer_ticks) is int and timer_ticks >= 0, 'explicit_PDCP_timer')
        self.duration = timer_ticks
        self.rx_deliv = self.rx_next = self.rx_reord = 0
        self.received = set()
        self.timer_deadline = None
        self.timer_running = False
        self.tick = 0
        self.discarded = 0

    def _contiguous(self):
        while self.rx_deliv in self.received:
            self.received.remove(self.rx_deliv)
            self.rx_deliv += 1

    def _start_if_gap(self, now):
        if not self.timer_running and self.rx_deliv < self.rx_next:
            self.rx_reord = self.rx_next
            self.timer_running = True
            self.timer_deadline = None if self.duration is None else now + self.duration

    def advance(self, now):
        C.nonnegative_tick(now)
        R.require(now >= self.tick, 'PDCP_time_reversal')
        while self.timer_running and self.timer_deadline is not None and self.timer_deadline <= now:
            expired_at = self.timer_deadline
            self.rx_deliv = self.rx_reord
            self.received = {sn for sn in self.received if sn >= self.rx_deliv}
            self._contiguous()
            self.timer_deadline = None
            self.timer_running = False
            self._start_if_gap(expired_at)
        self.tick = now

    def receive(self, sn, now):
        R.require(type(sn) is int and 0 <= sn < 2048, 'PDCP_no_wrap_half_window_scope')
        self.advance(now)
        if sn < self.rx_deliv or sn in self.received:
            self.discarded += 1
            return False
        self.received.add(sn)
        self.rx_next = max(self.rx_next, sn+1)
        if sn == self.rx_deliv:
            self._contiguous()
        if self.timer_running and self.rx_deliv >= self.rx_reord:
            self.timer_deadline = None
            self.timer_running = False
        self._start_if_gap(now)
        self.advance(now)  # A configured ms0 expires at this same model instant.
        return True  # Out-of-order upper delivery; expiry never delivers it twice.


class ProfiledGateway(C.CausalFifoGateway):
    def __init__(self, endpoints):
        super().__init__()
        self.phase = endpoints.gateway_phase_ticks
        self._last_boundary = self.phase - self.cycle

    def bind_decoded(self, token, protocol_key, application_bytes):
        super().bind_decoded(token, protocol_key, application_bytes)
        self._sizes[protocol_key] = ethernet_record_cost(application_bytes)['wire_byte_times']

    def add(self, evaluator_spec, gateway):
        token = evaluator_spec.message_id
        R.require(token in self._by_token, 'gateway_requires_actual_complete_decode')
        key = self._by_token[token]
        R.require(key not in self._arrived, 'duplicate_gateway_message')
        C.nonnegative_tick(gateway)
        R.require(gateway >= self._last_time, 'gateway_arrival_in_past')
        self.advance_to(gateway)
        self._arrived.add(key)
        eligible = self.phase + ((gateway-self.phase)//self.cycle+1)*self.cycle
        self._pending[key] = C._GatewayFrame(key, gateway, eligible, self._sizes[key])
        if (len(self._pending) > self.waiting_frames or
                sum(x.wire_bytes for x in self._pending.values()) > self.waiting_bytes):
            victim = max(self._pending.values(), key=lambda x: x.order)
            self._pending.pop(victim.protocol_key)
            self._drops[victim.protocol_key] = (gateway, 'finite_FIFO_buffer_overflow')


class ProfiledRx(C.V3.RxBearer):
    def __init__(self, timer_ticks, gateway, endpoints):
        super().__init__(timer_ticks)
        self.gateway = gateway
        self.pdcp_duration = (None if endpoints.pdcp_reordering_ms is None
                              else endpoints.pdcp_reordering_ms * R.MS)
        self.pdcp_windows = {}

    def advance(self, now):
        super().advance(now)
        for window in self.pdcp_windows.values():
            window.advance(now)

    def receive(self, *args, **kwargs):
        result = super().receive(*args, **kwargs)
        completed = []
        # The dispatcher's signature is (ue, pid, ndi, pdu, crc_ok, receipt_tick).
        now = args[5] if len(args) > 5 else kwargs['receipt_tick']
        for message in result.private_completed:
            key = message.ue, message.lcid
            if key not in self.pdcp_windows:
                self.pdcp_windows[key] = PdcpOutOfOrderWindow(self.pdcp_duration)
            if self.pdcp_windows[key].receive(message.pdcp_sn, now):
                completed.append(message)
                self.gateway.bind_decoded(message.token, (*key, message.pdcp_sn),
                                          len(message.application_bytes))
        return B.RxResult(result.public, tuple(completed))


class ScenarioRuntime(C.CausalContractRuntime):
    def __init__(self, *, endpoints: EndpointContract, **kwargs):
        R.require(isinstance(endpoints, EndpointContract), 'explicit_endpoint_contract_required')
        super().__init__(**kwargs)
        self.endpoints = endpoints
        self._source_receipt = None
        self._bearer_source_counts = Counter()
        self.profile['successor_identity'] = IDENTITY
        self.profile['effective_endpoint_contract'] = endpoints.export()
        self.profile['research_ue_capability_profile']['processing_timing_identity'] = (
            'N2 is DCI-to-PUSCH only; availability and assembly follow the explicit TimingLaw')
        self.profile['unchanged_parent_scope']['CQF'] = (
            'explicit phase cyclic FIFO; no private deadline pruning; raw untagged record framing')
        self.profile['mac_and_bearer']['receiver_delivery'] = (
            'outOfOrderDelivery with explicit PDCP t-Reordering and no-wrap receive window')
        self.profile['mac_and_bearer']['header_compression'] = 'notUsed'
        self._cqf = ProfiledGateway(endpoints)
        self._rx = ProfiledRx(self.profile['mac_and_bearer']['t_reassembly_ticks'], self._cqf, endpoints)

    def register_sources(self, sources):
        self._ensure_live()
        R.require(not self._started, 'source_registration_after_execution_started')
        sources = tuple(sources)
        R.require(all(isinstance(s, C.SourceMessage) for s in sources), 'typed_source_required')
        counts = self._bearer_source_counts + Counter((s.ue, s.class_id) for s in sources)
        R.require(all(n <= 2048 for n in counts.values()), 'PDCP_no_wrap_source_scope')
        receipt = None
        if self.endpoints.source_scope == 'complete_finite_burst':
            R.require(not self._messages, 'complete_source_must_be_one_atomic_batch')
            receipt = complete_source_receipt(sources, self.horizon_end_tick)
        super().register_sources(sources)
        self._bearer_source_counts = counts
        self._source_receipt = receipt

    def _calendar(self, until):
        # The predecessor queued/counts a whole extra epoch at an exact horizon.
        return super()._calendar(min(until, self.horizon_end_tick-1))

    def advance(self, until):
        if self.endpoints.source_scope == 'complete_finite_burst':
            R.require(self._source_receipt is not None, 'complete_source_not_registered')
        return super().advance(until)

    def qualification(self):
        result = super().qualification()
        result.update(identity=IDENTITY, endpoint_contract_sha256=self.endpoints.digest,
                      complete_source_registered=self._source_receipt is not None,
                      gateway_phase_explicit=True, receiver_PDCP_window_and_timer=True,
                      completion_semantics=self.endpoints.completion_semantics,
                      physical_last_bit_time_modelled=False,
                      empirical_scenario_validated=False, full_business_comparison_ready=False)
        return result

    def terminal_summary(self, *, require_complete=False):
        if require_complete and self.endpoints.source_scope == 'complete_finite_burst':
            R.require(self._source_receipt is not None, 'complete_source_not_registered')
        result = super().terminal_summary(require_complete=require_complete)
        result.update(identity=IDENTITY, source_scope=self.endpoints.source_scope,
                      source_contract=copy.deepcopy(self._source_receipt),
                      endpoint_metric='original_deadline_vs_cycle_end_accounting; not measured physical lateness')
        return result


@dataclass(frozen=True)
class PublicTimingModel:
    law: C.TimingLaw
    endpoints: EndpointContract
    identity: str = IDENTITY

    def birth_hypothesis(self, **kwargs):
        row = C.PublicTimingModel(self.law).birth_hypothesis(**kwargs)
        grant = kwargs['grant']
        phase = self.endpoints.gateway_phase_ticks
        gateway = grant.interval[1] + R.DECODE + R.FORWARD
        finish = phase + ((gateway-phase)//CYCLE+2)*CYCLE
        row['gateway_phase_ticks'] = phase
        row['completion_semantics'] = self.endpoints.completion_semantics
        row['earliest_empty_gateway_completion'] = finish if row['fresh_complete_message_fits'] else None
        row['possibly_timely'] = (row['fresh_complete_message_fits'] and row['temporal_constraints_met']
            and row['ready_for_new_data'] and finish <= row['original_deadline_tick'])
        return row


class ControllerPort(C.ControllerPort):
    def __init__(self, runtime):
        R.require(isinstance(runtime, ScenarioRuntime), 'matching_scenario_runtime_required')
        super().__init__(runtime)
        self.model = PublicTimingModel(runtime.law, runtime.endpoints)

    def observation(self):
        result = super().observation()
        result.update(identity=IDENTITY, endpoint_contract=self.model.endpoints.export())
        return result

    def decide(self, policy):
        R.require(getattr(policy, 'model_identity', None) == IDENTITY, 'legacy_or_unbound_controller_model')
        decision = policy.decide(self.observation(), self.model)
        if isinstance(decision, C.GrantDecision):
            self.submit(decision.grant, mode=decision.mode, rv=decision.rv)
        elif decision is not None:
            self.submit(decision)
        return decision
