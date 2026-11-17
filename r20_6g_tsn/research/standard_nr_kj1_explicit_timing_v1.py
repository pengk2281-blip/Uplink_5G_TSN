"""Independent K-J1 successor with explicit L2 release and PDU assembly times.

Application deadlines retain their original origin. Availability and assembly
are required inputs, never inferred from N2. prepare_ticks=0 below only removes
the old extra gate *after explicit L2 release*; it supplies no application delay.
The frozen bearer, fine resource ledger, receiver and CQF are reused unchanged.
No source tapes, policies, learning or business experiments run on import.
"""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass, replace
import hashlib
import heapq
import json

from r20_6g_tsn.research import standard_nr_kj1_bearer_v1 as B
from r20_6g_tsn.research import standard_nr_kj1_fine_dg_v1 as F
from r20_6g_tsn.research import standard_nr_kj1_runtime_v1 as R
from r20_6g_tsn.research import standard_nr_kj1_sr_successor_v1 as S


IDENTITY = 'KJ1_EXPLICIT_AVAILABILITY_AND_ASSEMBLY_V1'
EVIDENCE_KINDS = frozenset(('technical_fixture', 'measurement',
                            'implementation_trace', 'declared_model_boundary'))


@dataclass(frozen=True)
class TimingPoint:
    tick: int
    evidence_kind: str
    reference: str

    def __post_init__(self):
        R.require(type(self.tick) is int and self.tick >= 0, 'invalid_timing_tick')
        R.require(self.evidence_kind in EVIDENCE_KINDS, 'invalid_timing_evidence_kind')
        R.require(isinstance(self.reference, str) and bool(self.reference.strip()),
                  'timing_source_required')


@dataclass(frozen=True)
class FrozenAssembly:
    ue: int
    pid: int
    ndi: int
    tbs: int
    start: int
    end: int
    mode: str
    rv: int
    rnti: str
    pdu: B.TxPdu | None
    bsr_revision: int
    flags_after_assembly: tuple
    fresh: bool


class ExplicitBearer(S.SrBearer):
    def __init__(self, ue_id, *, owner):
        self.bsr_revision = 0
        super().__init__(ue_id, 0,
                         skip_empty=owner.profile['mac_and_bearer']['skip_uplink_tx_dynamic'],
                         owner=owner)

    def trigger_bsr(self, reason, lcg=None):
        self.bsr_revision += 1
        return super().trigger_bsr(reason, lcg)

    def build_new(self, *args, **kwargs):
        # Cancellation is committed at actual TX, not at the assembly snapshot.
        return B.UeBearer.build_new(self, *args, **kwargs)


class ExplicitTimingRuntime(S.SrRuntime):
    def __init__(self, *, horizon_end_tick: int, cg_configuration: TimingPoint,
                 cg_assemblies: dict[str, TimingPoint], mode: str, outcomes=None):
        R.require(type(horizon_end_tick) is int and horizon_end_tick > 0
                  and horizon_end_tick % R.MS == 0, 'whole_ms_horizon_required')
        R.require(isinstance(cg_configuration, TimingPoint), 'CG_configuration_time_required')
        R.require(mode in ('EXPLICIT_TECHNICAL', 'IDEAL_STRUCTURE'),
                  'explicit_reception_branch_required')
        # New protocol binds this profile directly. Do not replace the frozen
        # global loader to work around its historical goals.md pathname binding.
        self.profile = json.loads(R.PROFILE.read_text(encoding='utf-8'))
        R.require(hashlib.sha256(R.PARENT.read_bytes()).hexdigest()
                  == self.profile['bindings']['parent_design_sha256'], 'parent_profile_changed')
        self.parent = json.loads(R.PARENT.read_text(encoding='utf-8'))
        self.profile['successor_identity'] = IDENTITY
        self.profile['research_ue_capability_profile']['generation_preparation_ticks'] = None
        self.horizon_end_tick = horizon_end_tick
        self.mode, self.outcomes = mode, dict(outcomes or {})
        self.ledger = F.FineLedger(self.parent, self.profile)
        self._rx = B.RxBearer(self.profile['mac_and_bearer']['t_reassembly_ticks'])
        self._cqf = R.BoundedCqfFixture()
        self._ues, self._messages, self._issued = {}, {}, {}
        self._events, self._public, self._actual_intervals = [], [], []
        self._sequence, self.tick, self._calendar_until = 0, 0, -1
        self._sr_count, self._sr_prohibit, self._retx_bsr = Counter(), {}, {}
        self._expired, self._receiver_ndi, self._receiver_origin = set(), {}, {}
        self._sr_audit = defaultdict(lambda: deque(maxlen=32))
        self._received_new, self._issuing_grant = {}, None
        self._source_meta, self._evaluating_sr = defaultdict(list), set()
        self._sr_cells = [(x['slot'], s, rb) for x in self.parent['SR']['ranges']
                          for s in x['symbols']
                          for rb in range(x['PRB_inclusive'][0], x['PRB_inclusive'][1]+1)]
        self.costs, self.trace, self.timing_audit = Counter(), [], []
        self._availability, self._assembly_plans, self._assembled = {}, {}, {}
        self._started = False
        expected = {}
        for epoch in range(horizon_end_tick // R.MS):
            for ue, cls, _ in R.periodic_owner(epoch):
                expected[f'CG:{epoch}:{cls}'] = (ue, epoch)
        R.require(set(cg_assemblies) == set(expected), 'complete_CG_assembly_plan_required')
        for key, (ue, epoch) in expected.items():
            point = cg_assemblies[key]
            start, _ = R.span(epoch, 1, 2)
            R.require(isinstance(point, TimingPoint), 'CG_assembly_time_required')
            R.require(cg_configuration.tick <= point.tick <= start,
                      'CG_assembly_outside_valid_grant_interval')
            self._assembly_plans[key] = point
            self._push(point.tick, 9, 'assemble', (key, ue, epoch))

    def _ue(self, ue):
        if ue not in self._ues:
            self._ues[ue] = ExplicitBearer(ue, owner=self)
        return self._ues[ue]

    def inject_message(self, ue, class_id, generation_tick, token, *,
                       availability: TimingPoint, application=bytes(range(20))):
        R.require(not self._started, 'source_registration_after_execution_started')
        R.require(isinstance(availability, TimingPoint), 'explicit_availability_required')
        R.require(type(generation_tick) is int and generation_tick >= 0
                  and availability.tick >= generation_tick, 'availability_before_application')
        R.require(0 <= ue < 10000 and len(application) == 20, 'fixed_UE_or_payload')
        R.require(class_id in ('A0', 'A1', 'B0', 'B1', 'E2'), 'fixed_class')
        R.require(token not in self._messages, 'duplicate_source_token')
        if class_id != 'E2':
            owner, period, phase = {'A0': (0, 2, 0), 'A1': (1, 2, 1),
                                    'B0': (2, 4, 0), 'B1': (3, 4, 2)}[class_id]
            R.require(ue == owner and generation_tick % R.MS == 0
                      and (generation_tick // R.MS-phase) % period == 0, 'periodic_binding')
        deadline = generation_tick + (2 if class_id == 'E2' else 1)*R.MS
        R.require(generation_tick < self.horizon_end_tick, 'source_outside_horizon')
        message = R.spec(str(token), generation_tick, deadline, class_id)
        self._messages[token], self._availability[token] = message, availability
        self._source_meta[ue].append(dict(token=str(token), class_id=class_id,
                                        generation_tick=generation_tick, deadline_tick=deadline))
        self._push(generation_tick, 0, 'application', (ue, token))
        self._push(availability.tick, 1, 'available',
                   (ue, class_id, token, bytes(application), message))

    def issue(self, grant, *, assembly: TimingPoint, mode='new', rv=0, rnti='C'):
        R.require(isinstance(assembly, TimingPoint), 'explicit_assembly_required')
        R.require(grant.control[1] <= assembly.tick <= grant.interval[0],
                  'assembly_outside_grant_to_TX_interval')
        R.require(grant.interval[1] <= self.horizon_end_tick, 'grant_outside_horizon')
        super().issue(grant, mode=mode, rv=rv, rnti=rnti)
        self._assembly_plans[grant.grant_id] = assembly
        self._push(assembly.tick, 9, 'assemble', (grant.grant_id, grant.ue, None))

    def commit_action(self, action, *, assembly=None):
        if action.kind in ('advance', 'wait', 'idle', 'close'):
            return self.advance(dict(action.payload).get('next_tick', self.tick+1))
        fields = dict(action.payload)
        mode, rv = fields.pop('mode', 'new'), fields.pop('rv', 0)
        fields.pop('ue', None)
        fields['ue'] = action.ue_ids[0]
        return self.issue(R.Grant(**fields), assembly=assembly, mode=mode, rv=rv)

    def _reevaluate_sr(self, ue, cause):
        local = self._ue(ue)
        if not local.sr_pending or ue in self._evaluating_sr:
            return
        # A PDU already assembled cannot accommodate later data, even if its
        # physical transmission is still in the future.
        entries = [e for key, e in self._received_new.items() if e[0].ue == ue
                   and key in self._assembly_plans
                   and self._assembly_plans[key].tick >= self.tick
                   and key not in self._assembled]
        self._evaluating_sr.add(ue)
        try:
            clone, used = local.capacity_clone(), []
            for grant, mode, rv, rnti in sorted(entries, key=lambda e:
                    (self._assembly_plans[e[0].grant_id].tick, e[0].interval, e[0].grant_id)):
                if not self._effective_new(clone, grant, mode, rnti):
                    continue
                clone.apply_grant(grant.pid, grant.ndi, rv, grant.tbs,
                                  self._assembly_plans[grant.grant_id].tick, rnti=rnti)
                used.append(grant.grant_id)
                if not any(clone.buffer_bytes().values()):
                    self._cancel_sr(ue, 'valid_unassembled_grants_accommodate_all:'+cause, used)
                    return
        finally:
            self._evaluating_sr.remove(ue)

    def _assemble(self, key, ue, epoch):
        local = self._ue(ue)
        if epoch is None:
            grant, mode, rv, rnti = self._issued[key]
            pid, ndi, tbs = grant.pid, grant.ndi, grant.tbs
            start, end = grant.interval
        else:
            old = local.buffers.get(0)
            pid, ndi, tbs = 0, 1-old.ndi if old else 0, 32
            mode, rv, rnti = 'new', 0, 'CG'
            start, end = R.span(epoch, 1, 2)
        R.require(key not in self._assembled, 'PDU_assembled_twice')
        self._expire_and_timers(ue, self.tick)
        before = local.bsr_pending, local.sr_pending, local.bsr_reason
        revision = local.bsr_revision
        old = local.buffers.get(pid)
        fresh = mode != 'retx' and (rnti == 'CG' or rnti == 'C' and
                    (old is None or old.origin_rnti in ('CG', 'CS') or old.ndi != ndi))
        if mode == 'retx':
            pdu = local.retransmit(pid, ndi, rv, tbs, self.tick)
        else:
            pdu = local.apply_grant(pid, ndi, rv, tbs, self.tick,
                                    rnti=rnti, configured_new=(rnti == 'CG'))
        after = local.bsr_pending, local.sr_pending, local.bsr_reason
        local.bsr_pending, local.sr_pending, local.bsr_reason = before
        if pdu is not None:
            pdu = replace(pdu, start_tick=start)
            local.buffers[pid] = pdu
        self._assembled[key] = FrozenAssembly(ue, pid, ndi, tbs, start, end, mode, rv,
                                               rnti, pdu, revision, after, fresh)
        self._received_new.pop(key, None)
        self.timing_audit.append(dict(event='ASSEMBLY', key=key, tick=self.tick,
                                      transmit_tick=start, nonempty=pdu is not None))

    def _transmit_frozen(self, key):
        R.require(key in self._assembled, 'TX_without_registered_assembly')
        a = self._assembled[key]
        R.require(self.tick == a.start, 'TX_time_mismatch')
        local = self._ue(a.ue)
        self._expire_and_timers(a.ue, self.tick)
        if a.mode != 'retx' and local.bsr_revision == a.bsr_revision:
            local.bsr_pending, local.sr_pending, local.bsr_reason = a.flags_after_assembly
            if not local.sr_pending:
                self._cancel_sr(a.ue, 'frozen_MAC_PDU_at_TX')
        key_pid = a.ue, a.pid
        new_tb = a.rnti == 'CG' or a.rnti == 'C' and (
            self._receiver_ndi.get(key_pid) != a.ndi
            or self._receiver_origin.get(key_pid) in ('CG', 'CS'))
        if new_tb:
            self._rx.harq_seen.pop(key_pid, None)
        self._receiver_ndi[key_pid], self._receiver_origin[key_pid] = a.ndi, a.rnti
        success = self._success(key, a.pdu)
        self.costs['actual_PUSCH_transmissions'] += int(a.pdu is not None)
        if a.pdu is not None:
            self._actual_intervals.append((a.ue, a.start, a.end))
        if a.fresh and a.pdu is not None and a.pdu.contains_bsr:
            self._retx_bsr[a.ue] = a.start+self.profile['mac_and_bearer']['retx_bsr_timer_ticks']
        self.trace.append((a.start, key, 'transmit' if a.pdu else 'skip',
                           len(a.pdu.raw) if a.pdu else 0))
        self._push(a.end+R.DECODE, 20, 'receive',
                   (key, a.ue, a.pid, a.ndi, a.pdu, success, a.end))

    def advance(self, until):
        R.require(type(until) is int and self.tick <= until <= self.horizon_end_tick,
                  'time_reversal_or_horizon_exceeded')
        self._started = True
        self._calendar(until)
        while self._events and self._events[0][0] <= until:
            now, _, _, kind, data = heapq.heappop(self._events)
            self.tick = now
            if kind == 'application':
                ue, token = data
                self._push(self._messages[token].deadline_tick, 5, 'expire', ue)
            elif kind == 'available':
                ue, cls, token, app, message = data
                expired = now >= message.deadline_tick
                self.timing_audit.append(dict(event='L2_AVAILABLE', tick=now,
                                              token=str(token), expired=expired))
                if expired:
                    self._expired.add(token)
                else:
                    lcid, sn = self._ue(ue).enqueue(app, lcg=1 if cls == 'E2' else 0,
                        token=token, generation_tick=message.generation_tick,
                        deadline_tick=message.deadline_tick)
                    self._rx.register(ue, lcid, sn, token, message.generation_tick, message.deadline_tick)
            elif kind == 'assemble':
                self._assemble(*data)
            elif kind == 'expire':
                self._expire_and_timers(data, now)
            elif kind == 'grant_received':
                self._grant_received(data)
            elif kind == 'cg_tx':
                ue, cls, epoch, _ = data
                self.costs['CG_reserved_PRB_symbols'] += 24
                self._transmit_frozen(f'CG:{epoch}:{cls}')
            elif kind == 'dg_tx':
                self._transmit_frozen(data[0].grant_id)
            elif kind == 'sr_tx':
                epoch, slot, symbol = data
                for ue, local in tuple(self._ues.items()):
                    if ue % 2 != epoch % 2:
                        continue
                    sl, sym, _ = self._sr_cells[(ue//2)//12]
                    if (sl, sym) != (slot, symbol):
                        continue
                    self._expire_and_timers(ue, now)
                    self._reevaluate_sr(ue, 'before_SR_occasion')
                    if not local.sr_pending or self._sr_prohibit.get(ue, -1) > now:
                        continue
                    sr_end = R.span(epoch, slot, symbol, 1)[1]
                    if any(u == ue and max(a, now) < min(b, sr_end)
                           for u, a, b in self._actual_intervals):
                        self.costs['SR_PHY_suppressed'] += 1
                        continue
                    if self._sr_count[ue] >= self.profile['mac_and_bearer']['sr_trans_max']:
                        raise S.SrScopeExit(self.fault_snapshot(ue, now))
                    self._sr_count[ue] += 1
                    self._sr_prohibit[ue] = now+R.MS
                    self._audit_event(ue, 'SR_SENT', counter=self._sr_count[ue])
                    self.costs['actual_positive_SR'] += 1
                    self._push(sr_end+R.DECODE, 20, 'sr_receive', (ue, epoch))
            elif kind == 'sr_receive':
                ue, epoch = data
                self._public.append((now, {'ue': ue, 'kind': 'SR', 'epoch_observed': epoch}))
            elif kind == 'receive':
                key, ue, pid, ndi, pdu, success, _ = data
                result = self._rx.receive(ue, pid, ndi, pdu, success, now)
                public = dict(result.public)
                public.update(kind='PUSCH', grant_id=key, receive_tick=now,
                              complete_protocols=tuple((x.lcid, x.pdcp_sn) for x in result.private_completed))
                self._public.append((now, public))
                for completed in result.private_completed:
                    R.require(completed.token in self._messages, 'unbound_private_application_reassembly')
                    self._push(now+R.FORWARD, 30, 'gateway', completed.token)
            elif kind == 'gateway':
                self._cqf.add(self._messages[data], now)
            else:
                raise RuntimeError(kind)
            self._cqf.core.advance_to(now)
            self._rx.advance(now)
        self.tick = until
        self._cqf.core.advance_to(until)
        self._rx.advance(until)
        self.ledger.retire(until)
