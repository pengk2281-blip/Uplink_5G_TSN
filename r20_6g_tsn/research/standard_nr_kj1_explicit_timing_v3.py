"""V3: protocol-driven HARQ and deterministic, failure-aware model boundaries.

See the V3 protocol and coverage report. This remains a conditional structural
kernel, not a complete NR stack or empirically calibrated deployment model.
"""
from __future__ import annotations

import copy
from dataclasses import replace
from r20_6g_tsn.research import standard_nr_kj1_explicit_timing_v2 as V2

R, B, V1 = V2.R, V2.V1.B, V2.V1
TimingPoint = V2.TimingPoint
IDENTITY = 'KJ1_EXPLICIT_AVAILABILITY_AND_ASSEMBLY_V3'


class RlcUmRx(B.RlcUmRx):
    def advance(self, now):
        # Process each actual expiration, not the time a caller happens to poll.
        # TS38.322 5.2.2.2.4: any restart belongs to that expiration instant.
        while self.timer_deadline is not None and self.timer_deadline <= now:
            expired_at = self.timer_deadline
            self.next_reassembly = max(self.next_reassembly, self.timer_trigger)
            self._advance_reassembly()
            for sn in list(self.parts):
                if sn < self.next_reassembly:
                    self.parts.pop(sn)
                    self.discarded += 1
            self.timer_deadline = None
            self._timer(expired_at)


class RxBearer(B.RxBearer):
    def receive(self, ue, pid, ndi, pdu, crc_ok, receipt_tick):
        # Supply the corrected timer entity; preserve the existing byte decoder,
        # HARQ/PDCP duplicate filtering and private application bindings.
        if crc_ok and pdu is not None:
            raw = pdu.raw if isinstance(pdu, B.TxPdu) else bytes(pdu)
            for part in B.parse_mac(raw):
                key = ue, part.lcid
                if part.kind == 'sdu' and key not in self.rlc:
                    self.rlc[key] = RlcUmRx(self.timer_ticks)
        return super().receive(ue, pid, ndi, pdu, crc_ok, receipt_tick)


class ExplicitTimingRuntime(V2.ExplicitTimingRuntime):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._fault = None
        self.profile['successor_identity'] = IDENTITY
        self._rx = RxBearer(self.profile['mac_and_bearer']['t_reassembly_ticks'])

    def _ensure_live(self):
        R.require(self._fault is None, 'runtime_failed_requires_new_instance')

    def inject_message(self, ue, class_id, generation_tick, token, *,
                       availability, application=bytes(range(20))):
        self._ensure_live()
        R.require(isinstance(application, (bytes, bytearray, memoryview)),
                  'application_must_be_bytes_like')
        payload = bytes(application)
        R.require(len(payload) == 20, 'fixed_UE_or_payload')
        # Conversion and validation precede ANY source or event registration.
        return super().inject_message(ue, class_id, generation_tick, token,
                                      availability=availability, application=payload)

    def issue(self, grant, *, assembly, mode='new', rv=0, rnti='C'):
        self._ensure_live()
        R.require(isinstance(grant, R.Grant), 'typed_grant_required')
        for field in ('epoch', 'slot', 'symbol', 'rb', 'width', 'dci_epoch', 'k2'):
            value = getattr(grant, field)
            R.require(type(value) is int and value >= 0, 'invalid_' + field)
        R.require(grant.slot in (0, 1) and grant.symbol <= 12,
                  'invalid_PUSCH_slot_or_symbol')
        R.require(grant.occasion in ('first', 'middle', 'late'), 'unknown_occasion')
        return super().issue(grant, assembly=assembly, mode=mode, rv=rv, rnti=rnti)

    @staticmethod
    def _effective_new(local, grant, mode, rnti):
        # mode is scheduler intent, not an extra bit on the NR uplink grant.
        # 38.321 5.4.2.1 explicitly treats empty C-RNTI HARQ buffers as new.
        if rnti != 'C':
            return False
        old = local.buffers.get(grant.pid)
        return old is None or old.origin_rnti in ('CG', 'CS') or old.ndi != grant.ndi

    def _assemble(self, key, ue, epoch):
        local = self._ue(ue)
        if epoch is None:
            grant, intent, rv, rnti = self._issued[key]
            pid, ndi, tbs = grant.pid, grant.ndi, grant.tbs
            start, end = grant.interval
            fresh = self._effective_new(local, grant, intent, rnti)
            mode = 'new' if fresh else 'retx'
        else:
            old = local.buffers.get(0)
            pid, ndi, tbs = 0, 1-old.ndi if old else 0, 32
            mode, intent, rv, rnti, fresh = 'new', 'configured', 0, 'CG', True
            start, end = R.span(epoch, 1, 2)
        R.require(key not in self._assembled, 'PDU_assembled_twice')
        self._expire_and_timers(ue, self.tick)
        before = local.bsr_pending, local.sr_pending, local.bsr_reason
        revision = local.bsr_revision
        pdu = local.apply_grant(pid, ndi, rv, tbs, self.tick,
                                rnti=rnti, configured_new=(rnti == 'CG'))
        after = local.bsr_pending, local.sr_pending, local.bsr_reason
        local.bsr_pending, local.sr_pending, local.bsr_reason = before
        if pdu is not None:
            pdu = replace(pdu, start_tick=start)
            local.buffers[pid] = pdu
        self._assembled[key] = V1.FrozenAssembly(ue, pid, ndi, tbs, start, end, mode, rv,
                                                 rnti, pdu, revision, after, fresh)
        self._received_new.pop(key, None)
        if fresh and pdu is not None and pdu.contains_bsr:
            self._restart_retx_bsr(ue)
        self.timing_audit.append(dict(event='ASSEMBLY', key=key, tick=self.tick,
            transmit_tick=start, nonempty=pdu is not None,
            scheduler_intent=intent, actual_harq_operation=mode))

    def advance(self, until):
        self._ensure_live()
        # Invalid caller time is a rejected request, not a partially run model.
        R.require(type(until) is int and self.tick <= until <= self.horizon_end_tick,
                  'time_reversal_or_horizon_exceeded')
        try:
            return super().advance(until)
        except Exception as error:
            self._fault = dict(tick=self.tick, type=type(error).__name__, reason=str(error))
            raise

    def public_records(self, decision_tick=None):
        return copy.deepcopy(super().public_records(decision_tick))

    def validation(self):
        self._ensure_live()
        return super().validation()

    def qualification(self):
        result = super().qualification()
        result.update(identity=IDENTITY, runtime_valid=self._fault is None,
                      harq_operation='C-RNTI buffer and NDI determine new/retx; mode is intent')
        return result

    def terminal_summary(self, *, require_complete=False):
        if self._fault is not None:
            R.require(not require_complete, 'failed_runtime_not_complete')
            return dict(identity=IDENTITY, tick=self.tick, complete=False,
                registered_source_count=len(self._messages), classes=None,
                fault=copy.deepcopy(self._fault), qualification=self.qualification())
        result = super().terminal_summary(require_complete=require_complete)
        result.update(identity=IDENTITY, fault=None,
                      completion_scope='original_deadline_settlement_not_all_queues_drained')
        return result
