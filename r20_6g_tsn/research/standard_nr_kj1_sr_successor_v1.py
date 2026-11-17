"""Explicit minimal MAC SR successor; old bearer/runtime bytes stay frozen.

TS38.321 V19.4.0 5.4.4/5.4.5: distinguish SR and BSR, fresh pending SR,
received effective new-data grants, and actual BSR generation/transmission.
No RA recovery is supplied; true exhaustion still raises with private evidence.
"""
from __future__ import annotations
from collections import defaultdict, deque
import copy
import heapq

from r20_6g_tsn.research import standard_nr_kj1_runtime_v1 as R
from r20_6g_tsn.research.standard_nr_kj1_bearer_v1 import UeBearer

FAULT_SINK = None


class SrScopeExit(R.RuntimeScopeExit):
    def __init__(self, snapshot):
        self.snapshot = snapshot
        super().__init__('standard_SR_exhaustion_requires_unmodelled_RA__abort_not_free_recovery')


class SrBearer(UeBearer):
    def __init__(self, ue_id, prepare_ticks, *, skip_empty, owner):
        super().__init__(ue_id, prepare_ticks, skip_empty=skip_empty)
        self.owner = owner

    def trigger_bsr(self, reason, lcg=None):
        before = self.sr_pending
        super().trigger_bsr(reason, lcg)
        self.owner._audit_event(self.ue_id, 'BSR_TRIGGER', reason=reason, lcg=lcg)
        if self.sr_pending and not before:
            self.owner._sr_count[self.ue_id] = 0
            self.owner._audit_event(self.ue_id, 'NEW_PENDING_SR_COUNTER_ZERO')
        self.owner._reevaluate_sr(self.ue_id, 'BSR_trigger')

    def enqueue(self, *args, **kwargs):
        result = super().enqueue(*args, **kwargs)
        self.owner._reevaluate_sr(self.ue_id, 'data_available')
        return result

    def discard_unsubmitted(self, token):
        result = super().discard_unsubmitted(token)
        self.owner._audit_event(self.ue_id, 'DISCARD_NOTIFICATION', token=str(token), removed=result)
        self.owner._reevaluate_sr(self.ue_id, 'discard_volume_change')
        return result

    def build_new(self, *args, **kwargs):
        pending = self.sr_pending
        pdu = super().build_new(*args, **kwargs)
        if pending and not self.sr_pending:
            self.owner._cancel_sr(self.ue_id, 'actual_MAC_PDU_at_TX')
        return pdu

    def capacity_clone(self):
        # No callbacks or runtime copy. Actual assembly rules run only on this
        # isolated UE-local copy, using current data, not future source arrivals.
        clone = UeBearer(self.ue_id, self.prepare_ticks, skip_empty=self.skip_empty)
        clone.queues = {g:[copy.copy(sdu) for sdu in q] for g,q in self.queues.items()}
        clone.next_pdcp_sn = dict(self.next_pdcp_sn)
        clone.next_um_sn = dict(self.next_um_sn)
        clone.bsr_pending, clone.sr_pending = self.bsr_pending, self.sr_pending
        clone.bsr_reason, clone.last_trigger_lcg = self.bsr_reason, self.last_trigger_lcg
        clone.buffers = dict(self.buffers)
        clone.last_skip_reason = self.last_skip_reason
        return clone


class SrRuntime(R.Kj1Runtime):
    def __init__(self, **kwargs):
        self._sr_audit = defaultdict(lambda: deque(maxlen=32))
        self._received_new = {}
        self._issuing_grant = None
        self._source_meta = defaultdict(list)
        self._evaluating_sr = set()
        super().__init__(**kwargs)

    def _audit_event(self, ue, kind, **values):
        self._sr_audit[ue].append(dict(tick=self.tick, kind=kind, **values))

    def _ue(self, ue):
        if ue not in self._ues:
            self._ues[ue] = SrBearer(ue, R.PREP,
                skip_empty=self.profile['mac_and_bearer']['skip_uplink_tx_dynamic'], owner=self)
        return self._ues[ue]

    def inject_message(self, ue, class_id, generation_tick, token, application=bytes(range(20))):
        result = super().inject_message(ue, class_id, generation_tick, token, application)
        self._source_meta[ue].append(dict(token=str(token), class_id=class_id,
            generation_tick=generation_tick, deadline_tick=self._messages[token].deadline_tick))
        return result

    def issue(self, grant, *, mode='new', rv=0, rnti='C'):
        self._issuing_grant = (grant, mode, rv, rnti)
        try:
            return super().issue(grant, mode=mode, rv=rv, rnti=rnti)
        finally:
            self._issuing_grant = None

    def _push(self, tick, priority, kind, data):
        if kind == 'grant_received':
            if self._issuing_grant is None or self._issuing_grant[0].ue != data:
                raise R.RuntimeScopeExit('grant_receipt_identity_missing')
            data = self._issuing_grant[0].grant_id
        return super()._push(tick, priority, kind, data)

    @staticmethod
    def _effective_new(local, grant, mode, rnti):
        if mode != 'new' or rnti != 'C':
            return False
        old = local.buffers.get(grant.pid)
        return old is None or old.origin_rnti in ('CG','CS') or old.ndi != grant.ndi

    def _cancel_sr(self, ue, cause, grants=()):
        local = self._ue(ue)
        local.sr_pending = False
        self._sr_prohibit.pop(ue, None)
        # SR_COUNTER is reset on a fresh pending trigger, not on every report.
        self._audit_event(ue, 'SR_CANCEL', cause=cause, grants=list(grants),
                          BSR_still_pending=local.bsr_pending)

    def _reevaluate_sr(self, ue, cause):
        local = self._ue(ue)
        if not local.sr_pending or ue in self._evaluating_sr:
            return
        grants = [entry for entry in self._received_new.values()
                  if entry[0].ue == ue and entry[0].interval[0] >= self.tick]
        if not grants:
            return  # An empty queue alone is not an SR cancellation condition.
        self._evaluating_sr.add(ue)
        try:
            clone = local.capacity_clone()
            used = []
            for grant, mode, rv, rnti in sorted(grants, key=lambda e:(e[0].interval,e[0].grant_id)):
                # Physical rows/capability/LCP/headers/readiness are inherited.
                # A cached retransmission cannot transport newly queued data.
                if not self._effective_new(clone, grant, mode, rnti):
                    continue
                clone.apply_grant(grant.pid, grant.ndi, rv, grant.tbs,
                                  grant.interval[0], rnti=rnti)
                used.append(grant.grant_id)
                if not any(clone.buffer_bytes().values()):
                    self._cancel_sr(ue, 'valid_new_grants_accommodate_all:'+cause, used)
                    return
        finally:
            self._evaluating_sr.remove(ue)

    def _grant_received(self, grant_id):
        grant, mode, rv, rnti = self._issued[grant_id]
        local = self._ue(grant.ue)
        effective_new = self._effective_new(local, grant, mode, rnti)
        self._audit_event(grant.ue, 'GRANT_RECEIVED', grant_id=grant_id, mode=mode,
            effective_new=effective_new, pid=grant.pid, ndi=grant.ndi, tbs=grant.tbs)
        if effective_new:
            self._retx_bsr[grant.ue] = self.tick+self.profile['mac_and_bearer']['retx_bsr_timer_ticks']
            self._received_new[grant_id] = (grant, mode, rv, rnti)
            self._reevaluate_sr(grant.ue, 'grant_received')

    def _transmit(self, key, ue, pid, ndi, tbs, start, end, mode, rv, rnti):
        self._expire_and_timers(ue, start)
        self._reevaluate_sr(ue, 'TX_start_before_assembly')
        local = self._ue(ue)
        old = local.buffers.get(pid)
        fresh = mode != 'retx' and (rnti == 'CG' or
                (rnti == 'C' and (old is None or old.origin_rnti in ('CG','CS') or old.ndi != ndi)))
        if mode == 'retx': pdu = local.retransmit(pid, ndi, rv, tbs, start)
        else: pdu = local.apply_grant(pid, ndi, rv, tbs, start, rnti=rnti, configured_new=(rnti=='CG'))
        self._received_new.pop(key, None)
        key_pid = (ue,pid)
        new_receiver_TB = rnti=='CG' or (rnti=='C' and
            (self._receiver_ndi.get(key_pid)!=ndi or self._receiver_origin.get(key_pid) in ('CG','CS')))
        if new_receiver_TB: self._rx.harq_seen.pop(key_pid,None)
        self._receiver_ndi[key_pid]=ndi; self._receiver_origin[key_pid]=rnti
        success=self._success(key,pdu)
        self.costs['actual_PUSCH_transmissions']+=int(pdu is not None)
        if pdu is not None: self._actual_intervals.append((ue,start,end))
        # A retransmitted old BSR is not a fresh BSR-generation event.
        if fresh and pdu is not None and pdu.contains_bsr:
            self._retx_bsr[ue]=start+self.profile['mac_and_bearer']['retx_bsr_timer_ticks']
        self.trace.append((start,key,'transmit' if pdu else 'skip',len(pdu.raw) if pdu else 0))
        self._audit_event(ue,'TX',grant_id=key,mode=mode,fresh=fresh,tbs=tbs,
            transmitted=pdu is not None,remaining=local.buffer_bytes(),SR_pending=local.sr_pending)
        self._push(end+R.DECODE,20,'receive',(key,ue,pid,ndi,pdu,success,end))

    def fault_snapshot(self, ue, now):
        local=self._ue(ue)
        entries=[entry for entry in self._issued.values() if entry[0].ue==ue]
        return dict(kind='PRIVATE_OFFLINE_SR_EXHAUSTION_SNAPSHOT',ue=ue,tick=now,
            SR_counter=self._sr_count[ue],SR_limit=self.profile['mac_and_bearer']['sr_trans_max'],
            prohibit_until=self._sr_prohibit.get(ue),sr_pending=local.sr_pending,
            bsr_pending=local.bsr_pending,bsr_reason=local.bsr_reason,
            buffer_bytes=local.buffer_bytes(),retx_BSR_due=self._retx_bsr.get(ue),
            source_messages=self._source_meta[ue][-4:],
            queues={str(g):[dict(token=str(s.token),generation=s.generation_tick,deadline=s.deadline_tick,
                     offset=s.offset,total_bytes=len(s.data)) for s in q] for g,q in local.queues.items()},
            HARQ=[dict(pid=p.pid,ndi=p.ndi,tbs=p.tbs,start=p.start_tick,origin=p.origin_rnti,
                       private_refs=[list(x) for x in p.private_refs]) for p in local.buffers.values()],
            recent_grants=[dict(grant=g.__dict__,mode=m,rv=v,rnti=r) for g,m,v,r in entries[-16:]],
            recent_state_events=list(self._sr_audit[ue]),
            resource_costs=dict(self.costs),not_actor_input=True,no_free_RA=True)

    def advance(self, until):
        # Original event order and byte/PHY/CQF transitions, with only the
        # receipt/SR hooks changed. Do not silently continue a real RA branch.
        R.require(until>=self.tick,'time_reversal'); self._calendar(until)
        while self._events and self._events[0][0]<=until:
            now,_,_,kind,data=heapq.heappop(self._events);self.tick=now
            if kind=='generate':
                ue,cls,token,app,message=data
                lcid,sn=self._ue(ue).enqueue(app,lcg=1 if cls=='E2' else 0,token=token,
                    generation_tick=message.generation_tick,deadline_tick=message.deadline_tick)
                self._rx.register(ue,lcid,sn,token,message.generation_tick,message.deadline_tick)
                self._push(message.deadline_tick,5,'expire',ue)
            elif kind=='expire': self._expire_and_timers(data,now)
            elif kind=='grant_received': self._grant_received(data)
            elif kind=='cg_tx':
                ue,cls,epoch,rb=data; key=f'CG:{epoch}:{cls}'
                local=self._ue(ue);old=local.buffers.get(0);ndi=1-old.ndi if old else 0
                self.costs['CG_reserved_PRB_symbols']+=24
                self._transmit(key,ue,0,ndi,32,now,R.span(epoch,1,2)[1],'new',0,'CG')
            elif kind=='dg_tx':
                g,mode,rv,rnti=data
                self._transmit(g.grant_id,g.ue,g.pid,g.ndi,g.tbs,*g.interval,mode,rv,rnti)
            elif kind=='sr_tx':
                epoch,slot,symbol=data
                for ue,local in tuple(self._ues.items()):
                    if ue%2!=epoch%2:continue
                    sl,sym,_=self._sr_cells[(ue//2)//12]
                    if (sl,sym)!=(slot,symbol):continue
                    self._expire_and_timers(ue,now)
                    self._reevaluate_sr(ue,'before_SR_occasion')
                    if not local.sr_pending or self._sr_prohibit.get(ue,-1)>now:continue
                    overlap=any(u==ue and max(a,now)<min(b,R.span(epoch,slot,symbol,1)[1])
                                for u,a,b in self._actual_intervals)
                    if overlap:
                        self.costs['SR_PHY_suppressed']+=1;continue
                    if self._sr_count[ue]>=self.profile['mac_and_bearer']['sr_trans_max']:
                        snapshot=self.fault_snapshot(ue,now)
                        if FAULT_SINK is not None: FAULT_SINK(snapshot)
                        raise SrScopeExit(snapshot)
                    self._sr_count[ue]+=1;self._sr_prohibit[ue]=now+R.MS
                    self._audit_event(ue,'SR_SENT',counter=self._sr_count[ue])
                    self.costs['actual_positive_SR']+=1
                    self._push(R.span(epoch,slot,symbol,1)[1]+R.DECODE,20,'sr_receive',(ue,epoch))
            elif kind=='sr_receive':
                ue,epoch=data;self._public.append((now,{'ue':ue,'kind':'SR','epoch_observed':epoch}))
            elif kind=='receive':
                key,ue,pid,ndi,pdu,success,end=data
                result=self._rx.receive(ue,pid,ndi,pdu,success,now)
                public=dict(result.public);public.update(kind='PUSCH',grant_id=key,receive_tick=now)
                public['complete_protocols']=tuple((x.lcid,x.pdcp_sn) for x in result.private_completed)
                self._public.append((now,public))
                for completed in result.private_completed:
                    R.require(completed.token in self._messages,'unbound_private_application_reassembly')
                    self._push(now+R.FORWARD,30,'gateway',completed.token)
            elif kind=='gateway':self._cqf.add(self._messages[data],now)
            else:raise RuntimeError(kind)
            self._cqf.core.advance_to(now);self._rx.advance(now)
        self.tick=until;self._cqf.core.advance_to(until);self._rx.advance(until);self.ledger.retire(until)
