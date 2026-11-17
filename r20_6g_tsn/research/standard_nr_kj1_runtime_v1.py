"""Shared K-J1 byte bearer/calendar adapter, isolated from its public actors.

No source traffic generator or business runner is provided. Tests inject a few
explicit messages/outcomes. The ideal branch is a declared research boundary.
"""
from __future__ import annotations
from dataclasses import replace
import heapq
import json
from pathlib import Path
import hashlib
from collections import Counter

from r20_6g_tsn.research.standard_nr_kj1_bearer_v1 import UeBearer, RxBearer, TxPdu
from r20_6g_tsn.research.standard_nr_kj1_minimal_preflight_v1 import (
    Grant, FixtureCapability, BoundedCqfFixture, spec, span, MS, SLOT, PREP, DECODE, FORWARD,
    require, NotQualified, ROOT, PARENT, PARENT_SHA)
from r20_6g_tsn.research.standard_nr_kj1_cg_guard_preflight_v1 import CgProtectedTechnicalLedger

PROFILE = ROOT/'r20_6g_tsn/configs/standard_nr_kj1_model_profile_v1.json'


def load_profile():
    result=json.loads(PROFILE.read_text(encoding='utf-8'))
    assert hashlib.sha256(PARENT.read_bytes()).hexdigest()==result['bindings']['parent_design_sha256']==PARENT_SHA
    assert hashlib.sha256((ROOT/'goals.md').read_bytes()).hexdigest()==result['bindings']['goals_sha256']
    return result


def periodic_owner(epoch):
    result=[(0 if epoch%2==0 else 1, 'A0' if epoch%2==0 else 'A1', 0)]
    if epoch%2==0: result.append((2 if epoch%4==0 else 3, 'B0' if epoch%4==0 else 'B1',12))
    return tuple(result)


class RuntimeScopeExit(NotQualified):
    """A normative fallback outside the registered CG+DG subdomain was reached."""


class SharedLedger(CgProtectedTechnicalLedger):
    def __init__(self,parent,profile):
        cap=profile['research_ue_capability_profile']
        super().__init__(parent,FixtureCapability(cap['pdcch_monitoring_any_occasions']=='withoutDCI-Gap',cap['max_different_tbs_per_ue_slot']))
        self.last_pid_end={}; self.last_dci_pusch={}

    def admit(self,grant):
        cg_count=int(grant.slot==1 and any(u==grant.ue for u,_,_ in periodic_owner(grant.epoch)))
        existing=sum(x.ue==grant.ue and x.epoch==grant.epoch and x.slot==grant.slot for x in self.grants)
        require(existing+cg_count<self.capability.different_tb_per_slot,'CG_DG_joint_different_TB_capability')
        if grant.ue<4: require(grant.pid!=0,'PID0_reserved_for_periodic_CG')
        # Inert completed reservations can be retired without forgetting PID or
        # ordinary single-pool ordering. Future preauthorizations stay charged.
        require(grant.control[0]>=self.last_pid_end.get((grant.ue,grant.pid),-1),'historical_PID_not_ended')
        previous=self.last_dci_pusch.get(grant.ue)
        if previous and previous[0]<grant.control[1]:
            require(grant.interval[0]>=previous[1],'historical_single_pool_order')
        result=super().admit(grant)
        self.last_pid_end[grant.ue,grant.pid]=grant.interval[1]
        self.last_dci_pusch[grant.ue]=(grant.control[1],grant.interval[1])
        return result

    def retire(self,now):
        self.grants=[x for x in self.grants if x.interval[1]>=now]
        self.book.reservations=[x for x in self.book.reservations if x.opportunity.end_tick>=now]
        self.controls=Counter({k:v for k,v in self.controls.items() if k[0]*MS+MS>=now})


class Kj1Runtime:
    """Private environment. Controllers receive only public_records()."""
    def __init__(self,*,mode='EXPLICIT_TECHNICAL',outcomes=None):
        require(mode in ('EXPLICIT_TECHNICAL','IDEAL_STRUCTURE'),'explicit_reception_branch_required')
        self.profile=load_profile(); self.parent=json.loads(PARENT.read_text(encoding='utf-8'))
        self.mode=mode; self.outcomes=dict(outcomes or {})
        self.ledger=SharedLedger(self.parent,self.profile)
        self._ues={}; self._rx=RxBearer(self.profile['mac_and_bearer']['t_reassembly_ticks'])
        self._cqf=BoundedCqfFixture(); self._messages={}; self._events=[];self._sequence=0
        self._public=[];self.tick=0;self._calendar_until=-1;self._issued={};self._actual_intervals=[]
        self._sr_count=Counter();self._sr_prohibit={};self._retx_bsr={};self._expired=set()
        self._receiver_ndi={};self._receiver_origin={}
        self._sr_cells=[(x['slot'],s,r) for x in self.parent['SR']['ranges'] for s in x['symbols']
                        for r in range(x['PRB_inclusive'][0],x['PRB_inclusive'][1]+1)]
        self.costs=Counter();self.trace=[]

    def _push(self,tick,priority,kind,data):
        self._sequence+=1;heapq.heappush(self._events,(tick,priority,self._sequence,kind,data))

    def _ue(self,i):
        if i not in self._ues:
            self._ues[i]=UeBearer(i,PREP,skip_empty=self.profile['mac_and_bearer']['skip_uplink_tx_dynamic'])
        return self._ues[i]

    def inject_message(self,ue,class_id,generation_tick,token,application=bytes(range(20))):
        require(0<=ue<10000 and len(application)==20,'fixed_UE_or_payload')
        require(class_id in ('A0','A1','B0','B1','E2'),'fixed_class')
        require(token not in self._messages and generation_tick>=self.tick,'duplicate_or_past_injection')
        if class_id!='E2':
            owner={'A0':0,'A1':1,'B0':2,'B1':3}[class_id]
            period,phase=(2,0) if class_id=='A0' else ((2,1) if class_id=='A1' else ((4,0) if class_id=='B0' else (4,2)))
            require(ue==owner and generation_tick%MS==0 and (generation_tick//MS-phase)%period==0,'periodic_binding')
        deadline=generation_tick+(2 if class_id=='E2' else 1)*MS
        message=spec(str(token),generation_tick,deadline,class_id)
        self._messages[token]=message
        self._push(generation_tick,0,'generate',(ue,class_id,token,bytes(application),message))

    def _calendar(self,until):
        for epoch in range(self._calendar_until+1,until//MS+1):
            self.costs['SR_candidates_checked']+=5000
            for ue,cls,rb in periodic_owner(epoch):
                self._push(span(epoch,1,2)[0],10,'cg_tx',(ue,cls,epoch,rb))
            for slot,symbol in sorted({(sl,s) for sl,s,_ in self._sr_cells}):
                self._push(span(epoch,slot,symbol,1)[0],11,'sr_tx',(epoch,slot,symbol))
        self._calendar_until=max(self._calendar_until,until//MS)

    def issue(self,grant,*,mode='new',rv=0,rnti='C'):
        require(self.tick<=grant.control[0],'DCI_commitment_in_past')
        require(mode in ('new','retx'),'grant_mode')
        require(grant.grant_id not in self._issued,'duplicate_grant')
        self.ledger.admit(grant)
        self._issued[grant.grant_id]=(grant,mode,rv,rnti)
        self.costs['DCI']+=1;self.costs['CCE']+=2
        self.costs['DG_reserved_PRB_symbols']+=grant.width*2;self.costs['PUSCH_receive_candidates']+=1
        self._push(grant.control[1],8,'grant_received',grant.ue)
        self._push(grant.interval[0],10,'dg_tx',(grant,mode,rv,rnti))

    def commit_action(self,action):
        if action.kind in ('advance','wait','idle','close'):
            return self.advance(dict(action.payload).get('next_tick',self.tick+1))
        fields=dict(action.payload); mode=fields.pop('mode','new');rv=fields.pop('rv',0)
        fields.pop('ue',None);fields['ue']=action.ue_ids[0]
        return self.issue(Grant(**fields),mode=mode,rv=rv)

    def _expire_and_timers(self,ue,now):
        local=self._ue(ue)
        for q in local.queues.values():
            for sdu in tuple(q):
                if now>=sdu.deadline_tick and sdu.token not in self._expired:
                    # PDCP discard notification can discard only an SDU with
                    # no RLC segment submitted; it never clears a HARQ TB.
                    self._expired.add(sdu.token)
                    local.discard_unsubmitted(sdu.token)
        if self._retx_bsr.get(ue,now+1)<=now:
            if any(local.buffer_bytes().values()): local.trigger_bsr('retx')
            self._retx_bsr.pop(ue,None)

    def _success(self,key,pdu):
        if pdu is None:return False
        if self.mode=='IDEAL_STRUCTURE':return True
        require(key in self.outcomes,'technical_outcome_not_supplied')
        require(type(self.outcomes[key]) is bool,'CRC_fixture_must_be_boolean')
        return self.outcomes[key]

    def _transmit(self,key,ue,pid,ndi,tbs,start,end,mode,rv,rnti):
        self._expire_and_timers(ue,start);local=self._ue(ue)
        if mode=='retx': pdu=local.retransmit(pid,ndi,rv,tbs,start)
        else: pdu=local.apply_grant(pid,ndi,rv,tbs,start,rnti=rnti,configured_new=(rnti=='CG'))
        key_pid=(ue,pid)
        new_receiver_TB=(rnti=='CG' or (rnti=='C' and
                         (self._receiver_ndi.get(key_pid)!=ndi or self._receiver_origin.get(key_pid) in ('CG','CS'))))
        if new_receiver_TB:self._rx.harq_seen.pop(key_pid,None)
        self._receiver_ndi[key_pid]=ndi;self._receiver_origin[key_pid]=rnti
        success=self._success(key,pdu)
        self.costs['actual_PUSCH_transmissions']+=int(pdu is not None)
        if pdu is not None:self._actual_intervals.append((ue,start,end))
        if pdu is not None and pdu.contains_bsr:
            self._retx_bsr[ue]=start+self.profile['mac_and_bearer']['retx_bsr_timer_ticks']
        if not local.sr_pending:self._sr_count[ue]=0
        self.trace.append((start,key,'transmit' if pdu else 'skip',len(pdu.raw) if pdu else 0))
        self._push(end+DECODE,20,'receive',(key,ue,pid,ndi,pdu,success,end))

    def advance(self,until):
        require(until>=self.tick,'time_reversal'); self._calendar(until)
        while self._events and self._events[0][0]<=until:
            now,_,_,kind,data=heapq.heappop(self._events);self.tick=now
            if kind=='generate':
                ue,cls,token,app,message=data
                lcid,sn=self._ue(ue).enqueue(app,lcg=1 if cls=='E2' else 0,token=token,
                    generation_tick=message.generation_tick,deadline_tick=message.deadline_tick)
                self._rx.register(ue,lcid,sn,token,message.generation_tick,message.deadline_tick)
                self._push(message.deadline_tick,5,'expire',ue)
            elif kind=='expire': self._expire_and_timers(data,now)
            elif kind=='grant_received':
                self._retx_bsr[data]=now+self.profile['mac_and_bearer']['retx_bsr_timer_ticks']
            elif kind=='cg_tx':
                ue,cls,epoch,rb=data; key=f'CG:{epoch}:{cls}'
                local=self._ue(ue);old=local.buffers.get(0);ndi=1-old.ndi if old else 0
                self.costs['CG_reserved_PRB_symbols']+=24
                self._transmit(key,ue,0,ndi,32,now,span(epoch,1,2)[1],'new',0,'CG')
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
                    if not local.sr_pending or self._sr_prohibit.get(ue,-1)>now:continue
                    overlap=any(u==ue and max(a,now)<min(b,span(epoch,slot,symbol,1)[1])
                                for u,a,b in self._actual_intervals)
                    if overlap:
                        self.costs['SR_PHY_suppressed']+=1;continue
                    if self._sr_count[ue]>=self.profile['mac_and_bearer']['sr_trans_max']:
                        raise RuntimeScopeExit('standard_SR_exhaustion_requires_unmodelled_RA__abort_not_free_recovery')
                    self._sr_count[ue]+=1;self._sr_prohibit[ue]=now+MS
                    self.costs['actual_positive_SR']+=1
                    self._push(span(epoch,slot,symbol,1)[1]+DECODE,20,'sr_receive',(ue,epoch))
            elif kind=='sr_receive':
                ue,epoch=data; self._public.append((now,{'ue':ue,'kind':'SR','epoch_observed':epoch}))
            elif kind=='receive':
                key,ue,pid,ndi,pdu,success,end=data
                result=self._rx.receive(ue,pid,ndi,pdu,success,now)
                public=dict(result.public);public.update(kind='PUSCH',grant_id=key,receive_tick=now)
                public['complete_protocols']=tuple((x.lcid,x.pdcp_sn) for x in result.private_completed)
                self._public.append((now,public))
                for completed in result.private_completed:
                    require(completed.token in self._messages,'unbound_private_application_reassembly')
                    self._push(now+FORWARD,30,'gateway',completed.token)
            elif kind=='gateway': self._cqf.add(self._messages[data],now)
            else:raise RuntimeError(kind)
            self._cqf.core.advance_to(now);self._rx.advance(now)
        self.tick=until;self._cqf.core.advance_to(until);self._rx.advance(until);self.ledger.retire(until)

    def public_records(self,decision_tick=None):
        tick=self.tick if decision_tick is None else decision_tick
        require(tick<=self.tick,'cannot_observe_future')
        return tuple((t,dict(x)) for t,x in self._public if t<tick)

    def public_commitments(self):
        return tuple((g,mode,rv,rnti) for g,mode,rv,rnti in self._issued.values() if g.interval[1]+DECODE>=self.tick)

    def public_grant_history(self):
        return tuple(self._issued.values())

    def validation(self):
        # For offline evaluator/test only. Never supplied as a controller arg.
        delivered={k:t for k,t in self._cqf.core.deliveries.items() if t<=self.tick}
        return {'generated':len(self._messages),'deliveries':delivered,'dropped':dict(self._cqf.core.dropped),
                'private_generation':{str(k):v.generation_tick for k,v in self._messages.items()},'costs':dict(self.costs)}


def technical_cases():
    r=Kj1Runtime(mode='EXPLICIT_TECHNICAL',outcomes={'report':False,'report_retry':True,'fragment':True,'tail':True})
    r.inject_message(5,'E2',0,'private-event')
    r.issue(Grant('report',5,1,0,3,36,2,1,0,0,'late',2))
    r.advance(MS+7000)
    report_result=next(x for _,x in r.public_records() if x.get('grant_id')=='report')
    assert not r._ue(5).bsr_pending and not report_result['bsr']
    # Byte/RLC recovery cases are exercised in the bearer module; here verify
    # actual complete-data decoding and private endpoint bookkeeping.
    q=Kj1Runtime(mode='IDEAL_STRUCTURE')
    q.inject_message(5,'E2',0,'opaque-token')
    q.issue(Grant('q0',5,0,1,4,24,12,1,0,0,'first',1))
    q.advance(23000)
    assert len(q.validation()['deliveries'])==0
    q.advance(MS)
    assert len(q.validation()['deliveries'])==1
    assert 'opaque-token' not in repr(q.public_records())
    before=dict(q.costs)
    empty=Kj1Runtime(mode='IDEAL_STRUCTURE')
    empty.issue(Grant('empty',4000,1,0,3,36,2,1,0,0,'late',2));empty.advance(MS+7000)
    assert empty.costs['DG_reserved_PRB_symbols']==4 and empty.costs['DCI']==1
    assert empty.costs['actual_PUSCH_transmissions']==0
    try:q.issue(Grant('steal',4001,2,1,2,0,12,1,0,2,'first',1))
    except NotQualified:pass
    else:raise AssertionError('CG protection missing')
    # Fixed-business mixed-UE path: periodic CG sends its own SDU plus a Long
    # BSR, cancelling the event BSR. Next early5B sends2 RLC bytes; late32B
    # reassembles the remaining21 and reaches the unchanged E2 endpoint.
    m=Kj1Runtime(mode='IDEAL_STRUCTURE');epoch=400
    m.inject_message(0,'A0',epoch*MS,'A0-private')
    m.inject_message(2,'B0',epoch*MS,'B0-private')
    m.inject_message(0,'E2',epoch*MS,'E-private')
    m.issue(Grant('fragment',0,401,0,3,36,2,1,0,400,'late',2))
    m.advance(401*MS+7000)
    event_header=next(x for _,x in m.public_records() if x.get('grant_id')=='fragment')['rlc'][0]
    assert event_header['lcid']==4 and event_header['si']==1 and event_header['data_octets']==2
    assert 'E-private' not in m.validation()['deliveries']
    m.issue(Grant('tail',0,401,1,3,36,12,1,1,401,'middle',1))
    m.advance(402*MS)
    assert m.validation()['deliveries']['E-private']==402*MS
    assert m.validation()['deliveries']['A0-private']==400*MS+26880
    assert m.validation()['deliveries']['B0-private']==400*MS+26880
    assert 'E-private' not in repr(m.public_records())
    # A skipped early PUSCH is not an actual PHY overlap. Fresh data can still
    # send its configured positive SR although its full-PDU preparation is not
    # yet met. This result must never be interpreted as a known empty queue.
    fresh=Kj1Runtime(mode='IDEAL_STRUCTURE');fresh.inject_message(5,'E2',MS,'fresh-private')
    fresh.issue(Grant('too_early',5,1,0,3,36,2,1,0,0,'late',2));fresh.advance(MS+7000)
    assert any(x['kind']=='SR' and x['ue']==5 for _,x in fresh.public_records())
    assert fresh.costs['actual_PUSCH_transmissions']==0
    # SR exhaustion is a real standard fallback, not free access recovery. A
    # fixed CG+DG probe must abort if a controller lets this scope exit occur.
    stale=Kj1Runtime(mode='IDEAL_STRUCTURE');stale.inject_message(5,'E2',0,'stale-private')
    try:stale.advance(10*MS)
    except RuntimeScopeExit:pass
    else:raise AssertionError('unmodelled RA fallback silently ignored')
    return {'shared_byte_adapter':True,'actual_complete_message_to_strict_CQF':True,
            'CRC_failure_local_cancel_separated':True,'private_message_token_not_public':True,
            'empty_reservation_not_refunded':True,'CG_DG_joint_guard':True,
            'actual_mixed_CG_BSR_cancel_5B_fragment_32B_reassembly_CQF_chain':True,
            'skipped_PUSCH_does_not_suppress_actual_SR':True,
            'scope_exit_on_unmodelled_RA_is_fail_closed':True}
