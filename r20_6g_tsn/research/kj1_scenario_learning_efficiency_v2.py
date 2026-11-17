"""Equivalent menu arithmetic reuse and order-preserving SR occasion index.

No changed model, information, action, event or training semantics. The frozen
predecessors remain the executable reference. No work occurs at import time.
"""
from collections import defaultdict
import copy
import heapq
import math
import time
from r20_6g_tsn.research import kj1_scenario_learning_efficiency_v1 as E
from r20_6g_tsn.research import standard_nr_kj1_explicit_timing_v1 as V1

L,M,R=E.L,E.M,E.R
S=V1.S
IDENTITY='KJ1_SCENARIO_LEARNING_EFFICIENCY_V2'
ScenarioPPO=E.ScenarioPPO
source_namespace=E.source_namespace
DEFAULT_RECIPE=E.DEFAULT_RECIPE
NumericMenu=E.NumericMenu
physical_options=E.physical_options


def bucket_features(public,options,use_vq):
    """Same arithmetic as public_features, factor UE and geometry invariants.

    All caches die with this call. Service scores are independent of first-SR
    age and bearer debt, so repeated service arithmetic is shared separately
    from complete24-column feature rows. No physical action is removed.
    """
    if type(use_vq) is not bool:raise ValueError('explicit arm required')
    epoch=public.tick//R.MS
    occasion={R.span(epoch,0,s)[0]:n for n,s in (('first',0),('middle',8),('late',12))}[public.tick]
    remaining=(8-public.ledger.controls[epoch,occasion])/8
    demand=len(public.candidates())/10000
    phase=public.endpoint.gateway_phase_ticks/M.S.CYCLE
    period=2*R.MS;delta=dict(public.law.delays)['E2']
    features=[];geometry={};services={};cache={};ue_cache={}
    for ue,pid,ndi,rows in options.buckets:
        te,sl,sy,rb,width,_,_,_=rows[0]
        gkey=(te,sl,sy,width)
        if gkey not in geometry:
            a,b=R.span(te,sl,sy)
            cutoff=public.law.assembly(a).tick
            geometry[gkey]=(a,b,cutoff,{u for u,_,_ in R.periodic_owner(te)} if sl==0 else set())
        a,b,cutoff,cg_ues=geometry[gkey]
        if ue not in ue_cache:
            u=public.ues[ue];entry=public.debt.entries.get(ue)
            debt_key=((entry.confirmed_tick,entry.octet_mask.bit_count(),entry.debt)
                      if entry is not None and entry.active else None)
            ue_cache[ue]=(u,entry,debt_key,(public.tick-u.first_sr)/period if u.first_sr>=0 else 0.)
        u,entry,debt_key,first_age=ue_cache[ue]
        key=(width,(a,b),u.lo,u.hi,u.first_sr,len(u.request_times),u.completed,ue<4,ue in cg_ues,debt_key)
        if key in cache:features.append(cache[key]);continue
        skey=(gkey,u.lo,u.hi,u.completed,ue in cg_ues)
        if skey not in services:
            available_hi=min(u.hi,(cutoff-delta)//R.MS)
            denominator=M.PREFIX[u.hi+1]-M.PREFIX[u.lo]
            ready=((M.PREFIX[available_hi+1]-M.PREFIX[u.lo])/denominator
                   if available_hi>=u.lo and denominator else 0.)
            finish=public.forecast_finish(b)
            if u.completed or width!=12 or ue in cg_ues or finish is None:score=0.
            else:
                lo=max(u.lo,math.ceil((finish-2*R.MS)/R.MS))
                hi=min(u.hi,(cutoff-delta)//R.MS)
                score=(M.PREFIX[hi+1]-M.PREFIX[lo])/denominator if lo<=hi and denominator else 0.
            delay=((finish-public.tick)/period if finish is not None else
                   (b+R.DECODE+R.FORWARD+20*M.S.CYCLE-public.tick)/period)
            services[skey]=(ready,score,delay)
        ready,score,delay=services[skey]
        base=(0.,float(width==2),float(width==12),(a-public.tick)/period,
            (b+R.DECODE-public.tick)/period,first_age,
            len(u.request_times)/public.profile['mac_and_bearer']['sr_trans_max'],
            (public.tick-u.lo*R.MS)/period,(public.tick-u.hi*R.MS)/period,
            (u.hi-u.lo)*R.MS/period,ready,score,delay,remaining,demand,phase,float(ue<4))
        extra=L.action_debt_features(entry,protocol_bytes=public.debt.B,deadline_ticks=public.debt.D,
            tick=public.tick,tbs=5 if width==2 else 32,readiness_probability=ready,
            timely_probability=score,mode='new',pending_same_ue=False,use_vq=use_vq)
        row=base+extra
        if len(row)!=24 or not all(math.isfinite(v) for v in row):raise ValueError('finite frozen schema required')
        cache[key]=row;features.append(row)
    features.append((1.,)+(0.,)*12+(remaining,demand,phase,0.)+(0.,)*7)
    return tuple(features)


def build_menu(public,*,use_vq):
    # Initialize the same public demand index, then share an assembly memo only
    # within this call, including rows() and the legality calculation.
    public.candidates()
    view=copy.copy(public);view.law=E.AssemblyView(public.law)
    options,scope=E._physical_menu(view)
    if isinstance(options,E.PhysicalMenu):
        rows=bucket_features(view,options,use_vq)
        counts=[len(r) for _,_,_,r in options.buckets]+[1]
    else:
        rows=L.public_features(view,options,use_vq=use_vq);counts=[1]*len(options)
    return options,NumericMenu(rows,counts),(public.tick,public.serial),scope


class ModelPolicy(E.ModelPolicy):
    def choose(self,public):
        start=time.perf_counter()
        options,menu,stamp,scope=build_menu(public,use_vq=self.learner.use_vq)
        self.metrics['menu_and_features_seconds']+=time.perf_counter()-start
        self.metrics['menus']+=1;self.metrics['physical_rows']+=menu.size
        self.metrics['unique_rows']+=len(menu.features)
        self.metrics['menus_with_nonzero_VQ']+=int(bool(menu.features[:,21:].abs().sum()))
        if menu.size==1:
            index=0;self.metrics['forced_actions']+=1
        else:
            start=time.perf_counter()
            index,_,_=self.learner.select_menu(menu,deterministic=self.deterministic,record=self.collect)
            self.metrics['actor_and_record_seconds']+=time.perf_counter()-start
            self.metrics['learned_decisions']+=1
            self.metrics['learned_menus_with_nonzero_VQ']+=int(bool(menu.features[:,21:].abs().sum()))
        if stamp!=(public.tick,public.serial):raise ValueError('state changed during selection')
        return options[index]


class IndexedScenarioRuntime(M.S.ScenarioRuntime):
    @classmethod
    def promote(cls,runtime):
        if isinstance(runtime,cls):return runtime
        if type(runtime) is not M.S.ScenarioRuntime:raise TypeError('explicit scenario runtime required')
        runtime.__class__=cls
        runtime._sr_occasion_ues=defaultdict(list)
        for ue,local in runtime._ues.items():runtime._index_ue(ue,local)
        return runtime

    def _index_ue(self,ue,local):
        sl,sy,_=self._sr_cells[(ue//2)//12]
        self._sr_occasion_ues[ue%2,sl,sy].append((ue,local))

    def _ue(self,ue):
        if ue in self._ues:return self._ues[ue]
        local=super()._ue(ue)
        self._index_ue(ue,local)
        return local

    def advance(self,until):
        # Preserve ScenarioRuntime and V3 preconditions and fault behavior.
        if self.endpoints.source_scope=='complete_finite_burst':
            R.require(self._source_receipt is not None,'complete_source_not_registered')
        self._ensure_live()
        R.require(type(until) is int and self.tick<=until<=self.horizon_end_tick,
                  'time_reversal_or_horizon_exceeded')
        try:return self._advance_indexed(until)
        except Exception as error:
            self._fault=dict(tick=self.tick,type=type(error).__name__,reason=str(error))
            raise

    # _advance_indexed is copied below from frozen V1.advance. The only loop
    # change is replacing the full-UE scan/parity/cell filter with its ordered
    # membership index. A test compares the normalized ASTs exactly.

    def _advance_indexed(self, until):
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
                for ue, local in tuple(self._sr_occasion_ues.get((epoch % 2, slot, symbol), ())):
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


class LearningEpisode(E.LearningEpisode):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        IndexedScenarioRuntime.promote(self.runtime)
        if self.learner is not None:
            self.policy=ModelPolicy(self.learner,collect=self.collect,
                                    deterministic=kwargs.get('deterministic',True))
