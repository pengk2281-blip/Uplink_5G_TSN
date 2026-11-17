"""Shared, explicitly approximate public predictor for fixed K-J1 controllers.

The byte runtime is the validation model. This forecast uses a causal FIFO CQF
shadow, source-law birth beliefs and conditional report branches, not CQF truth.
It is a bounded public planning approximation, never an exact hidden-state bound.
"""
from __future__ import annotations
from dataclasses import dataclass, replace, field
from bisect import bisect_left, bisect_right
from functools import lru_cache
import math
import json

from r20_6g_tsn.research.standard_nr_kj1_controllers_v1 import (
    Action, ActionFeatures, Branch, PublicSnapshot, beta_grid_prior, BudgetExhausted)
from r20_6g_tsn.research.standard_nr_kj1_runtime_v1 import load_profile, periodic_owner
from r20_6g_tsn.research.standard_nr_kj1_minimal_preflight_v1 import (
    Grant, PARENT, MS, PREP, DECODE, FORWARD, CYCLE, EDGES, span)

MODEL_LIMITATIONS = (
    'public FIFO CQF shadow rather than private EDF queue; exact endpoint evaluated only in runtime',
    'ideal future reception only; ambiguous previous CRC payload/existence needs a registered belief, not a made-up probability',
    'conditional source-law birth support; no private generation/deadline is a state field',
    'four periodic UEs with unresolved cross-LCG history use conservative event-benefit zero until a qualified event report',
    'P2 is full-root contingent R-E rollout, not an optimal POMDP policy',
)


@dataclass(frozen=True)
class BeliefCohort:
    ue_ids: tuple[int,...]
    status: str = 'unknown'  # unknown / sr / bsr / partial / complete / recovery
    birth_support: tuple[int,...] = tuple(range(1000))
    sr_phase: int = 0
    sr_slot: int = 0
    sr_symbol: int = 3
    periodic_role: str = ''
    pid: int = 1
    ndi: int = 0
    rlc_remaining: int = 23
    recovery_tbs: int = 0
    history_key: tuple = ()
    last_sr_epoch: int = -1
    _cached_hash: int=field(init=False,repr=False,compare=False)

    def __post_init__(self):
        object.__setattr__(self,'_cached_hash',hash((self.ue_ids,self.status,self.birth_support,self.sr_phase,self.sr_slot,
                           self.sr_symbol,self.periodic_role,self.pid,self.ndi,self.rlc_remaining,self.recovery_tbs,
                           self.history_key,self.last_sr_epoch)))

    def __hash__(self):return self._cached_hash


@dataclass(frozen=True)
class _Forecast:
    used: int=0
    cqf_load: tuple=()
    pending: tuple=()  # (ready_tick, kind, immutable payload)


def build_snapshot(tick,cohorts,*,commitments=(),cqf_expected_load=()):
    normalized=[]
    for c in cohorts:
        if c.last_sr_epoch<0:
            epochs=[e for e in range(max(0,tick//MS-2),tick//MS+1) if e%2==c.sr_phase
                    and span(e,c.sr_slot,c.sr_symbol,1)[1]+DECODE<tick]
            c=replace(c,last_sr_epoch=max(epochs,default=-1))
        normalized.append(c)
    return PublicSnapshot(tick,tuple(normalized),tuple(commitments),(_Forecast(cqf_load=tuple(cqf_expected_load)),))


@lru_cache(maxsize=1)
def initial_cohorts():
    parent=json.loads(PARENT.read_text(encoding='utf-8'))
    cells=[(x['slot'],s) for x in parent['SR']['ranges'] for s in x['symbols']
           for _ in range(x['PRB_inclusive'][0],x['PRB_inclusive'][1]+1)]
    grouped={}
    for ue in range(10000):
        sl,s=cells[(ue//2)//12]
        role=('A0','A1','B0','B1')[ue] if ue<4 else ''
        grouped.setdefault((ue%2,sl,s,role),[]).append(ue)
    return tuple(BeliefCohort(tuple(ids),sr_phase=g,sr_slot=sl,sr_symbol=s,periodic_role=role)
                 for (g,sl,s,role),ids in sorted(grouped.items()))


def snapshot_from_public(tick,records,grant_history,*,ideal_sr_complete=True):
    """Whitelisted observer boundary; no environment/UE/CQF object is accepted.

    Empty SR history is conditioned only for never-granted UEs in the explicitly
    ideal receiver branch. Previously touched UEs retain the unresolved support.
    """
    templates=initial_cohorts(); grants={g.grant_id:g for g,_,_,_ in grant_history}
    histories={};touched={g.ue for g in grants.values()}
    for ready,record in records:
        if ready<tick:histories.setdefault(record['ue'],[]).append((ready,record))
    cohorts=[]
    for template in templates:
        ordinary=[]
        for ue in template.ue_ids:
            if ue not in histories and ue not in touched:ordinary.append(ue);continue
            c=replace(template,ue_ids=(ue,))
            support=set(range(1000));status='unknown';remaining=23;history=[];pid=1;ndi=0
            for ready,record in histories.get(ue,()):
                if record['kind']=='SR':
                    upper=record['epoch_observed'];support&=set(range(upper+1));status='sr'
                    if ue not in touched:support&=set(range(max(0,upper-1),1000))
                    history.append(('SR',ready))
                    continue
                g=grants.get(record.get('grant_id'))
                if record['crc']=='OK':
                    for bsr in record.get('bsr',()):
                        if bsr['lcg']!=1:continue
                        if bsr['lower_bytes']>0:
                            status='bsr'
                            upper=g.interval[0]//MS if g else (ready-DECODE)//MS
                            support&=set(range(upper+1))
                        elif g and status in ('sr','bsr'):status='complete'
                    for h in record.get('rlc',()):
                        if h['lcid']==4 and h['si']!=0:
                            status='partial';remaining=max(0,23-(h['offset']+h['data_octets']))
                            if g:
                                upper=(g.interval[0]-PREP)//MS
                                lower=g.interval[0]//MS-1 if h['si']==1 else 0
                                support&=set(range(max(0,lower),upper+1))
                    if any(lcid==4 for lcid,_ in record.get('complete_protocols',())):status='complete';remaining=0
                # CRC failure remains ambiguous. Never silently condition this
                # on a private empty buffer or failed message identity.
                elif g and status!='complete':
                    history.append(('ambiguous_CRC_or_DTX',g.interval[0],g.tbs))
                if g:pid=g.pid;ndi=1-g.ndi
                history.append(('rx',ready,record['crc'],tuple((h['lcid'],h['si'],h['offset'],h['data_octets']) for h in record.get('rlc',()))))
            cohorts.append(replace(c,status=status,birth_support=tuple(sorted(support)),pid=pid,ndi=ndi,
                                   rlc_remaining=remaining,history_key=tuple(history)))
        if ordinary:
            epoch=tick//MS
            previous=[e for e in range(max(0,epoch-2),epoch+1) if e%2==template.sr_phase
                      and span(e,template.sr_slot,template.sr_symbol,1)[1]+DECODE<tick]
            last=max(previous,default=-1)
            lower=last+1 if ideal_sr_complete else 0
            cohorts.append(replace(template,ue_ids=tuple(ordinary),birth_support=tuple(range(lower,1000)),last_sr_epoch=last))
    commitments=tuple(tuple(g.__dict__.items()) for g,_,_,_ in grant_history)
    return build_snapshot(tick,tuple(sorted(cohorts,key=lambda c:c.ue_ids[0])),commitments=commitments)


def technical_cases():
    from r20_6g_tsn.research.standard_nr_kj1_controllers_v1 import HORIZON_TICKS
    model=Kj1PublicModel();tau=401*MS+EDGES[8]
    # A source-consistent older/newer belief has two legal birth epochs, not an
    # invented .5 hidden-identity probability. It uses the actual Beta weights.
    c=BeliefCohort((5,),status='sr',birth_support=(400,401),sr_phase=1,sr_symbol=3,last_sr_epoch=401)
    state=build_snapshot(tau,(c,));end=tau+HORIZON_TICKS
    actions=model.actions(state,end)
    assert any(a.kind=='full' for a in actions) and any(a.kind=='small' for a in actions)
    assert all(a.ue_ids in ((),(5,)) for a in actions)
    full=next(a for a in actions if a.kind=='full' and dict(a.payload)['epoch']==401)
    committed=model.branches(state,full,end)
    assert len(committed)==1 and committed[0].reward==0 and committed[0].next_state.tick==tau
    assert committed[0].next_state.cohorts[0].status==state.cohorts[0].status
    assert committed[0].next_state.cohorts[0].birth_support==state.cohorts[0].birth_support
    advanced=model.branches(committed[0].next_state,next(a for a in model.actions(committed[0].next_state,end) if a.kind=='advance'),end)
    assert all(b.next_state.tick>tau for b in advanced)
    retired=replace(c,status='complete');assert model._ready(retired,tau)==()
    assert all(dict(a.payload).get('rb')!=0 or dict(a.payload).get('symbol')!=2 for a in actions if a.kind!='advance')
    return {'fixed_KJ1_catalog_and_CG_guard':True,'same_full_menu':True,
            'no_report_or_reward_on_grant_commit':True,'registered_beta_birth_belief':True,
            'public_FIFO_forecast_is_declared_approximation':True,'no_private_runtime_argument':True}


def _cohort_replace(state,old,new):
    values=list(state.cohorts);values.remove(old)
    values.extend(x for x in new if x.ue_ids)
    return tuple(sorted(values,key=lambda x:x.ue_ids[0]))


@lru_cache(maxsize=512)
def _public_grants(state):
    return tuple(Grant(**dict(x)) for x in state.commitments)


class UnsupportedPublicBelief(ValueError):pass


class Kj1PublicModel:
    def __init__(self):
        self.parent=json.loads(PARENT.read_text(encoding='utf-8'));self.profile=load_profile()
        self.prior=beta_grid_prior()
        acc=[0.0]
        for p in self.prior:acc.append(acc[-1]+p)
        self.cdf=tuple(acc)
        self.fresh_branch_computations=0;self.max_branch_computations=100000
        self.shapes=tuple((x['slot'],x['start_symbol'],x['start_PRB'],x['PRBs']) for x in self.parent['late_full_TBs'])

    def _occasion(self,tick):
        epoch,offset=divmod(tick,MS)
        for name,s in (('first',0),('middle',8),('late',12)):
            if offset==EDGES[s] and not(epoch%20==0 and name=='middle'):return epoch,name,s
        return None

    def _future_control(self,tick,end):
        possible=[e*MS+EDGES[s] for e in range(tick//MS,end//MS+1) for s in (0,8,12)
                  if not(e%20==0 and s==8) and tick<e*MS+EDGES[s]<=end]
        return min(possible,default=end)

    def _mass(self,support):
        if not support:return 0.0
        if support[-1]-support[0]+1==len(support):return self.cdf[support[-1]+1]-self.cdf[support[0]]
        return math.fsum(self.prior[g] for g in support)

    def _ready(self,c,start):
        if c.status=='complete':return ()
        lo=0 if c.status=='partial' else start//MS-1
        hi=(start-PREP)//MS
        return c.birth_support[bisect_left(c.birth_support,lo):bisect_right(c.birth_support,hi)]

    def _legal(self,state,g):
        if g.slot==1 and g.symbol==2 and (g.rb==0 or(g.rb==12 and g.epoch%2==0)):return False
        if g.ue<4 and g.pid==0:return False
        same=[x for x in _public_grants(state) if x.ue==g.ue]
        cg=int(g.slot==1 and any(u==g.ue for u,_,_ in periodic_owner(g.epoch)))
        if sum(x.epoch==g.epoch and x.slot==g.slot for x in same)+cg>=2:return False
        for x in _public_grants(state):
            overlap=max(x.interval[0],g.interval[0])<min(x.interval[1],g.interval[1])
            if overlap and (x.ue==g.ue or set(range(x.rb,x.rb+x.width))&set(range(g.rb,g.rb+g.width))):return False
        for x in same:
            if x.pid==g.pid and g.control[0]<x.interval[1]:return False
            if x.control[1]<g.control[1] and g.interval[0]<x.interval[1]:return False
        return True

    @lru_cache(maxsize=512)
    def actions(self,state,end):
        if state.tick>=end:return ()
        actionlist=[];occasion=self._occasion(state.tick);f=state.token[0]
        if self._has_due(state,state.tick):
            return (Action(f'drain_public:{state.tick}:{len(f.pending)}','advance',payload=(('next_tick',state.tick),)),)
        if occasion and f.used<8:
            epoch,name,_=occasion
            shapes=[(epoch,sl,s,rb,w) for sl,s,rb,w in self.shapes]
            shapes.extend((epoch+1,0,3,rb,w) for rb,w in [(36,12)]+[(x,2) for x in range(36,48,2)])
            for c in state.cohorts:
                if c.status=='complete':continue
                if c.status=='recovery' and not c.birth_support:
                    raise UnsupportedPublicBelief('ambiguous failed TB existence has no registered posterior')
                for txepoch,sl,s,rb,w in shapes:
                    start,finish=span(txepoch,sl,s)
                    if finish+DECODE>end or start-span(epoch,0,{'first':0,'middle':8,'late':12}[name])[1]<PREP:continue
                    k2=2*txepoch+sl-2*epoch
                    if k2 not in (0,1,2):continue
                    tbs=5 if w==2 else 32
                    if c.status=='recovery' and tbs!=c.recovery_tbs:continue
                    for ue in c.ue_ids:
                        pid=c.pid
                        # New TBs may use another free process when the first is
                        # already committed. No private HARQ buffer is queried.
                        if c.status!='recovery':
                            busy={x.pid for x in _public_grants(state) if x.ue==ue and x.interval[1]>state.tick}
                            choices=[p for p in range(1 if ue<4 else 0,16) if p not in busy]
                            if not choices:continue
                            pid=choices[0]
                        ident=f'{state.tick}:{ue}:{txepoch}:{sl}:{s}:{rb}:{w}:{pid}'
                        previous=[x for x in _public_grants(state) if x.ue==ue and x.pid==pid]
                        ndi=(1-previous[-1].ndi) if previous and c.status!='recovery' else c.ndi
                        g=Grant(ident,ue,txepoch,sl,s,rb,w,pid,ndi,epoch,name,k2)
                        if self._legal(state,g):break
                    else:continue
                    mode='retx' if c.status=='recovery' else 'new'
                    payload=tuple((k,v) for k,v in g.__dict__.items() if k!='ue')+(('mode',mode),('rv',0))
                    actionlist.append(Action(ident,'small' if w==2 else ('recovery' if mode=='retx' else 'full'),(g.ue,),payload))
        next_tick=self._next_event(state,end)
        actionlist.append(Action(f'advance:{state.tick}:{f.used}','advance',payload=(('next_tick',next_tick),)))
        return tuple(actionlist)

    def _next_event(self,state,end):
        if self._has_due(state,state.tick):return state.tick
        return self._future_control(state.tick,end)

    def _has_due(self,state,tick):
        if any((t<=tick if k=='delivery' else t<tick) for t,k,_ in state.token[0].pending):return True
        for c in state.cohorts:
            if c.status not in ('unknown','sr'):continue
            for epoch in range(max(0,tick//MS-2),tick//MS+1):
                if epoch%2==c.sr_phase and epoch>c.last_sr_epoch and span(epoch,c.sr_slot,c.sr_symbol,1)[1]+DECODE<tick:return True
        return False

    def _book_cqf(self,forecast,end_tick):
        finish=((end_tick+DECODE+FORWARD)//CYCLE+2)*CYCLE
        load=dict(forecast.cqf_load)
        while True:
            e=finish//MS
            periodic=len(periodic_owner(e)) if finish-e*MS==26880 else 0
            if load.get(finish,0)+periodic<3:break
            finish+=CYCLE
        load[finish]=load.get(finish,0)+1
        return finish,replace(forecast,cqf_load=tuple(sorted(load.items())))

    @lru_cache(maxsize=1024)
    def branches(self,state,action,end):
        self.fresh_branch_computations+=1
        if self.fresh_branch_computations>self.max_branch_computations:
            raise BudgetExhausted('shared_model_transition_computations')
        f=state.token[0]
        if action.kind!='advance':
            fields=dict(action.payload);fields.pop('mode');fields.pop('rv');fields['ue']=action.ue_ids[0]
            g=Grant(**fields)
            pending=f.pending+((g.interval[1]+DECODE,'grant',(tuple(g.__dict__.items()),action.kind)),)
            new=replace(f,used=f.used+1,pending=tuple(sorted(pending)))
            c=next(x for x in state.cohorts if g.ue in x.ue_ids)
            rest=replace(c,ue_ids=tuple(u for u in c.ue_ids if u!=g.ue))
            actor=replace(c,ue_ids=(g.ue,),history_key=c.history_key+(('public_commitment',tuple(g.__dict__.items())),))
            return (Branch(1.0,replace(state,cohorts=_cohort_replace(state,c,(rest,actor)),
                         commitments=state.commitments+(tuple(g.__dict__.items()),),token=(new,))),)
        t=dict(action.payload)['next_tick']
        pending_due=sorted(x for x in f.pending if (x[0]<=t if x[1]=='delivery' else x[0]<t))
        remaining=tuple(x for x in f.pending if x not in pending_due)
        control=self._occasion(t)
        base=replace(state,tick=t,token=(replace(f,used=0 if control and t>state.tick else f.used,pending=remaining),))
        if pending_due:
            # Process one observation at a time. Further same-tick observations
            # remain queued and use advance (no grant until they are consumed).
            item=pending_due[0];extra=tuple(pending_due[1:])+remaining
            base=replace(base,token=(replace(base.token[0],pending=extra),))
            _,kind,payload=item
            if kind=='delivery':return (Branch(1.0,base,payload[0],'complete_CQF_expected_timely'),)
            grant_fields,akind=payload;g=Grant(**dict(grant_fields));c=next(x for x in base.cohorts if g.ue in x.ue_ids)
            rest=replace(c,ue_ids=tuple(u for u in c.ue_ids if u!=g.ue))
            if akind=='small' and c.status=='partial':
                actor=replace(c,ue_ids=(g.ue,),history_key=c.history_key+(('padding_only_skip',g.interval[0]),))
                return (Branch(1.0,replace(base,cohorts=_cohort_replace(base,c,(rest,actor))),0.0,'selected_skip_no_new_report'),)
            ready=self._ready(c,g.interval[0]);other=tuple(x for x in c.birth_support if x not in set(ready))
            denom=self._mass(c.birth_support);p=self._mass(ready)/denom if denom else 0
            result=[]
            if p>0:
                actor=replace(c,ue_ids=(g.ue,),birth_support=ready,pid=g.pid,ndi=1-g.ndi,
                              history_key=c.history_key+(('decoded',akind,g.interval[0]),))
                forecast=base.token[0]
                if akind=='small':
                    newstatus='partial' if c.status=='bsr' and not c.periodic_role else 'bsr'
                    if c.status=='partial':newstatus='partial'
                    actor=replace(actor,status=newstatus,rlc_remaining=21 if newstatus=='partial' else c.rlc_remaining)
                else:
                    finish,forecast=self._book_cqf(forecast,g.interval[1])
                    timely=self._mass(tuple(b for b in ready if (b+2)*MS>=finish))/self._mass(ready)
                    if c.periodic_role and c.status=='unknown':timely=0.0
                    forecast=replace(forecast,pending=forecast.pending+((finish,'delivery',(timely,)),))
                    actor=replace(actor,status='complete',rlc_remaining=0)
                result.append(Branch(p,replace(base,cohorts=_cohort_replace(base,c,(rest,actor)),token=(forecast,)),0.0,'decoded_public_result'))
            if p<1:
                expired=tuple(b for b in other if (b+2)*MS<=g.interval[0])
                future=tuple(b for b in other if b not in set(expired))
                for support,label,status in ((expired,'zero_BSR_or_known_expired_source','complete'),
                                              (future,'DTX_not_exact_empty_time',c.status)):
                    probability=self._mass(support)/denom if denom else 0
                    if probability:
                        actor=replace(c,ue_ids=(g.ue,),birth_support=support,status=status,
                                      history_key=c.history_key+((label,g.interval[0]),))
                        result.append(Branch(probability,replace(base,cohorts=_cohort_replace(base,c,(rest,actor))),0.0,label))
            return tuple(result)
        # Exogenous SR uses an exact Binomial count over an exchangeable cohort.
        for c in base.cohorts:
            epochs=[e for e in range(max(0,t//MS-2),t//MS+1) if e%2==c.sr_phase and e>c.last_sr_epoch
                    and span(e,c.sr_slot,c.sr_symbol,1)[1]+DECODE<t]
            if c.status not in ('unknown','sr') or not epochs:continue
            epoch=min(epochs)
            positive=tuple(g for g in c.birth_support if g*MS+1096<=span(epoch,c.sr_slot,c.sr_symbol,1)[0])
            prior_transmissions=[g for g in _public_grants(base) if g.ue in c.ue_ids and
                                 g.interval[0]<=span(epoch,c.sr_slot,c.sr_symbol,1)[0]]
            if prior_transmissions:
                latest=max(g.interval[0] for g in prior_transmissions)
                positive=tuple(b for b in positive if b*MS+PREP>latest)
            negative=tuple(g for g in c.birth_support if g not in set(positive))
            den=self._mass(c.birth_support);p=self._mass(positive)/den if den else 0
            n=len(c.ue_ids);out=[]
            for k in range(n+1):
                if p==0:value=1.0 if k==0 else 0.0
                elif p==1:value=1.0 if k==n else 0.0
                else:value=math.exp(math.lgamma(n+1)-math.lgamma(k+1)-math.lgamma(n-k+1)+k*math.log(p)+(n-k)*math.log1p(-p))
                if value>0:
                    yes=replace(c,ue_ids=c.ue_ids[:k],status='sr',birth_support=positive,last_sr_epoch=epoch)
                    no=replace(c,ue_ids=c.ue_ids[k:],birth_support=negative,last_sr_epoch=epoch)
                    out.append(Branch(value,replace(base,cohorts=_cohort_replace(base,c,(yes,no))),0.0,f'SR_count:{k}'))
            mass=math.fsum(x.probability for x in out)
            return tuple(replace(x,probability=x.probability/mass) for x in out)
        return (Branch(1.0,base),)

    def terminal_value(self,state,end):
        # No free terminal grants/deliveries. Committed resources remain in the
        # public state and in the real adapter for the next receding root.
        if any((t<=end if k=='delivery' else t<end) for t,k,_ in state.token[0].pending):
            action=Action('terminal_committed_only','advance',payload=(('next_tick',end),))
            return math.fsum(b.probability*(b.reward+self.terminal_value(b.next_state,end))
                             for b in self.branches(state,action,end))
        return 0.0

    def describe(self,state,action,end):
        if action.kind=='advance':return ActionFeatures(0)
        gdict=dict(action.payload);start,finish=span(gdict['epoch'],gdict['slot'],gdict['symbol'])
        c=next(x for x in state.cohorts if action.ue_ids[0] in x.ue_ids)
        ready=self._ready(c,start);den=self._mass(c.birth_support)
        probability=self._mass(ready)/den if den else 0
        completion=((finish+DECODE+FORWARD)//CYCLE+2)*CYCLE
        direct=self._mass(tuple(b for b in ready if (b+2)*MS>=completion))/den if den else 0
        if c.periodic_role and c.status=='unknown':direct=0.0
        # Report is not a delivery. A transparent optimistic option-value term
        # ranks information acquisition for the rules; only future CQF receives
        # reward in branches. This is an algorithmic heuristic, not a bound.
        if action.kind=='small':
            next_control=self._future_control(finish+DECODE,end)
            direct=probability if next_control+PREP+2*1096+DECODE+FORWARD<=(state.tick//MS+2)*MS else 0.0
            if c.status=='partial':direct=0.0
        area=gdict['width']*2
        return ActionFeatures(direct,area/351,direct if completion>=(state.tick//MS+1)*MS else 0.0,
                              direct/8 if gdict['occasion']=='late' else 0.0)
