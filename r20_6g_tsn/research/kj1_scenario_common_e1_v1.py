"""Conditional shared E1 loop. Policies never receive the simulator/evaluator.

Frozen radio, bearer and endpoint kernels are reused without mutation. No
execution, sampling, learning or checkpoint access occurs on import.
"""
from __future__ import annotations
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict, deque
import copy
from dataclasses import dataclass, replace
import hashlib
import heapq
import json
import math
import random
from types import SimpleNamespace
import time

from r20_6g_tsn.research import standard_nr_kj1_scenario_contract_v2 as S
from r20_6g_tsn.research.kj1_persistent_service_vq_v1 import PersistentBearerDebt

C, R, B = S.C, S.R, S.B
IDENTITY = 'KJ1_SCENARIO_COMMON_E1_V1'
WEIGHTS = tuple(i*i*(999-i)**3 for i in range(1000))
PREFIX = [0]
for _w in WEIGHTS: PREFIX.append(PREFIX[-1]+_w)


def audit_deque(): return deque(maxlen=32)


class ActiveTimerRx(S.ProfiledRx):
    """Execution index for the explicitly infinite-PDCP-timer E1 only.

    Inactive RLC advance is a no-op. Infinite PDCP advance only stamps a
    diagnostic clock; receive() still advances its own COUNT window in order.
    All actual byte parsing, receive windows and RLC expirations are inherited.
    """
    @classmethod
    def promote(cls, original):
        if isinstance(original,cls): return original
        R.require(original.pdcp_duration is None, 'index_requires_explicit_infinite_PDCP_timer')
        result=cls.__new__(cls);result.__dict__=dict(original.__dict__)
        result.active_rlc={key for key,e in result.rlc.items() if e.timer_deadline is not None}
        return result

    def advance(self, now):
        for key in tuple(self.active_rlc):
            entity=self.rlc[key];entity.advance(now)
            if entity.timer_deadline is None: self.active_rlc.discard(key)

    def receive(self, *args, **kwargs):
        result=super().receive(*args,**kwargs)
        ue=args[0] if args else kwargs['ue']
        for header in result.public.get('rlc',()):
            key=ue,header['lcid']
            if self.rlc[key].timer_deadline is None: self.active_rlc.discard(key)
            else: self.active_rlc.add(key)
        return result


def binding(phase=0, scope='complete_finite_burst'):
    law = C.TimingLaw(delays={c: 0 for c in C.CLASSES}, assembly_lead_ticks=0,
        evidence_kind='conditional_analysis', reference=IDENTITY+': explicit optimistic timing boundary')
    endpoint = S.EndpointContract(source_scope=scope, initial_state='connected_empty_preconfigured',
        clock_model='single_reference_clock', gateway_phase_ticks=phase,
        completion_semantics='cycle_end_accounting', encapsulation='untagged_ethernet_record',
        pdcp_delivery='out_of_order', pdcp_reordering_ms=None,
        reference=IDENTITY+': predeclared phase pair and explicit infinite receiver timer')
    return law, endpoint


def generate_source(namespace):
    rng = random.Random(int.from_bytes(hashlib.sha256(namespace.encode()).digest(), 'big'))
    generations = [bisect_right(PREFIX, rng.randrange(PREFIX[-1]))-1 for _ in range(10000)]
    rows = [C.SourceMessage(u, 'E2', epoch*R.MS, f'{IDENTITY}:E2:{u}', bytes(range(20)))
            for u, epoch in enumerate(generations)]
    rows += [C.SourceMessage(u, cls, epoch*R.MS, f'{IDENTITY}:{cls}:{epoch}', bytes(range(20)))
             for cls, (u, period, phase) in C.PERIODIC.items() for epoch in range(phase, 1000, period)]
    return tuple(rows)


def control_points(end):
    return tuple(R.span(e, 0, symbol)[0] for e in range(math.ceil(end/R.MS))
        for name, symbol in (('first', 0), ('middle', 8), ('late', 12))
        if not (name == 'middle' and e % 20 == 0) and R.span(e, 0, symbol)[0] < end)


class DeltaPort:
    """Trusted incremental transport of the SAME strict-before public channel.

    The policy receives only detached records; the internal cursor avoids
    repeatedly copying an ever-growing complete public history.
    """
    def __init__(self, runtime, *, submit_port=None):
        self.__runtime = runtime
        self.__submit = S.ControllerPort(runtime) if submit_port is None else submit_port
        self.cursor = 0

    def drain(self):
        r = self.__runtime
        r._ensure_live()
        end = self.cursor
        while end < len(r._public) and r._public[end][0] < r.tick: end += 1
        records = copy.deepcopy(tuple(r._public[self.cursor:end]))
        self.cursor = end
        return records

    def submit(self, grant, mode='new', rv=0):
        return self.__submit.submit(grant, mode=mode, rv=rv)


@dataclass
class PublicUE:
    lo: int = 1
    hi: int = 998
    first_sr: int = -1
    request_times: tuple = ()
    served_cutoff: int = -1
    completed: bool = False
    touched: bool = False
    positive_bsr: bool = False


class PublicState:
    def __init__(self, law, endpoint, horizon):
        self.law, self.endpoint, self.horizon = law, endpoint, horizon
        self.parent = json.loads(R.PARENT.read_text(encoding='utf-8'))
        self.profile = json.loads(R.PROFILE.read_text(encoding='utf-8'))
        self.ledger = C.V3.V2.TimingLedger(self.parent, self.profile)
        self.tick = 0
        self.ues, self.grants, self.received, self.last_pid = {}, {}, set(), {}
        self.active = []
        self.serial = 0
        self.shadow = S.ProfiledGateway(endpoint)
        self.arrivals = []
        self.protocol_seen = set()
        self.debt = PersistentBearerDebt(protocol_bytes=23, deadline_ticks=2*R.MS,
                                         source_end_tick=1000*R.MS)
        self.metrics = Counter()
        self._forecast_cache = {}
        self._cells = [(x['slot'], symbol) for x in self.parent['SR']['ranges']
            for symbol in x['symbols'] for _ in range(x['PRB_inclusive'][0], x['PRB_inclusive'][1]+1)]

    def ue(self, u):
        if hasattr(self,'_candidate_ues'): self._candidate_ues.add(u)
        return self.ues.setdefault(u, PublicUE())

    def observe(self, tick, records):
        R.require(tick >= self.tick, 'public_time_reversal')
        self.tick = tick
        self.ledger.retire(tick)
        self.active = [g for g in self.active if g.interval[1]+R.DECODE >= tick]
        self._forecast_cache.clear()
        for ready, row in records:
            R.require(ready < tick, 'noncausal_feedback')
            u = row['ue']; state = self.ue(u)
            if row['kind'] == 'SR':
                sl, sy = self._cells[(u//2)//12]
                sent = R.span(row['epoch_observed'], sl, sy, 1)[0]
                if state.first_sr < 0:
                    state.first_sr = ready
                    # Only an untouched event-only UE has an unambiguous first SR.
                    if u >= 4 and not state.touched:
                        delta = dict(self.law.delays)['E2']
                        state.lo = max(state.lo, (sent-2*R.MS-delta)//R.MS+1)
                        state.hi = min(state.hi, (sent-delta)//R.MS)
                if sent > state.served_cutoff:
                    state.request_times += (sent,)
            elif row['kind'] == 'PUSCH':
                gid = row.get('grant_id'); g = self.grants.get(gid)
                self.received.add(gid)
                if g is not None:
                    cutoff = self.law.assembly(g.interval[0]).tick
                else:
                    # Public CG id/calendar, never the private source map.
                    R.require(str(gid).startswith('CG:'), 'unbound_public_grant')
                    epoch = int(gid.split(':')[1])
                    cutoff = self.law.assembly(R.span(epoch, 1, 2)[0]).tick
                # Receipt of a fresh PDU/empty attempt services only older SRs.
                state.served_cutoff = max(state.served_cutoff, cutoff)
                state.request_times = tuple(t for t in state.request_times if t > cutoff)
                if row['crc'] == 'FAIL_OR_DTX':
                    # This adapter is bound to IDEAL_STRUCTURE: the frozen
                    # _success branch returns false only for no PDU. This is
                    # not a rule for nonideal CRC failures or proof of delivery.
                    state.positive_bsr = False
                if row['crc'] == 'OK':
                    for v in row.get('bsr', ()):
                        if v['lcg'] == 1:
                            state.positive_bsr = v['lower_bytes'] > 0
                            if state.positive_bsr:
                                state.hi = min(state.hi, (cutoff-dict(self.law.delays)['E2'])//R.MS)
                    if any(h['lcid'] == 4 and h['si'] in (1,3) for h in row.get('rlc', ())):
                        state.positive_bsr = True
                    for lcid, sn in row.get('complete_protocols', ()):
                        key = u, lcid, sn
                        if lcid == 4: state.completed = True
                        if key not in self.protocol_seen:
                            self.protocol_seen.add(key)
                            heapq.heappush(self.arrivals, (ready+R.FORWARD, key))
            self.metrics['public_records'] += 1
            R.require(state.lo <= state.hi, 'empty_public_source_support')
            if hasattr(self,'_candidate_ues'):
                if state.request_times or state.positive_bsr and not state.completed: self._candidate_ues.add(u)
                else: self._candidate_ues.discard(u)
        self.debt.observe(tick, records)
        while self.arrivals and self.arrivals[0][0] <= tick:
            at, key = heapq.heappop(self.arrivals)
            token = repr(key)
            self.shadow.bind_decoded(token, key, 20)
            self.shadow.add(SimpleNamespace(message_id=token), at)
        self.shadow.advance_to(tick)

    def _small_shadow_copy(self):
        # Only pending frames affect future service. Completed batches already
        # advanced _last_boundary, so retaining their histories is unnecessary.
        gw = copy.copy(self.shadow)
        gw.core = gw
        gw._pending = dict(self.shadow._pending)
        keys = set(gw._pending)
        gw._by_key = {k: repr(k) for k in keys}
        gw._by_token = {v:k for k,v in gw._by_key.items()}
        gw._sizes = {k:84 for k in keys}
        gw._arrived = set(keys)
        gw._finishes, gw._drops, gw.service_log = {}, {}, []
        return gw

    def forecast_finish(self, end_tick):
        if end_tick in self._forecast_cache: return self._forecast_cache[end_tick]
        gw = self._small_shadow_copy()
        target = end_tick+R.DECODE+R.FORWARD
        future = list(self.arrivals)
        # Outstanding full grants are one-frame conservative reservations, not
        # knowledge of actual content or future CRC. Remove after public receipt.
        for g in self.active:
            if g.width == 12 and g.grant_id not in self.received:
                future.append((g.interval[1]+R.DECODE+R.FORWARD, (g.ue, 4, 10000+int(g.grant_id.split(':')[-1]))))
        for epoch in range(max(0, self.tick//R.MS-1), min(1000, target//R.MS+2)):
            at = R.span(epoch,1,2)[1]+R.DECODE+R.FORWARD
            for u, cls, _ in R.periodic_owner(epoch):
                _, period, _ = C.PERIODIC[cls]
                key = u, 3, epoch//period
                if at > self.tick and at <= target+2*S.CYCLE and key not in self.protocol_seen:
                    future.append((at, key))
        target_key = (10001, 4, 0)  # Common worst tie position, not hidden UE age.
        future.append((target, target_key))
        for at, key in sorted(set(future)):
            if at < self.tick: continue
            token = repr(key)
            if key in gw._by_key: continue
            gw.bind_decoded(token, key, 20)
            gw.add(SimpleNamespace(message_id=token), at)
        gw.advance_to(target+20*S.CYCLE)
        finish = gw.deliveries.get(repr(target_key))
        self._forecast_cache[end_tick] = finish
        return finish

    def score(self, grant):
        state = self.ue(grant.ue)
        if state.completed or grant.width != 12: return 0.0
        # A same-epoch periodic record before its CG may consume the full TB.
        if grant.slot == 0 and any(u == grant.ue for u,_,_ in R.periodic_owner(grant.epoch)):
            return 0.0
        finish = self.forecast_finish(grant.interval[1])
        if finish is None: return 0.0
        lo = max(state.lo, math.ceil((finish-2*R.MS)/R.MS))
        hi = min(state.hi, (self.law.assembly(grant.interval[0]).tick-dict(self.law.delays)['E2'])//R.MS)
        if lo > hi: return 0.0
        denominator = PREFIX[state.hi+1]-PREFIX[state.lo]
        return (PREFIX[hi+1]-PREFIX[lo])/denominator if denominator else 0.0

    def rows(self):
        epoch = self.tick//R.MS
        occasion = {R.span(epoch,0,s)[0]:n for n,s in (('first',0),('middle',8),('late',12))}[self.tick]
        shapes = [(0,3,36,12)] + [(x['slot'],x['start_symbol'],x['start_PRB'],x['PRBs'])
                                      for x in self.parent['late_full_TBs']]
        output = []
        for te in (epoch, epoch+1):
            for sl,sy,rb,width in shapes:
                k2 = 2*te+sl-2*epoch
                if k2 not in (0,1,2): continue
                start,end = R.span(te,sl,sy)
                if end > self.horizon or start-R.span(epoch,0,{'first':0,'middle':8,'late':12}[occasion])[1] < R.PREP: continue
                if self.law.assembly(start).tick < R.span(epoch,0,{'first':0,'middle':8,'late':12}[occasion])[1]: continue
                output.append((te,sl,sy,rb,width,epoch,occasion,k2))
                output.extend((te,sl,sy,r,2,epoch,occasion,k2) for r in range(rb,rb+width,2))
        return tuple(sorted(set(output), key=lambda row:(R.span(row[0],row[1],row[2])[0],-row[4],row[3])))

    def grant(self, ue, row, pid=None, mode='new'):
        te,sl,sy,rb,width,epoch,occasion,k2 = row
        if pid is None:
            pid = next((p for p in range(1,16) if (ue,p) not in self.last_pid
                        or self.tick > self.last_pid[ue,p][0]+R.DECODE), None)
        if pid is None: return None
        old = self.last_pid.get((ue,pid))
        ndi = (1-old[1] if old else 0) if mode == 'new' else (old[1] if old else 0)
        g = R.Grant(f'E1:{self.serial}',ue,te,sl,sy,rb,width,pid,ndi,epoch,occasion,k2)
        return g

    def legal_reference(self, grant):
        if grant is None: return False
        old = self.last_pid.get((grant.ue,grant.pid))
        if old and self.law.assembly(grant.interval[0]).tick < old[0]+R.DECODE+1: return False
        ledger = copy.copy(self.ledger)
        ledger.grants = list(self.ledger.grants)
        ledger.controls = self.ledger.controls.copy()
        ledger.last_pid_end = dict(self.ledger.last_pid_end)
        ledger.last_dci_pusch = dict(self.ledger.last_dci_pusch)
        ledger.book = copy.copy(self.ledger.book)
        ledger.book.reservations = list(self.ledger.book.reservations)
        try: ledger.admit(grant)
        except ValueError: return False
        return True

    def legal(self, g):
        """Same bound ledger predicates, avoiding per-candidate ledger copies.

        Selected grants still pass the original ledger and actual runtime.
        This predicate's equivalence is checked against legal_reference.
        """
        if g is None: return False
        if not (0<=g.ue<10000 and 0<=g.pid<16): return False
        if g.occasion not in ('first','middle','late') or g.dci_epoch%20==0 and g.occasion=='middle': return False
        if self.ledger.controls[g.dci_epoch,g.occasion]>=8: return False
        shape=g.slot,g.symbol,g.rb,g.width
        early=g.slot==0 and g.symbol==3 and (g.width==12 and g.rb==36 or g.width==2 and g.rb in range(36,48,2))
        if not early and shape not in self.ledger.late_shapes: return False
        if g.k2 not in (0,1,2) or 2*g.epoch+g.slot-2*g.dci_epoch!=g.k2: return False
        start,end=g.interval;control_start,control_end=g.control
        if start-control_end<R.PREP: return False
        old=self.last_pid.get((g.ue,g.pid))
        if old and self.law.assembly(start).tick<old[0]+R.DECODE+1: return False
        if g.ue<4 and g.pid==0: return False
        if control_start<self.ledger.last_pid_end.get((g.ue,g.pid),-1): return False
        prior=self.ledger.last_dci_pusch.get(g.ue)
        if prior and prior[0]<control_end and start<prior[1]: return False
        owners=R.periodic_owner(g.epoch)
        cg_count=int(g.slot==1 and any(u==g.ue for u,_,_ in owners))
        cg_start,cg_end=R.span(g.epoch,1,2)
        for u,_,rb in owners:
            if max(start,cg_start)<min(end,cg_end):
                if u==g.ue or max(g.rb,rb)<min(g.rb+g.width,rb+12): return False
        same=[x for x in self.ledger.grants if x.ue==g.ue]
        if cg_count+sum(x.epoch==g.epoch and x.slot==g.slot for x in same)>=self.ledger.capability.different_tb_per_slot: return False
        for x in same:
            if x.control[1]!=control_end:
                earlier,later=sorted((x,g),key=lambda v:v.control[1])
                if later.interval[0]<earlier.interval[1]: return False
            if x.pid==g.pid and control_start<x.interval[1]: return False
        for x in self.ledger.grants:
            if max(start,x.interval[0])<min(end,x.interval[1]):
                if x.ue==g.ue or max(g.rb,x.rb)<min(g.rb+g.width,x.rb+x.width): return False
        return True

    def commit(self, grant):
        R.require(self.legal(grant), 'public_nonlegal_commit')
        self.ledger.admit(grant)
        self.grants[grant.grant_id] = grant
        self.active.append(grant)
        self.last_pid[grant.ue,grant.pid] = grant.interval[1],grant.ndi
        self.ue(grant.ue).touched = True
        self.serial += 1
        self._forecast_cache.clear()

    def candidates(self):
        pending = {g.ue for g in self.active}
        if not hasattr(self,'_candidate_ues'):
            self._candidate_ues={u for u,s in self.ues.items() if s.request_times or s.positive_bsr and not s.completed}
        return tuple(u for u in sorted(self._candidate_ues) if u not in pending and
            (self.ues[u].request_times or self.ues[u].positive_bsr and not self.ues[u].completed))


def maximum_weight_matching(weights, limit):
    """Exact cardinality-bounded bipartite assignment; no top-K pruning."""
    if not weights or not weights[0] or limit <= 0: return []
    n,m = len(weights),len(weights[0]); source=n+m; sink=source+1
    graph=[[] for _ in range(sink+1)]
    def edge(u,v,cap,cost):
        graph[u].append([v,len(graph[v]),cap,cost]);graph[v].append([u,len(graph[u])-1,0,-cost])
    for i in range(n):
        edge(source,i,1,0.)
        for j in range(m):
            if weights[i][j] > 0: edge(i,n+j,1,1.-weights[i][j])
    for j in range(m): edge(n+j,sink,1,0.)
    potential=[0.] * len(graph)
    for _ in range(min(limit,n,m)):
        dist=[math.inf]*len(graph);dist[source]=0.;previous={};queue=[(0.,source)]
        while queue:
            d,u=heapq.heappop(queue)
            if d > dist[u]+1e-12: continue
            for k,(v,rev,cap,cost) in enumerate(graph[u]):
                if not cap: continue
                nd=d+cost+potential[u]-potential[v]
                if nd < dist[v]-1e-12:
                    dist[v]=nd;previous[v]=(u,k);heapq.heappush(queue,(nd,v))
        if sink not in previous: break
        # Unit flow has baseline cost 1: paths of cost >=1 add no benefit.
        if dist[sink]+potential[sink]-potential[source] >= 1.-1e-12: break
        for v,d in enumerate(dist):
            if math.isfinite(d): potential[v]+=d
        v=sink
        while v != source:
            u,k=previous[v];e=graph[u][k];e[2]-=1;graph[v][e[1]][2]+=1;v=u
    return [(i,e[0]-n) for i in range(n) for e in graph[i]
            if n <= e[0] < n+m and e[2]==0]


class CausalPolicy:
    model_identity = S.IDENTITY
    def __init__(self, name):
        R.require(name in ('FIFO','DEADLINE','MATCH'), 'registered_policy')
        self.name=name

    def choose(self, state):
        candidates=state.candidates()
        if not candidates: return None
        epoch=state.tick//R.MS
        occasion={R.span(epoch,0,s)[0]:n for n,s in (('first',0),('middle',8),('late',12))}[state.tick]
        free=8-state.ledger.controls[epoch,occasion]
        if free <= 0: return None
        rows=state.rows()
        urgent=tuple(u for u in candidates if len(state.ue(u).request_times) >= state.profile['mac_and_bearer']['sr_trans_max']-1)
        if urgent: candidates=urgent
        if self.name=='FIFO' or urgent:
            # The original branch reads only this row. Computing every other
            # UE's scores changes costs/cache counters, never the chosen action.
            candidates=(min(candidates,key=lambda u:(state.ue(u).first_sr,u)),)
        full_rows=[row for row in rows if row[4]==12]
        # Score only public hypotheses. Resource validity is independently
        # enforced here and again at actual runtime admission.
        options=[];matrix=[]
        for u in candidates:
            grants=[state.grant(u,row) for row in full_rows]
            scores=[state.score(g) if state.legal(g) else 0. for g in grants]
            matrix.append(scores)
            options.append(grants)
        state.metrics['full_candidates_scored'] += len(candidates)*len(full_rows)
        if self.name=='FIFO' or urgent:
            i=min(range(len(candidates)),key=lambda i:(state.ue(candidates[i]).first_sr,candidates[i]))
            positive=[j for j,p in enumerate(matrix[i]) if p > 0]
            if positive:
                j=max(positive,key=lambda j:(matrix[i][j],-options[i][j].interval[0],-options[i][j].rb))
                return options[i][j]
            cleanup_ues=[candidates[i]]
        elif self.name=='MATCH':
            matching=maximum_weight_matching(matrix,free)
            if matching:
                i,j=min(matching,key=lambda ij:(options[ij[0]][ij[1]].interval,ij))
                return options[i][j]
            cleanup_ues=sorted(candidates,key=lambda u:(state.ue(u).first_sr,u))
        else:
            choices=[(p,-state.ue(candidates[i]).hi,-options[i][j].interval[0],-candidates[i],-j,i,j)
                     for i,row in enumerate(matrix) for j,p in enumerate(row) if p>0]
            if choices:
                *_,i,j=max(choices)
                return options[i][j]
            cleanup_ues=sorted(candidates,key=lambda u:(state.ue(u).first_sr,u))
        for u in cleanup_ues:
            for row in rows:
                if row[4]!=2: continue
                g=state.grant(u,row)
                if state.legal(g): return g
        return None


class CommonEpisode:
    """Private executor/evaluator around identical policy-only public state."""
    max_grants_per_control = 8

    def __init__(self, sources, *, phase, policy, horizon=1005*R.MS, scope='complete_finite_burst'):
        start=time.perf_counter()
        law,endpoint=binding(phase,scope)
        self.runtime=S.ScenarioRuntime(endpoints=endpoint,law=law,horizon_end_tick=horizon,
                                      gateway_policy='causal_fifo',mode='IDEAL_STRUCTURE')
        self.runtime._rx=ActiveTimerRx.promote(self.runtime._rx)
        self.runtime._sr_audit=defaultdict(audit_deque)
        self.runtime.register_sources(sources)
        self.port=DeltaPort(self.runtime)
        self.public=PublicState(law,endpoint,horizon)
        self.policy=CausalPolicy(policy)
        self.points=control_points(horizon)
        self.index=0
        self.phase,self.name,self.horizon=phase,policy,horizon
        self.costs=Counter(preparation_seconds=time.perf_counter()-start)
        self.journal={}
        self.grant_log=[]
        self.complete=False

    def timed(self, name, fn, *args, **kwargs):
        start=time.perf_counter()
        try: return fn(*args,**kwargs)
        finally: self.costs[name]+=time.perf_counter()-start

    def settle(self):
        # This is private reward/metric bookkeeping; no source data or labels
        # are passed to policy/public state. Future scheduled finishes stay unpaid.
        gw=self.runtime._cqf
        for key,finish in gw._finishes.items():
            if finish > self.runtime.tick: continue
            token=gw._by_key[key]
            if token not in self.journal:
                msg=self.runtime._messages[token]
                self.journal[token]=(finish,finish<=msg.deadline_tick)

    def retire_intervals(self):
        if not hasattr(self,'retired_interval_history'): self.retired_interval_history=[]
        now=self.runtime.tick
        self.retired_interval_history.extend(x for x in self.runtime._actual_intervals if x[2]<=now)
        self.runtime._actual_intervals=[x for x in self.runtime._actual_intervals if x[2]>now]

    def step(self):
        R.require(not self.complete, 'episode_complete')
        self.retire_intervals()
        if self.index >= len(self.points):
            self.timed('environment_seconds',self.runtime.advance,self.horizon)
            records=self.timed('transport_seconds',self.port.drain)
            self.timed('observation_seconds',self.public.observe,self.horizon,records)
            self.timed('settlement_seconds',self.settle)
            self.complete=True
            return
        tick=self.points[self.index]
        self.timed('environment_seconds',self.runtime.advance,tick)
        records=self.timed('transport_seconds',self.port.drain)
        self.timed('observation_seconds',self.public.observe,tick,records)
        for _ in range(self.max_grants_per_control):
            grant=self.timed('selection_and_menu_seconds',self.policy.choose,self.public)
            if grant is None: break
            R.require(grant.control[0]==tick, 'not_current_DCI')
            self.timed('actual_submission_seconds',self.port.submit,grant)
            self.timed('public_commit_seconds',self.public.commit,grant)
            self.grant_log.append((tick,grant.ue,grant.width,grant.interval,grant.pid,grant.ndi))
        self.timed('settlement_seconds',self.settle)
        self.index+=1

    def result(self):
        R.require(self.complete, 'incomplete_is_not_business_failure')
        summary=self.runtime.terminal_summary(require_complete=True)
        timely=sum(v['timely'] for v in summary['classes'].values())
        R.require(timely==sum(v[1] for v in self.journal.values()), 'endpoint_journal_mismatch')
        counts={c:v['generated'] for c,v in summary['classes'].items()}
        if self.runtime.endpoints.source_scope=='complete_finite_burst':
            R.require(counts==S.EXPECTED_COUNTS, 'full_denominator_changed')
        return dict(identity=IDENTITY,policy=self.name,phase=self.phase,summary=summary,
            timely=timely,source_receipt=self.runtime._source_receipt,
            runtime_costs=dict(self.runtime.costs),public_costs=dict(self.public.metrics),
            wall_components=dict(self.costs),grants=len(self.grant_log),
            timely_tokens=sorted(t for t,(_,ok) in self.journal.items() if ok),
            grant_sha256=S.fingerprint(self.grant_log),debt_sha256=S.fingerprint(self.public.debt.snapshot()),
            private_journal_sha256=S.fingerprint(self.journal),
            online_budget_certified=False,training_updates=0,phase_robustness_proven=False)
