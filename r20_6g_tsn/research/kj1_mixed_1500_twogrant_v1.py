"""Complete, paired development comparison; the policies see only public state."""
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
import argparse
import csv
import gzip
import hashlib
import json
import random
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

from r20_6g_tsn.research import kj1_public_demand_window_v1 as Q
from r20_6g_tsn.research import kj1_scenario_padding_bsr_v1 as B
from r20_6g_tsn.research import kj1_scenario_common_e1_v1 as M

S, R, C = M.S, M.R, M.C
ID = 'KJ1_MIXED_1500_TWOGRANT_V1'
OUT = Path(__file__).resolve().parents[1]/'artifacts'/'kj1_mixed_1500_twogrant_v1_20261111'
COUNTS = dict(S.EXPECTED_COUNTS, E2=1500)
HORIZON = 1005 * R.MS
POINTS = M.control_points(HORIZON)


def save(path, value):
    raw = json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_bytes(gzip.compress(raw, mtime=0) if path.suffix == '.gz' else raw)
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rng(sample, purpose):
    key = f'{ID}/DEV/{sample}/{purpose}'.encode()
    return random.Random(int.from_bytes(hashlib.sha256(key).digest(), 'big'))


def source(sample):
    parent = json.loads(R.PARENT.read_bytes())
    cells = [(r['slot'], symbol) for r in parent['SR']['ranges'] for symbol in r['symbols']
             for _ in range(r['PRB_inclusive'][0], r['PRB_inclusive'][1]+1)]
    groups = defaultdict(list)
    for ue in range(4, 10000):
        groups[(ue%2,) + cells[(ue//2)//12]].append(ue)
    quota = {k: len(v)*1496//9996 for k,v in groups.items()}
    order = sorted(groups, key=lambda k: (-(len(groups[k])*1496 % 9996), k))
    for k in order[:1496-sum(quota.values())]:
        quota[k] += 1
    draw = rng(sample, 'roster')
    roster = sorted([0, 1, 2, 3] + [u for k in sorted(groups) for u in draw.sample(groups[k], quota[k])])
    draw = rng(sample, 'arrivals')
    rows = [C.SourceMessage(u, 'E2', (bisect_right(M.PREFIX,draw.randrange(M.PREFIX[-1]))-1)*R.MS,
                            f'{sample}:E2:{u}',bytes(range(20))) for u in roster]
    rows += [C.SourceMessage(u, c, e*R.MS, f'{sample}:{c}:{e}',bytes(range(20)))
             for c,(u,period,phase) in C.PERIODIC.items() for e in range(phase,1000,period)]
    return roster, rows


def source_receipt(rows, roster):
    events = [s for s in rows if s.class_id == 'E2']
    assert len(rows)==3000 and Counter(s.class_id for s in rows)==COUNTS
    assert len({s.token for s in rows})==3000 and len(set(roster))==1500
    assert sorted(s.ue for s in events)==roster and roster[:4]==[0,1,2,3]
    assert all(1<=s.generation_tick//R.MS<=998 for s in events)
    for c,(owner,period,phase) in C.PERIODIC.items():
        assert {(s.ue,s.generation_tick) for s in rows if s.class_id==c}=={(owner,e*R.MS) for e in range(phase,1000,period)}
    assert max(s.deadline_tick for s in rows)<=HORIZON
    return dict(identity=ID, messages=3000,counts=COUNTS,roster_sha256=S.fingerprint(roster),
                source_sha256=S.fingerprint([(s.token,s.ue,s.class_id,s.generation_tick,s.deadline_tick,s.application.hex()) for s in rows]))


class Endpoint(S.EndpointContract):
    def __post_init__(self):
        assert self.source_scope==ID
        S.EndpointContract(**dict(asdict(self),source_scope='complete_finite_burst'))


class Runtime(B.IndexedScenarioRuntime):
    def register_complete(self, rows, roster):
        assert not self._messages and self._source_receipt is None
        receipt=source_receipt(rows,roster)
        super().register_sources(rows)
        self._source_receipt=receipt

    def advance(self, until):
        assert self._source_receipt is not None
        return super().advance(until)


class Episode(M.CommonEpisode):
    def __init__(self, rows, roster, phase, policy):
        self.phase,self.name,self.horizon=phase,policy.name,HORIZON
        law,standard=M.binding(phase)
        endpoint=Endpoint(**dict(asdict(standard),source_scope=ID,reference=ID))
        self.runtime=Runtime(endpoints=endpoint,law=law,horizon_end_tick=HORIZON,
                             gateway_policy='causal_fifo',mode='IDEAL_STRUCTURE')
        self.runtime._sr_occasion_ues=defaultdict(list)
        B.W.bind_profile(self.runtime)
        self.runtime._rx=M.ActiveTimerRx.promote(self.runtime._rx)
        self.runtime._sr_audit=defaultdict(M.audit_deque)
        self.runtime.register_complete(rows,roster)
        self.port=M.DeltaPort(self.runtime)
        self.public=M.PublicState(law,endpoint,HORIZON)
        self.policy=policy
        self.points=POINTS
        self.index=0
        self.costs=Counter()
        self.journal={}
        self.grant_log=[]
        self.complete=False


@dataclass(frozen=True)
class Option:
    step: int
    grant: object
    finish: int
    score: float


def solve(options, caps, limits, forced=None):
    """One event, one radio tile, capped control occasions and exit windows."""
    groups=defaultdict(list)
    for i,o in enumerate(options):
        g=o.grant
        for key in [('ue',g.ue),('tile',g.interval,g.rb,g.width),('exit',o.finish),('control',o.step)]:
            groups[key].append(i)
    row, col, lower, upper=[],[],[],[]
    for k,ids in groups.items():
        row.extend([len(lower)]*len(ids))
        col.extend(ids)
        lower.append(int(k==('control',0)))
        upper.append(limits[k[1]] if k[0]=='control' else caps[k[1]] if k[0]=='exit' else 1)
    matrix=csc_matrix((np.ones(len(row)),(row,col)),shape=(len(lower),len(options)))
    floors=np.zeros(len(options))
    if forced is not None:
        floors[forced]=1
    result=milp(-1e6*np.array([o.score for o in options]),integrality=np.ones(len(options)),
                bounds=Bounds(floors,np.ones(len(options))),constraints=LinearConstraint(matrix,lower,upper),
                options={'mip_rel_gap':0})
    if not result.success:
        raise RuntimeError(f'window optimizer: {result.message}')
    selected=np.flatnonzero(result.x>.5)
    counts=matrix@np.array(result.x>.5,dtype=int)
    assert all(counts>=lower) and all(counts<=upper)
    return selected,sum(options[i].score for i in selected)


def two(public, window, graph):
    if graph is None or not graph.valid or not graph.plan('WINDOW') or window.ue not in graph.ues:
        return window, 'common', None
    if graph.capacities.get(graph.view.forecast_finish(window.interval[1]),0)<=0:
        return window,'common',None
    next_index=bisect_right(POINTS,public.tick)
    known=[u for u in graph.view.candidates() if u>=4 and not public.ues[u].completed]
    if next_index==len(POINTS) or len(known)<2:
        return window,'single_or_final',None
    future=Q.QueryView.from_public(public)
    future.tick=POINTS[next_index]  # geometry only; score and projections stay at the present tick
    slots=[]
    for step,v in enumerate((graph.view,future)):
        for row in v.rows():
            if row[4]!=12:
                continue
            for u in known:
                g=v.grant(u,row)
                if g is not None and v.legal(g):
                    weight=graph.view.score(g)
                    if weight>0:
                        slots.append(Option(step,g,graph.view.forecast_finish(g.interval[1]),weight))
    if not any(o.step for o in slots):
        return window,'no_next',None
    # The frozen shape catalogue consists of disjoint full tiles, sometimes
    # addressable at both control occasions. Enforce that geometry explicitly.
    tiles={(o.grant.interval,o.grant.rb,o.grant.width):o.grant for o in slots}
    unique=list(tiles.values())
    assert not any(Q.overlap(a,b) for i,a in enumerate(unique) for b in unique[i+1:])
    forecast=Q.W.WindowDebt(public,max(g.interval[1] for g in unique))
    if forecast.base._drops or forecast.base._pending:
        return window,'projection_fallback',None
    used=Counter(forecast.base._finishes.values())
    caps={o.finish:forecast.capacity-used[o.finish] for o in slots}
    options=[o for o in slots if caps[o.finish]>0]
    anchor=next((i for i,o in enumerate(options) if o.step==0 and o.grant==window),None)
    if anchor is None or not any(o.step for o in options):
        return window,'no_joint_alternative',None
    if all(o.step or o.grant==window for o in options):
        return window,'unique_first',None
    later=next(o.grant for o in options if o.step)
    limits=[graph.limit,8-future.ledger.controls[later.dci_epoch,later.occasion]]
    winplan,winvalue=solve(options,caps,limits,anchor)
    # Sum of individual best values is a valid upper bound.
    best_by_ue=defaultdict(float)
    for opt in options:
        best_by_ue[opt.grant.ue]=max(best_by_ue[opt.grant.ue],opt.score)
    if sum(best_by_ue.values())<=winvalue+1e-12:
        return window,'optimal_bound',None
    plan,value=solve(options,caps,limits)
    if value<=winvalue+1e-12:
        return window,'tie',None
    first=min((options[i].grant for i in plan if options[i].step==0),key=lambda g:(g.interval,g.ue,g.rb))
    def trace(indices):
        return [dict(step=options[i].step,ue=options[i].grant.ue,rb=options[i].grant.rb,
                     pusch=options[i].grant.interval,exit=options[i].finish,score=options[i].score) for i in indices]
    return first,'changed',dict(tick=public.tick,serial=public.serial,window=asdict(window),picked=asdict(first),
                                window_plan=trace(winplan),two_plan=trace(plan),scores=[winvalue,value])


class Policy:
    def __init__(self,name):
        self.name=name
        self.latencies=[]
        self.active_latencies=[]
        self.flags=Counter()
        self.switches=[]

    def choose(self,public):
        start=time.perf_counter_ns()
        if self.name=='FIFO':
            g=M.CausalPolicy('FIFO').choose(Q.QueryView.from_public(public))
        else:
            g,_,graph=Q.decide(public,'WINDOW')
            if self.name=='TWO' and g is not None:
                g,reason,trace=two(public,g,graph)
                self.flags[reason]+=1
                if trace is not None:
                    self.switches.append(trace)
        elapsed=time.perf_counter_ns()-start
        self.latencies.append(elapsed)
        if g is not None:
            self.active_latencies.append(elapsed)
        return g


def register():
    rows={}
    for sample in (0,1):
        roster,messages=source(sample)
        rows[str(sample)]=source_receipt(messages,roster)
        path=OUT/f'source_{sample}.json'
        data=dict(roster=roster,messages=[(s.token,s.ue,s.class_id,s.generation_tick,s.deadline_tick) for s in messages])
        if path.exists():
            assert json.loads(path.read_bytes())==json.loads(json.dumps(data))
        else:
            save(path,data)
    manifest=dict(identity=ID,sources=rows,implementation=digest(Path(__file__)),
                  protocol=digest(OUT/'PROTOCOL.md'),phases=[0,1920],methods=['FIFO','WINDOW','TWO'],
                  limit_seconds=1200,training=False)
    path=OUT/'registration.json'
    if path.exists():
        assert json.loads(path.read_bytes())==manifest
    else:
        save(path,manifest)
    return manifest


def run():
    reg=register()
    statefile=OUT/'execution.json'
    if statefile.exists():
        raise ValueError('existing execution record; do not overwrite')
    start=time.perf_counter()
    state=dict(complete=[],seconds=0.,status='running')
    save(statefile,state)
    try:
        for sample in (0,1):
            roster,rows=source(sample)
            for phase in reg['phases']:
                for name in reg['methods']:
                    key=f'{sample}_{phase}_{name}'
                    state['current']=key
                    save(statefile,state)
                    lap=time.perf_counter()
                    policy=Policy(name)
                    ep=Episode(rows,roster,phase,policy)
                    assert ep.runtime._source_receipt==reg['sources'][str(sample)]
                    while not ep.complete:
                        if time.perf_counter()-start>=reg['limit_seconds']:
                            raise TimeoutError('registered business time limit')
                        ep.step()
                    res=ep.result()
                    summary=res['summary']
                    assert summary['complete'] and {c:v['generated'] for c,v in summary['classes'].items()}==COUNTS
                    radio={}
                    sr={}
                    for tick,row in ep.runtime._public:
                        if row['kind']=='SR':
                            sr.setdefault(row['ue'],tick)
                        for lcid,sn in row.get('complete_protocols',()):
                            token=ep.runtime._cqf._by_key[row['ue'],lcid,sn]
                            radio[token]=(tick,row['grant_id'])
                    endpoints=[]
                    for s in rows:
                        finish,ok=ep.journal.get(s.token,(None,False))
                        rt,gid=radio.get(s.token,(None,None))
                        endpoints.append([s.token,s.ue,s.class_id,s.generation_tick,s.deadline_tick,rt,gid,finish,ok,sr.get(s.ue)])
                    assert sum(row[8] for row in endpoints)==res['timely']
                    grants=[asdict(g) for g in ep.public.grants.values()]
                    res.update(identity=ID,seconds=time.perf_counter()-lap,flags=policy.flags,
                               switches=len(policy.switches),timing_ns={k:[float(x) for x in np.percentile(v,[50,95])]
                               for k,v in [('all',policy.latencies),('grants',policy.active_latencies)]})
                    res.pop('timely_tokens')
                    save(OUT/f'{key}.json.gz',dict(result=res,endpoints=endpoints,grants=grants,switches=policy.switches))
                    state['complete'].append(key)
                    state['seconds']=time.perf_counter()-start
                    save(statefile,state)
                    print(key,summary['classes']['E2']['timely'],round(res['seconds'],2),flush=True)
        state['status']='complete'
    except BaseException as exc:
        state['status']='stopped'
        state['reason']=repr(exc)
        raise
    finally:
        state['seconds']=time.perf_counter()-start
        save(statefile,state)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['register','run'])
    args=parser.parse_args()
    register() if args.mode=='register' else run()

