"""Paired suffix interventions, identical frozen continuation and trace.

Actual future outcomes are consumed only by the event kernel. These are
post-hoc evaluator effects, never an idle permission or agent feature.
"""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import copy
import json
import statistics as st
from collections import Counter,defaultdict
from fractions import Fraction
from contextlib import contextmanager
from dataclasses import asdict, fields
from functools import lru_cache
from unittest.mock import patch
from tools.audit_stage8b_idle import OUT,OLD,read,write,capture,native_observation
from tools.run_stage8b_native import bindings,case
from r20_6g_tsn.mechanisms.vq_native import NativeEnvironment
from r20_6g_tsn.model.config import load_model_config
from rl_training.vq_native_runtime import NativeRL
from r20_6g_tsn.baselines.base_scheduler import Context


@lru_cache(maxsize=8192)
def _scalar_record(record):
    values = {f.name:getattr(record,f.name) for f in fields(record)}
    if any(type(v) not in (str,int,float,bool,type(None)) for v in values.values()):
        raise ValueError('cached log row must contain scalar immutable fields')
    return values


def log_asdict(obj):
    """Exactly the same Context log value, avoiding recursive scalar deep copies.

    Physics, context seen by policy, events and history are unchanged. Only the
    append-only diagnostic log serializer uses this equality-tested shortcut.
    """
    if not isinstance(obj,Context):return asdict(obj)
    value={f.name:getattr(obj,f.name) for f in fields(obj)}
    value['candidates']=tuple(dict(_scalar_record(p)) for p in obj.candidates)
    value['feedback_history']=tuple(dict(_scalar_record(p)) for p in obj.feedback_history)
    return value


class DeferredContext(dict):
    """Append-only frozen Context; materialize log fields only if inspected.

    The kernel/policy never consumes this log dictionary. Inspection via items
    or indexing returns exactly dataclasses.asdict values. No event is omitted.
    """
    def __init__(self,context):
        super().__init__((f.name,None) for f in fields(context));self.context=context

    def __getitem__(self,key):
        if key not in self:raise KeyError(key)
        value=getattr(self.context,key)
        return tuple(dict(_scalar_record(p)) for p in value) if key in ('candidates','feedback_history') else value

    def items(self):return ((key,self[key]) for key in self.keys())
    def get(self,key,default=None):return self[key] if key in self else default
    def __eq__(self,other):return dict(self.items())==other
    def __ne__(self,other):return not self==other


def deferred_log_asdict(obj):return DeferredContext(obj) if isinstance(obj,Context) else asdict(obj)


@contextmanager
def compact_log_serialization():
    with patch('r20_6g_tsn.adapters.scheduler_adapter.asdict',side_effect=deferred_log_asdict):yield


def clone_env(env):
    """Append-only historic rows are shallow-copied; mutable runtime is deep-copied."""
    sim=env.base._sim;memo={id(env.c):env.c,id(sim._specs):sim._specs,
        id(sim.outcomes._outcomes):sim.outcomes._outcomes}
    for items in [sim.log,sim.decisions,sim._served,sim._feedback,env.records,env.cost_steps,env.ledger.rows,env.base.steps]:
        memo[id(items)]=list(items)
    for p in sim.packets.values():
        memo[id(p.spec)]=p.spec;memo[id(p.state_history)]=list(p.state_history)
    for event in sim.queue._heap:memo[id(event)]=event
    return copy.deepcopy(env,memo)


def endpoint(env,targets):
    flows=defaultdict(lambda:[0,0])
    for p in env.base._sim.packets.values():
        flows[p.flow_id][0]+=1;flows[p.flow_id][1]+=int(p.on_time)
    n=sum(v[0] for v in flows.values());o=sum(v[1] for v in flows.values())
    rates={f:(N-O)/N for f,(N,O) in flows.items()};excess=[max(0.,rates[f]-float(Fraction(targets[f]))) for f in flows]
    return dict(N=n,O=o,primary=st.mean(excess),worst=max(rates.values()),SLA=sum(e<=1e-12 for e in excess)/len(excess),
        flows={f:dict(N=N,O=O,miss= rates[f]) for f,(N,O) in flows.items()})


def greedy(actor,o):
    # Numerical helper is external to the dependency-free migration modules.
    return __import__('rl_training.stage8b_idle_diagnostics',fromlist=['greedy']).greedy(actor,o)


def fork(env,action,actor,targets):
    branch=clone_env(env);o=branch.step(action)[0]
    while not branch.base.terminated:o=branch.step(greedy(actor,o))[0]
    return endpoint(branch,targets)


def labels(actual,alternative,idle=False):
    d=actual['O']-alternative['O'];p=actual['primary']-alternative['primary']
    same=actual['flows']==alternative['flows']
    return dict(NEW_minus_alternative_O=d,NEW_minus_alternative_primary=p,
        improves_SLA=p<-1e-12,improves_delivery=d>0,no_effect=same,
        causes_extra_miss=d<0,worsens_SLA=p>1e-12,idle_degradation=idle and (d<0 or p>1e-12),
        tradeoff=(d>0 and p>1e-12) or (d<0 and p<-1e-12))


def finish(results,idle,checks,worker=None):
    counts=defaultdict(Counter);idlecounts=Counter()
    for row in results:
        for name,flag in row['effects'].items():
            if type(flag) is bool:counts[str(row['policy_seed'])][name]+=flag
    for row in idle:
        e=row['effects'];idlecounts['alternative_better_delivery']+=e['NEW_minus_alternative_O']<0
        idlecounts['actual_idle_better_delivery']+=e['NEW_minus_alternative_O']>0
        idlecounts['equal_delivery']+=e['NEW_minus_alternative_O']==0
        idlecounts['equal_per_flow_results']+=e['no_effect']
    v=dict(passed=bool(checks) and all(checks),interventions=len(results),idle_probes=len(idle),counts={k:dict(v) for k,v in counts.items()},
        idle_counts=dict(idlecounts),held_out=False,optimizer_steps=0,G8=False,
        scope='fixed realized trace and frozen NEW continuation. Outcome labels only evaluator; overlap flags, not exclusive causal bins.',
        global_optimal_idle_necessity_proved=False,worker=worker,
        executor='independent CPU evaluator processes; no policy/trace/budget change')
    write(OUT/('intervention_review.json' if worker is None else f'worker{worker}_review.json'),v)
    print(json.dumps(v,ensure_ascii=False,indent=2));return v


def aggregate():
    results=[];idle=[];checks=[]
    paths=sorted((OLD/'development/replays').glob('*_NEW_*.json'))
    for path in paths:
        shard=read(OUT/'interventions'/f'{path.stem}.json')
        results+=shard['changes'];idle+=shard['idle'];checks+=shard['checks']
    if len(paths)!=24 or len(results)!=4410 or len(idle)!=742:raise ValueError('incomplete intervention coverage')
    return finish(results,idle,checks)


def run(worker=None,workers=1):
    capture();c=load_model_config();changes=read(OUT/'same_state_policy_differences.json')['events'];lookup=defaultdict(dict)
    for row in changes:lookup[row['case'],row['trace_seed'],row['policy_seed']][row['index']]=row
    results=[];idle=[];checks=[]
    paths=sorted((OLD/'development/replays').glob('*_NEW_*.json'))
    if worker is not None:paths=paths[worker::workers]
    for path in paths:
        r=read(path);seed=r['policy_seed'];name=r['template'];trace=r['trace_seed'];key=(name,trace,seed)
        targetfile=OUT/'interventions'/f'{path.stem}.json'
        if targetfile.exists():
            shard=read(targetfile);results+=shard['changes'];idle+=shard['idle'];checks+=shard['checks'];continue
        actor=NativeRL.load(OLD/'development/training/NEW'/f'seed{seed}'/'last.pt',expected_bindings=bindings())
        before=actor.parameter_digest();s,t=case(name,256,trace);env=NativeEnvironment(c,'L2_Z',t);o,_=env.reset(s)
        original=dict(N=r['metrics']['generated'],O=r['metrics']['on_time'])
        # Independent outcome endpoint from archived packet denominator.
        f=defaultdict(lambda:[0,0])
        for p in r['packets'].values():f[p['spec']['flow_id']][0]+=1;f[p['spec']['flow_id']][1]+=int(p['on_time'])
        rates={flow:(N-O)/N for flow,(N,O) in f.items()};ex=[max(0.,rates[flow]-float(Fraction(t[flow]))) for flow in f]
        original.update(primary=st.mean(ex),worst=max(rates.values()),SLA=sum(x<=1e-12 for x in ex)/len(ex),
            flows={flow:dict(N=N,O=O,miss=rates[flow]) for flow,(N,O) in f.items()})
        rows=[];idles=[];ok=[]
        for j,step in enumerate(r['active_cost_steps']):
            if o!=native_observation(r['active_observations'][j]):
                # Archived opportunity IDs were intentionally omitted by the observation reader.
                from dataclasses import replace
                if replace(o,opportunity_id=None)!=native_observation(r['active_observations'][j]):raise ValueError('prefix input mismatch')
            if j in lookup[key]:
                entry=lookup[key][j];a=entry['Z0_same_state_action']
                if not rows:
                    unchanged=fork(env,step['action'],actor,t);ok.append(unchanged==original)
                    if not ok[-1]:raise ValueError('cloned continuation differs from frozen original')
                alt=fork(env,a,actor,t)
                rows.append(dict(**entry,alternative=alt,actual=original,effects=labels(original,alt,step['action']==0)))
                if step['action']==0 and any(o.action_mask[1:]):
                    ps=r['policy_probabilities'][j];best=max((k for k,b in enumerate(o.action_mask) if b and k),key=lambda k:ps[k])
                    highest=alt if best==a else fork(env,best,actor,t)
                    idles.append(dict(index=j,tick=o.tick,policy_seed=seed,template=name,trace_seed=trace,
                        actual=original,best_current_packet_action=best,alternative=highest,effects=labels(original,highest,True),
                        scope='one action intervention then same NEW continuation; realized fixed trace, NOT global necessity proof'))
                if len(rows)%50==0:print(f'{path.stem}: checked {len(rows)} paired interventions',flush=True)
            o=env.step(step['action'])[0]
        ok.extend([endpoint(env,t)==original,before==actor.parameter_digest()])
        if not all(ok):raise ValueError('frozen prefix/checkpoint changed')
        shard=dict(changes=rows,idle=idles,checks=ok,scope='evaluator-only paired common trace suffix interventions')
        write(targetfile,shard);results+=rows;idle+=idles;checks+=ok
        print(f'{path.stem}: {len(rows)} same-state interventions, {len(idles)} idle packet probes',flush=True)
    return finish(results,idle,checks,worker)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--worker',type=int);parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--aggregate',action='store_true');args=parser.parse_args()
    if args.aggregate:aggregate()
    else:
        if args.worker is not None and not 0<=args.worker<args.workers:raise ValueError('invalid independent evaluator index')
        with compact_log_serialization():run(args.worker,args.workers)
