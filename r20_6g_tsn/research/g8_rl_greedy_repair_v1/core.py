from fractions import Fraction as F
from pathlib import Path
from time import monotonic
from hashlib import sha256
import json
from ..g8_rl_real_interface_v1.common import BASE,ROOT,read,write,sha
from ..g8_rl_frontier_v1 import exact
from ..g8_public_contract_rule_v1.run import rational

OUT=BASE/'artifacts/g8_rl_greedy_repair_v1'
PROTO=BASE/'docs/G8_RL_GREEDY_REPAIR_V1_PROTOCOL.md'
REPORT=BASE/'docs/G8_RL_GREEDY_REPAIR_FINDINGS_20261015.md'
SEEDS=(42,43,44)
ZERO=(F(0),)*5


def digest(value):
    return sha256(json.dumps(rational(value),sort_keys=True,separators=(',',':')).encode()).hexdigest()


class Budget:
    def __init__(self):
        self.started=monotonic();self.passes=0;self.paths=0;self.backups=0;self.audit_backups=0
    def elapsed(self):return monotonic()-self.started
    def check(self):
        if self.elapsed()>=590:raise TimeoutError('600-second budget reserve')
    def graph(self,label):
        self.check();assert self.passes<120
        self.passes+=1;write(OUT/'graph_counter'/f'{self.passes:03d}.json',dict(label=label,elapsed=self.elapsed()))
    def path(self,label):
        self.check();assert self.paths<768
        self.paths+=1;write(OUT/'path_counter'/f'{self.paths:03d}.json',dict(label=label,elapsed=self.elapsed()))
    def backup(self):
        assert self.backups<9216;self.backups+=1


class Graph:
    def __init__(self,k,path,reference,reference_policy,settled):
        self.plan=k;self.raw=exact.load(path);self.nodes=self.raw['nodes'];self.root=self.raw['root'];self.depth=self.raw['depth']
        self.ref=tuple(map(F,reference));self.reference={int(n):aa[0][0] for n,aa in reference_policy.items()}
        self.actions={n:tuple(a for a,ee in node['actions']) for n,node in enumerate(self.nodes) if node['k']<self.depth}
        assert set(self.reference)==set(self.actions)
        self.settled=settled;self.units=(F(1),F(1),F(1),F(1,settled),F(1));self.order=(1,0,2,3,4)
        self.raw['default_policy']={n:[(a,F(1))] for n,a in self.reference.items()}
        self.raw.pop('policy',None)
        self.reference_vector=self.vector(self.ref)
        self.layout_checks=0
        for n,aa in self.actions.items():
            assert self.reference[n] in aa and len(set(aa))==len(aa)
            for a,ee in self.nodes[n]['actions']:
                assert sum(p for p,z in ee)==1 and all(p>0 and self.nodes[z]['k']==self.nodes[n]['k']+1 for p,z in ee)
                self.layout_checks+=1
    def vector(self,raw):return tuple(100*self.units[j]*raw[j] for j in self.order)
    def tie(self,n,a):return a!=self.reference[n],a is None,a if a is not None else 10**30
    def validate(self,policy):
        assert set(policy)==set(self.actions)
        assert all(a in self.actions[n] for n,a in policy.items())
    def exact_policy(self,policy):
        self.validate(policy);return {n:[(a,F(1))] for n,a in policy.items()}
    def exploration(self,policy):
        self.validate(policy)
        return {n:[(a,F(1,2*len(aa))+(F(1,2) if a==policy[n] else F(0))) for a in aa] for n,aa in self.actions.items()}
    def evaluate(self,policy,budget,label):
        budget.graph(label+'/forward');a=exact.forward(self.raw,policy)
        budget.graph(label+'/backward');b=exact.evaluate(self.raw,policy);assert a==b
        v=self.vector(a);delta=tuple(x-y for x,y in zip(v,self.reference_vector))
        return dict(raw_costs=a,delta_pp=delta,strictly_feasible=all(x<=0 for x in delta[1:]),time_gain_pp=-delta[0])


def bellman(g,budget,mode):
    """The only optimizer inputs are the public graph, reference ties and units."""
    assert mode in ('time_only','lexicographic');budget.graph(f'full/{g.plan}/{mode}/Bellman')
    values={};table={};policy={}
    for n in g.raw['order']:
        node=g.nodes[n]
        if node['k']==g.depth:values[n]=g.vector(node['cost']);continue
        row={a:tuple(sum(p*values[z][j] for p,z in ee) for j in range(5)) for a,ee in node['actions']}
        a=min(row,key=lambda a:((row[a] if mode=='lexicographic' else (row[a][0],)),g.tie(n,a)))
        policy[n]=a;values[n]=row[a];table[n]=row
    g.validate(policy)
    return dict(policy=policy,Q=table,root_vector=values[g.root],mode=mode)


def assess(g,policy,bound,budget,label,seed=None,method=None):
    g.validate(policy)
    greedy=g.evaluate(g.exact_policy(policy),budget,label+'/greedy')
    exploration=g.evaluate(g.exploration(policy),budget,label+'/exploration_epsilon_half')
    lower=F(bound['certified_lower_time']);h=100*(g.ref[1]-lower)
    raw_time=greedy['raw_costs'][1];gap=100*(raw_time-lower)
    if greedy['strictly_feasible']:assert gap>=0
    near=greedy['strictly_feasible'] and gap<=F(1,1000) and (h==0 or gap<=h/10)
    if g.plan==1:near=near and raw_time<=g.ref[1]
    accepted=greedy['strictly_feasible']
    result=dict(plan=g.plan,label=label,seed=seed,method=method,policy_hash=digest(policy),policy=policy,
        greedy=greedy,exploration=exploration,headroom_pp=h,raw_time_minus_lower_pp=gap,
        certified_feasible_gap_pp=gap if accepted else None,near_bound=near,
        captured_headroom=None if h==0 else greedy['time_gain_pp']/h,
        deployment_accepted=accepted,deployment_policy='candidate' if accepted else 'unchanged_reference',
        deployed_cost_delta_pp=greedy['delta_pp'] if accepted else ZERO,
        deployed_time_gain_pp=greedy['time_gain_pp'] if accepted else F(0),
        exact_model_deployment_validation=True,returned_to_sampler=False)
    write(OUT/'evaluations'/f'{label}.json',rational(result));return result
