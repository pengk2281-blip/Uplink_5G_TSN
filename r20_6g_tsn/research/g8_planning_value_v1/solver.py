from collections import defaultdict
from fractions import Fraction as F
from time import monotonic
import gzip,json
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix


class Limit(Exception):pass


def expected(edges,values):
    return tuple(sum((prob*values[n][i] for prob,n in edges),F(0)) for i in range(5))


class Graph:
    def __init__(self,p):
        self.p=p;self.nodes=[];self.index={};self.term={};self.actions_count=0;self.begin=monotonic()
        self.root=self.add(0,p.initial)
        at=0
        while at<len(self.nodes):
            if at%100==0:self.guard()
            node=self.nodes[at];k=node['k'];state=node.get('state')
            if k<p.depth:
                for a in p.actions_at(k,state):
                    merged=defaultdict(F)
                    for prob,nxt in p.children(k,state,a):merged[self.add(k+1,nxt)]+=prob
                    node['actions'].append((a,tuple((w,n) for n,w in sorted(merged.items()))))
                    self.actions_count+=1
                    if self.actions_count>150000:raise Limit('state_actions>150000')
            at+=1
        self.order=sorted(range(len(self.nodes)),key=lambda n:self.nodes[n]['k'],reverse=True)
        self.edf={};self.best={};self.policy={}
        for n in self.order:
            node=self.nodes[n]
            if node['k']==p.depth:self.edf[n]=self.best[n]=node['cost'];continue
            a=p.edf_action(node['k'],node['state']);edges=dict(node['actions'])[a]
            self.edf[n]=expected(edges,self.edf)
            vv=[(action,expected(ee,self.best)) for action,ee in node['actions']]
            action,value=min(vv,key=lambda av:(av[1][0]+av[1][1],p.tie(av[0])))
            self.policy[n]=action;self.best[n]=value
            if n%100==0:self.guard()
        # EDF baseline optimizes its first action, exactly as the old rule.
        root=self.nodes[self.root]
        aa=[(a,expected(ee,self.edf)) for a,ee in root['actions']]
        self.first,self.F=min(aa,key=lambda av:(av[1][0]+av[1][1],p.tie(av[0])))
        self.D=self.best[self.root];self.seconds=monotonic()-self.begin

    def guard(self):
        if len(self.nodes)>50000:raise Limit('states>50000')
        if monotonic()-self.begin>10:raise Limit('graph_DP_seconds>10')

    def add(self,k,raw):
        if k==self.p.depth:
            state=self.p.canonical(k,raw);cost=self.p.metrics(state)
            assert cost==self.p.metrics(raw),'terminal compression changed cost'
            key=(k,cost)
            if key not in self.index:
                self.index[key]=len(self.nodes);self.nodes.append(dict(k=k,cost=cost,representative=state))
            return self.index[key]
        state=self.p.canonical(k,raw);key=(k,state)
        if key not in self.index:
            self.index[key]=len(self.nodes);self.nodes.append(dict(k=k,state=state,actions=[]))
        return self.index[key]

    def evaluate(self,selector):
        vv={}
        for n in self.order:
            node=self.nodes[n]
            if node['k']==self.p.depth:vv[n]=node['cost'];continue
            a=selector(n,node)
            assert a in dict(node['actions']),'policy not admissible'
            vv[n]=expected(dict(node['actions'])[a],vv)
        return vv[self.root]

    def weighted_min(self,weights):
        values={}
        for n in self.order:
            node=self.nodes[n]
            if node['k']==self.p.depth:values[n]=sum(w*v for w,v in zip(weights,node['cost']));continue
            values[n]=min(sum((prob*values[z] for prob,z in ee),F(0)) for _,ee in node['actions'])
        return values[self.root]

    def dump(self,path):
        data=dict(nodes=self.nodes,root=self.root,depth=self.p.depth,policy=self.policy,first=self.first,
                  F=self.F,D=self.D,seconds=self.seconds,actions_count=self.actions_count)
        def encode(x):
            if isinstance(x,F):return str(x)
            if isinstance(x,dict):return {str(k):encode(v) for k,v in x.items()}
            if isinstance(x,(tuple,list)):return [encode(v) for v in x]
            return x
        path.parent.mkdir(parents=True,exist_ok=True)
        with gzip.open(path,'xt',encoding='utf-8') as f:json.dump(encode(data),f,separators=(',',':'))


def joint(g,baseline):
    # State-action occupancy formulation; only edges into terminal states carry
    # centered terminal costs. All arithmetic certificates use original F costs.
    p=g.p;scale=1e6;settled=sum(v.N+p.q[i] for i,v in enumerate(p.obs.flows)) or 1
    units=(F(1),F(1),F(1),F(1,settled),F(1));side=(0,2,3,4)
    nonterminal=[n for n in range(len(g.nodes)) if g.nodes[n]['k']<p.depth]
    eq_index={n:i for i,n in enumerate(nonterminal)};variables=[]
    ri=[];ci=[];va=[];terminal_coeff=[]
    for n in nonterminal:
        for a,edges in g.nodes[n]['actions']:
            j=len(variables);variables.append((n,a,edges));ri.append(eq_index[n]);ci.append(j);va.append(1.)
            centered=[F(0)]*5
            for prob,z in edges:
                child=g.nodes[z]
                if child['k']<p.depth:ri.append(eq_index[z]);ci.append(j);va.append(-float(prob))
                else:
                    for i in range(5):centered[i]+=prob*(child['cost'][i]-baseline[i])*units[i]
            terminal_coeff.append(centered)
    matrix=coo_matrix((va,(ri,ci)),shape=(len(nonterminal),len(variables))).tocsc()
    target=np.zeros(len(nonterminal));target[eq_index[g.root]]=1.
    coeff=np.asarray([[float(v)*scale for v in vv] for vv in terminal_coeff]).T
    result=linprog(coeff[1],A_ub=coeff[list(side)],b_ub=np.zeros(4),A_eq=matrix,b_eq=target,bounds=(0,None),
        method='highs',options=dict(time_limit=3.,dual_feasibility_tolerance=1e-8,primal_feasibility_tolerance=1e-8))
    answer=dict(solver_status=int(result.status),message=result.message,variables=len(variables),flow_equations=len(nonterminal))
    if result.status!=0:return dict(answer,status='unknown_LP')
    answer['numerical_time_gain']=float(-result.fun/scale)
    # Extract a rational policy and independently propagate it exactly.
    masses=defaultdict(list)
    for value,(n,a,_) in zip(result.x,variables):
        if value>0:masses[n].append((a,F(float(value)).limit_denominator(10**12)))
    probability={}
    for n,aa in masses.items():
        aa=[(a,w) for a,w in aa if w>0];total=sum(w for _,w in aa)
        if total:probability[n]=[(a,w/total) for a,w in aa]
    flow={g.root:F(1)};cost=[F(0)]*5
    for n in reversed(g.order):
        mass=flow.get(n,F(0))
        if not mass:continue
        node=g.nodes[n]
        if node['k']==p.depth:
            for i,v in enumerate(node['cost']):cost[i]+=mass*v
            continue
        aa=probability.get(n,[(g.policy[n],F(1))])
        for a,w in aa:
            for prob,z in dict(node['actions'])[a]:flow[z]=flow.get(z,F(0))+mass*w*prob
    assert sum(flow.get(n,F(0)) for n in range(len(g.nodes)) if g.nodes[n]['k']==p.depth)==1
    cost=tuple(cost);violations={i:cost[i]-baseline[i] for i in side}
    exact_ok=all(v<=0 for v in violations.values());gain=baseline[1]-cost[1]
    answer.update(candidate=cost,candidate_policy=probability,candidate_time_gain=gain,candidate_constraint_deltas=violations,
                  candidate_exact_feasible=exact_ok,candidate_exact_joint=exact_ok and gain>0)
    # Any nonnegative multiplier yields a rigorous Bellman lower bound on time
    # for every feasible randomized policy, regardless of LP solver accuracy.
    raw=[max(0.,-float(x)) for x in result.ineqlin.marginals]
    certificates=[]
    for cap in (10000,100000000,1000000000000):
        lam=[F(x).limit_denominator(cap) for x in raw];weights=[F(0)]*5;weights[1]=1
        for i,w in zip(side,lam):weights[i]=w*units[i]
        minimum=g.weighted_min(weights)
        lower=minimum-sum(weights[i]*baseline[i] for i in side)
        upper=baseline[1]-lower;assert upper>=0,'certificate contradicts feasible baseline'
        certificates.append(dict(multipliers=lam,weights=weights,minimum=minimum,time_gain_upper_bound=upper))
    best=min(certificates,key=lambda x:x['time_gain_upper_bound']);answer['certificate']=best
    if answer['candidate_exact_joint']:answer['status']='exact_joint_witness'
    elif best['time_gain_upper_bound']<=0:answer['status']='exact_no_strict_joint'
    elif best['time_gain_upper_bound']<=F(1,100000000):answer['status']='certified_gain_at_most_1e-8'
    else:answer['status']='unknown_numeric_witness'
    return answer
