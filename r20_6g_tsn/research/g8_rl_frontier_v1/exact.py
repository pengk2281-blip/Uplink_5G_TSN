"""Finite-DAG constrained optimum certificates, with exact policy evaluation."""
from collections import defaultdict
from fractions import Fraction as F
import gzip
import json
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

SIDE=(0,2,3,4)


def load(path):
    with gzip.open(path,'rt',encoding='utf-8') as stream:
        graph=json.load(stream)
    for node in graph['nodes']:
        if node['k']==graph['depth']:
            node['cost']=tuple(map(F,node['cost']))
        else:
            node['actions']=[(a,tuple((F(p),z) for p,z in edges)) for a,edges in node['actions']]
    graph['order']=sorted(range(len(graph['nodes'])),key=lambda n:graph['nodes'][n]['k'],reverse=True)
    graph['default_policy']={int(n):[(a,F(1))] for n,a in graph['policy'].items()}
    return graph


def evaluate(graph,policy):
    value={}
    for n in graph['order']:
        node=graph['nodes'][n]
        if node['k']==graph['depth']:
            value[n]=node['cost'];continue
        aa=policy.get(n,graph['default_policy'][n]); assert sum(w for _,w in aa)==1
        assert all(w>=0 for _,w in aa)
        edges=dict(node['actions']);assert all(a in edges for a,_ in aa)
        value[n]=tuple(sum(w*p*value[z][k] for a,w in aa for p,z in edges[a]) for k in range(5))
    return value[graph['root']]


def forward(graph,policy):
    flow=defaultdict(F);flow[graph['root']]=F(1);total=F(0);value=[F(0)]*5
    for n in reversed(graph['order']):
        mass=flow[n];node=graph['nodes'][n]
        if node['k']==graph['depth']:
            total+=mass
            for k in range(5):value[k]+=mass*node['cost'][k]
        else:
            for a,w in policy.get(n,graph['default_policy'][n]):
                for p,z in dict(node['actions'])[a]:flow[z]+=mass*w*p
    assert total==1
    return tuple(value)


def bellman(graph,weights):
    value={};policy={}
    for n in graph['order']:
        node=graph['nodes'][n]
        if node['k']==graph['depth']:
            value[n]=sum(w*c for w,c in zip(weights,node['cost']));continue
        a,v=min(((a,sum(p*value[z] for p,z in edges)) for a,edges in node['actions']),key=lambda av:av[1])
        value[n]=v;policy[n]=[(a,F(1))]
    return value[graph['root']],policy


def solve(graph,reference,units):
    nodes=graph['nodes'];nt=[n for n in reversed(graph['order']) if nodes[n]['k']<graph['depth']]
    index={n:i for i,n in enumerate(nt)};variables=[];rows=[];columns=[];numbers=[];coeff=[]
    for n in nt:
        for a,edges in nodes[n]['actions']:
            j=len(variables);variables.append((n,a));rows.append(index[n]);columns.append(j);numbers.append(1.)
            cost=[F(0)]*5
            for p,z in edges:
                if nodes[z]['k']<graph['depth']:
                    rows.append(index[z]);columns.append(j);numbers.append(-float(p))
                else:
                    for k in range(5):cost[k]+=p*(nodes[z]['cost'][k]-reference[k])*units[k]
            coeff.append(cost)
    matrix=coo_matrix((numbers,(rows,columns)),shape=(len(nt),len(variables))).tocsc()
    rhs=np.zeros(len(nt));rhs[index[graph['root']]]=1.
    c=np.asarray([[float(v)*1e6 for v in row] for row in coeff]).T
    result=linprog(c[1],A_ub=c[list(SIDE)],b_ub=np.zeros(4),A_eq=matrix,b_eq=rhs,
        bounds=(0,None),method='highs',options={'time_limit':3.,'dual_feasibility_tolerance':1e-8,'primal_feasibility_tolerance':1e-8})
    candidate=None;policy=None;dual=[F(0)]*4
    if result.status==0:
        masses=defaultdict(list)
        for x,(n,a) in zip(result.x,variables):
            if x>0:masses[n].append((a,F(float(x)).limit_denominator(10**12)))
        policy={n:[(a,w/sum(q for _,q in aa)) for a,w in aa] for n,aa in masses.items()}
        candidate=evaluate(graph,policy)
        assert candidate==forward(graph,policy)
        dual=[F(max(0.,-float(v))).limit_denominator(10**8) for v in result.ineqlin.marginals]
    weights=[F(0)]*5;weights[1]=1
    for k,lam in zip(SIDE,dual):weights[k]=lam*units[k]
    lower,dual_policy=bellman(graph,weights)
    lower-=sum(weights[k]*reference[k] for k in SIDE)
    assert all(lam>=0 for lam in dual)
    return dict(numerical_status=int(result.status),message=result.message,variables=len(variables),
        candidate=candidate,candidate_policy=policy,dual_multipliers=dual,weights=weights,
        certified_time_lower_bound=lower,dual_policy=dual_policy)


def shape_identity(graph,potential):
    """Finite-horizon gamma=1 shaping, checked for every admissible action."""
    original={};shaped={};largest=F(0)
    for n in graph['order']:
        node=graph['nodes'][n]
        if node['k']==graph['depth']:
            assert potential[n]==0
            original[n]=shaped[n]=node['cost'][1]
            continue
        action_cost=[];shaped_cost=[]
        for _,edges in node['actions']:
            a=sum(p*original[z] for p,z in edges)
            # Minimize cost: subtract the potential-based reward increment.
            b=sum(p*(shaped[z]+potential[n]-potential[z]) for p,z in edges)
            assert b-a==potential[n]
            largest=max(largest,abs(b-a-potential[n]));action_cost.append(a);shaped_cost.append(b)
        original[n]=min(action_cost);shaped[n]=min(shaped_cost)
    assert shaped[graph['root']]-original[graph['root']]==potential[graph['root']]
    return dict(all_action_bellman_identity=True,max_exact_error=largest,
        root_constant_shift=potential[graph['root']],optimal_actions_unchanged=True)
