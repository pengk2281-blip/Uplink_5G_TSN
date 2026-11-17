from fractions import Fraction as F
from collections import defaultdict
import torch
from .common import *


def assess(learner,bound,label,budget):
    g=learner.graph
    with torch.no_grad():p=g.probabilities(learner.theta)
    pols={'randomized':g.quantized(p),'greedy':g.greedy(learner.theta)}
    results={};h=100*(g.reference[1]-F(bound['certified_lower_time']))
    for kind,policy in pols.items():
        raw,delta=g.canonical_value(policy,budget,f'assess/{g.plan}/{learner.mode}/{learner.seed}/{label}/{kind}')
        feasible=all(v<=0 for v in delta[1:]);gap=100*(raw[1]-F(bound['certified_lower_time']))
        if feasible:assert gap>=0
        close=feasible and gap<=F(1,1000) and (h==0 or gap<=h/10)
        result=dict(raw_costs=raw,cost_delta_pp=delta,strictly_feasible=feasible,
            numerically_noninferior=all(v<=F(1,100000000) for v in delta[1:]),
            certified_gap_pp=gap if feasible else None,raw_time_minus_lower_pp=gap,
            time_gain_pp=-delta[0],headroom_pp=h,captured_headroom_fraction=None if h==0 else -delta[0]/h,
            near_certified_bound=close,policy=policy)
        results[kind]=result
    row=dict(plan=g.plan,mode=learner.mode,seed=learner.seed,label=label,update=len(learner.logs),
        parameter_hash=thash(learner.theta),results=results,
        role='evaluation only; not an input to sampled optimizer')
    write(OUT/'evaluations'/f'graph{g.plan}_{learner.mode}_seed{learner.seed}_{label}.json',rational(row))
    return row


def coverage(graph,gate,budget):
    """Oracle-based diagnostics stay outside both learners."""
    g=graph;opt={int(n):[(a,F(w)) for a,w in aa] for n,aa in gate['deterministic_certificate'].items()}
    budget.graph(f'coverage/{g.plan}/certificate_support')
    reachable={g.root}
    for node in reversed(g.g['order']):
        if node not in reachable or g.nodes[node]['k']==g.depth:continue
        for a,w in opt[node]:
            if w:
                for probability,z in dict(g.nodes[node]['actions'])[a]:
                    if probability:reachable.add(z)
    relevant={n for n in reachable if g.nodes[n]['k']<g.depth and opt[n][0][0]!=g.ref_policy[n][0][0]}
    p=g.probabilities(torch.zeros(g.mask.shape,dtype=torch.float64)).detach()
    flow=g.occupancy(p,budget,f'coverage/{g.plan}/initial_occupancy')
    budget.graph(f'coverage/{g.plan}/initial_hit_probability')
    hits={}
    for n in g.g['order']:
        node=g.nodes[n]
        if n in relevant:hits[n]=1.
        elif node['k']==g.depth:hits[n]=0.
        else:
            r=g.row[n]
            hits[n]=sum(float(p[r,j])*float(probability)*hits[z]
                for j,(a,ee) in enumerate(node['actions']) for probability,z in ee)
    budget.graph(f'coverage/{g.plan}/initial_time_second_moment')
    moments={}
    for n in g.g['order']:
        node=g.nodes[n]
        if node['k']==g.depth:
            t=float(g.costs[n][0]);moments[n]=(t,t*t)
        else:
            r=g.row[n];moments[n]=tuple(sum(float(p[r,j])*float(probability)*moments[z][q]
                for j,(a,ee) in enumerate(node['actions']) for probability,z in ee) for q in (0,1))
    mean,second=moments[g.root];variance=max(0.,second-mean*mean)
    result=dict(plan=g.plan,certificate_support_relevant_nodes=sorted(relevant),
        relevant_actions={str(n):opt[n][0][0] for n in relevant},
        shortest_relevant_depth=min((g.nodes[n]['k'] for n in relevant),default=None),
        initial_probability_hit_certificate_different_state=hits[g.root],
        initial_expected_visits_certificate_different_states=float(flow[list(relevant)].sum()) if relevant else 0.,
        initial_time_mean_delta_pp=mean,initial_time_variance_pp2=variance,
        interpretation='certificate-different states, not a proof every such state/action improves the full outcome',
        supplied_to_sampled_training=False)
    write(OUT/f'coverage_graph{g.plan}.json',result);return result
