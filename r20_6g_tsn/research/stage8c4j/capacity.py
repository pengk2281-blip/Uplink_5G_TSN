"""Exact joint outer bounds and rationally verified causal inner certificates."""
from collections import defaultdict, Counter
from itertools import combinations, product
from fractions import Fraction as F
from .common import *
from .grid import H
from ...model.config import load_model_config
from ...structured_rl.contracts import make_contract
from ..stage8c4g.exact import calendar_after
from ..stage8c4i.feasibility import cohort_region, availability_bound

def certificate(s):
    model=load_model_config(require_verified_gates=False);p=model.tb_failure_probability
    contracts={c['flow_id']:make_contract(c['flow_id'],c['contract']) for c in s['contracts']}
    ids=tuple(sorted(contracts)); groups=defaultdict(list); used=set(); signatures=Counter(); offsets={}
    for q in s['packets']:groups[q['generation_tick']].append(q)
    for g,pp in sorted(groups.items()):
        slots=[tuple(x for x in calendar_after(model,g+model.preparation_ticks,g+q['deadline_duration_ticks'])
            if model.optimistic_delivery(x.end_tick)<=g+q['deadline_duration_ticks']) for q in pp]
        same=tuple(x.opportunity_id for x in slots[0]);assert all(tuple(x.opportunity_id for x in ss)==same for ss in slots)
        assert not used.intersection(same),'cohorts resource coupled; old 2-slot exact decomposition invalid'
        used.update(same);assert 1<=len(same)<=2
        if len(same)==2:assert slots[0][0].end_tick+model.decode_ticks+model.feedback_ticks+model.preparation_ticks<=slots[0][1].start_tick
        ff=tuple(sorted(q['flow_id'] for q in pp));signatures[(ff,len(same))]+=1
        for i in ff:offsets[i]=tuple(model.optimistic_delivery(x.end_tick)-g for x in slots[0])
    required={i:(1-c.epsilon)*s['packet_counts'][i] for i,c in contracts.items()}
    availability_necessary={}
    for i,c in contracts.items():
        if c.has_time:
            L=c.period+offsets[i][0]-c.deadline-1
            assert L>0 and L<c.period,'disjoint internal-pair forced outage intervals'
            maxmiss=2+c.eta*H/(p*p*L)
            required[i]=max(required[i],s['packet_counts'][i]-maxmiss)
            availability_necessary[i]=dict(L_ticks=L,pair_factor=p*p,max_expected_miss=maxmiss,
                proof='E[U]>=p² L [E[M]-2]^+; disjoint internal consecutive-miss intervals; initial/final two omitted')
    outer=[]
    for n in range(1,len(ids)+1):
        for subset in combinations(ids,n):
            cap=F(0);ideal=0
            for (ff,slots),count in signatures.items():
                hit=tuple(i for i in ff if i in subset)
                if not hit:continue
                ideal += count*min(len(hit),slots)
                cap += count*max(sum(v) for v in cohort_region(hit,slots,p))
            demand=sum(required[i] for i in subset)
            outer.append(dict(flows=subset,ideal_upper=ideal,expected_upper=cap,required=demand,
                excludes=demand>cap,deficit=max(F(0),demand-cap)))
    gamma_upper=F(1)
    for v in outer:
        alternatives=[]
        for i in v['flows']:
            N=s['packet_counts'][i];c=contracts[i]
            choices=[((1-c.epsilon)*N,c.epsilon*N)]
            if c.has_time:
                z=availability_necessary[i];budget=c.eta*H/(p*p*z['L_ticks'])
                choices.append((N-2-budget,budget))
            alternatives.append(choices)
        for terms in product(*alternatives):
            gamma_upper=min(gamma_upper,(v['expected_upper']-sum(t[0] for t in terms))/sum(t[1] for t in terms))
    result=dict(id=s['id'],NA=s['NA'],NB=s['NB'],phase=s['phase'],activation=s['activation'],
        packet_counts=s['packet_counts'],outer=outer,availability_necessary=availability_necessary,
        expected_finite_horizon_scope=True,not_pathwise_guarantee=True)
    excluding=[v for v in outer if v['excludes']]
    if excluding:
        result.update(region='I',Gamma_L=None,Gamma_U=gamma_upper,
            proof='joint expected service outer excludes necessary average/availability service',inner=None)
        return result
    regions=[]; time_slacks=[]
    for (ff,slots),count in signatures.items():
        aa=[i for i in ff if contracts[i].has_time]
        if aa:
            assert len(aa)==1 and slots==2,'unsupported inner witness, must not claim feasible'
            a=aa[0];bb=[i for i in ff if i!=a]
            vv=[tuple(1-p*p if i==a else (1-p)**2 if i==b else F(0) for i in ff) for b in bb] if bb else [tuple([1-p*p])]
        else:vv=cohort_region(ff,slots,p)
        regions.append(dict(flows=ff,slots=slots,cohorts=count,vertices=vv))
    for i,c in contracts.items():
        if c.has_time:
            u=availability_bound(c.period,c.deadline,*offsets[i],p)
            time_slacks.append(dict(flow=i,U_ratio_upper=u,eta=c.eta,slack=(c.eta-u)/c.eta))
    # Scientific feasibility LP; not a trainer, does not touch policy/checkpoints.
    from rl_training.stage8c4j_capacity import solve
    weights=solve(ids,regions,contracts,s['packet_counts'],min((v['slack'] for v in time_slacks),default=F(1)))
    service={i:F(0) for i in ids}
    for r,ws in zip(regions,weights):
        assert all(w>=0 for w in ws) and sum(ws)==1
        for v,w in zip(r['vertices'],ws):
            for i,x in zip(r['flows'],v):service[i]+=r['cohorts']*w*x
    avgslack={i:(contracts[i].epsilon-(1-service[i]/s['packet_counts'][i]))/contracts[i].epsilon for i in ids}
    gamma=min((*avgslack.values(),*(v['slack'] for v in time_slacks)))
    result.update(region='F' if gamma>F(1,10) else 'B' if gamma>=0 else 'Unresolved',Gamma_L=gamma,
        Gamma_U=gamma_upper,
        proof='rational verified causal ACK-tree mixture; A fixed first/retry with renewal upper',
        inner=dict(regions=regions,weights=weights,expected_service=service,average_relative_slack=avgslack,time_bounds=time_slacks))
    return result

def main():
    if changes():raise ValueError('history changed')
    rr=[certificate(s) for s in read(OUT/'grid.json')]
    write('feasibility.json',dict(rows=rr,counts=dict(Counter(r['region'] for r in rr)),
        Gamma_scope='certified family lower and necessary service outer; not exact global signed distance'))
    print(Counter(r['region'] for r in rr),flush=True)
    for r in rr:print(r['id'],r['region'],r['Gamma_L'],flush=True)

if __name__=='__main__':main()
