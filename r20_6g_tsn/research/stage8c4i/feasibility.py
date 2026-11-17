"""Inner causal witnesses and outer joint capacity certificates, not heuristic verdicts."""
from collections import defaultdict
from itertools import combinations, product
from fractions import Fraction as F
from math import ceil
from .common import *
from ...model.config import load_model_config
from ..stage8c4g.exact import calendar_after

def cohort_region(flows, slots, p=F(1,10)):
    """Exact finite causal decision trees for <=2 disjoint legal ULs, ACK before next UL.
    Coordinates are expected successful packets, not independent per-flow maxima.
    The convex hull of these vectors is the randomized per-cohort service region.
    """
    ids=tuple(flows); vectors=set(); q=1-p
    if slots==1:
        for a in (*ids,None):vectors.add(tuple(q if a==i else F(0) for i in ids))
    elif slots==2:
        for a in (*ids,None):
            if a is None:
                for b in (*ids,None):vectors.add(tuple(q if b==i else F(0) for i in ids))
                continue
            for good,bad in product((*[i for i in ids if i!=a],None),(*ids,None)):
                vectors.add(tuple((q if i==a else F(0))+(q*q if i==good else F(0))+
                                  (p*q if i==bad else F(0)) for i in ids))
    else:raise ValueError('V2 disjoint cohort scope requires one/two ULs')
    return sorted(vectors)

def availability_bound(period, deadline_offset, d1, d2, p=F(1,10)):
    """Stationary dominating renewal upper bound for the A-first/retry witness.
    Packet miss q=p²; initial receiver outage-free => finite integral <= stationary.
    Frozen survival=period and threshold first_deadline+period+1.
    """
    q=p*p
    previous_two=q*q*((1-p)*d1+p*(1-p)*d2+q*period)
    previous_exactly_one=q*(1-q)*q*(period-deadline_offset-1)
    return (previous_two+previous_exactly_one)/period

def main():
    if changes():raise ValueError('history changed')
    model=load_model_config(require_verified_gates=False);cfg=read(V2);rows=[]
    oldbounds={x['scenario']:x for x in read(PRE/'analysis.json')['physical_bounds']}
    for s in read(PRE/'development_V2_traces.json'):
        cohorts=defaultdict(list); ids=tuple(sorted(s['packet_counts']))
        for p in s['packets']:
            g=p['generation_tick'];d=g+p['deadline_duration_ticks']
            ops=tuple(q for q in calendar_after(model,g+model.preparation_ticks,d)
                if model.optimistic_delivery(q.end_tick)<=d)
            cohorts[g].append((p,ops))
        subsets=[];expected_minimum={i:(1-F(cfg['class_'+next(c['contract'] for c in s['contracts'] if c['flow_id']==i)]['epsilon']))*s['packet_counts'][i] for i in ids}
        minimum={i:ceil(v) for i,v in expected_minimum.items()}
        for k in range(1,len(ids)+1):
            for subset in combinations(ids,k):
                cap=sum(min(len(items),len({q.opportunity_id for p,ops in items for q in ops}))
                    for group in cohorts.values() if (items:=[(p,ops) for p,ops in group if p['flow_id'] in subset]))
                demand=sum(minimum[i] for i in subset);em=sum(expected_minimum[i] for i in subset)
                subsets.append(dict(flows=subset,ideal_capacity=cap,minimum_required=demand,
                    minimum_required_expectation=em,deficit=max(0,demand-cap),
                    expected_deficit=max(F(0),em-cap)))
        full=next(x for x in subsets if len(x['flows'])==len(ids))
        assert full['ideal_capacity']==oldbounds[s['id']]['perfect_radio_on_time_upper']
        signatures={}; arrival_disjoint=True;last_slot=set()
        for g,group in sorted(cohorts.items()):
            sets=[{q.opportunity_id for q in op} for _,op in group]
            assert all(x==sets[0] for x in sets),'same-cohort paths not identical'
            if last_slot.intersection(sets[0]):arrival_disjoint=False
            last_slot.update(sets[0]); signature=(tuple(sorted(p['flow_id'] for p,_ in group)),len(sets[0]))
            signatures[signature]=signatures.get(signature,0)+1
        region=[dict(flows=ff,slots=n,cohorts=count,vertices=cohort_region(ff,n)) for (ff,n),count in signatures.items()]
        witness=None
        if full['minimum_required_expectation']>full['ideal_capacity']:
            label='Infeasible'; proof='joint perfect-radio resource outer bound excludes target'
        else:
            # Only the two one-A/one-B normal/phase cases have this constructive witness.
            assert ids==('A0','B0') and len(region)==2
            first=next(iter(cohorts.values()));p,ops=next(v for v in first if v[0]['flow_id']=='A0')
            assert len(ops)==2
            assert ops[0].end_tick+model.decode_ticks+model.feedback_ticks+model.preparation_ticks<=ops[1].start_tick
            gen=p['generation_tick'];deliv=[model.optimistic_delivery(q.end_tick)-gen for q in ops]
            assert max(deliv)<=p['deadline_duration_ticks']
            A=cfg['class_A'];B=cfg['class_B'];P=A['period_ticks'];D=p['deadline_duration_ticks']
            u=availability_bound(P,D,*deliv,model.tb_failure_probability)
            ma=model.tb_failure_probability**2;mb=1-(1-model.tb_failure_probability)**2
            epsA,epsB,eta=F(A['epsilon']),F(B['epsilon']),F(A['eta_time'])
            assert ma<=epsA and mb<=epsB and u<=eta,'causal inner witness not feasible'
            slack=[(epsA-ma)/epsA,(epsB-mb)/epsB,(eta-u)/eta]
            witness=dict(policy='A first; ACK->B if due; NACK->A retry; idle otherwise',
                ACK_before_retry=True,receiver_report_not_needed_for_action=True,
                A_expected_miss=ma,B_expected_miss=mb,A_unavailability_expected_upper=u,
                A_delivery_offsets_ticks=deliv,normalized_tolerance_slack=slack,
                renewal_proof='q=p²; previous run exactly1 has probability q(1-q), >=2 has q²; sum half-open outage integrals; zero initial state dominated by stationary.',
                finite_and_periodic_expected_scope=True)
            label='Boundary' if min(slack)<=F(1,10) else 'Feasible';proof='constructive causal expected SLA inner witness'
        audit=read(PRE/'audits'/f"{s['id'].split('/')[-1]}_B4.json")
        n=len(audit);free=sum(a['reasonable']>1 for a in audit)
        tie=sum(a['legal']>=2 and F(a['gap'])==0 for a in audit)
        rows.append(dict(scenario=s['id'],family=s['source_family'],classification=label,proof=proof,
            ideal_full_bound=full,subset_certificates=subsets,cohort_slots_disjoint=arrival_disjoint,
            expected_service_region=region,expected_region_description='Minkowski sum of cohort convex hulls; availability adds cross-cohort renewal constraints; inner/outer certificates, not complete joint random SLA polytope.',
            causal_witness=witness,decisions=n,DFR=F(free,n),DFR_count=free,
            structural_learning_upper=tie if label!='Infeasible' else 0))
    agg={}
    for label in ('Feasible','Boundary','Infeasible'):
        rr=[x for x in rows if x['classification']==label];n=sum(x['decisions'] for x in rr)
        agg[label]=dict(scenarios=len(rr),decisions=n,DFR_count=sum(x['DFR_count'] for x in rr),
            DFR=F(sum(x['DFR_count'] for x in rr),n) if n else None,
            structural_learning_upper=sum(x['structural_learning_upper'] for x in rr))
    write('feasibility.json',dict(rows=rows,by_class=agg,probability_scope='fixed iid p=.1 expected SLA, not every realized tape',
        all_outcome_guarantee=False,all_failure_has_positive_probability=True,protocol_sha=sha(ROOT/'docs/STAGE8C4I_PROTOCOL.md')))
    for r in rows:print(r['family'],r['classification'],r['ideal_full_bound'],'DFR',float(r['DFR']),flush=True)

if __name__=='__main__':main()
