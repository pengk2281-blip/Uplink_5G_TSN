from fractions import Fraction as F
from collections import defaultdict
from dataclasses import replace
from statistics import mean,pvariance
from time import perf_counter_ns
from r20_6g_tsn.model.config import load_model_config
from r20_6g_tsn.structured_rl.opportunity import JointOpportunity
from r20_6g_tsn.research.stage8c3c.test_structured import fixture
from r20_6g_tsn.research.stage8c4_analysis.exact import Window
from .common import *

def boundary():
    ob,ct,op=fixture(deadlines=(19200,19200),z=(F(4),F(4,5)),classes=('B','B'))
    ob=replace(ob,flows=(replace(ob.flows[0],N=5,M=5),replace(ob.flows[1],N=5,M=1)))
    op=JointOpportunity(load_model_config(require_verified_gates=False)).calculate(ob,ct)
    w=Window(load_model_config(require_verified_gates=False),ob,ct,op)
    q={goal:w.root_q(goal) for goal in ('drift','services','sla_excess','sla_satisfied')}
    debts=[dict(flow=v.contract.flow_id,Z=v.Z,epsilon=v.contract.epsilon,N=v.N,M=v.M,
        public_margin=v.contract.epsilon-F(v.M,v.N)) for v in ob.flows]
    write('boundary_counterexample.json',dict(flows=debts,Q=q,
        drift_choice=max(q['drift'],key=q['drift'].get),satisfaction_choice=max(q['sla_satisfied'],key=q['sla_satisfied'].get),
        source='New preregistered type of counterexample requested by user; synthetic known state, not chosen performance scene.',
        mathematical_result='Reflected debt level and miss-rate boundary margin are different states. Linear drift and threshold-satisfied count need not have the same optimizer.'))

def noise():
    groups=defaultdict(list)
    for f in (OUT/'replays').glob('*.json'):
        for r in read(f):
            root=r['root']
            for v in r['outcomes']:
                groups[(root['trace'],root['tick'],v['continuation'],v['action'])].append(v)
    pairs=read(OUT/'summary.json')['paired_means'];ns=[]
    for r in pairs:
        ka=(r['trace'],r['tick'],r['kind'],r['actions'][0]);kb=(*ka[:-1],r['actions'][1])
        a=sorted(groups[ka],key=lambda v:v['replica']);b=sorted(groups[kb],key=lambda v:v['replica'])
        for ch in ('Z','Y','excess','sat','avail','OT'):
            def target(v):
                if ch in ('Z','Y'):return sum(float(F(x)) for x in v['costs']['long'][ch] if x is not None)
                return v['long'][ch]
            aa=list(map(target,a));bb=list(map(target,b));delta=[x-y for x,y in zip(aa,bb)]
            independent=pvariance(aa)+pvariance(bb);matched=pvariance(delta)
            ns.append(dict(trace=r['trace'],tick=r['tick'],kind=r['kind'],channel=ch,
                independent_draw_variance=independent,matched_variance=matched,
                nonzero_signs=len(set((v>0)-(v<0) for v in delta if abs(v)>1e-8))))
    summary=[]
    for kind in sorted(set(r['kind'] for r in ns)):
        for ch in ('Z','Y','excess','sat','avail','OT'):
            rr=[r for r in ns if r['kind']==kind and r['channel']==ch]
            independent=sum(r['independent_draw_variance'] for r in rr);matched=sum(r['matched_variance'] for r in rr)
            summary.append(dict(kind=kind,channel=ch,within_four_tape_independent_sum=independent,
                within_four_tape_matched_sum=matched,matched_over_independent=matched/independent if independent else None,
                opposing_realization_sign_pairs=sum(r['nonzero_signs']>1 for r in rr)))
    write('CRN_variance.json',dict(rows=ns,summary=summary,
        limitation='Four conditional noise completions. Variance ratios are exploratory, not asymptotic noise estimates or independence of roots.'))

def profile():
    calc=JointOpportunity(load_model_config(require_verified_gates=False));rows=[]
    for s in read(DEV):
        for r in read(PRE/f'forward/42/{s["id"]}.json')['rule']:
            ob,ct,op=restore(r);t=perf_counter_ns();actual=calc.calculate(ob,ct);ns=perf_counter_ns()-t
            if (actual.X,actual.U,actual.H,actual.legal_mask)!=(op.X,op.U,op.H,op.legal_mask):raise ValueError('O reference identity')
            rows.append(dict(trace=s['id'],tick=ct.tick,ns=ns,candidates=len(ct.candidates),depth=actual.depth,branches=actual.branches))
    write('O_fresh_timing.json',dict(rows=rows,summary=stats(r['ns'] for r in rows),
        limitation='One fresh per-state exact-O evaluation, same host as diagnostic approximate timing. No deadline/real-time guarantee; approximation excludes feature construction/H time.'))

def joint_satisfaction():
    mismatches=[];forks=0;classA_counts=set()
    for p in (OUT/'replays').glob('*.json'):
        for root in read(p):
            for r in root['outcomes']:
                forks+=1;rows=r['long']['flows']
                joint=sum(v['avg_sat'] and (v['time_excess'] is None or v['time_excess']==0) for v in rows)
                if joint!=r['long']['sat']:mismatches.append((p.stem,root['root']['tick'],r['continuation'],r['action']))
                classA_counts.update(v['N'] for v in rows if v['time_excess'] is not None)
    write('joint_SLA_scope.json',dict(forks=forks,average_vs_joint_sat_mismatches=mismatches,
        ClassA_final_packet_counts=sorted(classA_counts),
        explanation='Class A has 8 packets, epsilon=.1: even one miss exceeds average SLA. Average-SLA satisfaction thus implies no miss and zero unavailability in these reset traces. Joint and average satisfaction count coincide here; this is NOT a general redundancy of time SLA.',
        policy_or_contract_changed=False))

if __name__=='__main__':boundary();noise();profile();joint_satisfaction()
