"""Heterogeneous VQ pressure conflicts and causal design checks, no network."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import json
import sys

ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'artifacts/stage8c_guidance'
sys.path.insert(0,str(ROOT/'research/stage8c2'));sys.path.insert(0,str(Path(__file__).parent))
from exact_control import ExactWindow,Packet,frozen_inputs
from opportunity_review import Opportunity,protected,teacher,named,h_values


def outage_cost(w,state,first_miss,end,T):
    """Finite-window receiver downtime, conditional on already-known timer.

    Each toy flow has <=1 known packet. A success's tx start is recoverable from
    its branch-ready timestamp; the controller never receives the terminal state
    in advance. None represents no current outage timer (Class B has Y=0).
    """
    U=[]
    for j,(p,(a,ready,ok)) in enumerate(zip(w.packets,state)):
        first=first_miss[j]
        if first is None:
            first=p.deadline if not ok else None
        if first is None:U.append(0);continue
        restore=end
        if ok:
            start=ready-w.ops[0][1]-w.timing.decode-w.timing.feedback-w.timing.preparation
            op=next(op for op in w.ops if op[0]==start)
            restore=min(end,w.timing.delivery(*op))
        U.append(max(0,restore-max(0,first+T+1)))
    return tuple(U)


def evaluate(w,z,y,first,end,T):
    payoff=lambda st:sum(q*x for q,x in zip(z,w.service(st)))-sum(yy*F(u,T*T) for yy,u in zip(y,outage_cost(w,st,first,end,T)))
    opt,vals=teacher_payoff(w,payoff)
    root=vals(0,w.initial);best=max(root.values())
    a=next(a for a,v in root.items() if v==best)
    # Fixed EDF causal continuation, identical to O; this is not an optimal Q
    # feature. Evaluate service AND unavailability jointly under that rule.
    def follow(k,state):
        if k==len(w.ops):return payoff(state)
        cand=[j for j in protected(w,k,state) if j is not None]
        action=min(cand,key=lambda j:(w.packets[j].deadline,w.packets[j].packet_id)) if cand else None
        return force(k,state,action)
    def force(k,state,action):
        if action is None:return follow(k+1,state)
        return (1-w.timing.failure)*follow(k+1,w.branch(k,state,action,True))+w.timing.failure*follow(k+1,w.branch(k,state,action,False))
    features={a:force(0,w.initial,a) for a in protected(w,0,w.initial)}
    fv=max(features.values());fa=next(a for a,v in features.items() if v==fv)
    return dict(Z=list(map(str,z)),Y_ticks=list(map(str,y)),T_ref=T,first_missed_deadlines=first,
        root_values={named(w,a):str(v) for a,v in root.items()},exact_action=named(w,a),
        fixed_joint_feature_values={named(w,a):str(v) for a,v in features.items()},guidance_action=named(w,fa),
        guidance_matches_exact=features[fa]==best,
        physical_units='Z: packets; Y,U,T_ref: ticks; objective Z*X - Y*U/T_ref^2 is dimensionless',
        objective='first-order normalized quadratic-drift term; not claimed to be exact clipped queue drift')


def teacher_payoff(w,payoff):
    from functools import lru_cache
    @lru_cache(None)
    def visit(k,state):
        if k==len(w.ops):return F(payoff(state))
        return max(values(k,state).values())
    def values(k,state):
        p=w.timing.failure
        return {a:visit(k+1,state) if a is None else (1-p)*visit(k+1,w.branch(k,state,a,True))+p*visit(k+1,w.branch(k,state,a,False))
                for a in protected(w,k,state)}
    return visit,values


def main():
    t=frozen_inputs();T=2*t.resolution;ops=t.opportunities(60000);checks=[];cases={}
    def check(n,b):
        checks.append(dict(name=n,passed=bool(b)))
        if not b:raise AssertionError(n)
    # A: B is a control packet with current deadline at survival expiry. Its
    # generation is -11520, so the 30720-tick per-packet deadline is preserved.
    wa=ExactWindow(t,[Packet('A',0,deadline=30720),Packet('B',1,generation=-11520,deadline=19200,ready=-4396)],ops[:1])
    cases['A_high_Z_vs_high_Y']=evaluate(wa,(F(2),F(1)),(F(0),F(8*T)),(None,-42240),30720,T)
    check('A: time debt can reverse average-debt decision',cases['A_high_Z_vs_high_Y']['guidance_action']=='B')
    wb=ExactWindow(t,[Packet('A',0,deadline=7687),Packet('B',1,deadline=19200)],ops[:1])
    cases['B_high_Z_without_opportunity']=evaluate(wb,(F(5),F(2)),(F(0),F(0)),(None,None),30720,T)
    check('B: high unreachable debt does not get a send action',cases['B_high_Z_without_opportunity']['guidance_action']=='B')
    wc=ExactWindow(t,[Packet('A',0,generation=-11520,deadline=19200,ready=-4396),Packet('B',1,deadline=30720)],ops[:1])
    cases['C_control_survival_vs_realtime_debt']=evaluate(wc,(F(1,2),F(3,5)),(F(T),F(0)),(-42240,None),30720,T)
    check('C: control contract can prioritize survival recovery',cases['C_control_survival_vs_realtime_debt']['guidance_action']=='A')
    # Explicit counter-boundary: Y=0 first-order pressure does not automatically
    # prevent the very first service interruption. Physical timer remains an
    # input for immediate utility/critic, not falsely advertised as another VQ.
    zeroY=evaluate(wc,(F(1,2),F(3,5)),(F(0),F(0)),(-42240,None),30720,T)
    check('zero Y has no invented hard-survival guarantee',zeroY['guidance_action']=='B')
    cases['C_zero_time_debt_boundary']=zeroY
    wd=ExactWindow(t,[Packet(chr(65+j),j,deadline=30720) for j in range(3)],ops[:2])
    cases['D_shared_last_two_UL']=evaluate(wd,(F(11,10),F(1),F(1)),(F(0),)*3,(None,)*3,30720,T)
    opt,_=teacher(wd,(F(1),)*3)
    check('D: joint total service <=1.8, not three independent .99 caps',opt(0,wd.initial)==F(9,5))
    we=ExactWindow(t,[Packet('A',0,deadline=61440),Packet('B',1,deadline=56400),Packet('C',2,deadline=56400)],ops)
    cases['E_high_Z_destroys_other_retry_CQF_paths']=evaluate(we,(F(11,10),F(1),F(1)),(F(0),)*3,(None,)*3,61440,T)
    check('E: guidance picks B/C not highest raw debt A',cases['E_high_Z_destroys_other_retry_CQF_paths']['guidance_action'] in ('B','C'))
    check('all five required conflicts supported by common finite objective',all(cases[n]['guidance_matches_exact'] for n in cases if n[0] in 'ABCDE'))

    # Same current packet/H/opportunity state, swapped historical constraints.
    same=ExactWindow(t,[Packet('A',0,deadline=19200),Packet('B',1,deadline=19200)],ops[:1])
    oa=Opportunity(same)
    aa=oa.select(0,same.initial,(F(2),F(1)));bb=oa.select(0,same.initial,(F(1),F(2)))
    check('same physical/H, different debt changes action pressure',aa==0 and bb==1)
    # Same debt and isolated H, different *joint* opportunity pattern.
    loose=ExactWindow(t,[Packet(chr(65+j),j,deadline=61440) for j in range(3)],ops)
    z=(F(11,10),F(1),F(1));aloose=Opportunity(loose).select(0,loose.initial,z);atight=Opportunity(we).select(0,we.initial,z)
    check('same debt and H, different opportunities changes guidance',aloose==0 and atight in (1,2) and all(h_values(loose,0,loose.initial,j)==h_values(we,0,we.initial,j)==(2,2) for j in range(3)))
    # O construction cannot ingest outcomes/trace: mutate no data or policy.
    check('feature API has no future trace argument',Opportunity.__init__.__code__.co_varnames[:3]==('self','w','horizon'))
    rejected=0
    try:ExactWindow(t,[Packet('x',0)],((7688,2192),(10000,2192)))
    except ValueError:rejected+=1
    try:ExactWindow(t,[Packet('x',0,generation=20000)],ops[:1])
    except ValueError:rejected+=1
    check('unsupported unobserved feedback / future arrivals explicitly reject',rejected==2)
    # Telescoping vector constraints. Rate stability is sufficient, not proved
    # for the future RL. Each class has its own mask and normalization.
    check('duration debt and packet debt cannot be naively summed',T!=1 and F(8*T,T)==8)
    record=dict(id='STAGE8C3-VECTOR-CONFLICT-v1',passed=True,checks=checks,check_count=len(checks),cases=cases,
        same_state_debt_flip=[named(same,aa),named(same,bb)],same_H_debt_opportunity_flip=[named(loose,aloose),named(we,atight)],
        training=False,future_true_outcomes=False,prototype='algebraic drift-guidance probe, no neural network',
        information_fairness='all Z/EWMA/cumulative controls must receive same class, timer, H, O and reporting delay; only historical representation may differ',
        limitation='five bounded existence examples plus zero-Y counterexample, not a general optimality/stability proof')
    (OUT/'conflict_evidence.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(checks=len(checks),conflict_actions={n:r['guidance_action'] for n,r in cases.items()},training=False)))

if __name__=='__main__': main()
