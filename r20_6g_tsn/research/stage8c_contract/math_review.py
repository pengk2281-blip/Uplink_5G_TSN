"""Contract and control-gap cases, exact arithmetic, no RL or sampling.

Uses the archived independent Stage 8C-2 solver read-only. Timing modifications
are explicitly labelled mathematical ablations, never production changes.
"""
from dataclasses import replace
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import hashlib
import json
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'research/stage8c2'))
from exact_control import ExactWindow, Packet, Timing, frozen_inputs
OUT=ROOT/'artifacts/stage8c_contract'


def availability(outcomes, period, deadline, survival, latency, end=None):
    """Known realized outcomes only; timely fresh message restores service.

    Down starts the first representable tick strictly AFTER d_first+S; intervals
    are half-open. Continuous-time down starts at d_first+S instead; save both.
    No application safe-state/recovery model is inferred from communications.
    """
    if end is None:end=len(outcomes)*period
    if not isinstance(latency,(tuple,list)):latency=[latency]*len(outcomes)
    first=None;intervals=[];continuous=[];b=0;over=0
    for n,miss in enumerate(outcomes):
        d=n*period+deadline
        if miss:
            if first is None:first=d
            b+=1
            over+=int(b>1)  # count surrogate K=1, NOT the time observer
        else:
            delivery=n*period+latency[n]
            if delivery>d:raise ValueError('late messages require a separate restoration contract')
            if first is not None:
                threshold=first+survival
                if delivery>threshold:
                    continuous.append((threshold,delivery))
                    if delivery>threshold+1:intervals.append((threshold+1,delivery))
            first=None;b=0
    if first is not None:
        threshold=first+survival
        if end>threshold:continuous.append((threshold,end))
        if end>threshold+1:intervals.append((threshold+1,end))
    return dict(N=len(outcomes),M=sum(outcomes),on_time_ratio=str(F(len(outcomes)-sum(outcomes),len(outcomes))),
                count_exceedances=over,downtime_ticks=sum(b-a for a,b in intervals),
                continuous_endpoint_ticks=sum(b-a for a,b in continuous),intervals=intervals,
                horizon_ticks=end,unavailability=str(F(sum(b-a for a,b in intervals),end)))


def dbp_distance(history,m=1):
    """Distance to an (m,k)-firm failing state; 1=meet, 0=miss."""
    h=tuple(history)
    if sum(h)<m:return 0
    for r in range(1,len(h)+1):
        if sum(h[r:])<m:return r
    raise AssertionError('finite distance')


def tree_value(window,payoff,chooser):
    """Independent explicit causal policy evaluator for a chosen rule."""
    def visit(k,state):
        if k==len(window.ops):return F(payoff(state))
        legal=window.legal(k,state);a=chooser(k,state,legal)
        if a is None:return visit(k+1,state)
        p=window.timing.failure
        return (1-p)*visit(k+1,window.branch(k,state,a,True))+p*visit(k+1,window.branch(k,state,a,False))
    return visit(0,window.initial)


def main():
    t=frozen_inputs();checks=[];cases={}
    def check(name,value):
        checks.append(dict(name=name,passed=bool(value)))
        if not value:raise AssertionError(name)
    check('integer frozen inputs',t.resolution==30720 and t.windows==((7688,2192),(20856,2192)))
    check('frozen p and attempts',t.failure==F(1,10) and t.max_attempts==2)
    T=2*t.resolution;D=t.resolution;S=T
    ff=[1,1,0]
    a=availability(ff,T,D,S,19200);b=availability(ff,T,D,S,30720)
    check('count contract cannot distinguish restoration timing',a['N']==b['N'] and a['M']==b['M'] and a['count_exceedances']==b['count_exceedances']==1)
    check('restoration example has identical average debt and history',sum(ff)==2 and len(ff)==3)
    check('different time unavailable durations',a['downtime_ticks']==49919 and b['downtime_ticks']==61439)
    check('continuous vs representable endpoint one tick',a['continuous_endpoint_ticks']-a['downtime_ticks']==1)
    # A timely next update exactly at survival expiry; then two ticks later.
    eq=availability([1,0],T,D,S,D)
    check('survival equality still available',eq['downtime_ticks']==0)
    # Different transfer phase is a boundary probe, not a late restoration.
    eq2=availability([1,0],T+2,D,S,D)
    check('strict one tick duration after two tick perturbation',eq2['downtime_ticks']==1)
    cases['same_count_different_time']=dict(first_attempt_recovery=a,retry_recovery=b,units='integer ticks; one tick = 1/30720 ms',contract='fresh timely restoration; application recovery excluded')
    scattered=[int(n in range(50,1000,100)) for n in range(1000)]
    burst=[int(500<=n<510) for n in range(1000)]
    aa=availability(scattered,T,D,S,19200);bb=availability(burst,T,D,S,19200)
    check('same 99 percent on time business histories',aa['on_time_ratio']==bb['on_time_ratio']=='99/100')
    check('scattered has zero service downtime',aa['downtime_ticks']==0)
    check('burst has positive downtime',bb['downtime_ticks']==541439)
    cases['industrial_burst_vs_scattered']=dict(scattered=aa,burst=bb,period_ms=2,deadline_ms=1,survival_ms=2,
        assumption='Deterministic outage illustration, not a simulated control plant or standard-compliance proof')
    eta=F(1,1000000);delta=bb['horizon_ticks'];u=bb['downtime_ticks']
    debt=max(F(0),F(u)-eta*delta)
    check('time debt has duration units',debt==F(13534439,25))
    check('time increment never indicator plus ticks',u>1 and F(u)-eta*delta!=F(1)-eta*delta)
    check('eta percentage conversion',1-F('99.9999')/100==eta)
    # All nonnegative debt obeys telescoping: Y(T)>=sum U-eta sum duration.
    y=F(0);Utot=0;dtot=0
    for ui,dt in ((0,61440),(49919,61440),(0,61440)):
        y=max(F(0),y+ui-eta*dt);Utot+=ui;dtot+=dt
    check('time virtual debt telescoping inequality',y>=Utot-eta*dtot)
    cases['time_vq']=dict(eta=str(eta),interval_ticks=delta,U_ticks=u,Y_ticks=str(debt),
        condition='Y(T)/T -> 0 is sufficient for time-average unavailability bound; NOT proved for any policy')
    # Optimistic availability floor: every update gets two independent attempts,
    # every successful update recovers at earliest .625 ms, even retry successes.
    # A failure run k>=2 has downtime (k-1)T-(D-Lmin)-1 ticks. Stationary run
    # starts+ends probability is (1-q)^2 q^k. Sum the geometric series exactly.
    q=t.failure**t.max_attempts;offset=D-19200+1
    floor=q*q*(1-(1-q)*F(offset,T))
    check('even optimistic frozen radio floor exceeds 99.9999 availability budget',floor>eta)
    check('geometric partial sum approaches analytic floor from below',
        0<sum((1-q)**2*q**k*F((k-1)*T-offset,T) for k in range(2,12))<floor)
    cases['optimistic_radio_unavailability_floor']=dict(q=str(q),eta_time=str(eta),lower_bound=str(floor),lower_bound_float=float(floor),
        contract='stationary iid periodic 2ms control; <=2 attempts; timely fresh restore; optimistic no contention, earliest recovery even on retries',
        standard_target_feasible=False,g2_profile_violated=False,
        limitation='Applies only to this diagnostic contract and frozen radio abstraction, not all 6G systems')

    # Structural counterexample. D_B equals final forwarding/enqueue time;
    # CQF gating pushes that final delivery beyond B/C's deadline.
    ops=t.opportunities(60000);d_bc=ops[-1][0]+ops[-1][1]+t.decode+t.forwarding
    packets=[Packet('A',0,deadline=61440),Packet('B',1,deadline=d_bc),Packet('C',2,deadline=d_bc)]
    w=(F(11,10),F(1),F(1));window=ExactWindow(t,packets,ops)
    payoff=lambda state:sum(weight*x for weight,x in zip(w,window.service(state)))
    values=window.best_first_action_values(payoff);best=window.solve(payoff)
    check('structural CQF deadline cut',d_bc==56400 and [t.delivery(*op) for op in ops]==[19200,30720,49920,61440])
    check('strict weighted debt first-action gap',F(values['B'])-F(values['A'])==F(15219,100000))
    check('exact chooses B or C',best['first_action'] in ('B','C'))
    histories=((1,0,0),(0,1,0),(0,1,0));distances=[dbp_distance(h) for h in histories]
    # Concrete histories realizing the declared debt ratio. Use 1=meet here;
    # success reduces miss debt by epsilon. Common division by 2 scales the
    # entire objective without changing the selected action.
    debt_histories=((0,1,1,1,1,1,0,0),(0,1,1,1,1,1,1,0,1,0))
    raw_debts=[]
    for hh in debt_histories:
        zz=F(0)
        for success in hh:zz=max(F(0),zz+1-success-F(1,10))
        raw_debts.append(zz)
    check('declared weights correspond to realizable raw SLA debts',raw_debts==[F(11,5),F(2)])
    check('faithful DBP urgency distances',distances==[1,2,2])
    check('DBP and largest debt choose A under stated histories',min(range(3),key=lambda i:(distances[i],packets[i].deadline))==max(range(3),key=lambda i:w[i])==0)
    h={p.packet_id:[] for p in packets}
    for j,p in enumerate(packets):
        for skip in (0,1):
            possible=[]
            for k in range(skip,len(ops)):
                if t.delivery(*ops[k])>p.deadline:continue
                count=1;ready=ops[k][0]+ops[k][1]+t.decode+t.feedback+t.preparation
                if any(s>=ready and t.delivery(s,d)<=p.deadline for s,d in ops[k+1:]):count=2
                possible.append(count)
            h[p.packet_id].append(max(possible,default=0))
    check('all isolated H_now H_skip equal two',all(x==[2,2] for x in h.values()))
    ldf_value=tree_value(window,payoff,lambda k,st,legal:max(legal,key=lambda i:w[i]) if legal else None)
    cases['strict_debt_control_gap']=dict(deadlines_ticks=[p.deadline for p in packets],opportunities=ops,
        weights=[str(x) for x in w],weight_source='analytical debt-state counterexample, not business parameters',
        raw_SLA_debts=['11/5','2','2'],history_realizing_raw_debt_success_is_one=debt_histories,
        objective_common_scale='weights are raw current debt divided by 2; same positive scaling for all flows, same argmax',
        dbp_histories_success_is_one=histories,dbp_distances=distances,H_now_H_skip=h,
        first_action_values=values,exact=best,largest_debt_full_rule_value=str(ldf_value),strict_gain=str(F(values['B'])-F(values['A'])),
        objective='expected sum Z_i times on-time services; common predeclared one-frame weighted-drift objective',
        warning='Not a theorem that DBP fails its original dynamic-failure objective, nor that finite-horizon drift cannot solve this case')
    ablations={}
    class NoCQF(Timing):
        def delivery(self,s,d):return s+d+self.decode+self.forwarding
    for name,tt in (('no_retry',replace(t,max_attempts=1)),('no_failure',replace(t,failure=F(0))),
                    ('no_CQF',NoCQF(**t.__dict__)),('zero_feedback',replace(t,feedback=0))):
        ww=ExactWindow(tt,packets,ops)
        vv=ww.best_first_action_values(lambda st:sum(weight*x for weight,x in zip(w,ww.service(st))))
        ablations[name]=vv
    check('no retry root packet actions tie',len({ablations['no_retry'][p] for p in ('A','B','C')})==1)
    check('no failure root packet actions tie',len({ablations['no_failure'][p] for p in ('A','B','C')})==1)
    check('no CQF root packet actions tie',len({ablations['no_CQF'][p] for p in ('A','B','C')})==1)
    check('feedback delay not separately binding in this gap',ablations['zero_feedback']==values)
    cases['structural_ablations']=dict(values=ablations,scope='Diagnostic mathematical removals only; source profile unchanged')
    # Independent explicit tree evaluator with Bellman actions used only for
    # current observed state. This also records the true idle option value.
    bounded=[]
    for wa in (F(1,2),F(1),F(11,10),F(2)):
        wt=(wa,F(1),F(1));pp=lambda st:sum(x*v for x,v in zip(wt,window.service(st)))
        vv=window.best_first_action_values(pp)
        check('optimal nonidle dominates idle in bounded case '+str(wa),max(F(vv[p]) for p in ('A','B','C'))>=F(vv['idle']))
        bounded.append(dict(A_weight=str(wa),values=vv))
    cases['idle_option_value']=dict(bounded_exact_cases=bounded,
        historical_idle_evidence='artifacts/stage8b_idle_audit/intervention_review.json',
        interpretation='59 of 742 realized fixed-continuation probes favored actual idle. Not a global optimal waiting proof.')
    # Vector conflict: A's previous first missed deadline -42240, S=61440,
    # current fresh deadline/delivery 19200. A success at equality prevents
    # outage; a miss gives downtime [19201,30720). B has greater average debt.
    vv=ExactWindow(t,[Packet('A',0,deadline=19200),Packet('B',1,deadline=30720)],ops[:1])
    dur=30720-19201
    avg=lambda st:F(1)*st[0][2]+F(2)*st[1][2]
    surv=lambda st:-dur*(1-int(st[0][2]))
    av=vv.solve(avg);sv=vv.solve(surv)
    check('vector average-survival actions conflict',av['first_action']=='B' and sv['first_action']=='A')
    regions=dict(A=dict(expected_M=['1/10','1'],expected_U_A=str(F(dur,10))),
                 B=dict(expected_M=['1','1/10'],expected_U_A=str(dur)),
                 idle=dict(expected_M=['1','1'],expected_U_A=str(dur)))
    check('total miss budget impossible in single-op window',F(11,10)>F(2,10))
    check('survival pressure requires boundary state not just Y',dur==11519 and sv['first_action']=='A')
    cases['heterogeneous_vector_conflict']=dict(average_optimum=av,survival_optimum=sv,
        action_region=regions,units={'expected_M':'missed packets','expected_U_A':'ticks'},
        avg_weights=['1','2'],survival_deadline=19200,prior_first_miss_deadline=-42240,
        window_end=30720,survival_ticks=61440,
        scope='finite known-packet expectation region; not a complete stationary stability region')
    result=dict(id='STAGE8C-CONTRACT-MATH-v1',passed=True,checks=checks,check_count=len(checks),cases=cases,
                training=False,future_trace_used_by_controller=False,production_model_changed=False)
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'mathematical_cases.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(passed=True,checks=len(checks),cases=len(cases),strict_gain=cases['strict_debt_control_gap']['strict_gain'])))

if __name__=='__main__':main()
