"""Reproducible Stage 8C-2 math/counterexample/Bellman evidence. NO training."""
from dataclasses import replace
from fractions import Fraction as F
import hashlib
import itertools
import json
from pathlib import Path
import time
from exact_control import (ROOT, ExactWindow, Packet, frozen_inputs, history,
                           terminal_history, dominates_randomized_pair)

OUT=ROOT/'artifacts/stage8c2'


def portable(v):
    if isinstance(v,F):return str(v)
    if isinstance(v,dict):return {str(k):portable(x) for k,x in v.items()}
    if isinstance(v,(list,tuple,set,frozenset)):return [portable(x) for x in v]
    return v


def main():
    checks,cases=[],[]
    def check(label,ok):
        checks.append(dict(name=label,passed=bool(ok)))
        if not ok:raise AssertionError(label)
    def case(cid,**kw):cases.append(dict(id=cid,**portable(kw)))
    t=frozen_inputs()
    check('raw profile exact tick conversion',(t.windows,t.preparation,t.capacity)==(((7688,2192),(20856,2192)),7124,350))
    check('raw profile independent success delivery',t.delivery(7688,2192)==19200 and t.delivery(20856,2192)==30720)
    check('CQF strict boundary via phase',t.delivery(22056,2192)==34560 and t.delivery(22055,2192)==30720)
    check('feedback before retry',7688+2192+t.decode+t.feedback+t.preparation==20292)
    check('20 byte fits; 40 byte not', (20+t.overhead_bytes)*8<=t.capacity<(40+t.overhead_bytes)*8)
    ops=t.windows
    packets=[Packet('A',0),Packet('B',1)]
    joint=ExactWindow(t,packets,ops)
    vectors=joint.vectors()
    total=lambda st:sum(joint.service(st))
    optimum=joint.solve(total)
    check('joint expected successes <=1.8',max(sum(v) for v in vectors)==F(9,5))
    check('causal retry and spread endpoints present',(F(99,100),F(81,100)) in vectors and (F(9,10),F(9,10)) in vectors)
    check('individual .99 each is outside joint region',all(not all(x>=F(99,100) for x in v) for v in vectors))
    check('DP equals exhaustive support function',F(optimum['value'])==max(map(sum,vectors)))
    case('C1-01_individual_vs_joint', packets=packets.__str__(),opportunities=ops,
         service_vectors=sorted(vectors), individually_reachable=[F(99,100)]*2, joint_DP=optimum,
         scope='Two current packets; feedback-causal policies; finite stochastic service region.')

    dead=[Packet('high',0,deadline=19199),Packet('low',1)]
    w=ExactWindow(t,dead,ops)
    raw=w.solve(lambda st:10*w.service(st)[0]+w.service(st)[1])
    check('unreachable high debt cannot become an action',w.legal(0,w.initial)==(1,) and raw['first_action']=='low')
    case('C1-02_unserviceable_debt', Z=[10,1],deadlines=[19199,30720], result=raw,
         individual_success_max=[0,F(99,100)],scope='Causal known timing impossibility, not future radio outcomes.')

    tight=[Packet('urgent',0,deadline=19200),Packet('flexible',1)]
    w=ExactWindow(t,tight,ops)
    bytotal=w.solve(lambda st:sum(w.service(st)))
    root=w.best_first_action_values(lambda st:sum(w.service(st)))
    check('lower debt last opportunity is optimal',bytotal['first_action']=='urgent' and F(root['urgent'])==F(9,5) and F(root['flexible'])==F(99,100))
    case('C1-03_last_opportunity',Z=[1,10],deadline=[19200,30720],root_values=root,optimum=bytotal,
         scope='Raw debt sorting alone would lose a first-service opportunity; H protects it.')

    w=ExactWindow(t,tight,ops)
    vs=w.vectors()
    eps=(F(1,10),F(1,10))
    surplus=sorted(tuple(v[i]-(1-eps[i])*w.counts[i] for i in range(2)) for v in vs)
    cap=[max(F(0),max(v[i] for v in surplus)) for i in range(2)]
    check('marginal repayment caps reverse raw debt order',cap==[F(0),F(9,100)] and 10>1)
    check('marginal repayment cannot be jointly promised',not any(dominates_randomized_pair(a,b,(F(0),F(9,100))) is not None for a in surplus for b in surplus))
    check('zero expected surplus does not mean serving is worthless',F(root['urgent'])>F(root['idle']))
    case('C1-04_marginal_cap_trap',Z=[10,1], epsilon=eps, signed_surplus_region=surplus,
         individual_positive_caps=cap, simultaneous_nonincreasing_repayment_target=[0,F(9,100)],target_feasible=False,
         danger='Independent positive parts hide the additional miss debt imposed on another flow.')

    w=ExactWindow(t,packets,ops)
    drift=w.solve(lambda st:2*w.service(st)[0]+w.service(st)[1])
    check('weighted-debt support matches finite-horizon optimum',F(drift['value'])==max(2*v[0]+v[1] for v in w.vectors()))
    case('C1-05_equal_total_different_debt',Z=[2,1],service_endpoints=[[F(99,100),F(81,100)],[F(81,100),F(99,100)]],
         common_total=F(9,5),linear_drift_costs=[2*(1-F(99,100))+1-F(81,100),2*(1-F(81,100))+1-F(99,100)],
         best=drift,scope='Largest debt with full coupled finite-horizon control is already a classical comparison, not a new VQ recurrence.')

    # Reflection makes E[queue reduction] different from -E[g].
    z=F(1,20);eps=F(1,10);p=t.failure
    expected_final=(1-p)*max(F(0),z-eps)+p*(z+1-eps)
    check('zero mean g can increase a small reflected queue',p-eps==0 and expected_final-z==F(9,200))
    case('C1-06_reflection',old_Z=z,E_g=p-eps,E_new_Z=expected_final,E_actual_reduction=z-expected_final,
         scope='Do not equate linear expected surplus with exact expected queue decrease.')

    # There is no single independent per-flow capacity vector for this window.
    w=ExactWindow(t,packets,ops);vs=w.vectors()
    c=tuple(sorted(tuple(v[i]-F(9,10) for i in range(2)) for v in vs))
    witness=dominates_randomized_pair((F(9,100),-F(9,100)),(-F(9,100),F(9,100)),(F(0),F(0)))
    check('randomized policy can keep expected debt balanced',witness==F(1,2))
    check('cannot guarantee positive surplus in both flows',max(sum(x) for x in c)==0)
    case('C1-07_joint_repayment_region', signed_vectors=c, zero_surplus_mixing_alpha=witness,
         debt_target=[F(1,100),F(1,100)], target_feasible=False,
         definition='d>=0 and exists randomized causal policy with all signed c_i>=d_i; expectation, not sample-path guarantee.')

    # P3 denominator with debt units is dimensionless but singular at zero service.
    ratio=[F(10)/(F(0)+F(1,100)),F(1)/(F(9,100)+F(1,100))]
    check('opportunity ratio rewards no-service flow',ratio==[1000,10])
    case('C1-08_pressure_failures',raw_pressure=[10,1],cap_pressure=[0,F(9,100)],ratio_pressure=ratio,
         denominator_delta=F(1,100),delta_status='illustration in debt units; not a tuned parameter',
         decision='Reject these standalone indices as a proposed controller; exact action-conditional drift is the comparison.')

    # Same N/M/Z, different burst contract outcomes.
    a=(1,0,1,0,0,0,0,0,0,1);b=(1,0,0,0,0,0,0,0,1,1)
    ha,hb=history(a),history(b)
    check('same ordinary Z but different trailing burst',ha['Z']==hb['Z']==2 and ha['b']==1 and hb['b']==2)
    check('same cumulative ratio but different survival exceedance',ha['cumulative']==hb['cumulative']==F(3,10) and ha['overruns']==0 and hb['overruns']==1)
    check('Y distinguishes burst budget',ha['Y']==0 and hb['Y']==F(9,10))
    case('C2-01_same_Z',A=a,B=b,state_A=ha,state_B=hb,epsilon=F(1,10),K=1,eta=F(1,10),
         parameter_status='K/eta illustrative count-SLA values, not standard acceptance values.')
    case('C2-02_same_cumulative',same_N=10,same_M=3,A=ha,B=hb,
         mathematical_object='average miss proportion differs from the proportion of update epochs beyond allowed consecutive misses.')

    # Exact EWMA with beta=1/2 is injective for finite equal-length binary strings
    # and a common initialization. Avoid claiming an impossible exact collision.
    ewm={}
    for bits in itertools.product((0,1),repeat=12):
        h=history(bits,K=2)
        ewm.setdefault(h['EWMA'],[]).append(bits)
    check('finite exact EWMA is injective for beta half',len(ewm)==4096 and all(len(v)==1 for v in ewm.values()))
    qa=(0,)*10+(1,1); qb=(1,)*10+(0,1)
    hqa,hqb=history(qa,K=2),history(qb,K=2)
    def round_cent(x):return F((x.numerator*200+x.denominator)//(2*x.denominator),100)
    check('reported two-decimal EWMA collision with different run',round_cent(hqa['EWMA'])==round_cent(hqb['EWMA'])==F(3,4) and hqa['b']==2 and hqb['b']==1)
    check('next miss triggers only the b=K flow',int(hqa['b']+1>2)==1 and int(hqb['b']+1>2)==0)
    case('C2-03_EWMA_boundary',A=qa,B=qb,raw_EWMA=[hqa['EWMA'],hqb['EWMA']],
         reported_EWMA=F(3,4),b=[2,1],K=2,exact_unrounded_collision=False,
         scope='Identical reported quantized statistic only. No claim that full-precision EWMA cannot distinguish these finite histories.')

    more=(1,0,1,0,1,0,1,0,0,0);less=(1,0,0,0,0,0,0,0,0,1)
    hmore,hless=history(more),history(less)
    check('more dispersed misses lower immediate survival risk',hmore['Z']>hless['Z'] and hmore['b']==0 and hless['b']==1)
    case('C2-04_average_vs_burst_priority',histories=[more,less],states=[hmore,hless],
         next_miss_survival_indicator=[int(hmore['b']+1>1),int(hless['b']+1>1)])

    one=ExactWindow(t,packets,(ops[0],))
    avg=one.solve(lambda st:4*one.service(st)[0]+2*one.service(st)[1])
    def survival_payoff(st):
        return -sum(terminal_history(one,st,(F(4),F(2)),(0,1),(F(1),F(1)),
                      (F(1,10),)*2,(1,1),(F(1,10),)*2)[3])
    surv=one.solve(survival_payoff)
    root=one.best_first_action_values(survival_payoff)
    check('average and survival objectives choose opposite actions',avg['first_action']=='A' and surv['first_action']=='B')
    check('preventive service cuts immediate expected overrun .9',F(root['B'])==-F(1,10) and F(root['A'])==-1)
    case('C2-05_decision_conflict',H_each=1,same_information=['packet states','H','b','Y','Z','EWMA','cumulative'],
         old_Z=[4,2],b=[0,1],K=[1,1],average_DP=avg,survival_DP=surv,survival_root_values=root,
         DBP_distance_order='B before A',
         conclusion='A new business objective requires a different decision; DBP/burst-aware control can already express this behavior.')

    # Same short-term b, different past exceedance debt affects Y-weighted drift.
    initz=(F(1),F(1));initb=(1,1);inity=(F(1),F(3));ep=(F(1,10),)*2;kk=(1,1);eta=(F(1,10),)*2
    ychoice=one.solve(lambda st:-sum(inity[i]*terminal_history(one,st,initz,initb,inity,ep,kk,eta)[3][i] for i in range(2)))
    check('Y can distinguish equally near burst limits',ychoice['first_action']=='B')
    # Actual different controller scores on identical b/H inputs. Each gives
    # the count-contract boundary precedence, then its own historical signal.
    # This is a deterministic comparison, not repeated calls relabeled as
    # different algorithms and not a trained RL performance claim.
    def same_info_choice(signal):
        runs=(hmore['b'],hless['b'])
        selected=max(one.legal(0,one.initial),key=lambda j:(int(runs[j]>=1),signal[j],-j))
        return one.packets[selected].packet_id
    shared={
        'Z_plus_shared_b_guard':same_info_choice((hmore['Z'],hless['Z'])),
        'EWMA_plus_shared_b_guard':same_info_choice((hmore['EWMA'],hless['EWMA'])),
        'cumulative_plus_shared_b_guard':same_info_choice((hmore['cumulative'],hless['cumulative'])),
        'run_distance_control':same_info_choice((F(0),F(0))),
    }
    check('same-info risk control can match new decision',set(shared.values())=={'B'})
    case('C2-06_same_information',equal_b=[1,1],Y=list(inity),Y_weighted_exact=ychoice,
         equal_objective_shared_results=shared,
         conclusion='No independent VQ performance benefit established. Optimal finite-state control can use the same contract state whatever estimator label it carries.')

    opportunity=ExactWindow(t,packets,ops)
    score_comparison={}
    for name,key in [('Z','Z'),('EWMA','EWMA'),('cumulative','cumulative')]:
        weights=(hmore[key],hless[key])
        result=opportunity.solve(lambda st,wg=weights:sum(wg[i]*opportunity.service(st)[i] for i in range(2)))
        score_comparison[name]=dict(weights=weights,result=result)
    check('same joint-region information permits historical score disagreement',
          score_comparison['Z']['result']['first_action']=='A' and score_comparison['EWMA']['result']['first_action']=='B'
          and score_comparison['cumulative']['result']['first_action']=='A')
    case('C1-09_same_information', shared_inputs=['all currently known packets','identical H','identical joint window','b','K'],
         comparison=score_comparison,conclusion='Different objectives select different frontier points. This is not proof of independent performance gain.')

    y=F(0);peak=F(0);historical_events=[]
    for e in (1,)+(0,)*19:
        y=max(F(0),y+e-F(1,10));peak=max(peak,y);historical_events.append(e)
    check('queue clears without erasing irreversible event',y==0 and sum(historical_events)==1)
    check('critical run boundary is b=K not K-1',int(1+1>1)==1 and int(0+1>1)==0)
    case('C2-07_recovery',events=historical_events,peak_Y=peak,final_Y=y,permanent_event_count=1,
         conclusion='Average exceedance debt may be amortized; application shutdown/loss cannot be undone.')

    # Standard time availability and update-epoch exceedance are different units.
    T,S,d1=61440,61440,30720
    at_deadlines=[(n,(n-1)*T,int((n-1)*T>S)) for n in range(1,5)]
    check('standard strict time threshold not floor count at equality',at_deadlines[1][2]==0 and at_deadlines[2][2]==1)
    first_down_tick=d1+S+1
    check('time threshold can occur between known deadline samples',first_down_tick==92161 and first_down_tick < d1+2*T)
    case('C2-08_standard_mapping',T_ticks=T,S_ticks=S,first_missed_deadline=d1,
         no_success_elapsed_at_deadlines=at_deadlines,first_time_unavailable_tick=first_down_tick,
         literature_M2_count_contract_K1='two lost updates imply outage; distinct sample/time boundary convention',
         eta_unknown=True,warning='Do not infer eta from 1-availability; time fraction is not update exceedance fraction.')
    # Same F,F,S update labels on the source-backed 2-ms period. Third fresh
    # message is delivered on first attempt versus retry, both by its deadline.
    # Availability clock resumes on reception, not on the later label deadline.
    recovery=[2*T+t.delivery(s,d) for s,d in ops]
    downtime=[r-first_down_tick for r in recovery]
    observation=2*T+30720
    check('event frequency does not determine downtime fraction',downtime==[49919,61439] and recovery[1]==observation)
    case('C2-10_event_vs_time',update_labels=['F','F','S'],sampled_overrun_count=[1,1],sampled_updates=[3,3],
         first_down_tick=first_down_tick,recovery_ticks=recovery,
         downtime_ticks=downtime,observation_ticks=observation,event_fraction=[F(1,3)]*2,
         time_unavailability=[F(d,observation) for d in downtime],
         scope='Same count history, different actual recovery delivery within deadline; frozen calendar/CQF. No automatic eta=1-A mapping.')

    # Even all legal transmissions cannot guarantee zero stochastic burst risk.
    check('two independent double-failure updates have positive risk',t.failure**4==F(1,10000))
    case('C2-09_uncontrollable_lower_bound',iid_attempt_failure=t.failure,attempts_per_update=2,
         two_updates_both_fail_probability=t.failure**4,
         conclusion='Count-SLA with zero tolerance cannot have a sample-path guarantee under iid nonzero failure.')

    # Three current packets, four opportunities; DP complexity evidence.
    multi=ExactWindow(t,[Packet('A',0,deadline=61440),Packet('B',1,deadline=61440),Packet('C',2,deadline=61440)],t.opportunities(60000))
    started=time.perf_counter();mv=multi.vectors();mr=multi.solve(lambda st:sum(multi.service(st)))
    elapsed=time.perf_counter()-started
    check('three packet Bellman equals exhaustive policy vectors',F(mr['value'])==max(sum(v) for v in mv))
    case('EX-01_complexity',packets=3,opportunities=len(multi.ops),distinct_expected_service_vectors=len(mv),
         frontier_states=multi.frontier_states,Bellman_states=mr['memo_states'],CPU_seconds=elapsed,
         exact_optimum=mr,scope='Small oracle is a causal model-based controller, not a future-trace oracle or scalable proof.')

    rejected=False
    try:ExactWindow(t,packets,((7688,2192),(10000,2192)))
    except ValueError:rejected=True
    check('reject unobserved feedback branch before next decision',rejected)
    rejected=False
    try:ExactWindow(t,[Packet('future',0,generation=8000)],ops)
    except ValueError:rejected=True
    check('reject future arrivals in known-packet window',rejected)
    bad=ExactWindow(t,[Packet('oversize',0,payload=40)],ops)
    check('oversize cannot be scheduled',bad.legal(0,bad.initial)==())
    case('EX-02_causality',pending_feedback_rejected=True,future_arrival_rejected=True,oversize_rejected=True,
         stochastic_access='model probability only; branch after feedback; no future trace passed to DP')

    output=dict(id='STAGE8C2-EXACT-v1',status='passed',case_count=len(cases),check_count=len(checks),
                checks=checks,cases=cases,training=False,profile_sha256=hashlib.sha256((ROOT/'configs/study_profile.json').read_bytes()).hexdigest(),
                limits=['At most one 20-byte PDU per opportunity','Current generated packets only','No CQF background arrivals',
                        'All transmission feedback known before next tested decision','Toy K/eta not a formal business profile',
                        'No independent performance or novelty certification'])
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'exact_cases.json').write_text(json.dumps(portable(output),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(cases=len(cases),checks=len(checks),passed=True,DP_3packet_vectors=len(mv)),ensure_ascii=False))


if __name__=='__main__':main()
