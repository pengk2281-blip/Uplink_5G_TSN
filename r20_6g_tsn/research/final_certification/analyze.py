from fractions import Fraction as F
import statistics as st
from scipy.stats import t as student_t
from .common import *
from ..stage8c4n.analyze import ni

def interval(values,alpha):
    xs=[float(F(x)) for x in values];n=len(xs);mean=st.mean(xs);sd=st.stdev(xs) if n>1 else 0.
    half=float(student_t.ppf(1-alpha/2,n-1))*sd/n**.5 if n>1 else None
    return dict(n=n,mean=mean,std=sd,lower=mean-half if half is not None else None,upper=mean+half if half is not None else None,alpha=alpha,df=n-1)

def main():
    assert not integrity();config=read(CONFIG);rows=[read(p) for p in sorted((OUT/'runs').glob('*.json'))]
    ids=sorted({r['config'] for r in rows});assert len(ids)==6 and len(rows)==66
    by={(r['config'],r['method'],r['seed']):r for r in rows};contrasts=[]
    for method in config['comparators']:
        for key in config['primary']:
            effects=[F(by[s,method,None]['metrics'][key])-F(by[s,'Teacher',None]['metrics'][key]) for s in ids]
            contrasts.append(dict(comparator=method,metric=key,effects=effects,unadjusted95=interval(effects,.05),adjusted=interval(effects,.05/9),
                all_families_nonnegative=all(v>=0 for v in effects)))
    supported=[key for key in config['primary'] if all(r['adjusted']['lower']>0 and r['all_families_nonnegative'] for r in contrasts if r['metric']==key)]
    OT=[F(by[s,'Teacher',None]['metrics']['on_time_ratio'])-F(by[s,'H',None]['metrics']['on_time_ratio']) for s in ids]
    safety=all(v>=-F(1,100) for v in OT) and interval(OT,.05)['lower']>=-.01
    learned=[]
    for name in ('Frozen_RL','Frozen_BC'):
        for seed in config['seeds']:
            rr=[by[s,name,seed] for s in ids]
            learned.append(dict(method=name,seed=seed,NI_count=sum(r['NI'] for r in rr),configs=len(rr),
                all_NI=all(r['NI'] for r in rr),H_errors=sum(r['structure'].get('H_errors',0) for r in rr),
                online_O_calls=sum(r['student_online_exact_calls'] for r in rr),
                means={k:st.mean(float(F(r['metrics'][k])) for r in rr if r['metrics'][k] is not None) for k in
                    ('on_time_ratio','average_excess','worst_flow_miss','time_excess','satisfied_ratio')}))
    denominator_checks=[]
    for sid in ids:
        rr=[r for r in rows if r['config']==sid]
        denominator_checks.append(dict(config=sid,same_generated=len({r['metrics']['generated'] for r in rr})==1,
            same_accounting_clock=len({r['metrics']['accounting_tick'] for r in rr})==1,
            same_private_tape=len({r['private_outcome_binding'] for r in rr})==1,
            settled_all=all(sum(v['N'] for v in r['metrics']['flows'])==r['metrics']['generated'] and sum(v['M'] for v in r['metrics']['flows'])==r['metrics']['misses'] for r in rr)))
    checks=dict(complete_66_runs=len(rows)==66,all_flushed=all(r['full_FLUSH'] for r in rows),
        zero_updates=all(r['policy_updates']==0 for r in rows),same_inputs_and_accounting=all(all(v for k,v in r.items() if k!='config') for r in denominator_checks),
        H_errors_zero=all((r.get('action_H_errors',0) if r['seed'] is None else r['structure'].get('H_errors',0))==0 for r in rows),
        student_O_free=all(r['student_online_exact_calls']==0 for r in rows if r['seed'] is not None),
        NI_recomputed=all(ni(r['metrics'],by[r['config'],'Teacher',None]['metrics'],config)==r['NI'] for r in rows if r['seed'] is not None))
    result=dict(contrasts=contrasts,supported_teacher_primary=supported,Teacher_increment_verified=bool(supported) and safety,
        teacher_OT_vs_H=OT,teacher_OT95=interval(OT,.05),teacher_OT_safety=safety,learned=learned,
        denominator_checks=denominator_checks,checks=checks,evidence_checks_passed=all(checks.values()),
        runs=66,families=6,policy_updates=0,held_out_evaluated=True,
        Conditional_RL_Necessity=False,G8=False,Stage8C5_allowed=False,V3_created=False,
        original_G8_certification_protocol_completed=False,new_G8_definition_adopted=False,stop_all_algorithm_search=True)
    write('analysis.json',result);print({k:v for k,v in result.items() if k not in ('contrasts','denominator_checks')},flush=True)
    assert all(checks.values())

if __name__=='__main__':main()
