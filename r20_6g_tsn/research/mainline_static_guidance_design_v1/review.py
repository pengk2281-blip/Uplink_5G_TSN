"""Independent scalar values and central differences; no prototype import."""
import math
import time
from .common import *

SCALAR_CALLS=0


def independent(a):
    global SCALAR_CALLS
    SCALAR_CALLS+=1
    assert a['tag'].startswith('SYNTHETIC-')
    logits=[float(x) for x in a['logits']]; g=[Fraction(x) for x in a['scores']]
    legal=[i for i,ok in enumerate(a['mask']) if ok]; top=g[a['target']]
    assert a['target'] in legal and all(top>=g[i] for i in legal)
    worst=min(g[i] for i in legal);width=top-worst
    normalized=[(top-x)/width if width and i in legal else Fraction(0) for i,x in enumerate(g)]
    anchor=max(logits[i] for i in legal)
    e=[math.exp(logits[i]-anchor) if i in legal else 0. for i in range(len(g))]
    denominator=sum(e)
    p=[x/denominator for x in e]
    value=a['weight']*sum(e[i]*float(normalized[i]) for i in legal)/denominator
    return value,p,[str(x) for x in normalized]


def main():
    start=time.monotonic();assert not (OUT/'review.json').exists() and not (OUT/'review_failure.json').exists()
    try:
        bindings();c=read(CONFIG);d=read(OUT/'synthetic_design_checks.json')
        assert read(OUT/'execution_complete.json')['complete']
        numerical=d['numerical_cases'];assert len(numerical)==15
        chains=[d['single_state_counterexample'][k] for k in ('before','after')]
        chains += [d['aggregation_counterexample'][k] for k in ('state_A','state_B')]
        chains += [d['correction_example'][k] for k in ('before','after')]
        max_error=0.;coordinates=0;eps=c['synthetic_finite_difference']['epsilon'];tol=c['synthetic_finite_difference']['absolute_tolerance']
        for r in numerical+chains:
            a=r['inputs'];v,p,rho=independent(a)
            assert math.isclose(v,r['value'],abs_tol=1e-12,rel_tol=1e-12) and rho==r['normalized_regret']
            assert all(math.isclose(x,y,abs_tol=1e-12,rel_tol=1e-12) for x,y in zip(p,r['probabilities']))
            for i,legal in enumerate(a['mask']):
                if not legal:assert r['logit_gradient'][i]==0.;continue
                hi=dict(a);lo=dict(a);hi['logits']=[float(x) for x in a['logits']];lo['logits']=list(hi['logits'])
                hi['logits'][i]+=eps;lo['logits'][i]-=eps
                gradient=(independent(hi)[0]-independent(lo)[0])/(2*eps)
                error=abs(gradient-r['logit_gradient'][i]);max_error=max(max_error,error)
                assert error<tol,(a['tag'],i,error);coordinates+=1
            assert abs(sum(r['logit_gradient']))<1e-12
        h_vectors=[[0.,-1.,10.]]*2+[[0.,1.],[0.,-3.]]+[[0.,-1.]]*2
        parameter_gradients=[]
        for r,h in zip(chains,h_vectors):
            a=r['inputs'];theta=next(float(v)/u for v,u in zip(a['logits'],h) if u)
            hi=dict(a);lo=dict(a);hi['logits']=[(theta+eps)*x for x in h];lo['logits']=[(theta-eps)*x for x in h]
            gradient=(independent(hi)[0]-independent(lo)[0])/(2*eps)
            assert abs(gradient-r['parameter_gradient'])<tol;parameter_gradients.append(gradient)
            winner=min(range(len(h)),key=lambda i:(-float(a['logits'][i]),i))
            assert winner==r['chosen']
            assert str(Fraction(a['scores'][a['target']])-Fraction(a['scores'][winner]))==r['raw_G_regret']
        before,after=chains[:2]
        assert before['value']>after['value'] and Fraction(before['raw_G_regret'])==0 and Fraction(after['raw_G_regret'])>0
        single=d['single_state_counterexample'];assert single['margin_changes'][0]>0 and single['margin_changes'][1]<0
        assert single['old_CE_gradient']>0 and parameter_gradients[0]<0
        aggregate=d['aggregation_counterexample'];assert aggregate['margin_changes'][0]<0 and aggregate['margin_changes'][1]>0
        assert parameter_gradients[2]>0 and parameter_gradients[3]<0 and sum(parameter_gradients[2:4])<0
        assert chains[4]['value']>chains[5]['value'] and Fraction(chains[4]['raw_G_regret'])>0 and Fraction(chains[5]['raw_G_regret'])==0
        by={r['inputs']['tag']:r for r in numerical}
        assert all(by['SYNTHETIC-'+name]['value']==0 and not any(by['SYNTHETIC-'+name]['logit_gradient']) for name in ('singleton','all_tied','zero_weight'))
        for a,b in [('affine_base','affine_transformed'),('multiple_optimal','alternate_optimal_label'),('logit_shift_base','logit_shift_transformed')]:
            u,v=by['SYNTHETIC-'+a],by['SYNTHETIC-'+b]
            assert abs(u['value']-v['value'])<1e-12 and all(abs(x-y)<1e-12 for x,y in zip(u['logit_gradient'],v['logit_gradient']))
        batch=d['batch_check'];ref=by['SYNTHETIC-critical_weight']
        assert batch['denominator']==3 and abs(batch['value']-2*ref['value']/3)<1e-12
        assert not any(batch['logit_gradients'][0]) and all(abs(x-y/3)<1e-12 for x,y in zip(batch['logit_gradients'][1],ref['logit_gradient']))
        assert d['actual_synthetic_computation_counts']==dict(synthetic_objective_evaluations=24,synthetic_logit_gradient_vectors=24)
        # Original static data are checked as input bindings, not passed to the loss.
        inp,data,_,_=bound_inputs();q=read(OUT/'input_readiness.json');expected=[]
        for i in range(7680):
            m=inp[i];t=data['demos'][i]
            assert len(m['guidance'])==len(m['actions'])==len(t['mask'])
            assert list(t['mask'])==m['mask'] and t['features']==m['features'] and t['weight']==m['weight'] and t['target']==m['target']
            values=[Fraction(v) for v in m['guidance']]
            assert all(values[t['target']]>=values[j] for j in range(len(values)) if t['mask'][j])
            expected.append(dict(global_index=i,config=m['config'],record_index=m['record_index'],input_hash=m['input_hash']))
        assert expected==q['record_index_rows'] and q['static_records_checked']==q['score_rows_complete']==7680
        assert d['original_candidate_evaluations']==d['original_policy_forward_calls']==d['original_policy_gradient_calls']==0
        assert not c['real_candidate_evaluation_authorized'] and not c['loss_change_execution_authorized'] and not c['training_permission']
        bindings();assert time.monotonic()-start<c['design_review_seconds']
        write('review.json',dict(passed=True,numerical_cases=15,chain_cases=6,
            finite_difference_logit_coordinates=coordinates,finite_difference_parameter_coordinates=6,
            scalar_value_calls=SCALAR_CALLS,max_finite_difference_error=max_error,
            single_state_behavior_counterexample_verified=True,aggregation_counterexample_verified=True,
            possible_synthetic_correction_verified=True,original_static_input_bindings_checked=7680,
            original_candidate_evaluations=0,optimizer_step_calls=0,parameter_updates=0,
            training_permission=False,original_G8=False,seconds=time.monotonic()-start))
        print(dict(independent_design_review_passed=True,original_candidate_execution=False,training_permission=False))
    except Exception as ex:
        write('review_failure.json',dict(error=repr(ex),seconds=time.monotonic()-start,stopped=True,no_retry=True,training_permission=False));raise


if __name__=='__main__':main()
