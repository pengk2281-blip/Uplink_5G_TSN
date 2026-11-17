import math
from fractions import Fraction
from .objective import value_and_logit_gradient, regrets, batch, COUNTERS


def inputs(name, logits, scores, mask=None, target=0, weight=1.):
    return dict(tag='SYNTHETIC-'+name,logits=logits,scores=scores,
        mask=[True]*len(scores) if mask is None else mask,target=target,weight=weight)


def numeric_cases():
    return [
        inputs('singleton',[0.,1000.],['1','999'],[True,False]),
        inputs('all_tied',[.2,-.3,.7],['2','2','2']),
        inputs('multiple_optimal',[.2,-.3,.7],['1','1','0']),
        inputs('illegal_ignored',[0.,1000.,0.],['1','999','0'],[True,False,True]),
        inputs('free_weight',[1.,-.4,.9],['4','2','-2'],weight=.1),
        inputs('critical_weight',[1.,-.4,.9],['4','2','-2']),
        inputs('extreme_legal',[1000.,-1000.,0.],['1','0','-1']),
        inputs('affine_base',[.2,-.4,.9],['7','3','1']),
        inputs('affine_transformed',[.2,-.4,.9],['26','14','8']),
        inputs('alternate_optimal_label',[.2,-.3,.7],['1','1','0'],target=1),
        inputs('logit_shift_base',[3.,-1.,.4],['1','0','-1']),
        inputs('logit_shift_transformed',[35.,31.,32.4],['1','0','-1']),
        inputs('zero_weight',[.2,-.3,.7],['2','1','0'],weight=0.),
        inputs('exact_tiny_gap',[0.,0.,0.],['1','999999999999999999/1000000000000000000','999999999999999998/1000000000000000000']),
        inputs('negative_infinity_illegal',['-inf',0.,1.],['999','1','0'],[False,True,True],target=1)
    ]


def evaluate(a):
    kwargs=dict(a);kwargs['logits']=[float(x) for x in a['logits']]
    v,g,p,r=value_and_logit_gradient(**kwargs)
    return dict(inputs=a,value=v,logit_gradient=g,probabilities=p,normalized_regret=r)


def chain(h, scores, theta, tag):
    a=inputs(tag,[theta*v for v in h],scores)
    result=evaluate(a)
    result['parameter_gradient']=math.fsum(v*z for v,z in zip(h,result['logit_gradient']))
    result['chosen']=max(range(len(h)),key=lambda i:(a['logits'][i],-i))
    target=a['target'];result['raw_G_regret']=str(Fraction(scores[target])-Fraction(scores[result['chosen']]))
    return result


def check():
    result=[evaluate(a) for a in numeric_cases()];by={r['inputs']['tag']:r for r in result}
    close=lambda a,b:math.isclose(a,b,abs_tol=1e-12,rel_tol=1e-12)
    for name in ('singleton','all_tied','zero_weight'):
        r=by['SYNTHETIC-'+name];assert r['value']==0. and not any(r['logit_gradient'])
    for r in result:
        assert close(math.fsum(r['logit_gradient']),0.)
        assert 0<=r['value']<=r['inputs']['weight']
        assert all(r['logit_gradient'][i]==0. and r['probabilities'][i]==0. for i,legal in enumerate(r['inputs']['mask']) if not legal)
    for a,b in [('affine_base','affine_transformed'),('multiple_optimal','alternate_optimal_label'),('logit_shift_base','logit_shift_transformed')]:
        u,v=by['SYNTHETIC-'+a],by['SYNTHETIC-'+b]
        assert close(u['value'],v['value']) and all(close(x,y) for x,y in zip(u['logit_gradient'],v['logit_gradient']))
    free,critical=by['SYNTHETIC-free_weight'],by['SYNTHETIC-critical_weight']
    assert close(critical['value'],10*free['value'])
    assert all(close(x,10*y) for x,y in zip(critical['logit_gradient'],free['logit_gradient']))
    assert by['SYNTHETIC-exact_tiny_gap']['normalized_regret']==['0','1/2','1']
    chosen=numeric_cases()[5];singleton=numeric_cases()[0]
    mean,grads=batch([singleton,chosen,chosen]);assert close(mean,2*critical['value']/3)
    assert not any(grads[0]) and all(close(x,y/3) for x,y in zip(grads[1],critical['logit_gradient']))
    rejected=[]
    for tag,scores,mask,target in [('SYNTHETIC-invalid_teacher',['0','1'],[True,True],0),
                                  ('SYNTHETIC-invalid_mask',['1','0'],[False,True],0),
                                  ('ORIGINAL-RECORD',['1','0'],[True,True],0)]:
        try:regrets(scores,mask,target,tag=tag)
        except ValueError:rejected.append(tag)
        else:raise AssertionError('Invalid input accepted')
    h=[0.,-1.,10.];score=['0','-1','-1/10'];before=chain(h,score,0.,'single_state_before')
    delta=-1e-4*before['parameter_gradient'];after=chain(h,score,delta,'single_state_after')
    ce_gradient=math.fsum(h)/len(h)-h[0]
    assert ce_gradient>0 and before['parameter_gradient']<0
    margin_changes=[(h[0]-h[i])*delta for i in (1,2)]
    assert margin_changes[0]>0 and margin_changes[1]<0 and after['value']<before['value']
    assert Fraction(before['raw_G_regret'])==0 and Fraction(after['raw_G_regret'])>0
    one=chain([0.,1.],['1','0'],0.,'aggregate_state_A')
    two=chain([0.,-3.],['1','0'],0.,'aggregate_state_B')
    shared=-1e-4*.5*(one['parameter_gradient']+two['parameter_gradient'])
    assert -1*shared<0 and 3*shared>0
    good_before=chain([0.,-1.],['1','0'],-.01,'correction_before')
    good_after=chain([0.,-1.],['1','0'],-.01-.1*good_before['parameter_gradient'],'correction_after')
    assert good_after['value']<good_before['value'] and Fraction(good_before['raw_G_regret'])>0 and Fraction(good_after['raw_G_regret'])==0
    return dict(numerical_cases=result,invalid_inputs_rejected=rejected,
        batch_check=dict(value=mean,logit_gradients=grads,denominator=3,repeated_samples_retained=True),
        single_state_counterexample=dict(before=before,after=after,delta=delta,old_CE_gradient=ce_gradient,margin_changes=margin_changes),
        aggregation_counterexample=dict(state_A=one,state_B=two,shared_delta=shared,margin_changes=[-shared,3*shared]),
        correction_example=dict(before=good_before,after=good_after),
        actual_synthetic_computation_counts=dict(COUNTERS),
        checks=['singleton_zero','all_tied_zero','multiple_optimal_set','illegal_mask',
                'weights_preserved','original_batch_denominator_and_duplicates','exact_G_before_float_conversion',
                'extreme_legal_logits','illegal_negative_infinity','G_positive_affine_invariance',
                'legal_logit_shift_invariance','bias_gradient_zero','invalid_binding_rejection',
                'original_state_API_blocked','single_state_finite_behavior_failure',
                'cross_state_aggregation_failure','possible_finite_correction'],
        original_candidate_evaluations=0,original_policy_forward_calls=0,
        original_policy_gradient_calls=0,exact_O_calls=0,environment_replays=0,
        optimizer_step_calls=0,parameter_updates=0,training_permission=False)
