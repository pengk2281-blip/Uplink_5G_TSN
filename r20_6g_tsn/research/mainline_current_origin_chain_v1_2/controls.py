from time import monotonic
from unittest.mock import patch
from dataclasses import replace
import numpy as np,torch
from rl_training.stage8c4n_learning import Learner
from .common import *
from .origin import CurrentOrigin,ShadowSession,Step
from .counts import initial_counts
from ..mainline_behavior_repair_trial_v1.math_core import flat
from ..mainline_behavior_repair_trial_v1.transaction import digest,snapshot

def fixture(warm=False):
    l=Learner('B5',123,dict(learning_rate=.001,adam_eps=1e-8,max_grad_norm=1.))
    x=torch.zeros((2,9,27),dtype=torch.float64);x[:,0]=torch.linspace(-.8,.8,27);x[:,1]=-x[:,0]
    present=torch.zeros((2,9),dtype=torch.bool);present[:,:2]=True
    if warm:
        with torch.no_grad():
            z=torch.cat((x,torch.zeros_like(x)),dim=-1)
            h=l.policy.net[:-1](z)
            l.policy.net[-1].weight.copy_(-.2*(h[0,0]-h[0,1])[None,:])
    b=dict(dx=x,dp=present,dm=present.clone(),dt=torch.zeros(2,dtype=torch.int64),dw=torch.ones(2,dtype=torch.float64),
        idx=torch.tensor([0,1]),ids=torch.tensor([0,1]),second=torch.tensor([0,1]))
    meta=[dict(synthetic_only=True,global_index=i,config='SYNTHETIC',record_index=i,input_hash=digest(x[i]),critical=True,
        region='fixture',guidance=['1','0'],mask=[True,True],h_mask=[True,True],last=False,retry=False,
        actions=[0,1],deadlines={0:2,1:1}) for i in range(2)]
    return l,b,meta,[[(0,1)],[(0,1)]]

def controls():
    torch.set_num_threads(1);names=[];l,b,m,pairs=fixture();session=ShadowSession(l);c=initial_counts()
    o=CurrentOrigin(session,b,m,pairs,c,generation=0,source_kind='synthetic');p=o.packet
    good=p['theta_before']+.5*p['Adam_delta']
    step=o.evaluate(good,claim=o.token,out=PREP,name='synthetic-positive',end=monotonic()+120)
    write_at(PREP,'positive_certificate.json',step.payload['finite'])
    assert step.payload['finite']['status']=='SAFE_CORRECTION';names.append('complete_current_origin_positive_certificate')
    def rejected(fn,text):
        try:fn()
        except (ValueError,TypeError) as exc:assert text in str(exc)
        else:raise AssertionError('counterexample not rejected: '+text)
    rejected(lambda:o.require_before('wrong'), 'stale certificate comparison origin');names.append('stale_probability_loss_origin')
    old=p['logits_before'].copy();p['logits_before'][0,0]+=.1
    rejected(o.verify,'origin packet changed');p['logits_before']=old;names.append('cached_probability_tamper')
    old=p['Adam_delta'].copy();p['Adam_delta'][0]+=1e-8
    rejected(o.verify,'origin packet changed');p['Adam_delta']=old;names.append('old_Adam_proposal_tamper')
    saved=flat(session.shadow.policy).clone()
    with torch.no_grad():next(session.shadow.policy.parameters()).view(-1)[0]+=1e-8
    rejected(o.verify,'current learner no longer matches origin')
    with torch.no_grad():next(session.shadow.policy.parameters()).view(-1)[0]-=1e-8
    # Exact restoration rather than assuming subtracting an increment undoes rounding.
    from ..mainline_behavior_repair_trial_v1.transaction import restore
    restore(session.shadow,o.before);names.append('current_parameter_changed')
    group=session.shadow.opt.param_groups[0];rate=group['lr'];group['lr']=rate*2
    rejected(o.verify,'current learner no longer matches origin');group['lr']=rate;names.append('current_optimizer_option_changed')
    altered=copy_payload=dict(step.payload);altered['finite']=dict(step.payload['finite'],status='UNSAFE')
    rejected(lambda:Step(altered,step.fingerprint).validate(),'certified step payload changed');names.append('certificate_payload_tamper')
    try:o.advance_shadow(step,fault_after='policy')
    except RuntimeError as exc:assert 'synthetic shadow adoption fault' in str(exc)
    else:raise AssertionError('fault did not trigger')
    assert snapshot(session.shadow).fingerprint()==o.before_hash and session.generation==0
    names.append('complete_shadow_rollback_after_policy_fault')
    o.advance_shadow(step);assert session.generation==1;names.append('current_parameters_and_moments_adopted_once')
    rejected(lambda:o.advance_shadow(step),'origin already consumed');names.append('duplicate_adoption_rejected')
    successor=CurrentOrigin(session,b,m,pairs,c,generation=1,source_kind='synthetic')
    rejected(lambda:successor.require_before(o.token),'stale certificate comparison origin');names.append('prior_generation_token_rejected')
    rejected(lambda:successor.advance_shadow(step),'step certified from another origin');names.append('prior_certificate_rejected_at_new_origin')
    assert not np.array_equal(successor.packet['Adam_delta'],p['Adam_delta'])
    names.append('Adam_recomputed_after_true_moment_handoff')
    rejected(lambda:CurrentOrigin(l,b,m,pairs,c,generation=0,source_kind='synthetic'),'explicit cloned shadow session required')
    names.append('live_learner_cannot_be_origin_adoption_target')
    l2,b2,m2,pa2=fixture(warm=True);s2=ShadowSession(l2);c2=initial_counts()
    o2=CurrentOrigin(s2,b2,m2,pa2,c2,generation=0,source_kind='synthetic')
    good2=o2.packet['theta_before']+.5*o2.packet['Adam_delta']
    progress=o2.evaluate(good2,claim=o2.token,out=PREP,name='synthetic-progress',end=monotonic()+120)
    write_at(PREP,'progress_certificate.json',progress.payload['finite'])
    assert progress.payload['finite']['status']=='SAFE_PROGRESS';o2.advance_shadow(progress)
    names.append('intermediate_safe_progress_shadow_only')
    l3,b3,m3,pa3=fixture();s3=ShadowSession(l3);c3=initial_counts();o3=CurrentOrigin(s3,b3,m3,pa3,c3,generation=0,source_kind='synthetic')
    unsafe=o3.evaluate(o3.packet['theta_before']-.5*o3.packet['Adam_delta'],claim=o3.token,out=PREP,name='synthetic-unsafe',end=monotonic()+120)
    assert unsafe.payload['finite']['status']=='UNSAFE'
    rejected(lambda:o3.advance_shadow(unsafe),'unsafe or non-progress step cannot advance origin')
    assert snapshot(s3.shadow).fingerprint()==o3.before_hash and s3.generation==0
    names.append('unsafe_step_does_not_advance_parameters_or_moments')
    session.validate_live();s2.validate_live();s3.validate_live()
    base=dict(status='UNSAFE',before_snapshot_hash='test-before')
    write_at(PREP,'append_control/record.json',base)
    write_at(PREP,'append_control/adoption.json',dict(adopted=False,after_snapshot_hash='test-before'))
    assert read(PREP/'append_control/record.json')==base
    names.append('certificate_and_adoption_append_separately')
    try:write_at(PREP,'append_control/record.json',base)
    except FileExistsError:pass
    else:raise AssertionError('original immutable record overwritten')
    names.append('certificate_stays_write_once')
    from ..mainline_behavior_repair_append_log_v1.transport import AppendOnlySink,StatusReader
    from ..mainline_behavior_repair_timed_trial_v1.telemetry import Recorder
    sink=AppendOnlySink('recovery-positive',PREP,65536);rec=Recorder(sink)
    rec.external_phase('preparation',initial_counts());rec.external_phase('complete',rec.counts);sink.close()
    result=StatusReader(PREP/'phases/recovery-positive.jsonl').finish(normal=True)
    assert result['normal_return'] and result['records']==2
    names.append('read_only_recovery_complete_status_accepted')
    sink=AppendOnlySink('recovery-empty',PREP,65536);sink.close()
    rejected(lambda:StatusReader(PREP/'phases/recovery-empty.jsonl').finish(normal=True),'normal return lacks complete closed status')
    names.append('missing_read_only_status_rejected')
    return dict(passed=True,checks=len(names),names=names,synthetic_counts=[c,c2,c3],research_executed=False)

def main():
    if PREP.exists() or OUT.exists():raise FileExistsError('one current-origin preflight')
    e=registration();write_at(PREP,'entry.json',e)
    try:
        r=controls();write_at(PREP,'checks.json',r);verify(e['bindings'],e['external'])
        write_at(PREP,'decision.json',dict(passed=True,status='CURRENT_ORIGIN_PREFLIGHT_PASSED',checks=r['checks']))
    except BaseException as exc:
        write_at(PREP,'failure.json',dict(error=repr(exc),research_executed=False));raise
    finally:seal(PREP,e)
    print(read(PREP/'decision.json'),flush=True)

if __name__=='__main__':main()
