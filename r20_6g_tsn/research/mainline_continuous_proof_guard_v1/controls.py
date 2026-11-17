from copy import deepcopy
from time import monotonic
import numpy as np,torch
from .common import *
from .origin import IssuedOrigin
from ..mainline_current_origin_chain_v1_2.controls import fixture
from ..mainline_current_origin_chain_v1_2.origin import ShadowSession,Step
from ..mainline_continuous_correction_trial_v1.counts import initial_counts
from ..mainline_behavior_repair_trial_v1.transaction import digest,snapshot

def controls():
    torch.set_num_threads(1);l,b,m,pairs=fixture(warm=True);session=ShadowSession(l);counts=initial_counts();names=[]
    o=IssuedOrigin(session,b,m,pairs,counts,generation=0,source_kind='synthetic')
    good=o.evaluate(o.packet['theta_before']+.5*o.packet['Adam_delta'],claim=o.token,out=PREP/'good',name='synthetic',end=monotonic()+120)
    bad=o.evaluate(o.packet['theta_before']-.5*o.packet['Adam_delta'],claim=o.token,out=PREP/'bad',name='synthetic',end=monotonic()+120)
    assert good.payload['finite']['status']=='SAFE_PROGRESS' and bad.payload['finite']['status']=='UNSAFE'
    def reject(step,text):
        before=snapshot(session.shadow).fingerprint()
        try:o.advance_shadow(step)
        except ValueError as exc:assert text in str(exc)
        else:raise AssertionError('proof mismatch accepted')
        assert snapshot(session.shadow).fingerprint()==before and session.generation==0
    assembled=deepcopy(good.payload);assembled['policy_after']=bad.payload['policy_after'].copy()
    reject(Step(assembled,digest(assembled)),'not issued');names.append('safe_certificate_repacked_with_unsafe_parameters_rejected')
    reject(Step(deepcopy(good.payload),good.fingerprint),'not issued');names.append('copied_or_deserialized_certificate_not_adoptable')
    old=good.fingerprint
    object.__setattr__(good,'fingerprint',digest(assembled))
    reject(good,'fingerprint rebound');object.__setattr__(good,'fingerprint',old)
    names.append('issued_object_hash_rebinding_rejected')
    old=good.payload['policy_after'].copy();good.payload['policy_after'][0]+=.1
    reject(good,'payload changed');good.payload['policy_after']=old
    names.append('issued_candidate_payload_mutation_rejected')
    reject(bad,'unsafe or non-progress');names.append('genuine_unsafe_issued_step_rejected')
    try:o.advance_shadow(good,fault_after='policy')
    except RuntimeError:pass
    else:raise AssertionError('fault not triggered')
    assert session.generation==0 and snapshot(session.shadow).fingerprint()==o.before_hash
    names.append('issued_positive_certificate_survives_complete_fault_rollback')
    o.advance_shadow(good);assert session.generation==1;names.append('genuine_current_issued_step_adopted_once')
    try:o.advance_shadow(good)
    except ValueError as exc:assert 'consumed' in str(exc)
    else:raise AssertionError('duplicate issued step adopted')
    names.append('duplicate_issued_step_rejected')
    successor=IssuedOrigin(session,b,m,pairs,counts,generation=1,source_kind='synthetic')
    try:successor.advance_shadow(good)
    except ValueError as exc:assert 'not issued' in str(exc)
    else:raise AssertionError('other-generation certificate adopted')
    names.append('prior_instance_certificate_rejected_at_successor')
    session.validate_live()
    return dict(passed=True,checks=len(names),names=names,counts=counts,synthetic_only=True,real_solver_repeated=False)

def main():
    if PREP.exists():raise FileExistsError('one issued proof preflight')
    e=registration();write_at(PREP,'entry.json',e)
    try:
        r=controls();write_at(PREP,'checks.json',r);verify(e['bindings'],e['external'])
        write_at(PREP,'decision.json',dict(passed=True,status='ISSUED_PROOF_PREFLIGHT_PASSED',checks=r['checks']))
    except BaseException as exc:write_at(PREP,'failure.json',dict(error=repr(exc),synthetic_only=True));raise
    finally:seal(PREP,e)
    print(read(PREP/'decision.json'),flush=True)

if __name__=='__main__':main()
