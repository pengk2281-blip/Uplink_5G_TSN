from copy import deepcopy
from time import monotonic
from unittest.mock import patch
from statistics import median
import numpy as np,torch
from .common import *
from .origin import FastIssuedOrigin,packet_hash
from ..mainline_current_origin_chain_v1_2.controls import fixture
from ..mainline_current_origin_chain_v1_2.origin import ShadowSession,Step
from ..mainline_continuous_correction_trial_v1.counts import initial_counts
from ..mainline_behavior_repair_trial_v1.transaction import digest

def controls():
    torch.set_num_threads(1);names=[];l,b,m,pairs=fixture(warm=True);counts=initial_counts();session=ShadowSession(l)
    # Synthetic performance metadata; never a real research input.
    m[0]['large_synthetic_metadata']=[[float((i+j)%97)/97 for j in range(243)] for i in range(7680)]
    o=FastIssuedOrigin(session,b,m,pairs,counts,generation=0,source_kind='synthetic');p=o.packet
    assert digest(p)==o.packet_hash;names.append('original_complete_hash_and_token_retained')
    assert packet_hash(deepcopy(p))[0]==packet_hash(p)[0];names.append('native_marshal2_stable_for_complete_copied_packet')
    legacy=[];fast=[]
    for _ in range(3):
        start=monotonic();digest(p);legacy.append(monotonic()-start)
        start=monotonic();packet_hash(p);fast.append(monotonic()-start)
    write_at(PREP,'hash_benchmark.json',dict(synthetic_only=True,states_in_metadata_blob=7680,features_per_blob_row=243,
        legacy_seconds=legacy,native_seconds=fast,median_legacy=median(legacy),median_native=median(fast),
        native_faster_in_this_fixture=median(fast)<median(legacy),no_actual_solver_speedup_claimed=True))
    def altered(field,change):
        old=deepcopy(p[field]);change(p[field])
        try:o.verify()
        except ValueError as exc:assert 'packet changed' in str(exc)
        else:raise AssertionError('complete packet mutation ignored: '+field)
        p[field]=old
        alias={'batch':'b','metadata':'meta','protected_pairs':'pairs'}.get(field)
        if alias:setattr(o,alias,old)
    altered('metadata',lambda v:v[0]['large_synthetic_metadata'][3000].__setitem__(120,123.))
    names.append('deep_large_metadata_float_tamper_detected')
    altered('metadata',lambda v:v[0]['guidance'].__setitem__(0,'0'))
    names.append('teacher_guidance_tamper_detected')
    altered('batch',lambda v:v['dx'].__setitem__((0,0,0),1.))
    names.append('full_batch_tensor_tamper_detected')
    altered('Adam_states',lambda v:v[0]['exp_avg'].reshape(-1).__setitem__(0,1.))
    names.append('nested_Adam_moment_tamper_detected')
    altered('Adam_delta',lambda v:v.__setitem__(0,1.))
    names.append('current_Adam_proposal_tamper_detected')
    altered('logits_before',lambda v:v.__setitem__((0,0),1.))
    names.append('cached_probability_input_tamper_detected')
    altered('protected_pairs',lambda v:v[0].append((1,0)))
    names.append('protected_pairs_tamper_detected')
    old_batch=p['batch'];p['batch']=deepcopy(old_batch)
    try:o.verify()
    except ValueError as exc:assert 'functional input references changed' in str(exc)
    else:raise AssertionError('packet/functional batch divergence accepted')
    p['batch']=old_batch
    names.append('packet_and_actual_functional_input_reference_mismatch_rejected')
    # Current field types/dtypes are part of the full identity.
    a=np.array([0.,-0.]);assert packet_hash({'x':a})[0]!=packet_hash({'x':a.astype(np.float32)})[0]
    assert packet_hash({'x':[0.,-0.]})[0]!=packet_hash({'x':[0.,0.]})[0]
    names.append('dtype_and_negative_zero_preserved')
    good=o.evaluate(p['theta_before']+.5*p['Adam_delta'],claim=o.token,out=PREP/'good',name='synthetic',end=monotonic()+120)
    try:o.advance_shadow(Step(deepcopy(good.payload),good.fingerprint))
    except ValueError as exc:assert 'not issued' in str(exc)
    else:raise AssertionError('native hashing bypassed issuance')
    names.append('fast_hashing_preserves_issued_object_guard')
    o.advance_shadow(good);assert session.generation==1;names.append('fast_origin_genuine_safe_step_adopted')
    # Reuse the public API's independent two-native-step integration checks.
    from ..mainline_continuous_issued_adapter_v1 import controls as api
    with patch.object(api,'IssuedOrigin',FastIssuedOrigin),patch.object(api,'PREP',PREP/'public_API'):
        integration=api.controls()
    write_at(PREP,'public_API_checks.json',integration)
    names.append('fast_origin_public_API_two_native_steps_passed')
    assert o.validation_counts['fast_packet_calls']>0;session.validate_live()
    return dict(passed=True,checks=len(names),names=names,validation_counts=o.validation_counts,
        public_API_checks=integration['checks'],synthetic_only=True,whole_packet_not_skipped=True)

def main():
    if PREP.exists():raise FileExistsError('one complete native-packet preflight')
    e=registration();write_at(PREP,'entry.json',e)
    try:
        r=controls();write_at(PREP,'checks.json',r);verify(e['bindings'],e['external'])
        write_at(PREP,'decision.json',dict(passed=True,status='FAST_CURRENT_PACKET_PREFLIGHT_PASSED',checks=r['checks']))
    except BaseException as exc:write_at(PREP,'failure.json',dict(error=repr(exc),synthetic_only=True));raise
    finally:seal(PREP,e)
    print(read(PREP/'decision.json'),flush=True)

if __name__=='__main__':main()
