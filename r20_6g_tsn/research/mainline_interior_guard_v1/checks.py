from fractions import Fraction as F
from time import monotonic
from unittest.mock import patch
import math
import numpy as np
import torch
from .common import *
from .constructor import InteriorConstructor,allowance,inward,ALGORITHM
from ..mainline_signed_risk_adapter_v1.constructor import SignedConstructor
from ..mainline_constraint_representation_adapter_v1.fixtures import make
from ..mainline_behavior_repair_trial_v1 import worker
from ..mainline_behavior_repair_trial_v1.transaction import snapshot
from ..mainline_behavior_repair_timed_trial_v1.telemetry import Recorder,MemorySink
from ..mainline_signed_risk_adapter_v1.bridge import original
from ..mainline_behavior_contract_review_20261008.common import load_metadata

def denied(*args,**kw):raise AssertionError('research load/solve/update/save forbidden in preflight')

def controls(names):
    eta=allowance(1e-9);tau=10e-9
    assert F(eta)>=20*F(1e-9) and F(math.nextafter(eta,-math.inf))<20*F(1e-9)
    cases=np.array([-1e-16,0.,1e-16,eta/2,eta,eta*2,1.,-1.],dtype=np.float64)
    ids=np.arange(6,dtype=np.int64);out=inward(cases,ids,eta)
    for k in ids:
        assert F(float(out[k]))<=F(float(cases[k]))-F(eta)
        names.append('directed_exact_bound_'+str(k))
    assert (out[:5]<0).all() and out[5]>0
    assert out[6:].tobytes()==cases[6:].tobytes() and not out.flags.writeable and not np.shares_memory(out,cases)
    names.extend(('tiny_negative_rejected','exact_zero_conservatively_excluded','near_guard_not_rounded_safe',
        'strict_interior_preserved','unselected_norm_and_loss_bitwise','immutable_owned_callback','guard_derived_no_result_tuning'))
    # The largest documented native feasibility allowance, including its relaxed exit.
    assert -float(out[1])>tau and -float(out[0])>tau
    c=.75*eta;shift=inward(np.array([c]),np.array([0],dtype=np.int64),eta)[0]
    assert -shift<tau and c>tau
    names.extend(('unsafe_or_zero_old_row_cannot_meet_native_allowance','conditional_native_exit_implies_positive_original_callback'))
    for bad in (np.nan,np.inf,0.,-1.):
        try:allowance(bad)
        except ValueError:pass
        else:raise AssertionError('invalid ftol accepted')
        names.append('invalid_ftol_'+str(bad))
    for ids in (np.array([-1],dtype=np.int64),np.array([8],dtype=np.int64),np.array([0,0],dtype=np.int64),np.array([0.])):
        try:inward(cases,ids,eta)
        except ValueError:pass
        else:raise AssertionError('invalid row domain accepted')
        names.append('invalid_row_domain_'+str(ids.tolist()))
    try:inward(np.array([np.nan]),np.array([0],dtype=np.int64),eta)
    except ValueError:pass
    else:raise AssertionError('nonfinite callback accepted')
    names.append('nonfinite_row_rejected')

def observation_audit(end):
    # Static, same-state/action feature-alias counterexample test. Not a full
    # claim of state observability across histories/configurations.
    meta,_=load_metadata();aliases=[];all_same=0
    for i,m in enumerate(meta):
        if i%64==0:deadline(end)
        legal=[j for j,v in enumerate(m['mask']) if v];x=np.array(m['features'])
        if len(legal)>1 and all(np.array_equal(x[legal[0]],x[j]) for j in legal[1:]):all_same+=1
        for n,a in enumerate(legal):
            for b in legal[n+1:]:
                if np.array_equal(x[a],x[b]) and F(m['guidance'][a])!=F(m['guidance'][b]):aliases.append(dict(global_index=i,a=a,b=b))
    result=dict(states=len(meta),same_state_equal_action_features_with_distinct_G=aliases,all_legal_features_identical_states=all_same,
        no_checkpoint_or_network_reads=True,across_state_observability_not_proved=True)
    write_at(OUT,'observation_audit.json',result)
    if aliases:raise ValueError('teacher distinctions absent from action input: guard cannot cure this')
    return result

def main():
    start=monotonic();cfg=read(PLAN);end=start+cfg['preflight_seconds'];e=freeze();names=[];controls(names)
    assert cfg['original_ftol']==settings()['ftol']==1e-9
    source=FORTRAN.read_text(encoding='utf-8')
    assert 'tol = ten*acc' in source and 'h3.LT.tol' in source and 'h2.LT.acc' in source
    names.append('frozen_native_regular_and_relaxed_exit_allowances_verified')
    torch.set_num_threads(1);rng=torch.random.get_rng_state().clone();cases=[]
    try:
        with patch('torch.load',side_effect=denied) as loads,patch('torch.save',side_effect=denied),patch.object(torch.optim.Adam,'step',side_effect=denied),patch.object(worker.Learner,'update',side_effect=denied):
            for variant in cfg['variants']:
                for head in cfg['head_modes']:
                    resources(end)
                    l,b,m,t,d,z,loss=make(variant,head,read(ROOT/cfg['learning_config']),cfg['fixture_states'])
                    before=snapshot(l).fingerprint();counts=worker.initial_counts()
                    obj=InteriorConstructor(l,b,m,t,d,z,loss,settings(),counts,end,observer=Recorder(MemorySink()),cell=variant+'_seed42_cp0',
                        proxy_source_hash=e['bindings'][original.PROXY_PATH],synthetic_only=True)
                    for point,u in enumerate((obj.start.copy(),obj.start.copy()*.5)):
                        base=SignedConstructor.represented_values(obj,u,lambda q:obj.values(q)['constraints'])
                        guard=obj.represented_values(u,lambda q:obj.values(q)['constraints'])
                        jac=obj.represented_J(u,obj.jacobian)
                        parent_jac=obj.signed_J(u,obj.jacobian)[obj.ids]
                        assert jac.tobytes()==parent_jac.tobytes() and jac.shape==(len(obj.ids),2305)
                        wanted=inward(base,obj.interior_ids,obj.interior_guard)
                        assert guard.tobytes()==wanted.tobytes()
                        assert obj.signed_values(u)['vector'].tobytes()==obj.value_projection[1].tobytes()
                        # All final screens still receive full unshifted data.
                        full=obj.values(u)['constraints'];status=obj.screen_vector(full)
                        assert status==('FULL_PROXY_PASS' if np.all(full>=0) else 'REJECT_FULL_PROXY')
                        fc=dict(counts);extra=dict(obj.signed_counts)
                        assert obj.represented_values(u,lambda q:obj.values(q)['constraints']) is guard
                        assert counts==fc and extra==obj.signed_counts
                        prefix=f'{variant}_{head}_{point}'
                        names.extend(prefix+'_'+k for k in ('shifted_only_selected_rows','signed_full_vector_unmodified','all2305_J_columns_bitwise',
                            'final_zero_gate_unmodified','cache_identity_no_additional_forward'))
                        name=f'{variant}_{head}_{point}.npz'
                        save_at(OUT,name,dict(base=base,guarded=guard,indices=obj.interior_ids,baseJ=parent_jac,guardedJ=jac))
                        cases.append(dict(variant=variant,head=head,point=point,file=name,parameters=2305,rows=len(obj.ids),
                            guard=obj.interior_guard,plan=obj.plan['interior_guard']))
                    old=float(obj.interior_cache[2][0]);obj.interior_cache[2].setflags(write=True);obj.interior_cache[2][0]=old+.25
                    try:obj.bound()
                    except ValueError:pass
                    else:raise AssertionError('guard cache mutation accepted')
                    obj.interior_cache[2][0]=old;obj.interior_cache[2].setflags(write=False);obj.bound()
                    changed=obj.interior_guard;obj.interior_guard=changed/2
                    try:obj.bound()
                    except ValueError:pass
                    else:raise AssertionError('guard mutation accepted')
                    obj.interior_guard=changed;obj.bound()
                    assert snapshot(l).fingerprint()==before and obj.native.calls==obj.native_calls_before and counts['solver_calls']==0
                    names.extend(f'{variant}_{head}_'+k for k in ('guard_cache_tampering_rejected','guard_value_tampering_rejected','live_snapshot_unchanged_zero_backend_calls'))
            assert loads.call_count==0
            observation=observation_audit(end);names.append('all7680_same_state_action_alias_counterexamples_checked')
        assert torch.equal(rng,torch.random.get_rng_state());names.append('RNG_unchanged')
        resources(end);verify(e['bindings'],e['external'])
        write_at(OUT,'checks.json',dict(passed=True,names=names,checks=len(names),cases=cases,seconds=monotonic()-start,
            research_solver_calls=0,compiled_calls=0,research_checkpoint_reads=0,training_updates=0,
            prior_signed_mathematics_inherited_not_redifferentiated=True,observation_audit_scope='within-state legal-action features only'))
        print(dict(passed=True,checks=len(names),research_solve=False),flush=True)
    except BaseException as exc:
        write_at(OUT,'failure.json',dict(error=repr(exc),seconds=monotonic()-start,no_retry=True));raise

if __name__=='__main__':main()
