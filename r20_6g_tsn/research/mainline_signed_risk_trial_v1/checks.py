from time import monotonic
from itertools import product
from types import SimpleNamespace
from unittest.mock import patch
from fractions import Fraction as F
import numpy as np
import torch
from .common import *
from .oracle import *
from ..mainline_signed_risk_adapter_v1.constructor import SignedConstructor
from ..mainline_signed_risk_adapter_v1 import bridge
from ..mainline_behavior_repair_stream_v1.review import independent_fixture
from ..mainline_constraint_representation_adapter_v1.review import annotate_own
from ..mainline_behavior_repair_trial_v1 import worker
from ..mainline_behavior_repair_trial_v1.transaction import snapshot
from ..mainline_behavior_repair_timed_trial_v1.telemetry import Recorder,MemorySink
from ..mainline_signed_risk_adapter_v1.checks import denied

def archive_controls(names):
    from . import runtime
    point=np.zeros(2305,dtype=np.float64);point[0]=.125
    fake=SimpleNamespace(binding_checks={'legacy':4,'binary':7},plan={'binding':{'binding_algorithm':'control-only'}},
        legacy_source_binding='a'*64,source_binding='b'*64,native_record={'variant':'batched'},native=SimpleNamespace(calls=4),native_calls_before=1,
        signed_cache={'key':point.tobytes()},final_x=point.copy(),signed_gate=None,signed_counts={'full_state_forwards':1},total_states=7680,
        theta=np.zeros(2305),signed_layout_hash='c'*64,bound=denied)
    records={};arrays={}
    with patch.object(runtime,'write_at',lambda o,n,v:records.update({n:v})),patch.object(runtime,'save_at',lambda o,n,v:arrays.update({n:v})):
        runtime.archive_runtime(PREP,'B4_seed42_cp0',fake)
        assert records['native/B4_seed42_cp0.json']['compiled_calls']==3 and records['native/B4_seed42_cp0.json']['signed_risk_callbacks_changed']
        assert records['signed_runtime/B4_seed42_cp0.json']['cache_is_final_x'] and not records['signed_runtime/B4_seed42_cp0.json']['signed_gate_ran']
        assert arrays['signed_runtime/B4_seed42_cp0.npz']['cached_u'].tobytes()==point.tobytes() and arrays['signed_runtime/B4_seed42_cp0.npz']['cached_u'].flags.owndata
        fake.final_x=None;runtime.archive_runtime(PREP,'B4_seed42_cp0',fake)
        assert not records['signed_runtime/B4_seed42_cp0.json']['cache_is_final_x']
        fake.signed_cache['key']=np.zeros(3).tobytes()
        try:runtime.archive_runtime(PREP,'B4_seed42_cp0',fake)
        except ValueError:pass
        else:raise AssertionError('wrong cached point shape accepted')
    names.extend(('post_context_archive_no_observer_or_forward','native_and_signed_scope_disclosed','cached_point_owned_bitwise_copy','missing_final_not_claimed_final','wrong_cached_point_scope_rejected'))

def main(dry=False):
    start=monotonic();cfg=configuration();end=start+cfg['preflight_seconds'];torch.set_num_threads(1)
    e=read(ROOT/cfg['parent']) if dry else read(PREP/'entry.json');names=[];rng=torch.random.get_rng_state().clone();cases=[]
    with patch('torch.load',side_effect=denied) as load,patch('torch.save',side_effect=denied),patch.object(torch.optim.Adam,'step',side_effect=denied),patch.object(worker.Learner,'update',side_effect=denied):
        for v in ('B4','B5','B6'):
            l,b,m,t,d,z,loss=independent_fixture(v,'nonzero',read(BASE/'configs/stage8c4n.json'));annotate_own(b,m);before=snapshot(l).fingerprint()
            obj=SignedConstructor(l,b,m,t,d,z,loss,settings(),worker.initial_counts(),end,observer=Recorder(MemorySink()),cell=v+'_seed42_cp0',
                proxy_source_hash=e['bindings'][bridge.original.PROXY_PATH],synthetic_only=True)
            lay=layout(m,z);assert lay==obj.signed_layout;names.append(v+'_independent_layout')
            for n,u in enumerate((obj.start.copy(),obj.start.copy()*.5)):
                data=obj.signed_values(u);old=obj.values(u)['constraints'];theta,new,weights=deployed(l,b,t.numpy(),d.numpy(),u)
                full,counts=signed_vector(old,lay,m,z,new,lambda:deadline(end))
                assert full.tobytes()==data['vector'].tobytes() and np.array_equal(theta,data['theta'].numpy()) and new.tobytes()==data['logits'].tobytes() and weights.tobytes()==data['weights'].tobytes()
                for i,k in lay['expected']:assert own_coefficients(new[i],m[i]).tobytes()==data['coefficients'][k].tobytes()
                names.extend(v+str(n)+'_'+x for x in ('full_signed_rows_bitwise','actual_parameter_full_forward_and_weights','coefficients_independently_recomputed'))
            assert snapshot(l).fingerprint()==before and obj.native.calls==obj.native_calls_before;names.append(v+'_zero_live_updates_or_native_calls')
            cases.append(dict(variant=v,states=len(m),rows=obj.m,parameters=2305))
        for old,signed,raw in product((False,True),repeat=3):
            assert gate(old,signed,raw)==(old and signed and raw);names.append('gate_'+str((old,signed,raw)))
        neg=lower_bound([0.,0.],[0.,1e-12],dict(mask=[True,True],guidance=['1','0']))
        identity=lower_bound([0.,0.],[1.,1.],dict(mask=[True,True],guidance=['1','0']))
        assert neg['expected']['value']<0 and neg['high']['value']<0 and identity['expected']['value']==identity['high']['value']==0
        names.extend(('small_real_increase_rejected','common_shift_exact_identity'))
        try:bridge.admission(RUN,cells()[0],e,False)
        except PermissionError:pass
        else:raise AssertionError('unregistered trial admitted')
        assert load.call_count==0 and not RUN.exists();names.append('unregistered_research_blocked_no_checkpoint_load')
        archive_controls(names)
    assert torch.equal(rng,torch.random.get_rng_state());names.append('RNG_unchanged')
    result=dict(passed=True,checks=len(names),names=names,cases=cases,seconds=monotonic()-start,research_solver_calls=0,compiled_calls=0,research_checkpoint_reads=0,
                full_242_parent_checks_inherited_not_repeated=True,shared_Decimal_exp_kernel=True,reused_parent_independent_scalar=True)
    deadline(end)
    if not dry:
        verify(e['bindings'],e['external']);deadline(end);write_at(PREP,'checks.json',result);manifest(PREP,e,'primary_manifest.json')
        write_at(PREP,'decision.json',dict(status='SIGNED_RISK_FINITE_ENTRANCE_PREFLIGHT_PASSED',checks=len(names),research_executed=False,training_permission=False))
        seal(PREP,e)
        assert sum(p.stat().st_size for p in PREP.rglob('*') if p.is_file())<=cfg['preflight_output_bytes']
    print(dict(passed=True,checks=len(names),research_executed=False))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--dry',action='store_true');a=p.parse_args();main(a.dry)
