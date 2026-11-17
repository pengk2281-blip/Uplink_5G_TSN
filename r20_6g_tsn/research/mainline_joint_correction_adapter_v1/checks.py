"""Synthetic full pipeline controls; no optimizer or saved research data."""
from copy import deepcopy
from functools import wraps
from time import monotonic
from unittest.mock import patch
import numpy as np
import torch
from .common import *
from .constructor import JointConstructor,TargetBase,joint_rows
from .selection import pair_bound
from . import bridge
from ..mainline_full_coverage_trial_v1.constructor import TrialConstructor as Parent
from ..mainline_constraint_representation_adapter_v1.fixtures import make
from ..mainline_behavior_repair_trial_v1 import worker,constructor as original
from ..mainline_behavior_repair_trial_v1.transaction import snapshot,digest
from ..mainline_behavior_repair_timed_trial_v1.telemetry import Recorder,MemorySink
from ..mainline_zero_guard_adapter_v1.backend import kernel
from ..mainline_explicit_correction_target_audit_v1.spec import state
from ..mainline_signed_cache_marshal_adapter_v1_1.controls import controls as cache_controls


def denied(*a,**k):raise AssertionError('no checkpoint, solver, training or publication in joint preflight')


def reject(obj,field,value,names,label):
    saved=getattr(obj,field);setattr(obj,field,value)
    try:
        try:obj.bound()
        except ValueError:pass
        else:raise AssertionError('joint mutation admitted: '+field)
    finally:setattr(obj,field,saved)
    obj.bound();names.append(label+'_'+field+'_mutation_rejected')


def main(cfg,e):
    begin=monotonic();end=begin+cfg['preflight_seconds'];torch.set_num_threads(1);names=[];cases=[]
    rng=torch.random.get_rng_state().clone()
    assert [c for c in JointConstructor.__mro__ if c not in (JointConstructor,TargetBase)]==list(Parent.__mro__)
    assert JointConstructor.jacobian is Parent.jacobian and JointConstructor.signed_J is Parent.signed_J
    names.extend(('all_parent_layers_retained_in_order','original_and_signed_derivative_methods_retained'))
    assert pair_bound('0',0.,1.,1e-8)==float('inf') and pair_bound('1',0.,1.,1e-8)==0.
    names.extend(('zero_derivative_positive_need_infinite','zero_need_zero_derivative_zero'))
    with patch('torch.load',side_effect=denied) as load,patch('torch.save',side_effect=denied),\
         patch.object(torch.optim.Adam,'step',side_effect=denied),patch.object(worker.Learner,'update',side_effect=denied),\
         patch.object(original,'minimize',side_effect=denied):
        for v in cfg['variants']:
            for head in cfg['heads']:
                limits(end);l,b,m,t,d,z,loss=make(v,head,read(BASE/'configs/stage8c4n.json'),cfg['fixture_states'])
                snap=snapshot(l).fingerprint();kw=dict(cell=v+'_seed42_cp0',proxy_source_hash=e['bindings'][PROXY],synthetic_only=True)
                ref=Parent(l,b,m,t,d,z,loss,settings(),worker.initial_counts(),end,observer=Recorder(MemorySink()),**kw)
                obj=JointConstructor(l,b,m,t,d,z,loss,settings(),worker.initial_counts(),end,observer=Recorder(MemorySink()),**kw)
                ids=np.asarray(obj.plan['original_proxy_row_ids']);assert len(ids)==ref.m and obj.original_row_count==ref.m
                assert obj.target_row_count>0 and obj.m==ref.m+obj.target_row_count
                records=[];label=v+'_'+head
                for n,u in enumerate((obj.start.copy(),obj.start.copy()*.5)):
                    limits(end)
                    rv=ref.values(u)['constraints'];nv=obj.values(u)['constraints']
                    rj=ref.jacobian(u);nj=obj.jacobian(u)
                    rs=ref.signed_values(u);ns=obj.signed_values(u)
                    rsj=ref.signed_J(u,ref.jacobian);nsj=obj.signed_J(u,obj.jacobian)
                    rr=ref.represented_values(u,lambda a:ref.values(a)['constraints'])
                    nr=obj.represented_values(u,lambda a:obj.values(a)['constraints'])
                    rrj=ref.represented_J(u,ref.jacobian);nrj=obj.represented_J(u,obj.jacobian)
                    kept=np.array([obj.ids.tolist().index(int(ids[j])) for j in ref.ids],dtype=np.int64)
                    pairs=[(rv,nv[ids]),(rj,nj[ids]),(rs['vector'],ns['vector'][ids]),(rsj,nsj[ids]),(rr,nr[kept]),(rrj,nrj[kept])]
                    for a,c in pairs:assert a.tobytes()==c.tobytes(),(label,n,'old row changed')
                    for key in ('logits','weights','coefficients'):
                        assert rs[key].tobytes()==ns[key].tobytes(),(label,key)
                    assert ref.counts['parameter_evaluations']==obj.counts['parameter_evaluations']
                    assert ref.counts['jacobian_evaluations']==obj.counts['jacobian_evaluations']
                    # Complete callbacks at the same point must not shift target twice.
                    oldcounts=dict(obj.counts);again=obj.values(u)['constraints']
                    assert again.tobytes()==nv.tobytes() and obj.counts==oldcounts
                    file='points/'+label+str(n)+'.npz'
                    arrays=dict(u=u,theta=t.numpy(),delta=d.numpy(),x=b['dx'].numpy(),present=b['dp'].numpy(),mask=b['dm'].numpy(),
                                old_logits=z,parent_values=rv,joint_values=nv,parent_J=rj,joint_J=nj,
                                parent_signed=rs['vector'],joint_signed=ns['vector'],parent_signed_J=rsj,joint_signed_J=nsj,
                                parent_represented=rr,joint_represented=nr,parent_represented_J=rrj,joint_represented_J=nrj,
                                old_map=ids,new_ids=obj.ids,old_represented_positions=kept)
                    save_at(OUT,file,arrays)
                    records.append(dict(file=file,hashes={k:digest(a) for k,a in arrays.items()},full_rows=obj.m,old_rows=ref.m))
                    names.extend(label+str(n)+'_'+s for s in ('old_proxy_values_allrows_bitwise','old_proxy_J_all2305_bitwise',
                        'old_signed_values_allrows_bitwise','old_signed_J_all2305_bitwise','old_interior_and_projection_bitwise',
                        'logits_weights_coefficients_bitwise','solver_evaluation_caps_unchanged','cached_target_margin_applied_once'))
                saved=deepcopy(obj.target_record);changed=deepcopy(saved);changed['positive_margin']*=2
                reject(obj,'target_record',changed,names,label)
                reject(obj,'target_margin',obj.target_margin*2,names,label)
                altered=deepcopy(obj.selection_table);altered[-1]['old_regret']='forged'
                reject(obj,'selection_table',altered,names,label)
                with patch('r20_6g_tsn.research.mainline_joint_correction_adapter_v1.selection.pair_bound',lambda *a:0.):
                    try:obj.bound()
                    except ValueError:pass
                    else:raise AssertionError('selector changed')
                obj.bound();names.append(label+'_selector_function_changed_rejected')
                cache_controls(obj,names,label)
                # Controlled logits exercise the real stored guard; these are not candidate certificates.
                i=obj.selected_target['global_index'];q=obj.selected_target['q'];good=z.copy()
                for j in obj.selected_target['bad']:good[i,j]=-1.
                good[i,q]=1.;assert obj.check_stored_target(good,m)['status']=='STORED_TARGET_PASS'
                wrong=good.copy();wrong[i,obj.selected_target['bad'][0]]=2.
                assert obj.check_stored_target(wrong,m)['status']=='REJECT_STORED_TARGET'
                called=[]
                @wraps(worker.certificate)
                def certificate(*a,**k):called.append(True);return 'controlled-marker'
                args=dict(cell=obj.cell,old=z,new=wrong,oldw=None,neww=None,meta=m,pairs=[],entry=[],theta_before=t,
                          theta_after=t,delta=d,loss_before=loss,loss_after=loss,value_before=None,value_after=None,end=end)
                try:bridge.protect_stored(obj,certificate,**args)
                except AssertionError:pass
                else:raise AssertionError('stored rejection overwritten')
                assert not called
                args['new']=good;assert bridge.protect_stored(obj,certificate,**args)=='controlled-marker' and len(called)==1
                @wraps(worker.certificate)
                def old_rejected(*a,**k):return dict(status='UNSAFE')
                assert bridge.protect_stored(obj,old_rejected,**args)==dict(status='UNSAFE')
                names.extend(label+'_'+s for s in ('stored_positive_target_pass','stored_wrong_target_reject','rejection_before_original_certificate','original_certificate_called_on_target_pass'))
                names.append(label+'_original_rejection_not_overwritten_by_target_pass')
                assert snapshot(l).fingerprint()==snap
                cases.append(dict(variant=v,head=head,meta=m,target_record=obj.target_record,selection_table=obj.selection_table,
                                  plan=obj.plan,counts=obj.counts,points=records,learner_unchanged=True))
        # Exercise the actual production constructor factory and restoration, without worker execution.
        l,b,m,t,d,z,loss=make('B4','nonzero',read(BASE/'configs/stage8c4n.json'),cfg['fixture_states'])
        oldfactory=worker.Constructor
        with bridge.worker_context(OUT/'factory','B4_seed42_cp0',e,synthetic_only=True) as holder:
            obj=worker.Constructor(l,b,m,t,d,z,loss,settings(),worker.initial_counts(),end)
            assert holder['constructor'] is obj and type(obj) is JointConstructor
        assert worker.Constructor is oldfactory
        names.extend(('real_bridge_factory_reaches_joint_constructor','worker_factory_restored'))
        assert load.call_count==0 and kernel().calls==0 and torch.equal(rng,torch.random.get_rng_state())
    names.extend(('research_checkpoint_reads_zero','compiled_solver_calls_zero','training_and_saving_forbidden','global_RNG_preserved'))
    write_at(OUT,'implementation_checks.json',dict(passed=True,checks=len(names),names=names,cases=cases,
                                                seconds=monotonic()-begin,research_executed=False))
