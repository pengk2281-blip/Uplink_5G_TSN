import argparse
from copy import deepcopy
from types import SimpleNamespace
from time import monotonic
from unittest.mock import patch
import numpy as np
import torch
import scipy.optimize._slsqp_py as py
from .common import *
from .constructor import SignedConstructor,cache_hash
from . import bridge
from ..mainline_constraint_representation_adapter_v1.fixtures import make
from ..mainline_constraint_representation_adapter_v1.checks import hooks
from ..mainline_behavior_repair_trial_v1 import constructor as original,worker as worker
from ..mainline_behavior_repair_trial_v1.math_core import flat,policy_loss,forward
from ..mainline_behavior_repair_trial_v1.transaction import snapshot,clone,new_audit,digest
from ..mainline_behavior_repair_timed_trial_v1.telemetry import Recorder,MemorySink
from ..mainline_behavior_repair_append_trial_v1.audit import audit_cell

def denied(*a,**k):raise AssertionError('research backend/load/update/save forbidden')

def models(entry,end,names):
    c=read(PLAN);answer=[]
    for variant in c['variants']:
        for head in c['head_modes']:
            l,b,m,t,d,z,loss=make(variant,head,read(ROOT/c['learning_config']),c['fixture_states']);before=snapshot(l).fingerprint()
            obs=Recorder(MemorySink());counts=worker.initial_counts()
            obj=SignedConstructor(l,b,m,t,d,z,loss,settings(),counts,end,observer=obs,cell=f'{variant}_seed42_cp0',
                proxy_source_hash=entry['bindings'][bridge.original.PROXY_PATH],synthetic_only=True)
            points=[obj.start.copy(),obj.start.copy()*.5];points[1][1]=.01;records=[];prefix=variant+'_'+head
            for n,u in enumerate(points):
                deadline(end);base=obj.values(u);oldJ=obj.jacobian(u);new=obj.signed_values(u);newJ=obj.signed_J(u,obj.jacobian)
                at=len(obj.witness);tail=len(obj.witness)+len(obj.expected)+len(obj.high)
                assert np.array_equal(new['vector'][:at],base['constraints'][:at]) and np.array_equal(new['vector'][tail:],base['constraints'][tail:])
                assert np.array_equal(newJ[:at],oldJ[:at]) and np.array_equal(newJ[tail:],oldJ[tail:])
                assert not newJ[at:tail,-1].any()
                v=obj.represented_values(u,lambda x:obj.values(x)['constraints']);j=obj.represented_J(u,obj.jacobian)
                assert v.tobytes()==new['vector'][obj.ids].tobytes() and j.tobytes()==newJ[obj.ids].tobytes()
                fv=dict(counts);fc=dict(obj.signed_counts)
                assert obj.represented_values(u,lambda x:obj.values(x)['constraints']) is v and obj.represented_J(u,obj.jacobian) is j
                assert fv==counts and fc==obj.signed_counts
                assert not v.flags.writeable and not j.flags.writeable and not np.shares_memory(v,new['vector']) and not np.shares_memory(j,newJ)
                assert np.array_equal(new['theta'].numpy(),(t+obj.radius*torch.tensor(u)).numpy())
                assert new['logits'].shape==(len(m),9) and obj.signed_counts['full_forward_states']==(n+1)*len(m)
                names.extend(prefix+'_point'+str(n)+'_'+x for x in ('nonrisk_values_bitwise','nonrisk_J_bitwise','full_row_projection_all2305cols',
                    'cache_identity_no_extra_work','immutable_private_projection','actual_Torch_parameter_expression','full_state_forward_counted','common_output_bias_risk_derivative_exact_zero'))
                records.append(dict(point=n,full_rows=obj.m,represented_rows=len(obj.ids),full_parameter_columns=newJ.shape[1],
                    original_vector_hash=digest(base['constraints']),signed_vector_hash=digest(new['vector']),
                    original_J_hash=digest(oldJ),signed_J_hash=digest(newJ),nonrisk_bitwise=True,extra_counts=dict(obj.signed_counts)))
            # Entire cache/basis mutation controls; restore exact contents after each.
            payload=obj.signed_cache;old=float(payload['coefficients'].flat[0]);payload['coefficients'].setflags(write=True);payload['coefficients'].flat[0]=old+.125
            try:obj.bound()
            except ValueError:pass
            else:raise AssertionError('coefficient cache mutation accepted')
            payload['coefficients'].flat[0]=old;payload['coefficients'].setflags(write=False);obj.bound()
            for field in ('logits','weights','vector'):
                arr=payload[field];index=tuple(np.argwhere(np.isfinite(arr))[0]);damaged=arr.copy();damaged[index]=float(arr[index])+.125;payload[field]=damaged
                try:obj.bound()
                except ValueError:pass
                else:raise AssertionError(field+' cache mutation accepted')
                payload[field]=arr;obj.bound();names.append(prefix+'_'+field+'_full_cache_mutation_rejected')
            saved_theta=float(payload['theta'][0]);payload['theta'][0]=saved_theta+.125
            try:obj.bound()
            except ValueError:pass
            else:raise AssertionError('stored theta cache mutation accepted')
            payload['theta'][0]=saved_theta;obj.bound();names.append(prefix+'_stored_theta_cache_mutation_rejected')
            arr=obj.signed_J_cache['J'];saved_J=float(arr[0,0]);arr.setflags(write=True);arr[0,0]=saved_J+.125
            try:obj.bound()
            except ValueError:pass
            else:raise AssertionError('signed J cache mutation accepted')
            arr[0,0]=saved_J;arr.setflags(write=False);obj.bound();names.append(prefix+'_signed_J_cache_mutation_rejected')
            old_layout=deepcopy(obj.signed_layout);obj.signed_layout['active'][0]+=1
            try:obj.bound()
            except ValueError:pass
            else:raise AssertionError('signed layout changed unnoticed')
            obj.signed_layout=old_layout;obj.bound()
            original_guidance=m[-1]['guidance'][0];m[-1]['guidance'][0]='999'
            try:obj.bound()
            except ValueError:pass
            else:raise AssertionError('metadata mutation accepted')
            m[-1]['guidance'][0]=original_guidance;obj.bound()
            assert snapshot(l).fingerprint()==before and obj.native.calls==obj.native_calls_before and counts['solver_calls']==0
            names.extend(prefix+'_'+x for x in ('signed_coefficient_cache_mutation_rejected','signed_layout_mutation_rejected','full_metadata_mutation_rejected','live_snapshot_and_zero_native_calls'))
            answer.append(dict(variant=variant,head=head,synthetic_states=len(m),points=records,plan=obj.plan))
    return answer

def simulated_driver(mode,record):
    def driver(fun,x0,*a,**kw):
        assert not a and kw['method']=='SLSQP' and kw['options']==dict(maxiter=20,ftol=1e-9,disp=False)
        cons=kw['constraints'];assert len(cons)==1 and cons[0]['type']=='ineq'
        v=cons[0]['fun'](x0);j=cons[0]['jac'](x0);structured=dict(eq=(),ineq=(dict(fun=cons[0]['fun'],jac=cons[0]['jac'],args=()),))
        packed=py._eval_constraint(x0,structured);normal=py._eval_con_normals(x0,structured,len(v),len(x0),len(v),0,len(v))
        assert np.array_equal(v,packed) and np.array_equal(j,normal[:,:2305]) and not normal[:,-1].any()
        assert cons[0]['fun'](x0) is v and cons[0]['jac'](x0) is j
        assert float(fun(x0))==0 and np.array_equal(kw['jac'](x0),np.zeros(2305))
        record.update(method=kw['method'],options=kw['options'],parameter_columns=2305,rows=len(v),
            objective=float(fun(x0)),gradient_hash=digest(kw['jac'](x0)),packed_values_hash=digest(packed),packed_J_hash=digest(normal),
            synthetic_driver_only=True,compiled_calls=0)
        if mode=='exception':raise RuntimeError('injected synthetic driver error')
        return SimpleNamespace(success=mode!='nonconvergence',status=9 if mode=='nonconvergence' else 0,
            message='SYNTHETIC_DRIVER_ONLY',nit=1,nfev=1,njev=1,fun=float(fun(x0)),x=x0.copy())
    return driver

def context_case(mode,entry,end,names):
    l,b,m,t,d,z,loss=make('B4','nonzero',read(ROOT/read(PLAN)['learning_config']),4)
    offset=0
    with torch.no_grad():
        for p in l.policy.parameters():p.copy_(t[offset:offset+p.numel()].reshape(p.shape));offset+=p.numel()
    before=snapshot(l).fingerprint();shadow=clone(l);saved=hooks();cell=cells()[0];out=OUT/'synthetic_context'/mode;record={};seen=[];captured={}
    save_at(out,'context_inputs.npz',dict(**{k:v.detach().numpy() for k,v in b.items() if isinstance(v,torch.Tensor)},
        lam=np.asarray(b['lam']),theta=t.numpy(),delta=d.numpy(),baseline=z))
    write_at(out,'context_metadata.json',dict(metadata=m,loss=loss,variant='B4',learning_config=l.config))
    with patch.object(original,'minimize',simulated_driver(mode,record)):
        try:
            with bridge.worker_context(out,cell,entry,synthetic_only=True) as holder:
                count=worker.initial_counts();worker.phase(cell,'preparation',count)
                obj=worker.Constructor(shadow,b,m,t,d,z,loss,settings(),count,end)
                original_values=obj.values
                def controlled(u):
                    value=original_values(u)
                    if obj.solve_attempted and not obj.observer.solver_active and mode in ('pass','old_reject','signed_reject'):
                        value=dict(value);value['constraints']=np.zeros(obj.m)
                        if mode=='old_reject':value['constraints'][-3]=-1e-17
                    return value
                obj.values=controlled
                final=obj.final_signed_screen
                def controlled_final(u):
                    obj.signed_values(u)
                    cache=dict(obj.signed_cache);vector=np.zeros(obj.m)
                    if mode=='signed_reject':vector[len(obj.witness)]=-1e-17
                    vector.setflags(write=False);cache['vector']=vector;cache['hash']=cache_hash(cache);obj.signed_cache=cache
                    return final(u)
                if mode in ('pass','signed_reject'):obj.final_signed_screen=controlled_final
                count['solver_calls']=1;worker.phase(cell,'solver',count);result=obj.solve();worker.phase(cell,'certificate',count);finite=None
                if result.success:
                    count['final_parameter_proposals']+=1;candidate=t+obj.radius*torch.tensor(result.x);pos=0
                    with torch.no_grad():
                        for p in shadow.policy.parameters():p.copy_(candidate[pos:pos+p.numel()].reshape(p.shape));pos+=p.numel()
                        stored=flat(shadow.policy);after=shadow.policy(b['dx'],b['dp'],b['dm']).numpy();afterloss=float(policy_loss(shadow,b,stored))
                    finite=worker.certificate(cell,z,after,torch.tensor(z).softmax(-1).numpy(),torch.tensor(after).softmax(-1).numpy(),
                        m,[[] for _ in m],obj.entry_errors,t,stored,d,loss,afterloss,None,None,end);seen.append('certificate')
                    original_hash=obj.signed_gate['values_hash'];obj.signed_gate['values_hash']='0'*64
                    try:obj.certificate_guard(cell,t,stored)
                    except ValueError:pass
                    else:raise AssertionError('stale signed gate accepted')
                    obj.signed_gate['values_hash']=original_hash
                    try:obj.certificate_guard(cell,t,stored+1e-10)
                    except ValueError:pass
                    else:raise AssertionError('different stored candidate accepted')
                    names.extend(('stale_signed_gate_rejected','different_stored_parameter_rejected'))
                audit=new_audit();assert worker.publish(l,snapshot(shadow),certified=False,parent_hash=before,planned_rng_after=l.rng.get_state(),audit=audit) is False
                for fn in (lambda:l.update(None),lambda:l.opt.step(),lambda:torch.save(None,out/'bad.pt'),lambda:worker.publish(None,None,certified=True)):
                    try:fn()
                    except AssertionError:pass
                    else:raise AssertionError('training guard bypass')
                worker.write('cells/'+cell+'.json',dict(cell=cell,status=finite['status'] if finite else 'SOLVER_NO_CERTIFIED_CANDIDATE',
                    counts=count,finite=finite,solver=dict(success=bool(result.success),status=result.status,message=result.message,iterations=1,function_evaluations=1,jacobian_evaluations=1,objective=result.fun),
                    original_live_hash_before=before,original_live_hash_after=snapshot(l).fingerprint(),synthetic_only=True))
                worker.phase(cell,'complete',count);captured.update(obj=obj)
        except RuntimeError:
            if mode!='exception':raise
        else:
            if mode=='exception':raise AssertionError('exception swallowed')
    assert hooks()==saved and snapshot(l).fingerprint()==before
    names.extend(mode+'_'+x for x in ('hooks_restored_initialized_baseline','full_live_snapshot_preserved','driver_options_and_pack_preserved'))
    journal=audit_cell(out,cell,mode!='exception')
    if mode=='exception':
        assert not seen;names.append(mode+'_error_propagated_no_certificate')
    else:
        c=read(out/'cells'/f'{cell}.json');obj=captured['obj'];assert obj.native.calls==obj.native_calls_before
        if mode=='signed_reject':
            assert c['representation_screen']['full_proxy_status']=='FULL_PROXY_PASS' and c['status']=='REJECT_SIGNED_RISK' and not seen and c['counts']['final_parameter_proposals']==0
        if mode=='old_reject':assert c['status']=='REJECT_FULL_PROXY' and not seen
        if mode=='nonconvergence':assert not seen and c['finite'] is None
        if mode=='pass':assert len(seen)==1 and c['finite']['states']==4
        names.extend(mode+'_'+x for x in ('dual_gate_before_actual_certificate','publication_update_save_blocked','whole_journal_verified_zero_compiled_calls'))
    return dict(mode=mode,driver=record,certificate_calls=len(seen),journal=journal,controlled_final_vectors=mode in ('pass','old_reject','signed_reject'))

def run(entry,dry=False):
    start=monotonic();end=start+read(PLAN)['preflight_seconds'];torch.set_num_threads(1);names=[];rng=torch.random.get_rng_state().clone()
    with patch('torch.load',side_effect=denied) as load,patch.object(torch.optim.Adam,'step',side_effect=denied),patch.object(worker.Learner,'update',side_effect=denied),patch('torch.save',side_effect=denied):
        cases=models(entry,end,names)
        contexts=[] if dry else [context_case(mode,entry,end,names) for mode in ('nonconvergence','old_reject','signed_reject','pass','exception')]
        assert load.call_count==0
    assert torch.equal(rng,torch.random.get_rng_state());names.append('global_Torch_RNG_unchanged')
    try:bridge.admission(RUN,cells()[0],entry,False)
    except PermissionError:pass
    else:raise AssertionError('unregistered research admitted')
    assert not RUN.exists();names.append('research_trial_not_created_or_admitted')
    result=dict(passed=True,checks=len(names),names=names,cases=cases,contexts=contexts,seconds=monotonic()-start,
        research_checkpoint_reads=0,research_solver_calls=0,compiled_numeric_calls=0,research_forwards=0,research_Jacobians=0,
        research_parameter_points=0,training_updates=0,checkpoint_saves=0,shared_original_native_backend=True)
    if not dry:
        check_limits(end);verify(entry['bindings'],entry['external']);deadline(end);write_at(OUT,'implementation_checks.json',result);manifest(OUT,entry,'primary_manifest.json')
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dry',action='store_true');a=p.parse_args()
    if a.dry:
        parent=read(ROOT/read(PLAN)['parent']);r=run(dict(parent,stage='SYNTHETIC_PREFLIGHT_ONLY'),True);print(dict(dry_models_passed=True,checks=r['checks']))
    else:
        entry=read(OUT/'entry.json')
        try:r=run(entry);print(dict(passed=True,checks=r['checks'],seconds=r['seconds']))
        except BaseException as e:write_at(OUT,'implementation_failure.json',dict(type=type(e).__name__,error=str(e)));raise
