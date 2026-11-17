from fractions import Fraction as F
import gzip
import hashlib
import json
from time import monotonic
from unittest.mock import patch
import numpy as np
import torch
from rl_training.stage8c4n_learning import Learner
from ..mainline_behavior_contract_review_20261008.common import load_metadata
from ..mainline_behavior_repair_trial_v1 import constructor as dense_module
from ..mainline_behavior_repair_stream_v1 import constructor as stream_module
from ..mainline_behavior_repair_trial_v1 import transaction
from ..mainline_behavior_repair_trial_v1.math_core import flat,forward,policy_loss,predict_adam
from .common import *


def counters():
    return dict(policy_forward_batches=0,policy_forward_states=0,autograd_calls=0,
                parameter_evaluations=0,jacobian_evaluations=0,analytic_jacobian_legal_actions=0)


def main():
    start=monotonic();cfg=read(CONFIG);end=start+cfg['worker_seconds'];torch.set_num_threads(cfg['torch_threads'])
    entry=read(OUT/'entry.json');verify(entry['bindings'],entry['external']);phase('preparation')
    global_before=transaction.digest(dict(torch=torch.random.get_rng_state(),numpy=np.random.get_state()))
    learner=Learner.load(ROOT/cfg['checkpoint']);before=transaction.snapshot(learner).fingerprint()
    def blocked(*a,**k):raise AssertionError('Solver/update/publication forbidden in this read-only audit')
    learner.update=learner.opt.step=learner.vopt.step=blocked
    with np.load(ROOT/cfg['bundle'],allow_pickle=False) as z:arrays={k:z[k] for k in z.files}
    keys=('dx','dp','dm','dt','dw','x','p','mask','t','w','idx','ids','adv','targetv','action','oldlogp')
    b={k:torch.from_numpy(arrays[k].copy()) for k in keys}
    b['lam']=learner.config['guide_schedule']['start']
    meta,pairs=load_metadata();assert len(meta)==7680 and sum(map(len,pairs))==2996
    config_counts={}
    for i,m in enumerate(meta):
        if i%64==0:deadline(end)
        k=len(m['features']);assert len(m['mask'])==len(m['actions'])==k
        assert np.array_equal(arrays['dx'][i,:k],m['features']) and not arrays['dx'][i,k:].any()
        assert arrays['dp'][i,:k].all() and not arrays['dp'][i,k:].any()
        assert np.array_equal(arrays['dm'][i,:k],m['mask']) and not arrays['dm'][i,k:].any()
        assert int(arrays['dt'][i])==m['target'] and float(arrays['dw'][i])==m['weight']
        demo={key:m[key] for key in ('features','mask','target','weight')}
        canonical=json.dumps(demo,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
        assert hashlib.sha256(canonical).hexdigest()==m['input_hash']
        config_counts[m['config']]=config_counts.get(m['config'],0)+1
    assert sorted(config_counts.values())==[2560]*3
    theta=flat(learner.policy);assert np.array_equal(theta.numpy(),arrays['theta_before'])
    plan,tail=transaction.sampling_plan(learner,len(b['x']),len(b['dx']))
    assert len(plan)==40 and torch.equal(plan[0]['idx'],b['idx']) and torch.equal(plan[0]['ids'],b['ids'])
    old_setup=read(ROOT/cfg['old_setup']);assert plan[0]['hash']==old_setup['first_plan_hash']
    preparation_counts=counters()
    t=theta.detach().requires_grad_(True);loss=policy_loss(learner,b,t,preparation_counts)
    grad=torch.autograd.grad(loss,t)[0].detach();preparation_counts['autograd_calls']+=1
    assert np.allclose(grad.numpy(),arrays['g_total'],atol=1e-10,rtol=1e-8)
    old_loss=float(loss.detach());assert abs(old_loss-read(ROOT/cfg['source_result'])['finite_objective_before']['total'])<=1e-10
    delta,states,_,_=predict_adam(learner.policy,learner.opt,grad,learner.config['max_grad_norm'])
    assert np.allclose(delta.numpy(),arrays['delta_predicted'],atol=1e-10,rtol=1e-8)
    assert np.allclose(torch.cat([s['exp_avg'].flatten() for s in states]).numpy(),arrays['moment_m_predicted'],atol=1e-10,rtol=1e-8)
    assert np.allclose(torch.cat([s['exp_avg_sq'].flatten() for s in states]).numpy(),arrays['moment_v_predicted'],atol=1e-10,rtol=1e-8)
    save('arrays/original_Adam_input.npy',delta.numpy())
    with torch.no_grad():old=forward(learner.policy,theta,b['dx'],b['dp'],b['dm'],preparation_counts).numpy()
    assert np.array_equal(old,arrays['logits_before'])
    setup_seconds=monotonic()-start;original_config=read(ROOT/cfg['original_trial_config'])
    results={};outputs={};traces={};descriptions={};objects=[]
    fn=dense_module.legal_action_jacobian
    with patch.object(dense_module,'minimize',side_effect=blocked) as solver,patch.object(transaction,'publish',side_effect=blocked) as publisher:
        for name in cfg['method_order']:
            deadline(end);counts=counters();cls=dense_module.Constructor if name=='dense' else stream_module.StreamedConstructor
            obj=cls(learner,b,meta,theta,delta,old,old_loss,original_config,counts,end);objects.append(obj)
            descriptions[name]=obj.describe();u=obj.start.copy()
            assert len(u)==2305 and obj.m==4825
            point_hash=array_hash(u);records=[]
            def observed_derivative(tt,inputs):
                begin=monotonic();jj=fn(tt,inputs)
                records.append(dict(rows=len(inputs),input_hash=array_hash(inputs.numpy()),
                                    output_hash=array_hash(jj.numpy()),seconds=monotonic()-begin))
                return jj
            phase(name+'_values');begin=monotonic();values=obj.values(u);value_seconds=monotonic()-begin
            phase(name+'_jacobian');begin=monotonic()
            with patch.object(dense_module if name=='dense' else stream_module,'legal_action_jacobian',side_effect=observed_derivative):
                jac=obj.jacobian(u)
            jacobian_seconds=monotonic()-begin
            assert counts['parameter_evaluations']==counts['jacobian_evaluations']==1
            assert counts['analytic_jacobian_legal_actions']==4867
            saved=dict(counts);assert obj.jacobian(u) is jac and saved==counts
            assert transaction.snapshot(learner).fingerprint()==before
            outputs[name]=(values['constraints'],jac)
            save('arrays/'+name+'_values.npy',values['constraints']);save('arrays/'+name+'_jacobian.npy',jac)
            traces[name]=records
            results[name]=dict(value_seconds=value_seconds,jacobian_seconds=jacobian_seconds,counts=counts,
                               point_hash=point_hash,value_hash=array_hash(values['constraints']),jacobian_hash=array_hash(jac),
                               legal_derivative_blocks=len(records),stream_observation=getattr(obj,'stream_observation',None))
        assert solver.call_count==publisher.call_count==0
    assert descriptions['dense']==descriptions['stream']
    assert results['dense']['point_hash']==results['stream']['point_hash']
    assert results['dense']['counts']==results['stream']['counts']
    assert [(r['rows'],r['input_hash'],r['output_hash']) for r in traces['dense']]==[(r['rows'],r['input_hash'],r['output_hash']) for r in traces['stream']]
    assert np.array_equal(outputs['dense'][0],outputs['stream'][0]) and np.array_equal(outputs['dense'][1],outputs['stream'][1])
    assert outputs['dense'][0].tobytes()==outputs['stream'][0].tobytes()
    assert outputs['dense'][1].tobytes()==outputs['stream'][1].tobytes()
    layout=[];dense=objects[0]
    for k,q,j in dense.witness:
        i=int(dense.active[k]);m=meta[i];layout.append(dict(kind='witness',global_index=i,config=m['config'],record_index=m['record_index'],
            input_hash=m['input_hash'],safe_action=m['actions'][q],other_action=m['actions'][j]))
    for label,indices in (('expected',dense.expected),('high',dense.high)):
        for k in indices:
            i=int(dense.active[k]);m=meta[i];layout.append(dict(kind=label,global_index=i,config=m['config'],record_index=m['record_index'],input_hash=m['input_hash']))
    layout.extend(dict(kind=k) for k in ('original_policy_loss','radius_upper','radius_lower'))
    assert len(layout)==4825
    with (OUT/'constraint_layout.jsonl.gz').open('xb') as raw,gzip.GzipFile(fileobj=raw,mode='wb',mtime=0) as f:
        for i,row in enumerate(layout):f.write((json.dumps(dict(row_index=i,**row),ensure_ascii=False,separators=(',',':'))+'\n').encode())
    write('derivative_block_traces.json',traces)
    assert transaction.snapshot(learner).fingerprint()==before
    global_after=transaction.digest(dict(torch=torch.random.get_rng_state(),numpy=np.random.get_state()))
    assert global_before==global_after
    phase('verification');verify(entry['bindings'],entry['external']);deadline(end)
    write('execution.json',dict(passed=True,cell=cfg['cell'],states_verified=7680,configs=config_counts,protected_pairs=2996,
        setup=descriptions['dense'],complete_values_and_Jacobians_bitwise_equal=True,max_absolute_error=0.,
        fixed_parameter_points=1,source_batch_and_Adam_verified=True,input_hashes_verified=True,
        original_Adam_input_hash=array_hash(delta.numpy()),
        original_Adam_input_max_archive_difference=float(np.max(np.abs(delta.numpy()-arrays['delta_predicted']))),
        original_first_plan_hash=plan[0]['hash'],before_Learner_fingerprint=before,after_Learner_fingerprint=transaction.snapshot(learner).fingerprint(),
        global_RNG_unchanged=True,preparation_counts=preparation_counts,methods=results,setup_seconds=setup_seconds,
        original_files_unchanged=True,solver_calls=0,optimizer_step_calls=0,Learner_update_calls=0,policy_publications=0,
        checkpoint_saves=0,environment_replays=0,new_teacher_queries=0,held_out_semantic_reads=0,
        scientific_solver_trial_started=False,seconds=monotonic()-start))
    phase('complete');print(dict(passed=True,full_shape=list(outputs['dense'][1].shape),methods=results,seconds=monotonic()-start),flush=True)


if __name__=='__main__':
    try:main()
    except BaseException as ex:
        write('execution_failure.json',dict(passed=False,type=type(ex).__name__,error=str(ex),scientific_solver_trial_started=False))
        raise
