"""Independent current gradient/Adam and original finite-state certificate review."""
from time import monotonic
from unittest.mock import patch
import numpy as np,torch
from .common import *
from ..mainline_safe_witness_trial_v1.base_review import arrays_for
from ..mainline_safe_witness_trial_v1 import candidate_review as independent
from ..mainline_boundary_attribution.run import calculate
from ..mainline_behavior_contract_review_20261008.common import load_metadata

def arrays(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}

def install_parameters(module,theta):
    at=0
    with torch.no_grad():
        for p in module.parameters():p.copy_(torch.tensor(theta[at:at+p.numel()]).reshape(p.shape));at+=p.numel()
    assert at==len(theta)

def reference_prediction(module,raw,m,v,steps,group,maxnorm):
    # Independent NumPy bias correction and moment equations, with the
    # original clipping epsilon. Primary code uses torch.lerp/addcmul.
    lengths=[p.numel() for p in module.parameters()];offset=0
    norms=[np.linalg.norm(raw[sum(lengths[:i]):sum(lengths[:i+1])]) for i in range(len(lengths))]
    gn=float(np.linalg.norm(norms));clipped=raw*min(1.,maxnorm/(gn+1e-6))
    beta1,beta2=group['betas'];mm=beta1*m+(1-beta1)*clipped;vv=beta2*v+(1-beta2)*clipped*clipped
    delta=np.empty_like(raw)
    for i,n in enumerate(lengths):
        sl=slice(offset,offset+n);step=int(steps[i])+1
        delta[sl]=-group['lr']*mm[sl]/((1-beta1**step)*(np.sqrt(vv[sl])/np.sqrt(1-beta2**step)+group['eps']))
        offset+=n
    return clipped,mm,vv,delta

def check_prediction(module,raw,origin,group,maxnorm,prefix=''):
    clipped,mm,vv,delta=reference_prediction(module,raw,origin[prefix+'m_before'],origin[prefix+'v_before'],origin[prefix+'step_before'],group,maxnorm)
    assert np.allclose(mm,origin[prefix+'m_predicted'],atol=1e-12,rtol=1e-10)
    assert np.allclose(vv,origin[prefix+'v_predicted'],atol=1e-12,rtol=1e-10)
    assert np.array_equal(origin[prefix+'step_predicted'],origin[prefix+'step_before']+1)
    return clipped,delta

def main():
    e=entry();begin=monotonic();end=begin+settings()['review_seconds'];torch.set_num_threads(1);meta,pairs=load_metadata();answers=[]
    for cell in read(OUT/'execution.json')['completed']:
        result=read(OUT/'cells'/f'{cell}.json');l,b,source,_=arrays_for(cell);boot=arrays(OUT/'bootstrap'/f'{cell}.npz')
        assert np.allclose(boot['m_predicted'],source['moment_m_predicted'],atol=1e-10,rtol=1e-8)
        assert np.allclose(boot['v_predicted'],source['moment_v_predicted'],atol=1e-10,rtol=1e-8)
        before_parent=arrays(WIDE/'proposals'/f'{cell}.npz');previous=None
        roles=['replay',*result['path_attempted']]
        for role in roles:
            deadline(end);leaf=OUT/'origins'/cell/role;record=read(leaf/'record.json');o=arrays(leaf/'origin.npz');prop=arrays(leaf/'proposals'/f'{cell}.npz')
            if role!='replay':record.update(read(leaf/'adoption.json'))
            if role=='replay':
                assert np.array_equal(o['theta_before'],before_parent['stored_parameters'])
                assert np.array_equal(o['m_before'],boot['m_predicted']) and np.array_equal(o['v_before'],boot['v_predicted'])
                assert np.array_equal(o['step_before'],boot['step_predicted']) and record['source_kind']=='hypothetical_archive'
            elif previous is None:
                assert np.array_equal(o['theta_before'],source['theta_before'])
                assert np.array_equal(o['m_before'],boot['m_before']) and np.array_equal(o['v_before'],boot['v_before'])
                assert np.array_equal(o['step_before'],boot['step_before']) and record['parent_step_hash'] is None
            else:
                po,pp,pr=previous
                assert pr['adopted'] and np.array_equal(o['theta_before'],pp['stored_parameters'])
                assert np.array_equal(o['m_before'],po['m_predicted']) and np.array_equal(o['v_before'],po['v_predicted'])
                assert np.array_equal(o['step_before'],po['step_predicted'])
                assert record['parent_step_hash']==pr['step_fingerprint'] and record['before_snapshot_hash']==pr['after_snapshot_hash']
            install_parameters(l.policy,o['theta_before'])
            t=torch.tensor(o['theta_before'],requires_grad=True);loss=calculate(l,b,l.variant,l.config,t)['total']
            g=torch.autograd.grad(loss,t)[0].detach().numpy()
            assert np.allclose(g,o['gradient'],atol=1e-12,rtol=1e-9)
            clipped,delta=check_prediction(l.policy,g,o,record['policy_group'],l.config['max_grad_norm'])
            assert np.allclose(clipped,o['clipped_gradient'],atol=1e-12,rtol=1e-9)
            assert np.allclose(delta,o['Adam_delta'],atol=1e-10,rtol=1e-8)
            if cell.startswith('B4_'):
                install_parameters(l.value,o['value_before'])
                tv=torch.tensor(o['value_before'],requires_grad=True);named={};at=0
                for key,p in l.value.named_parameters():named[key]=tv[at:at+p.numel()].reshape(p.shape);at+=p.numel()
                pred=torch.func.functional_call(l.value,named,(b['x'][b['idx']],b['p'][b['idx']]))
                vl=l.config['value_coef']*(pred-b['targetv'][b['idx']]).square().mean();vg=torch.autograd.grad(vl,tv)[0].detach().numpy()
                _,vd=check_prediction(l.value,vg,o,record['value_group'],l.config['max_grad_norm'],prefix='value_')
                assert np.allclose(vd,o['value_Adam_delta'],atol=1e-10,rtol=1e-8)
                assert np.array_equal(prop['stored_value_parameters'],o['value_before']+o['value_Adam_delta'])
                if role=='replay':
                    assert np.array_equal(o['value_m_before'],boot['value_m_predicted']) and np.array_equal(o['value_v_before'],boot['value_v_predicted'])
                elif previous is not None:
                    assert np.array_equal(o['value_before'],previous[1]['stored_value_parameters'])
                    assert np.array_equal(o['value_m_before'],previous[0]['value_m_predicted']) and np.array_equal(o['value_v_before'],previous[0]['value_v_predicted'])
            with patch.object(independent,'OUT',leaf),patch.object(independent,'BOUND',leaf/'source'),\
                 patch.object(independent.Learner,'load',staticmethod(lambda path:l)):
                checked=independent.candidate_review(cell,meta,pairs,record,end)
            if role!='replay':previous=(o,prop,record)
            answers.append(dict(cell=cell,role=role,certificate=checked,current_gradient_all_columns_verified=True,
                current_Adam_independent_equations_verified=True,origin_handoff_verified=True))
        assert result['actual_live_hash_before']==result['actual_live_hash_after']
        if result['path_stop']:
            last=read(OUT/'origins'/cell/result['path_attempted'][-1]/'adoption.json');before_record=read(OUT/'origins'/cell/result['path_attempted'][-1]/'record.json')
            last['before_snapshot_hash']=before_record['before_snapshot_hash']
            assert not last['adopted'] and last['after_snapshot_hash']==last['before_snapshot_hash']
        assert result['counts']['research_live_commits']==result['counts']['optimizer_step_calls']==result['counts']['Learner_update_calls']==0
    verify(e['bindings'],e['external'])
    write_at(OUT,'review.json',dict(passed=True,checks=answers,new_solver_calls=0,new_parameter_positions=0,
        independent_gradient_checks=len(answers),new_independent_autograd_calls=sum(2 if a['cell'].startswith('B4_') else 1 for a in answers),
        original_acceptance_changed=False,seconds=monotonic()-begin))
    print(dict(review_passed=True,checked_steps=len(answers)),flush=True)

if __name__=='__main__':main()
