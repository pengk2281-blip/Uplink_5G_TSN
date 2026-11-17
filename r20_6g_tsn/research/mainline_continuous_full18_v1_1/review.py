"""Independent current gradient/Adam and original finite-state certificate review."""
from time import monotonic
from fractions import Fraction as F
from ..mainline_safe_witness_trial_v1.oracle import joint_proxy,joint_layout
from ..mainline_signed_risk_trial_v1.oracle import signed_vector
from ..mainline_behavior_repair_trial_v1.math_core import named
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

def review_structure(cell,leaf,l,b,meta,o,prop,record,end,extra_autograd):
    plan=read(leaf/'solver/plan.json');data=arrays(leaf/'solver/final.npz');basis=arrays(leaf/'solver/basis.npz')
    assert plan['continuous_progress']['origin_token']==record['origin_token']
    assert plan['continuous_progress']['before_snapshot_hash']==record['before_snapshot_hash']
    goal=read(OUT/'targets'/f'{cell}.json');target=plan['joint_correction']['target']
    assert target==goal['target'] and plan['joint_correction']['original_terminal_positive_margin']==goal['original_terminal_positive_margin']
    old=prop['logits_before'];i=target['global_index'];q=target['q']
    gap=min(F(float(old[i,q]))-F(float(old[i,j])) for j in target['bad'])
    assert str(gap)==plan['joint_correction']['intermediate_common_gap_threshold']
    threshold=F(plan['joint_correction']['positive_margin'])
    assert threshold>=gap and float(threshold) in (float(gap),np.nextafter(float(gap),np.inf))
    full=joint_proxy(cell,l,b,meta,o['theta_before'],o['Adam_delta'],old,record['finite']['policy_objective_before'],data['u'],plan=plan)
    assert np.array_equal(full,data['full'])
    lay=joint_layout(cell,meta,old,plan=plan)
    signed,_=signed_vector(full,lay,meta,old,prop['logits_after'],guard=lambda:deadline(end))
    assert np.array_equal(signed,data['signed'])
    radius=float(torch.tensor(o['Adam_delta']).norm())
    assert np.array_equal(o['theta_before']+radius*data['u'],prop['stored_parameters'])
    seed_theta=torch.tensor(o['theta_before']+radius*basis['seed'],requires_grad=True)
    zz=torch.func.functional_call(l.policy,named(l.policy,seed_theta),(b['dx'][i:i+1],b['dp'][i:i+1],b['dm'][i:i+1]))[0]
    rows=[]
    for j in target['bad']:
        g=torch.autograd.grad(zz[q]-zz[j],seed_theta,retain_graph=True)[0].detach().numpy();extra_autograd[0]+=1
        rows.append(radius*g)
    assert np.allclose(np.array(rows),basis['target_J'],atol=1e-10,rtol=1e-8)
    assert F(record['target_gap_after'])-F(record['target_gap_before'])==F(record['target_gain'])
    after=prop['logits_after']
    actual_after=min(F(float(after[i,q]))-F(float(after[i,j])) for j in target['bad'])
    assert F(record['target_gap_before'])==gap and F(record['target_gap_after'])==actual_after
    if record['adopted']:
        assert np.all(full>=0) and np.all(signed>=0) and F(record['target_gain'])>0
        assert record['status'] in ('SAFE_PROGRESS','SAFE_CORRECTION')
    return dict(full_original_non_target_and_intermediate_rows_verified=True,signed_rows_verified=True,
        initial_target_J_all_columns_verified=True,fixed_target_verified=True)

def main():
    e=entry();begin=monotonic();end=begin+settings()['review_seconds'];torch.set_num_threads(1);meta,pairs=load_metadata();answers=[];cumulative_answers=[];extra_autograd=[0]
    from ..mainline_safe_witness_trial_v1 import selection_review
    with patch.object(selection_review,'RUN',OUT),patch.object(selection_review,'settings',settings):
        selection_review.main(meta,end)
    forward_counts=dict(policy_forward_batches=0,policy_forward_states=0,value_forward_batches=0,value_forward_states=0)
    for cell in read(OUT/'execution.json')['completed']:
        result=read(OUT/'cells'/f'{cell}.json')
        if cell in RECOVERED:
            source=CERT/'cells'/cell;leaf=OUT/'origins'/cell/'path01'
            assert read(leaf/'recovery.json')['serialized_Step_not_adopted']
            row=next(r for r in read(CERT/'analysis.json')['rows'] if r['cell']==cell)
            for name in ['origin.npz',f'proposals/{cell}.npz',f'source/bundles/{cell}.npz']:
                a=arrays(leaf/name);original=arrays(source/name)
                assert a.keys()==original.keys() and all(np.array_equal(a[k],original[k]) for k in a)
            assert read(leaf/'record.json')==read(source/'record.json')
            assert sha(leaf/'states'/f'{cell}.jsonl.gz')==sha(source/'states'/f'{cell}.jsonl.gz')
            assert row['genuine_current_issued_shadow_adoption'] and row['repacked_proof_rejected'] and row['terminal_pass']
            assert result['cumulative']==row['finite'] and result['cumulative_reuses_identical_step_certificate']
            answers.append(dict(cell=cell,role='path01',certificate=row['independent_review'],
                independent_review_reused_identical_inputs=True,current_gradient_all_columns_verified=True,
                current_Adam_independent_equations_verified=True,origin_handoff_verified=True))
            cumulative_answers.append(dict(cell=cell,certificate=row['independent_review'],reused_identical_single_step_comparison=True))
            continue
        l,b,source,_=arrays_for(cell);boot=arrays(OUT/'bootstrap'/f'{cell}.npz')
        assert np.allclose(boot['m_predicted'],source['moment_m_predicted'],atol=1e-10,rtol=1e-8)
        assert np.allclose(boot['v_predicted'],source['moment_v_predicted'],atol=1e-10,rtol=1e-8)
        previous=None
        forward_counts['policy_forward_batches']+=2
        forward_counts['policy_forward_states']+=len(b['ids'])+len(b['second'] if cell.startswith('B5_') else b['idx'])
        def record_forward(kind):
            def count(module,args):
                forward_counts[kind+'_forward_batches']+=1;forward_counts[kind+'_forward_states']+=len(args[0])
            return count
        handles=[l.policy.register_forward_pre_hook(record_forward('policy')),l.value.register_forward_pre_hook(record_forward('value'))]
        initial_plan=read(OUT/'representation'/f'{cell}.json')['joint_correction']
        goal=read(OUT/'targets'/f'{cell}.json')
        assert goal['target']==initial_plan['target'] and goal['original_terminal_positive_margin']==initial_plan['positive_margin']
        assert goal['search_calls']==1 and goal['entry_errors']==initial_plan['selection']['candidate_errors']>0
        assert result['counts']['target_selection_derivative_passes']==1
        roles=result['path_attempted']
        for role in roles:
            deadline(end);leaf=OUT/'origins'/cell/role;record=read(leaf/'record.json');o=arrays(leaf/'origin.npz');prop=arrays(leaf/'proposals'/f'{cell}.npz')
            record.update(read(leaf/'adoption.json'))
            record.update(read(leaf/'progress_evidence.json'))
            assert record['genuine_current_issued_object_used']
            assert read(leaf/'issuance_check.json')['repacked_proof_rejected']
            assert record['generation']==roles.index(role)
            if previous is None:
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
                if previous is None:
                    assert np.array_equal(o['value_before'],boot['value'])
                    assert np.array_equal(o['value_m_before'],boot['value_m_before']) and np.array_equal(o['value_v_before'],boot['value_v_before'])
                    assert np.array_equal(o['value_step_before'],boot['value_step_before'])
                else:
                    assert np.array_equal(o['value_before'],previous[1]['stored_value_parameters'])
                    assert np.array_equal(o['value_m_before'],previous[0]['value_m_predicted']) and np.array_equal(o['value_v_before'],previous[0]['value_v_predicted'])
                    assert np.array_equal(o['value_step_before'],previous[0]['value_step_predicted'])
            with patch.object(independent,'OUT',leaf),patch.object(independent,'BOUND',leaf/'source'),\
                 patch.object(independent.Learner,'load',staticmethod(lambda path:l)):
                checked=independent.candidate_review(cell,meta,pairs,record,end)
            structural=review_structure(cell,leaf,l,b,meta,o,prop,record,end,extra_autograd)
            previous=(o,prop,record)
            answers.append(dict(cell=cell,role=role,certificate=checked,current_gradient_all_columns_verified=True,
                current_Adam_independent_equations_verified=True,origin_handoff_verified=True,structural_review=structural))
        assert result['actual_live_hash_before']==result['actual_live_hash_after']
        if result['path_stop'] and result['path_attempted'] and not read(OUT/'origins'/cell/result['path_attempted'][-1]/'adoption.json')['adopted']:
            last=read(OUT/'origins'/cell/result['path_attempted'][-1]/'adoption.json');before_record=read(OUT/'origins'/cell/result['path_attempted'][-1]/'record.json')
            last['before_snapshot_hash']=before_record['before_snapshot_hash']
            assert not last['adopted'] and last['after_snapshot_hash']==last['before_snapshot_hash']
        if result['cumulative'] is not None:
            install_parameters(l.policy,boot['theta'])
            if cell.startswith('B4_'):install_parameters(l.value,boot['value'])
            leaf=OUT/'cumulative'/cell;rec=read(leaf/'record.json')
            with patch.object(independent,'OUT',leaf),patch.object(independent,'BOUND',leaf/'source'),patch.object(independent.Learner,'load',staticmethod(lambda path:l)):
                total=independent.candidate_review(cell,meta,pairs,rec,end)
            cumulative_answers.append(dict(cell=cell,certificate=total))
            cf=rec['finite'];unsafe=['greedy_regression','mask_errors','H_errors','last_errors','retry_errors','expected_increase','high_increase','binary_expected_increase','binary_high_increase','unresolved']
            progress=F(cf['entry_binary_expected_after'])<F(cf['entry_binary_expected_before']) and F(cf['entry_ideal_expected']['160'][1][1])<F(cf['entry_ideal_expected']['160'][0][0])
            nonnorm=cf['objectives_safe'] and not any(cf['counts'][k] for k in unsafe) and progress and cf['counts']['corrected']>0 and F(cf['entry_greedy_regret_after'])<F(cf['entry_greedy_regret_before'])
            assert bool(nonnorm)==result['cumulative_non_norm_correction_pass']
            target=read(OUT/'targets'/f'{cell}.json')
            final=arrays(leaf/'proposals'/f'{cell}.npz')['logits_after'];t=target['target'];i=t['global_index'];q=t['q']
            fixed_ok=all(F(float(final[i,q]))-F(float(final[i,j]))>=F(target['original_terminal_positive_margin']) for j in t['bad'])
            assert bool(fixed_ok)==result['final_fixed_target_pass']
        assert result['counts']['continuous_iterations']<=200
        assert result['counts']['continuous_iterations']==sum(read(OUT/'origins'/cell/r/'solver/solver.json')['iterations'] for r in roles) or any((OUT/'origins'/cell/f'path{n:02d}/budget_stop.json').exists() for n in range(1,MAX_STEPS+1))
        assert result['counts']['restoration_objective_calls']+result['counts']['continuous_target_objective_calls']<=1000
        assert result['counts']['parameter_evaluations']<=1000 and result['counts']['jacobian_evaluations']<=1000
        assert result['counts']['research_live_commits']==result['counts']['optimizer_step_calls']==result['counts']['Learner_update_calls']==0
        assert result['finite_step_shadow_correction_verified']==bool(result['final_fixed_target_pass'] and result['cumulative_non_norm_correction_pass'] and result['path_adopted'])
        for handle in handles:handle.remove()
    verify(e['bindings'],e['external'])
    write_at(OUT,'review.json',dict(passed=True,checks=answers,new_solver_calls=0,new_parameter_positions=0,
        independent_gradient_checks=len(answers),new_independent_autograd_calls=sum(2 if a['cell'].startswith('B4_') else 1 for a in answers if a['cell'] not in RECOVERED)+extra_autograd[0],
        cumulative_checks=cumulative_answers,actual_forward_counts=forward_counts,
        reused_independent_states=3*7680,recovered_common_prefixes=RECOVERED,original_acceptance_changed=False,selection_review=read(OUT/'joint_review.json'),seconds=monotonic()-begin))
    print(dict(review_passed=True,checked_steps=len(answers)),flush=True)

if __name__=='__main__':main()
