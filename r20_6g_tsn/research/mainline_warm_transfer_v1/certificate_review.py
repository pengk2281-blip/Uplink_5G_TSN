from time import monotonic
from unittest.mock import patch
from fractions import Fraction as F
import numpy as np,torch
from .common import *
from ..mainline_continuous_full18_v1_1 import review as previous
from ..mainline_safe_witness_trial_v1 import selection_review
from ..mainline_safe_witness_trial_v1 import candidate_review as independent
from ..mainline_safe_witness_trial_v1.base_review import arrays_for
from ..mainline_behavior_contract_review_20261008.common import load_metadata
from ..mainline_boundary_attribution.run import calculate
from ..mainline_behavior_repair_trial_v1.math_core import named
from ..mainline_explicit_correction_target_audit_v1.spec import state
from ..mainline_batch_window_v1.window import batch_hash

def main():
    e=entry();begin=monotonic();end=begin+settings()['review_seconds'];torch.set_num_threads(1)
    meta,pairs=load_metadata();answers=[];cum=[];batches=[];extra=[0];selections=[];ordinary_autograd=0
    forwards=dict(policy_forward_batches=0,policy_forward_states=0,value_forward_batches=0,value_forward_states=0)
    for cell in read(OUT/'execution.json')['completed']:
        result=read(OUT/'cells'/f'{cell}.json');l,original,_,_=arrays_for(cell);previous_adoption=None;generation=0
        forwards['policy_forward_batches']+=2;forwards['policy_forward_states']+=len(original['ids'])+len(original['second'] if cell.startswith('B5') else original['idx'])
        def hook(kind):
            def count(module,args):forwards[kind+'_forward_batches']+=1;forwards[kind+'_forward_states']+=len(args[0])
            return count
        handles=[l.policy.register_forward_pre_hook(hook('policy')),l.value.register_forward_pre_hook(hook('value'))]
        previous_epoch_token=None;last_boot=None
        for epoch_result in result['batches']:
            epoch=epoch_result['epoch'];leaf=OUT/'windows'/cell/f'batch{epoch:02d}';provenance=read(leaf/'batch.json')
            source=previous.arrays(leaf/f'selection_source/bundles/{cell}.npz');boot=previous.arrays(leaf/f'bootstrap/{cell}.npz');last_boot=boot
            b={k:torch.tensor(source[k]) if isinstance(original[k],torch.Tensor) else float(source[k]) for k in original}
            assert batch_hash(b)==provenance['hash']
            assert provenance['epoch']==epoch and provenance['generation']==generation
            assert provenance['token']!=previous_epoch_token;previous_epoch_token=provenance['token']
            assert epoch_result['start_generation']==generation
            for k,old in original.items():
                actual=b[k]
                if epoch>0 and k in ('idx','ids','second'):assert torch.equal(actual,old[(1 if epoch==1 else 0)::2])
                elif epoch>0 and k=='oldlogp' and cell.startswith('B4'):
                    i=b['idx'];other=torch.ones(len(old),dtype=torch.bool);other[i]=False
                    assert torch.equal(actual[other],old[other])
                elif isinstance(old,torch.Tensor):assert torch.equal(actual,old),k
                else:assert float(actual)==old
            if previous_adoption is None:
                assert np.array_equal(boot['theta'],source['theta_before'])
                from ..mainline_behavior_repair_trial_v1.math_core import flat
                assert np.array_equal(boot['theta'],flat(l.policy).numpy())
            else:
                po,pp,pr=previous_adoption
                assert np.array_equal(boot['theta'],pp['stored_parameters'])
                for key in ('m','v','step'):assert np.array_equal(boot[key+'_before'],po[key+'_predicted'])
                if cell.startswith('B4'):
                    assert np.array_equal(boot['value'],pp['stored_value_parameters'])
                    for key in ('m','v','step'):assert np.array_equal(boot['value_'+key+'_before'],po['value_'+key+'_predicted'])
                assert provenance['parent_step_hash']==pr['step_fingerprint']
            previous.install_parameters(l.policy,boot['theta'])
            if epoch>0 and cell.startswith('B4'):
                anchor=previous.arrays(leaf/'oldlogp_anchor.npz');assert np.array_equal(anchor['theta'],boot['theta'])
                i=b['idx']
                with torch.no_grad():z=l.policy(b['x'][i],b['p'][i],b['mask'][i]).numpy()
                # Independent NumPy log-normalizer rather than primary Categorical.
                maximum=z.max(axis=1);logs=maximum+np.log(np.exp(z-maximum[:,None]).sum(axis=1))
                reference=z[np.arange(len(i)),b['action'][i].numpy()]-logs
                assert np.allclose(reference,b['oldlogp'][i].numpy(),atol=2e-13,rtol=1e-12)
            t=torch.tensor(boot['theta'],requires_grad=True);loss=calculate(l,b,l.variant,l.config,t)['total']
            grad=torch.autograd.grad(loss,t)[0].detach().numpy();ordinary_autograd+=1
            assert np.allclose(grad,source['gradient'],atol=1e-12,rtol=1e-9)
            if epoch_result['status']=='NO_ERROR_HOLD':
                held=read(leaf/'hold.json');assert held['before']==held['after'] and held['parameter_adoptions']==held['optimizer_advances']==0
                assert epoch_result['end_generation']==generation and not epoch_result['path_attempted']
                with torch.no_grad():z=l.policy(b['dx'],b['dp'],b['dm']).numpy()
                assert np.array_equal(z,source['logits_before']) and not any(state(z[i],m)['regret']!='0' for i,m in enumerate(meta))
                batches.append(dict(cell=cell,epoch=epoch,no_error_identity_verified=True,states=len(meta)));continue
            with patch.object(selection_review,'RUN',leaf),patch.object(selection_review.original,'BOUND',leaf/'selection_source'),patch.object(selection_review,'settings',settings):
                selection_review.main(meta,end)
            selections.append(read(leaf/'joint_review.json'))
            for role in epoch_result['path_attempted']:
                step_leaf=leaf/'origins'/cell/role;rec=read(step_leaf/'record.json');o=previous.arrays(step_leaf/'origin.npz');prop=previous.arrays(step_leaf/f'proposals/{cell}.npz')
                rec.update(read(step_leaf/'adoption.json'));rec.update(read(step_leaf/'progress_evidence.json'))
                binding=read(step_leaf/'batch_binding.json');assert binding==dict(epoch=epoch,token=provenance['token'],batch_hash=provenance['hash'])
                assert rec['generation']==generation and read(step_leaf/'issuance_check.json')['repacked_proof_rejected']
                if previous_adoption is None:
                    assert rec['parent_step_hash'] is None
                    for key in ('theta_before','m_before','v_before','step_before'):
                        assert np.array_equal(o[key],boot['theta' if key=='theta_before' else key])
                else:
                    po,pp,pr=previous_adoption;assert pr['adopted']
                    assert np.array_equal(o['theta_before'],pp['stored_parameters'])
                    for key in ('m','v','step'):assert np.array_equal(o[key+'_before'],po[key+'_predicted'])
                    assert rec['parent_step_hash']==pr['step_fingerprint'] and rec['before_snapshot_hash']==pr['after_snapshot_hash']
                    if cell.startswith('B4'):
                        assert np.array_equal(o['value_before'],pp['stored_value_parameters'])
                        for key in ('m','v','step'):assert np.array_equal(o['value_'+key+'_before'],po['value_'+key+'_predicted'])
                previous.install_parameters(l.policy,o['theta_before'])
                t=torch.tensor(o['theta_before'],requires_grad=True);loss=calculate(l,b,l.variant,l.config,t)['total']
                g=torch.autograd.grad(loss,t)[0].detach().numpy();ordinary_autograd+=1
                assert np.allclose(g,o['gradient'],atol=1e-12,rtol=1e-9)
                clipped,delta=previous.check_prediction(l.policy,g,o,rec['policy_group'],l.config['max_grad_norm'])
                assert np.allclose(clipped,o['clipped_gradient'],atol=1e-12,rtol=1e-9)
                assert np.allclose(delta,o['Adam_delta'],atol=1e-10,rtol=1e-8)
                if cell.startswith('B4'):
                    previous.install_parameters(l.value,o['value_before']);tv=torch.tensor(o['value_before'],requires_grad=True)
                    pred=torch.func.functional_call(l.value,named(l.value,tv),(b['x'][b['idx']],b['p'][b['idx']]))
                    vl=l.config['value_coef']*(pred-b['targetv'][b['idx']]).square().mean()
                    vg=torch.autograd.grad(vl,tv)[0].detach().numpy();ordinary_autograd+=1
                    _,vd=previous.check_prediction(l.value,vg,o,rec['value_group'],l.config['max_grad_norm'],prefix='value_')
                    assert np.allclose(vd,o['value_Adam_delta'],atol=1e-10,rtol=1e-8)
                    assert np.array_equal(prop['stored_value_parameters'],o['value_before']+o['value_Adam_delta'])
                with patch.object(independent,'OUT',step_leaf),patch.object(independent,'BOUND',step_leaf/'source'),patch.object(independent.Learner,'load',staticmethod(lambda path:l)):
                    checked=independent.candidate_review(cell,meta,pairs,rec,end)
                with patch.object(previous,'OUT',leaf):structural=previous.review_structure(cell,step_leaf,l,b,meta,o,prop,rec,end,extra)
                answers.append(dict(cell=cell,epoch=epoch,role=role,certificate=checked,structure=structural,
                                    current_gradient_and_Adam_verified=True,batch_and_parent_handoff_verified=True))
                if rec['adopted']:previous_adoption=(o,prop,rec);generation+=1
                else:assert rec['after_snapshot_hash']==rec['before_snapshot_hash']
            assert epoch_result['end_generation']==generation
            if epoch_result['cumulative'] is not None:
                previous.install_parameters(l.policy,boot['theta'])
                if cell.startswith('B4'):previous.install_parameters(l.value,boot['value'])
                cumulative=leaf/'cumulative'/cell;rec=read(cumulative/'record.json')
                with patch.object(independent,'OUT',cumulative),patch.object(independent,'BOUND',cumulative/'source'),patch.object(independent.Learner,'load',staticmethod(lambda path:l)):
                    checked=independent.candidate_review(cell,meta,pairs,rec,end)
                cum.append(dict(cell=cell,epoch=epoch,certificate=checked))
                cf=rec['finite'];bad=['greedy_regression','mask_errors','H_errors','last_errors','retry_errors','expected_increase','high_increase','binary_expected_increase','binary_high_increase','unresolved']
                progress=F(cf['entry_binary_expected_after'])<F(cf['entry_binary_expected_before']) and F(cf['entry_ideal_expected']['160'][1][1])<F(cf['entry_ideal_expected']['160'][0][0])
                safe=bool(cf['objectives_safe'] and not any(cf['counts'][k] for k in bad) and progress and cf['counts']['corrected']>0 and F(cf['entry_greedy_regret_after'])<F(cf['entry_greedy_regret_before']))
                assert safe==epoch_result['cumulative_non_norm_pass']
                goal=read(leaf/f'targets/{cell}.json');after=previous.arrays(cumulative/f'proposals/{cell}.npz')['logits_after']
                from ..mainline_continuous_full18_v1_1.runtime import terminal
                assert terminal(after,goal['target'],goal['original_terminal_positive_margin'],meta)==epoch_result['fixed_target_pass']
            assert epoch_result['success']==bool(epoch_result['fixed_target_pass'] and epoch_result['cumulative_non_norm_pass'] and epoch_result['path_adopted'])
            batches.append(dict(cell=cell,epoch=epoch,batch_membership_verified=True,current_oldlogp_verified=cell.startswith('B4') and epoch>0,
                                target_selected_at_current_batch=True,success=epoch_result['success']))
        final=previous.arrays(OUT/f'final/{cell}.npz')
        if previous_adoption:
            o,p,r=previous_adoption;assert np.array_equal(final['theta'],p['stored_parameters'])
            for a,k in [('m','m_predicted'),('v','v_predicted'),('steps','step_predicted')]:assert np.array_equal(final[a],o[k])
            if cell.startswith('B4'):
                assert np.array_equal(final['value_theta'],p['stored_value_parameters'])
                for a,k in [('value_m','value_m_predicted'),('value_v','value_v_predicted'),('value_steps','value_step_predicted')]:assert np.array_equal(final[a],o[k])
        else:
            assert np.array_equal(final['theta'],last_boot['theta'])
            for a,k in [('m','m_before'),('v','v_before'),('steps','step_before')]:assert np.array_equal(final[a],last_boot[k])
        assert result['actual_live_hash_before']==result['actual_live_hash_after'] and result['final_generation']==generation<=16
        c=result['counts'];assert c['continuous_iterations']<=200 and c['parameter_evaluations']<=1000 and c['jacobian_evaluations']<=1000
        assert c['restoration_objective_calls']+c['continuous_target_objective_calls']<=1000
        assert c['research_live_commits']==c['optimizer_step_calls']==c['Learner_update_calls']==0
        assert result['window_success']==(len(result['batches'])==len(EPOCHS) and all(r['success'] for r in result['batches']))
        for handle in handles:handle.remove()
    verify(e['bindings'],e['external'])
    write_at(OUT,'review.json',dict(passed=True,checks=answers,cumulative_checks=cum,batch_checks=batches,
        independent_state_comparisons=(len(answers)+len(cum))*7680+sum(a.get('states',0) for a in batches),
        new_independent_autograd_calls=ordinary_autograd+extra[0],actual_forward_counts=forwards,
        selection_action_rows=sum(a['autodiff_action_rows'] for a in selections),selection_reviews=selections,
        new_solver_calls=0,training_permission=False,seconds=monotonic()-begin))
    print(dict(review_passed=True,steps=len(answers),batches=len(batches)),flush=True)

if __name__=='__main__':main()
