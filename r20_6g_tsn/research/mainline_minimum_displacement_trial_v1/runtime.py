import sys
from time import monotonic
from unittest.mock import patch
import numpy as np,torch
from .common import *
from .domain import Domain,exact_domain
from ..mainline_safe_witness_trial_v1.constructor import RestorationConstructor
from ..mainline_safe_witness_trial_v1.counters import initial_counts
from ..mainline_safe_witness_trial_v1.base_review import arrays_for
from ..mainline_safe_witness_trial_v1 import candidate_review as independent
from ..mainline_behavior_repair_trial_v1 import worker
from ..mainline_behavior_repair_trial_v1.math_core import flat,forward,policy_loss,value_loss,predict_adam
from ..mainline_behavior_repair_trial_v1.transaction import snapshot,digest
from ..mainline_behavior_contract_review_20261008.common import load_metadata
from ..mainline_behavior_repair_append_log_v1.transport import AppendOnlySink
from ..mainline_zero_guard_trial_v1.telemetry import GuardRecorder
from ..mainline_explicit_correction_target_audit_v1.spec import state,margins


def blocked(*a,**k):raise AssertionError('training or checkpoint saving forbidden')


def main(cell):
    e=entry();assert cell in CELLS;begin=monotonic();cfg=settings();end=begin+cfg['cell_seconds']
    torch.set_num_threads(1);counts=dict(initial_counts(),minimum_norm_solver_calls=0,minimum_norm_objective_calls=0)
    sink=AppendOnlySink(cell,OUT,65536);observer=GuardRecorder(sink)
    observer.attach(counts);observer.external_phase('preparation',counts)
    try:
        with patch.object(worker.Learner,'update',blocked),patch.object(torch.optim.Adam,'step',blocked),patch.object(torch,'save',blocked):
            meta,pairs=load_metadata();l,b,a,oldloss=arrays_for(cell);before=snapshot(l)
            theta=flat(l.policy);assert np.array_equal(theta.numpy(),a['theta_before'])
            # Reconfirm the original Adam vector and moment prediction, without committing it.
            delta,states,_,_=predict_adam(l.policy,l.opt,torch.tensor(a['g_total']),l.config['max_grad_norm'])
            assert np.allclose(delta.numpy(),a['delta_predicted'],atol=1e-10,rtol=1e-8)
            assert np.allclose(torch.cat([v['exp_avg'].flatten() for v in states]).numpy(),a['moment_m_predicted'],atol=1e-10,rtol=1e-8)
            assert np.allclose(torch.cat([v['exp_avg_sq'].flatten() for v in states]).numpy(),a['moment_v_predicted'],atol=1e-10,rtol=1e-8)
            obj=RestorationConstructor(l,b,meta,theta,torch.tensor(a['delta_predicted']),a['logits_before'],oldloss,cfg,counts,end,
                observer=observer,cell=cell,proxy_source_hash=e['bindings']['r20_6g_tsn/research/mainline_behavior_repair_trial_v1/constructor.py'])
            prior=read(OLD_RUN/'representation'/f'{cell}.json')
            assert obj.target_record==prior['joint_correction'] and obj.radius==prior['norm_reserve']['radius']
            parent_result=read(PARENT/'cells'/f'{cell}.json');k=parent_result['factor']
            assert parent_result['expanded_safe_witness'] and parent_result['all_other_original_protections_pass']
            with np.load(PARENT/'proposals'/f'{cell}.npz',allow_pickle=False) as z:
                old_u=z['u'].copy();seed=z['v'].copy();parent_theta=z['stored_parameters'].copy()
            assert (k*seed).tobytes()==old_u.tobytes()
            warm_theta=a['theta_before']+obj.radius*(k*seed)
            assert np.array_equal(warm_theta,parent_theta)
            domain=Domain(obj,k)
            write_at(OUT,f'representation/{cell}.json',obj.plan)
            write_at(OUT,f'domain/{cell}.json',dict(factor=k,original_radius=obj.radius,diagnostic_radius=k*obj.radius,
                roundoff_proof=domain.roundoff,original_physical_initializer_bitwise_unchanged=True,
                original_Adam_and_final_certificate_unchanged=True,original_source_basis=obj.source_binding))
            final,solver=domain.solve(seed);obj.started=None
            full,signed=domain.full(final);data=obj.signed_values(k*final);stored=data['theta'].numpy()
            weights=data['weights'];new=data['logits'];old=a['logits_before'];oldw=torch.tensor(old).softmax(-1).numpy()
            with torch.no_grad():newloss=float(policy_loss(l,b,torch.tensor(stored),counts))
            vb=va=None;vd=np.empty(0);vstored=np.empty(0)
            if cell.startswith('B4_'):
                vt=flat(l.value).requires_grad_(True);vl=value_loss(l,b,vt,counts);vg=torch.autograd.grad(vl,vt)[0].detach();counts['autograd_calls']+=1
                value_delta,_,_,_=predict_adam(l.value,l.vopt,vg,l.config['max_grad_norm'])
                vd=value_delta.numpy();vstored=(vt.detach()+value_delta).numpy();vb=float(vl.detach())
                with torch.no_grad():va=float(value_loss(l,b,torch.tensor(vstored),counts))
            errors=[i for i,m in enumerate(meta) if state(old[i],m)['regret']!='0']
            observer.external_phase('actual_certificate',counts)
            with patch.object(worker,'OUT',OUT):
                finite=worker.certificate(cell,old,new,oldw,weights,meta,pairs,errors,a['theta_before'],stored,a['delta_predicted'],oldloss,newloss,vb,va,end)
            target=obj.selected_target;target_proof=margins(new[target['global_index']],target,obj.target_margin)
            target_ok=bool(target_proof['satisfied'] and state(new[target['global_index']],meta[target['global_index']])['regret']=='0')
            norm=exact_domain(a['theta_before'],stored,a['delta_predicted'],k)
            assert norm['pass_original']==finite['norm_safe']
            dangerous=['greedy_regression','mask_errors','H_errors','last_errors','retry_errors','expected_increase','high_increase',
                'binary_expected_increase','binary_high_increase','unresolved']
            from fractions import Fraction as F
            progress=bool(F(finite['entry_binary_expected_after'])<F(finite['entry_binary_expected_before']) and
                F(finite['entry_ideal_expected']['160'][1][1])<F(finite['entry_ideal_expected']['160'][0][0]))
            other=bool(target_ok and finite['objectives_safe'] and not any(finite['counts'][x] for x in dangerous) and
                finite['counts']['corrected']>0 and F(finite['entry_greedy_regret_after'])<F(finite['entry_greedy_regret_before']) and progress)
            raw_squared_smaller=F(norm['actual_squared'])<F(parent_result['exact_norm']['actual_squared'])
            reduced=bool(other and norm['pass_diagnostic'] and np.all(full>=0) and np.all(signed>=0) and raw_squared_smaller)
            save_at(OUT,f'proposals/{cell}.npz',dict(v=final,u=k*final,actual_delta=stored-a['theta_before'],stored_parameters=stored,
                logits_before=old,logits_after=new,weights_before=oldw,weights_after=weights,value_delta=vd,stored_value_parameters=vstored,
                full_diagnostic=full,signed_diagnostic=signed))
            assert snapshot(l).fingerprint()==before.fingerprint();counts['candidate_vector_archives']=1
            result=dict(cell=cell,status=finite['status'],finite=finite,solver=solver,counts=counts,factor=k,exact_norm=norm,
                full_diagnostic_pass=bool(np.all(full>=0)),signed_diagnostic_pass=bool(np.all(signed>=0)),
                original_target_pass=target_ok,target_proof=target_proof,all_other_original_protections_pass=other,
                expanded_safe_witness=bool(other and norm['pass_diagnostic']),
                other_protections_pass_but_original_norm_reject=bool(other and norm['pass_diagnostic'] and not norm['pass_original']),
                parent_norm_ratio=parent_result['exact_norm']['norm_ratio'],parent_exact_squared=parent_result['exact_norm']['actual_squared'],
                exact_smaller_than_parent=bool(raw_squared_smaller),new_lower_displacement_witness=reduced,
                best_certified_norm_ratio=norm['norm_ratio'] if reduced else parent_result['exact_norm']['norm_ratio'],
                local_optimizer_only=True,global_minimum_certified=False,prior_witness_preserved=True,
                original_live_hash_before=before.fingerprint(),original_live_hash_after=snapshot(l).fingerprint(),seconds=monotonic()-begin)
            write_at(OUT,f'cells/{cell}.json',result)
            observer.external_phase('complete',counts)
            write_at(OUT,f'timing/{cell}.json',observer.summary())
            print(dict(cell=cell,status=result['status'],iterations=solver['iterations'],expanded_witness=result['expanded_safe_witness'],
                corrected=finite['counts']['corrected'],risk_increases=finite['counts']['expected_increase'],norm_ratio=norm['norm_ratio'],
                lower_witness=reduced,parent_norm_ratio=result['parent_norm_ratio']),flush=True)
    except BaseException as exc:
        write_at(OUT,f'cell_failures/{cell}.json',dict(error=repr(exc),counts=counts,automatic_retries=0,seconds=monotonic()-begin));raise
    finally:sink.close()

if __name__=='__main__':main(sys.argv[1])
