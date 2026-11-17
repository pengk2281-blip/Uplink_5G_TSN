"""Pass existing accepted endpoints to the unchanged actual stored certificate."""
from pathlib import Path
from time import monotonic
from unittest.mock import patch
import math
import numpy as np
import torch
from .mainline_safe_witness_trial_v1.common import ROOT,BASE,RUN,REPRESENTATIVES,read,sha,verify,write_at,save_at,seal,deadline
from .mainline_behavior_repair_trial_v1 import worker
from .mainline_behavior_repair_trial_v1.math_core import flat,forward,policy_loss,value_loss,predict_adam,install_prediction
from .mainline_behavior_repair_trial_v1.transaction import snapshot,digest
from .mainline_behavior_repair_design_v1.gate_spec import displacement_safe
from .mainline_behavior_contract_review_20261008.common import load_metadata
from .mainline_safe_witness_trial_v1.base_review import arrays_for
from .mainline_safe_witness_trial_v1.oracle import joint_proxy
from .mainline_safe_witness_trial_v1 import candidate_review as independent
from .mainline_explicit_correction_target_audit_v1.spec import state,margins
from rl_training.stage8c4n_learning import Policy,Value

OUT=BASE/'artifacts/mainline_endpoint_gate_repair_v1'
PARENT=BASE/'artifacts/mainline_safe_witness_endpoint_audit_v1'
PROTO=BASE/'docs/MAINLINE_ENDPOINT_GATE_REPAIR_V1_PROTOCOL.md'


def permission(raw_success,slack,full,signed,theta,before,delta):
    """Auxiliary slack describes internal restoration; actual gates decide eligibility."""
    return bool(raw_success and math.isfinite(slack) and slack>=0 and full.ndim==signed.ndim==1 and full.size==signed.size>0 and
        np.isfinite(full).all() and np.isfinite(signed).all() and np.all(full>=0) and np.all(signed>=0) and
        displacement_safe(before.tolist(),theta.tolist(),delta.tolist()))


def controls():
    a=np.array([1.]);t=np.array([.5]);b=np.array([0.]);d=np.array([1.])
    assert permission(True,.1,a,a,t,b,d)
    cases=[(False,.1,a,a,t),(True,float('nan'),a,a,t),(True,-1.,a,a,t),
        (True,.1,np.array([-1e-300]),a,t),(True,.1,a,np.array([-1e-300]),t),
        (True,.1,np.array([float('inf')]),a,t),(True,.1,a,a,np.array([1.1])),
        (True,.1,a,a,np.array([.001])),(True,.1,np.array([]),np.array([]),t)]
    for success,s,f,v,x in cases:assert not permission(success,s,f,v,x,b,d)
    return dict(passed=True,checks=10,positive_auxiliary_not_automatic_rejection=True,
        risk_full_and_exact_norm_not_relaxed=True,stored_certificate_still_required=True)


def main():
    if OUT.exists():raise FileExistsError('one additive endpoint gate repair registration')
    begin=monotonic();end=begin+600;m=read(PARENT/'delivery_manifest.json');verify(m['bindings'],m['external'])
    assert read(PARENT/'decision.json')['status']=='READ_ONLY_SAFE_WITNESS_ENDPOINT_AUDIT_CLOSED'
    files=[Path(__file__),PROTO,PARENT/'delivery_manifest.json']
    entry=dict(bindings={**m['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=m['external'],
        scope=REPRESENTATIVES,existing_endpoints_only=True,new_solver_calls=0,new_J_evaluations=0,
        auxiliary_gate_repaired=True,all_original_final_gates_retained=True,training_permission=False)
    write_at(OUT,'entry.json',entry);rows=[];forward_counts={};current_cell=None
    def observe(module,args):
        if isinstance(module,(Policy,Value)):
            key='policy' if isinstance(module,Policy) else 'value'
            c=forward_counts[current_cell];c[key+'_batches']+=1;c[key+'_states']+=len(args[0])
    hook=torch.nn.modules.module.register_module_forward_pre_hook(observe)
    try:
        write_at(OUT,'controls.json',controls());torch.set_num_threads(1);meta,pairs=load_metadata()
        for cell in REPRESENTATIVES:
            current_cell=cell;forward_counts[cell]=dict(policy_batches=0,policy_states=0,value_batches=0,value_states=0)
            deadline(end);record=read(RUN/'restoration'/f'{cell}.json');plan=read(RUN/'representation'/f'{cell}.json')
            first=record['stages'][0];assert len(record['stages'])==1 and record['chosen_stage'] is None
            with np.load(RUN/'restoration'/f'{cell}.npz',allow_pickle=False) as z:u=z['final_u'];assert np.array_equal(u,z['stage1_u'])
            assert digest(u)==first['u_hash']==record['final_x_hash']
            with np.load(RUN/'signed'/f'{cell}.npz',allow_pickle=False) as z:
                theta=z['stored_parameters'];cached=z['logits'];weights=z['weights'];signed=z['full_signed']
            l,b,a,old_loss=arrays_for(cell);before=snapshot(l);counts=worker.initial_counts()
            # Independent full proxy recomputation; no optimization and no new parameter position.
            full=joint_proxy(cell,l,b,meta,a['theta_before'],a['delta_predicted'],a['logits_before'],old_loss,u,plan)
            allowed=permission(first['success'],first['slack'],full,signed,theta,a['theta_before'],a['delta_predicted'])
            row=dict(cell=cell,eligible_for_actual_stored_certificate=allowed,slack=first['slack'],
                raw_full_pass=bool(np.all(full>=0)),signed_full_pass=bool(np.all(signed>=0)),new_solver_calls=0,new_J_evaluations=0,
                source_iterations=record['total_iterations'],source_parameters=read(RUN/'cells'/f'{cell}.json')['counts']['parameter_evaluations'])
            if not allowed:
                row.update(status='REJECT_ACTUAL_CONSTRAINTS_BEFORE_CERTIFICATE',full_safe_correction_certified=False)
                rows.append(row);assert snapshot(l).fingerprint()==before.fingerprint();continue
            endpoints=sorted((RUN/'accepted_positions'/cell).glob('*.json'));last=read(endpoints[-1])
            assert last['mode']==0 and last['point_hash']==__import__('hashlib').sha256(u.tobytes()).hexdigest()
            original=flat(l.policy);assert np.array_equal(original.numpy(),a['theta_before'])
            delta,states,_,_=predict_adam(l.policy,l.opt,torch.tensor(a['g_total']),l.config['max_grad_norm'])
            assert np.allclose(delta.numpy(),a['delta_predicted'],atol=1e-10,rtol=1e-8)
            assert np.allclose(torch.cat([v['exp_avg'].reshape(-1) for v in states]).numpy(),a['moment_m_predicted'],atol=1e-10,rtol=1e-8)
            assert np.allclose(torch.cat([v['exp_avg_sq'].reshape(-1) for v in states]).numpy(),a['moment_v_predicted'],atol=1e-10,rtol=1e-8)
            old=forward(l.policy,original,b['dx'],b['dp'],b['dm'],counts).detach().numpy()
            newtheta=torch.tensor(theta);new=forward(l.policy,newtheta,b['dx'],b['dp'],b['dm'],counts).detach().numpy()
            assert np.array_equal(old,a['logits_before']) and np.array_equal(new,cached)
            oldw=torch.tensor(old).softmax(-1).numpy();neww=torch.tensor(new).softmax(-1).numpy()
            assert np.array_equal(neww,weights)
            with torch.no_grad():oldloss=float(policy_loss(l,b,original,counts));newloss=float(policy_loss(l,b,newtheta,counts))
            vb=va=None;value_delta=np.empty(0);stored_value=np.empty(0)
            if cell.startswith('B4_'):
                vt=flat(l.value).requires_grad_(True);vl=value_loss(l,b,vt,counts);vg=torch.autograd.grad(vl,vt)[0].detach();counts['autograd_calls']+=1
                vd,vs,_,_=predict_adam(l.value,l.vopt,vg,l.config['max_grad_norm'])
                vb=float(vl.detach());value_delta=vd.numpy();stored_value=(vt.detach()+vd).numpy()
                with torch.no_grad():va=float(value_loss(l,b,torch.tensor(stored_value),counts))
            target=plan['joint_correction']['target'];i=target['global_index']
            proof=margins(new[i],target,plan['joint_correction']['positive_margin'])
            target_ok=state(new[i],meta[i])['regret']=='0' and proof['satisfied']
            errors=[i for i,mm in enumerate(meta) if state(old[i],mm)['regret']!='0']
            with patch.object(worker,'OUT',OUT):
                finite=worker.certificate(cell,old,new,oldw,neww,meta,pairs,errors,a['theta_before'],theta,a['delta_predicted'],oldloss,newloss,vb,va,end)
            save_at(OUT,'proposals/'+cell+'.npz',dict(u=u,actual_delta=theta-a['theta_before'],stored_parameters=theta,
                value_delta=value_delta,stored_value_parameters=stored_value,logits_before=old,logits_after=new,weights_before=oldw,weights_after=neww))
            status=finite['status'] if target_ok else 'REJECT_STORED_TARGET'
            counts['final_parameter_proposals']=1;counts['candidate_vector_archives']=1
            result=dict(cell=cell,status=finite['status'],target_gated_status=status,finite=finite,counts=counts,
                original_live_hash_before=before.fingerprint(),original_live_hash_after=snapshot(l).fingerprint())
            write_at(OUT,'cells/'+cell+'.json',result)
            with patch.object(independent,'OUT',OUT):checked=independent.candidate_review(cell,meta,pairs,result,end)
            assert snapshot(l).fingerprint()==before.fingerprint()
            row.update(status=status,full_safe_correction_certified=status=='SAFE_CORRECTION',finite=finite,
                original_target_pass=bool(target_ok),target_proof=proof,value_storage_verified=True,independent_certificate=checked,
                counts=counts,new_parameter_positions=0,uncommitted_existing_endpoint=True)
            rows.append(row)
        write_at(OUT,'analysis.json',dict(cells=rows,complete_model_forward_counts=forward_counts,
            forward_count_scope='all primary, full-proxy and independent certificate policy/value calls',
            original_trial_not_reclassified=True,no_live_commit=True,new_solver_calls=0,new_J_evaluations=0))
        passed=[r['cell'] for r in rows if r.get('full_safe_correction_certified')]
        write_at(OUT,'decision.json',dict(status='ENDPOINT_GATE_REPAIR_VALIDATION_CLOSED',coverage=len(rows),safe_correction=len(passed),passed=passed,
            remaining=[r['cell'] for r in rows if not r.get('full_safe_correction_certified')],new_solver_calls=0,new_J_evaluations=0,
            original18_verified=False,original_trial_not_reclassified=True,training_permission=False,seconds=monotonic()-begin))
        lines=['# 恢复阶段准入传递链修复','',f'**六个原末点均覆盖；其中{len(passed)}/6通过完整实际存储安全纠错证书。** 这是对既有确定末点的附加验证，旧试验不改判，全18尚未重新验证。','',
            '|边界|阶段准入|完整证书|实际纠错|','|---|---|---|---:|']
        for r in rows:lines.append(f"|{r['cell']}|{r['eligible_for_actual_stored_certificate']}|{r['status']}|{r.get('finite',{}).get('counts',{}).get('corrected','—')}|")
        lines+=['','修复规则：正辅助变量描述额外内缩问题，不能独立否决已满足原完整代理、独立signed风险与精确实际范数的末点。准入只允许继续完整实际证书检查；二进制风险、实际贪心退化、固定目标、政策与价值目标均保留，任何失败仍拒绝。','',
            '无新求解、导数或新的参数位置；重新核对同一末点的前向、损失与B4原价值Adam预测，并由独立证书实现再核对。所有候选保留在影子验证中，不更新实际学习器，不训练，不保存checkpoint。原预算与原半径不增加。','']
        (OUT/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8');verify(entry['bindings'],entry['external']);deadline(end)
    except BaseException as exc:
        write_at(OUT,'failure.json',dict(error=repr(exc),no_retry=True));raise
    finally:
        hook.remove();seal(OUT,entry)
    sealed=read(OUT/'delivery_manifest.json');verify(sealed['bindings'],sealed['external']);print(read(OUT/'decision.json'),flush=True)


if __name__=='__main__':main()
